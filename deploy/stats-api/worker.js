/**
 * Neurazor Live Lichess Stats API (Cloudflare Worker + KV)
 *
 * Single GET endpoint returning live Lichess ELO rating, games played, won, lost,
 * drawn, win/score percentages, per-time-control ratings, and live game status.
 *
 * Why KV-backed?
 * Lichess rate-limits (HTTP 429) shared Cloudflare Workers egress IPs. A tiny
 * change-detecting sync service on the Oracle VPS (which already runs Neurazor
 * 24/7 on a dedicated IP) pushes fresh snapshots to POST /internal/sync whenever
 * stats change. Public GET requests read directly from Cloudflare KV at the edge
 * in <20ms with zero Lichess 429 errors.
 *
 * Routes:
 *   GET  /              -> Live JSON stats for Neurazor (or ?username=<name>)
 *   GET  /api/stats     -> Alias for /
 *   GET  /stats         -> Alias for /
 *   GET  /health        -> Service health check
 *   POST /internal/sync -> Authenticated (Bearer SYNC_SECRET) snapshot upsert
 */

const USERNAME_RE = /^[A-Za-z0-9_-]{2,20}$/;
const STANDARD_TIME_CONTROLS = ["blitz", "rapid", "bullet", "classical"];
const CACHE_TTL_SECONDS = 10;
const UPSTREAM_TIMEOUT_MS = 8000;
const MAX_SYNC_BODY_BYTES = 65536;
const USER_AGENT = "NeurazorStatsAPI/1.0 (+https://github.com/SomSamantray/nnue-chess-engine)";

const BASE_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Accept",
  "X-Content-Type-Options": "nosniff",
};

export function parseUsername(raw, defaultUsername = "Neurazor") {
  const candidate = (raw == null || raw === "") ? defaultUsername : String(raw).trim();
  if (!USERNAME_RE.test(candidate)) {
    return null;
  }
  return candidate;
}

function roundPct(numerator, denominator) {
  if (!denominator || denominator <= 0) return 0;
  return Math.round((numerator / denominator) * 10000) / 100;
}

function normalizePerf(perf) {
  if (!perf || typeof perf !== "object") return null;
  const games = Number(perf.games ?? 0);
  if (!Number.isFinite(games) || games <= 0) {
    // Lichess assigns provisional 3000/1500 ratings to unplayed time controls; exclude them.
    return null;
  }
  const rating = Number(perf.rating);
  if (!Number.isFinite(rating)) return null;
  return {
    elo: rating,
    games,
    rd: Number.isFinite(Number(perf.rd)) ? Number(perf.rd) : null,
    prog: Number.isFinite(Number(perf.prog)) ? Number(perf.prog) : 0,
    provisional: Boolean(perf.prov),
  };
}

export function normalizeLichessStats(raw, options = {}) {
  const perfs = raw?.perfs && typeof raw.perfs === "object" ? raw.perfs : {};
  const ratings = {};
  let primaryTimeControl = null;
  let primaryGames = -1;

  for (const tc of STANDARD_TIME_CONTROLS) {
    const normalized = normalizePerf(perfs[tc]);
    ratings[tc] = normalized;
    if (normalized && normalized.games > primaryGames) {
      primaryGames = normalized.games;
      primaryTimeControl = tc;
    }
  }

  const count = raw?.count && typeof raw.count === "object" ? raw.count : {};
  const won = Math.max(0, Number(count.win ?? 0) || 0);
  const lost = Math.max(0, Number(count.loss ?? 0) || 0);
  const drawn = Math.max(0, Number(count.draw ?? 0) || 0);
  const countedAll = Math.max(0, Number(count.all ?? 0) || 0);
  const gamesPlayed = countedAll > 0 ? countedAll : (won + lost + drawn);

  const username =
    typeof raw?.username === "string" && raw.username
      ? raw.username
      : (options.requestedUsername ?? "Neurazor");
  const defaultUsername = options.defaultUsername ?? "Neurazor";
  const isDefaultBot = username.toLowerCase() === defaultUsername.toLowerCase();
  const playingUrl =
    typeof raw?.playing === "string" && raw.playing.startsWith("https://")
      ? raw.playing
      : null;

  return {
    username,
    title: typeof raw?.title === "string" ? raw.title : null,
    elo: primaryTimeControl ? ratings[primaryTimeControl].elo : null,
    primary_time_control: primaryTimeControl,
    games_played: gamesPlayed,
    won,
    lost,
    drawn,
    win_rate_pct: roundPct(won, gamesPlayed),
    score_pct: roundPct(won + 0.5 * drawn, gamesPlayed),
    ratings,
    live: {
      playing: Boolean(playingUrl),
      game_url: playingUrl,
      watch_url:
        isDefaultBot && options.watchUrl
          ? options.watchUrl
          : `https://lichess.org/@/${encodeURIComponent(username)}/tv`,
    },
    profile_url:
      typeof raw?.url === "string" && raw.url
        ? raw.url
        : `https://lichess.org/@/${encodeURIComponent(username)}`,
    updated_at: (options.now instanceof Date ? options.now : new Date()).toISOString(),
  };
}

/**
 * Constant-time token comparison using SHA-256 digests so lengths are never leaked.
 */
export async function verifyBearerToken(authHeader, expectedSecret) {
  if (typeof authHeader !== "string" || typeof expectedSecret !== "string" || !expectedSecret) {
    return false;
  }
  const match = /^Bearer\s+(.+)$/i.exec(authHeader.trim());
  if (!match) return false;
  const provided = match[1].trim();
  if (!provided) return false;

  const encoder = new TextEncoder();
  const [providedHash, expectedHash] = await Promise.all([
    crypto.subtle.digest("SHA-256", encoder.encode(provided)),
    crypto.subtle.digest("SHA-256", encoder.encode(expectedSecret)),
  ]);
  const a = new Uint8Array(providedHash);
  const b = new Uint8Array(expectedHash);
  if (typeof crypto.subtle.timingSafeEqual === "function") {
    return crypto.subtle.timingSafeEqual(a, b);
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

function jsonResponse(body, status = 200, extraHeaders = {}, isHead = false) {
  const headers = new Headers({
    ...BASE_HEADERS,
    "Content-Type": "application/json; charset=utf-8",
    ...extraHeaders,
  });
  return new Response(isHead ? null : JSON.stringify(body, null, 2), { status, headers });
}

export function createHandler(deps = {}) {
  const fetchFn = deps.fetch ?? globalThis.fetch;
  const nowFn = deps.now ?? (() => new Date());

  return {
    async fetch(request, env = {}, _ctx = undefined) {
      const url = new URL(request.url);
      const method = request.method.toUpperCase();
      const isHead = method === "HEAD";
      const pathname = url.pathname.replace(/\/+$/, "") || "/";
      const defaultUsername = env?.LICHESS_USERNAME || "Neurazor";
      const watchUrl = env?.WATCH_URL || "https://neurazor.pages.dev";

      if (method === "OPTIONS") {
        return new Response(null, {
          status: 204,
          headers: {
            ...BASE_HEADERS,
            "Access-Control-Max-Age": "86400",
          },
        });
      }

      // Internal authenticated sync endpoint for Oracle VPS -> Cloudflare KV
      if (pathname === "/internal/sync") {
        if (method !== "POST") {
          return jsonResponse(
            { error: "Method not allowed", allowed: ["POST"] },
            405,
            { Allow: "POST", "Cache-Control": "no-store" }
          );
        }
        const authorized = await verifyBearerToken(request.headers.get("Authorization"), env?.SYNC_SECRET);
        if (!authorized) {
          console.error(JSON.stringify({ event: "sync_unauthorized", path: pathname }));
          return jsonResponse({ error: "Unauthorized" }, 401, { "Cache-Control": "no-store" });
        }
        if (!env?.STATS_KV) {
          console.error(JSON.stringify({ event: "sync_missing_kv" }));
          return jsonResponse({ error: "STATS_KV binding not configured" }, 500, { "Cache-Control": "no-store" });
        }

        const contentLength = Number(request.headers.get("Content-Length") || 0);
        if (Number.isFinite(contentLength) && contentLength > MAX_SYNC_BODY_BYTES) {
          return jsonResponse({ error: "Payload too large" }, 413, { "Cache-Control": "no-store" });
        }

        let raw;
        try {
          raw = await request.json();
        } catch {
          return jsonResponse({ error: "Invalid JSON body" }, 400, { "Cache-Control": "no-store" });
        }

        const username = parseUsername(raw?.username, defaultUsername);
        if (!username) {
          return jsonResponse({ error: "Invalid username in sync payload" }, 400, { "Cache-Control": "no-store" });
        }

        const normalized = normalizeLichessStats(raw, {
          requestedUsername: username,
          defaultUsername,
          watchUrl,
          now: nowFn(),
        });

        const kvKey = `user:${normalized.username.toLowerCase()}`;
        await env.STATS_KV.put(kvKey, JSON.stringify(normalized));
        console.log(JSON.stringify({
          event: "sync_updated",
          username: normalized.username,
          elo: normalized.elo,
          games_played: normalized.games_played,
          won: normalized.won,
          lost: normalized.lost,
          drawn: normalized.drawn,
        }));

        return jsonResponse(
          {
            ok: true,
            username: normalized.username,
            elo: normalized.elo,
            games_played: normalized.games_played,
            updated_at: normalized.updated_at,
          },
          200,
          { "Cache-Control": "no-store" }
        );
      }

      if (method !== "GET" && method !== "HEAD") {
        return jsonResponse(
          { error: "Method not allowed", allowed: ["GET", "HEAD", "OPTIONS"] },
          405,
          { Allow: "GET, HEAD, OPTIONS", "Cache-Control": "no-store" },
          isHead
        );
      }

      if (pathname === "/health") {
        return jsonResponse(
          {
            status: "ok",
            service: "neurazor-api",
            default_username: defaultUsername,
            kv_configured: Boolean(env?.STATS_KV),
          },
          200,
          { "Cache-Control": "no-store" },
          isHead
        );
      }

      if (pathname !== "/" && pathname !== "/api/stats" && pathname !== "/stats") {
        return jsonResponse(
          {
            error: "Not found",
            endpoints: ["/", "/api/stats", "/stats", "/health"],
          },
          404,
          { "Cache-Control": "no-store" },
          isHead
        );
      }

      const username = parseUsername(url.searchParams.get("username"), defaultUsername);
      if (!username) {
        return jsonResponse(
          {
            error: "Invalid Lichess username. Must be 2-20 characters matching [A-Za-z0-9_-].",
          },
          400,
          { "Cache-Control": "no-store" },
          isHead
        );
      }

      const kvKey = `user:${username.toLowerCase()}`;
      if (env?.STATS_KV) {
        try {
          const stored = await env.STATS_KV.get(kvKey, "json");
          if (stored && typeof stored === "object") {
            console.log(JSON.stringify({
              event: "stats_request",
              username: stored.username ?? username,
              source: "kv",
              elo: stored.elo,
              games_played: stored.games_played,
              status: 200,
            }));
            return jsonResponse(
              stored,
              200,
              {
                "Cache-Control": `public, max-age=${CACHE_TTL_SECONDS}, s-maxage=${CACHE_TTL_SECONDS}, stale-while-revalidate=30`,
                "X-Data-Source": "kv",
              },
              isHead
            );
          }
        } catch (err) {
          console.error(JSON.stringify({
            event: "kv_read_error",
            username,
            error: err instanceof Error ? err.message : String(err),
          }));
        }
      }

      // Direct upstream fallback for non-synced usernames (best-effort)
      try {
        const upstreamUrl = `https://lichess.org/api/user/${encodeURIComponent(username)}`;
        const upstream = await fetchFn(upstreamUrl, {
          method: "GET",
          headers: { Accept: "application/json", "User-Agent": USER_AGENT },
          signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
        });

        if (upstream.status === 404) {
          return jsonResponse(
            { error: "Lichess user not found", username },
            404,
            { "Cache-Control": "public, max-age=30" },
            isHead
          );
        }

        if (upstream.status === 429) {
          const retryAfter = upstream.headers.get("Retry-After") || "60";
          return jsonResponse(
            { error: "Lichess API rate limited; please retry shortly.", retry_after_seconds: Number(retryAfter) || 60 },
            429,
            { "Retry-After": retryAfter, "Cache-Control": "no-store" },
            isHead
          );
        }

        if (!upstream.ok) {
          return jsonResponse(
            { error: "Upstream Lichess API error", upstream_status: upstream.status },
            502,
            { "Cache-Control": "no-store" },
            isHead
          );
        }

        const raw = await upstream.json();
        const payload = normalizeLichessStats(raw, {
          requestedUsername: username,
          defaultUsername,
          watchUrl,
          now: nowFn(),
        });

        return jsonResponse(
          payload,
          200,
          {
            "Cache-Control": `public, max-age=${CACHE_TTL_SECONDS}, s-maxage=${CACHE_TTL_SECONDS}, stale-while-revalidate=30`,
            "X-Data-Source": "lichess-direct",
          },
          isHead
        );
      } catch (err) {
        const isTimeout = err instanceof Error && (err.name === "TimeoutError" || err.name === "AbortError");
        console.error(JSON.stringify({
          event: "upstream_fetch_failed",
          username,
          timeout: isTimeout,
          error: err instanceof Error ? err.message : String(err),
        }));
        return jsonResponse(
          { error: isTimeout ? "Timed out fetching Lichess API" : "Failed to reach Lichess API" },
          isTimeout ? 504 : 502,
          { "Cache-Control": "no-store" },
          isHead
        );
      }
    },
  };
}

export default createHandler();
