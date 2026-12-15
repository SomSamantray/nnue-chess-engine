import test from "node:test";
import assert from "node:assert/strict";
import { createHandler, normalizeLichessStats, parseUsername, verifyBearerToken } from "./worker.js";

const SAMPLE_NEURAZOR = {
  id: "neurazor",
  username: "Neurazor",
  title: "BOT",
  perfs: {
    bullet: { games: 0, rating: 3000, rd: 500, prog: 0, prov: true },
    blitz: { games: 464, rating: 2724, rd: 45, prog: 13 },
    rapid: { games: 0, rating: 3000, rd: 500, prog: 0, prov: true },
    classical: { games: 0, rating: 3000, rd: 500, prog: 0, prov: true },
  },
  url: "https://lichess.org/@/Neurazor",
  playing: "https://lichess.org/ki8seNVH/white",
  count: { all: 466, rated: 466, draw: 219, loss: 122, win: 125, playing: 1 },
};

function makeMockKV() {
  const store = new Map();
  return {
    store,
    async get(key, type) {
      const val = store.get(key);
      if (val === undefined) return null;
      return type === "json" ? JSON.parse(val) : val;
    },
    async put(key, value) {
      store.set(key, String(value));
    },
  };
}

test("parseUsername validates Lichess usernames and rejects injection", () => {
  assert.equal(parseUsername(null, "Neurazor"), "Neurazor");
  assert.equal(parseUsername("", "Neurazor"), "Neurazor");
  assert.equal(parseUsername("Magnus_Carlsen-1"), "Magnus_Carlsen-1");
  assert.equal(parseUsername("a"), null);
  assert.equal(parseUsername("../admin"), null);
  assert.equal(parseUsername("user?foo=bar"), null);
  assert.equal(parseUsername("this_username_is_way_too_long_123"), null);
});

test("verifyBearerToken performs constant-time comparison", async () => {
  assert.equal(await verifyBearerToken("Bearer secret_123", "secret_123"), true);
  assert.equal(await verifyBearerToken("bearer secret_123", "secret_123"), true);
  assert.equal(await verifyBearerToken("Bearer wrong", "secret_123"), false);
  assert.equal(await verifyBearerToken("Basic secret_123", "secret_123"), false);
  assert.equal(await verifyBearerToken(null, "secret_123"), false);
  assert.equal(await verifyBearerToken("Bearer secret_123", ""), false);
});

test("normalizeLichessStats extracts primary played ELO and ignores unplayed provisional 3000", () => {
  const fixedDate = new Date("2026-12-15T15:36:16.000Z");
  const stats = normalizeLichessStats(SAMPLE_NEURAZOR, {
    defaultUsername: "Neurazor",
    watchUrl: "https://neurazor.pages.dev",
    now: fixedDate,
  });

  assert.equal(stats.username, "Neurazor");
  assert.equal(stats.title, "BOT");
  assert.equal(stats.elo, 2724);
  assert.equal(stats.primary_time_control, "blitz");
  assert.equal(stats.games_played, 466);
  assert.equal(stats.won, 125);
  assert.equal(stats.lost, 122);
  assert.equal(stats.drawn, 219);
  assert.equal(stats.win_rate_pct, 26.82);
  assert.equal(stats.score_pct, 50.32);
  assert.deepEqual(stats.ratings.blitz, {
    elo: 2724,
    games: 464,
    rd: 45,
    prog: 13,
    provisional: false,
  });
  assert.equal(stats.ratings.bullet, null);
  assert.equal(stats.ratings.rapid, null);
  assert.equal(stats.ratings.classical, null);
  assert.deepEqual(stats.live, {
    playing: true,
    game_url: "https://lichess.org/ki8seNVH/white",
    watch_url: "https://neurazor.pages.dev",
  });
  assert.equal(stats.updated_at, "2026-12-15T15:36:16.000Z");
});

test("POST /internal/sync populates KV and GET /, /api/stats, /stats serve from KV without upstream calls", async () => {
  let upstreamCalls = 0;
  const mockKV = makeMockKV();
  const handler = createHandler({
    now: () => new Date("2026-12-15T15:45:00.000Z"),
    fetch: async () => {
      upstreamCalls += 1;
      throw new Error("Should not call upstream Lichess when KV has data");
    },
  });

  const env = {
    STATS_KV: mockKV,
    LICHESS_USERNAME: "Neurazor",
    WATCH_URL: "https://neurazor.pages.dev",
    SYNC_SECRET: "super_secret_sync_key",
  };

  // Unauthorized sync rejected with 401
  const rUnauth = await handler.fetch(
    new Request("https://neurazor-api.example.workers.dev/internal/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer wrong" },
      body: JSON.stringify(SAMPLE_NEURAZOR),
    }),
    env
  );
  assert.equal(rUnauth.status, 401);

  // Authorized sync writes normalized snapshot into KV
  const rSync = await handler.fetch(
    new Request("https://neurazor-api.example.workers.dev/internal/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: "Bearer super_secret_sync_key" },
      body: JSON.stringify(SAMPLE_NEURAZOR),
    }),
    env
  );
  assert.equal(rSync.status, 200);
  const syncBody = await rSync.json();
  assert.equal(syncBody.ok, true);
  assert.equal(syncBody.elo, 2724);
  assert.equal(syncBody.games_played, 466);

  // GET / and /api/stats serve from KV with 0 upstream Lichess calls
  for (const path of ["/", "/api/stats", "/stats"]) {
    const r = await handler.fetch(new Request(`https://neurazor-api.example.workers.dev${path}`), env);
    assert.equal(r.status, 200);
    assert.equal(r.headers.get("X-Data-Source"), "kv");
    assert.equal(r.headers.get("Access-Control-Allow-Origin"), "*");
    const body = await r.json();
    assert.equal(body.elo, 2724);
    assert.equal(body.games_played, 466);
    assert.equal(body.won, 125);
    assert.equal(body.lost, 122);
    assert.equal(body.drawn, 219);
  }
  assert.equal(upstreamCalls, 0);

  // HEAD returns empty body
  const rHead = await handler.fetch(new Request("https://neurazor-api.example.workers.dev/", { method: "HEAD" }), env);
  assert.equal(rHead.status, 200);
  assert.equal(await rHead.text(), "");

  // OPTIONS CORS preflight
  const rOpt = await handler.fetch(new Request("https://neurazor-api.example.workers.dev/", { method: "OPTIONS" }), env);
  assert.equal(rOpt.status, 204);

  // Health check
  const rHealth = await handler.fetch(new Request("https://neurazor-api.example.workers.dev/health"), env);
  assert.equal(rHealth.status, 200);
  assert.deepEqual(await rHealth.json(), {
    status: "ok",
    service: "neurazor-api",
    default_username: "Neurazor",
    kv_configured: true,
  });
});

test("Worker handles validation, method guards, 404s, rate limits, and upstream timeouts on fallback", async () => {
  const mockKV = makeMockKV();
  const handler = createHandler({
    fetch: async (url) => {
      if (url.endsWith("/MissingUser")) return new Response("Not Found", { status: 404 });
      if (url.endsWith("/RateLimited")) return new Response("Slow down", { status: 429, headers: { "Retry-After": "42" } });
      if (url.endsWith("/TimeoutUser")) {
        const err = new Error("The operation timed out");
        err.name = "TimeoutError";
        throw err;
      }
      return new Response("Internal", { status: 500 });
    },
  });
  const env = { STATS_KV: mockKV };

  assert.equal((await handler.fetch(new Request("https://api.test/", { method: "POST" }), env)).status, 405);
  assert.equal((await handler.fetch(new Request("https://api.test/internal/sync", { method: "GET" }), env)).status, 405);
  assert.equal((await handler.fetch(new Request("https://api.test/unknown"), env)).status, 404);
  assert.equal((await handler.fetch(new Request("https://api.test/?username=../etc/passwd"), env)).status, 400);
  assert.equal((await handler.fetch(new Request("https://api.test/?username=MissingUser"), env)).status, 404);

  const r429 = await handler.fetch(new Request("https://api.test/?username=RateLimited"), env);
  assert.equal(r429.status, 429);
  assert.equal(r429.headers.get("Retry-After"), "42");

  assert.equal((await handler.fetch(new Request("https://api.test/?username=TimeoutUser"), env)).status, 504);
  assert.equal((await handler.fetch(new Request("https://api.test/?username=BrokenUser"), env)).status, 502);
});
