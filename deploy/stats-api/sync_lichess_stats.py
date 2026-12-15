#!/usr/bin/env python3
"""Lightweight Lichess -> Cloudflare Worker KV sync daemon for Neurazor.

Fetches public stats from https://lichess.org/api/user/<LICHESS_USERNAME> on
the Oracle VPS (dedicated clean IP) and pushes updates to the Cloudflare Worker
POST /internal/sync endpoint ONLY when stats change or after the heartbeat
interval expires, keeping daily KV writes well below Cloudflare's 1,000/day
free tier while keeping live ELO, games played, wins, and losses fresh within
seconds.

Required environment variables:
  SYNC_URL          e.g. https://neurazor-api.som-samantray-316.workers.dev/internal/sync
  SYNC_SECRET       Shared bearer secret matching the Worker's SYNC_SECRET binding
Optional environment variables:
  LICHESS_USERNAME  Default: Neurazor
  SYNC_INTERVAL_SEC Default: 20
  HEARTBEAT_SEC     Default: 1800 (30 minutes)
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

USER_AGENT = "NeurazorStatsSync/1.0 (+https://github.com/SomSamantray/nnue-chess-engine)"


def fetch_lichess_user(username: str, timeout: float = 10.0) -> dict:
    url = f"https://lichess.org/api/user/{urllib.parse.quote(username)}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def state_fingerprint(raw: dict) -> tuple:
    perfs = raw.get("perfs") or {}
    count = raw.get("count") or {}
    ratings_fp = tuple(
        (
            tc,
            int((perfs.get(tc) or {}).get("games") or 0),
            int((perfs.get(tc) or {}).get("rating") or 0),
            int((perfs.get(tc) or {}).get("prog") or 0),
        )
        for tc in ("blitz", "rapid", "bullet", "classical")
    )
    return (
        raw.get("username"),
        raw.get("title"),
        ratings_fp,
        int(count.get("all") or 0),
        int(count.get("win") or 0),
        int(count.get("loss") or 0),
        int(count.get("draw") or 0),
        raw.get("playing") or None,
    )


def push_to_worker(sync_url: str, sync_secret: str, raw: dict, timeout: float = 10.0) -> dict:
    body = json.dumps(raw).encode("utf-8")
    req = urllib.request.Request(
        sync_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {sync_secret}",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync Neurazor Lichess stats to Cloudflare Worker KV.")
    parser.add_argument("--once", action="store_true", help="Fetch and push once, then exit.")
    parser.add_argument(
        "--interval",
        type=float,
        default=float(os.environ.get("SYNC_INTERVAL_SEC", "20")),
        help="Polling interval in seconds (default: 20).",
    )
    parser.add_argument(
        "--heartbeat",
        type=float,
        default=float(os.environ.get("HEARTBEAT_SEC", "1800")),
        help="Force a KV refresh at most every N seconds even if unchanged (default: 1800).",
    )
    args = parser.parse_args()

    sync_url = os.environ.get("SYNC_URL", "").strip()
    sync_secret = os.environ.get("SYNC_SECRET", "").strip()
    username = os.environ.get("LICHESS_USERNAME", "Neurazor").strip() or "Neurazor"

    if not sync_url or not sync_secret:
        print("ERROR: SYNC_URL and SYNC_SECRET environment variables are required.", file=sys.stderr)
        return 1

    last_fp = None
    last_push_ts = 0.0

    while True:
        try:
            raw = fetch_lichess_user(username)
            fp = state_fingerprint(raw)
            now = time.monotonic()
            if args.once or fp != last_fp or (now - last_push_ts) >= args.heartbeat:
                res = push_to_worker(sync_url, sync_secret, raw)
                last_fp = fp
                last_push_ts = now
                print(
                    json.dumps(
                        {
                            "event": "synced",
                            "username": res.get("username"),
                            "elo": res.get("elo"),
                            "games_played": res.get("games_played"),
                            "updated_at": res.get("updated_at"),
                        }
                    ),
                    flush=True,
                )
        except urllib.error.HTTPError as exc:
            print(
                json.dumps({"event": "sync_http_error", "status": exc.code, "reason": str(exc.reason)}),
                file=sys.stderr,
                flush=True,
            )
            if args.once:
                return 1
        except Exception as exc:
            print(
                json.dumps({"event": "sync_error", "error": str(exc)}),
                file=sys.stderr,
                flush=True,
            )
            if args.once:
                return 1

        if args.once:
            return 0
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
