# Multi-stage Dockerfile for running NNUE-Chess via lichess-bot on a CPU VPS.
# Match GCC 12 with Debian 12 Bookworm's runtime libstdc++6 ABI.
FROM gcc:12-bookworm AS builder

WORKDIR /src
COPY engine ./engine
RUN make -C engine release CXX=g++

FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 botuser

WORKDIR /app
RUN git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git /app/lichess-bot \
    && pip install --no-cache-dir -r /app/lichess-bot/requirements.txt

COPY --from=builder /src/engine/build/nnue-chess /app/engine/build/nnue-chess
COPY deploy/config.yml.example /app/deploy/config.yml.example
COPY deploy/run_bot.sh /app/deploy/run_bot.sh
RUN chmod +x /app/deploy/run_bot.sh /app/engine/build/nnue-chess \
    && mkdir -p /app/weights && chown -R botuser:botuser /app

USER botuser
ENV ENGINE_DIR=/app/engine/build \
    LICHESS_BOT_DIR=/app/lichess-bot \
    EVAL_FILE=<empty>

# Provide LICHESS_BOT_TOKEN at runtime:
#   docker run --rm -e LICHESS_BOT_TOKEN=... -e EVAL_FILE=/app/weights/best.nnue -v ./weights:/app/weights:ro nnue-chess-bot
ENTRYPOINT ["/app/deploy/run_bot.sh"]
