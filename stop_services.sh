#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PIXIV_BENCH=${PIXIV_BENCH:-./data/PixivBench}
COMPOSE_ENV_ARGS=()
if [[ -n "${COMPOSE_ENV_FILE:-}" ]]; then COMPOSE_ENV_ARGS=(--env-file "$COMPOSE_ENV_FILE")
elif [[ -f .env ]]; then COMPOSE_ENV_ARGS=(--env-file .env); fi
for file in "$PIXIV_BENCH"/service_pids/*.pid; do
  [[ -f "$file" ]] || continue
  pid=$(cat "$file");kill "$pid" 2>/dev/null || true
  rm -f "$file"
done
docker compose "${COMPOSE_ENV_ARGS[@]}" stop webapp query embed-api qdrant redis
