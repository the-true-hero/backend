#!/usr/bin/env bash
set -euo pipefail
cd /home/z0z0r4/projects/SSCD
PIXIV_BENCH=${PIXIV_BENCH:-/mnt/e/PixivBench}
for file in "$PIXIV_BENCH"/service_pids/*.pid; do
  [[ -f "$file" ]] || continue
  pid=$(cat "$file")
  kill "$pid" 2>/dev/null || true
  rm -f "$file"
done
docker compose stop qdrant
