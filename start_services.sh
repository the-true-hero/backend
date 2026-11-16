#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_DIR=$(pwd)
export PIXIV_BENCH=${PIXIV_BENCH:-./data/PixivBench}
export SSCD_STATE_DIR=${SSCD_STATE_DIR:-./data/state}
if [[ -f "$SSCD_STATE_DIR/seaweedfs/credentials.env" ]]; then source "$SSCD_STATE_DIR/seaweedfs/credentials.env"; fi
if [[ -z "${REDIS_HOST_PORT:-}" && -n "${COMPOSE_ENV_FILE:-}" && -f "$COMPOSE_ENV_FILE" ]]; then
  REDIS_HOST_PORT=$(sed -n 's/^REDIS_HOST_PORT=//p' "$COMPOSE_ENV_FILE" | tail -n 1)
fi
REDIS_HOST_PORT=${REDIS_HOST_PORT:-6379}
export REDIS_HOST_PORT
export REDIS_URL=${REDIS_URL:-redis://127.0.0.1:${REDIS_HOST_PORT}/0}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OPENBLAS_NUM_THREADS=4
export PYTHONUTF8=1
PYTHON=${PYTHON:-python3}
FEATURE_WORKER_DEVICES=${FEATURE_WORKER_DEVICES:-0}
IFS=',' read -r -a WORKER_DEVICES <<< "$FEATURE_WORKER_DEVICES"
declare -A SEEN_DEVICES
for device in "${WORKER_DEVICES[@]}"; do
  device=${device//[[:space:]]/}
  if [[ -z "$device" || -n "${SEEN_DEVICES[$device]:-}" ]]; then
    echo 'FEATURE_WORKER_DEVICES must contain distinct devices, e.g. 0,1 or cpu' >&2; exit 2
  fi
  SEEN_DEVICES[$device]=1
done
FEATURE_WORKERS=${#WORKER_DEVICES[@]}
export FEATURE_WORKER_DEVICES FEATURE_WORKERS
COMPOSE_ENV_ARGS=()
if [[ -n "${COMPOSE_ENV_FILE:-}" ]]; then COMPOSE_ENV_ARGS=(--env-file "$COMPOSE_ENV_FILE")
elif [[ -f .env ]]; then COMPOSE_ENV_ARGS=(--env-file .env); fi
compose(){ docker compose "${COMPOSE_ENV_ARGS[@]}" "$@"; }
mkdir -p "$PIXIV_BENCH/service_logs" "$PIXIV_BENCH/service_pids" "$PIXIV_BENCH/vector_db/qdrant" "$SSCD_STATE_DIR"
compose up -d qdrant redis seaweed-master seaweed-volume seaweed-s3 query webapp embed-api
for attempt in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:6333/healthz >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS http://127.0.0.1:6333/healthz >/dev/null
for attempt in $(seq 1 30); do
  if docker exec sscd-redis-1 redis-cli ping 2>/dev/null | rg -q PONG; then break; fi
  sleep 1
done
[[ "$(docker exec sscd-redis-1 redis-cli ping 2>/dev/null || true)" == PONG ]]
for script in feature_worker.py; do
  for pidfile in "$PIXIV_BENCH"/service_pids/feature_worker_*.pid; do
    [[ -f "$pidfile" ]] || continue
    number=${pidfile##*feature_worker_}; number=${number%.pid}
    if (( number > FEATURE_WORKERS )); then kill "$(cat "$pidfile")" 2>/dev/null || true; fi
  done
  for number in $(seq 1 "$FEATURE_WORKERS"); do
    pidfile="$PIXIV_BENCH/service_pids/feature_worker_${number}.pid"
    device=${WORKER_DEVICES[$((number-1))]//[[:space:]]/}
    torch_device=$device
    if [[ "$device" =~ ^[0-9]+$ ]]; then torch_device="cuda:$device"; fi
    devicefile="$PIXIV_BENCH/service_pids/feature_worker_${number}.device"
    desired="$torch_device|$REDIS_URL"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      if [[ -f "$devicefile" ]] && [[ "$(cat "$devicefile")" == "$desired" ]]; then continue; fi
      kill "$(cat "$pidfile")" 2>/dev/null || true
    fi
    echo "$desired" > "$devicefile"
    setsid -f bash -c 'echo $$ > "$1"; exec env PYTHONPATH="$2/services" REDIS_URL="$3" FEATURE_QUEUE_NAME=features SSCD_DEVICE="$4" "$5" "$2/services/feature_worker.py"' _ \
      "$pidfile" "$PROJECT_DIR" "$REDIS_URL" "$torch_device" "$PYTHON" > "$PIXIV_BENCH/service_logs/feature_worker_${number}.log" 2>&1
  done
done
for attempt in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:8100/health >/dev/null 2>&1 && curl -fsS http://127.0.0.1:8102/health >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS http://127.0.0.1:8100/health >/dev/null
curl -fsS http://127.0.0.1:8102/health >/dev/null
echo 'SSCD services are ready: http://127.0.0.1:8100/'
