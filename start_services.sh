#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PIXIV_BENCH=${PIXIV_BENCH:-./data/PixivBench}
export SSCD_STATE_DIR=${SSCD_STATE_DIR:-./data/state}
if [[ -f "$SSCD_STATE_DIR/seaweedfs/credentials.env" ]]; then source "$SSCD_STATE_DIR/seaweedfs/credentials.env"; fi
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
VECTOR_WORKERS=${VECTOR_WORKERS:-2}
USER_WORKERS=${USER_WORKERS:-4}
for count in "$VECTOR_WORKERS" "$USER_WORKERS"; do
  if ! [[ "$count" =~ ^[1-9][0-9]*$ ]]; then echo 'VECTOR_WORKERS and USER_WORKERS must be positive integers' >&2; exit 2; fi
done
export VECTOR_WORKERS USER_WORKERS
export FEATURE_URL=${FEATURE_URL:-http://127.0.0.1:8101}
export VECTOR_URL=${VECTOR_URL:-http://127.0.0.1:8102}
mkdir -p "$PIXIV_BENCH/service_logs" "$PIXIV_BENCH/service_pids" "$PIXIV_BENCH/vector_db/qdrant" "$SSCD_STATE_DIR/service_queue"
docker compose up -d qdrant
for attempt in $(seq 1 60); do
  if curl -fsS http://127.0.0.1:6333/healthz >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS http://127.0.0.1:6333/healthz >/dev/null
for script in feature_service.py vector_service.py user_service.py; do
  pidfile="$PIXIV_BENCH/service_pids/$script.pid"
  configfile="$PIXIV_BENCH/service_pids/$script.config"
  case "$script" in
    feature_service.py) desired="devices=$FEATURE_WORKER_DEVICES" ;;
    vector_service.py) desired="workers=$VECTOR_WORKERS" ;;
    user_service.py) desired="workers=$USER_WORKERS" ;;
  esac
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    if [[ -f "$configfile" ]] && [[ "$(cat "$configfile")" == "$desired" ]]; then continue; fi
    kill "$(cat "$pidfile")" 2>/dev/null || true
  fi
  echo "$desired" > "$configfile"
  setsid -f bash -c 'echo $$ > "$1"; exec env PYTHONPATH="$(pwd)/services" PIXIV_BENCH="$PIXIV_BENCH" SSCD_STATE_DIR="$2" FEATURE_QUEUE_DB="$2/service_queue/features.sqlite3" VECTOR_QUEUE_DB="$2/service_queue/vectors.sqlite3" USER_QUEUE_DB="$2/service_queue/user.sqlite3" FEATURE_WORKER_DEVICES="$3" FEATURE_WORKERS="$4" VECTOR_WORKERS="$5" USER_WORKERS="$6" "$7" "services/$8"' _ \
    "$pidfile" "$SSCD_STATE_DIR" "$FEATURE_WORKER_DEVICES" "$FEATURE_WORKERS" "$VECTOR_WORKERS" "$USER_WORKERS" "$PYTHON" "$script" > "$PIXIV_BENCH/service_logs/${script%.py}.log" 2>&1
done
for pidfile in "$PIXIV_BENCH"/service_pids/feature_worker_*.pid; do
  [[ -f "$pidfile" ]] || continue
  number=${pidfile##*feature_worker_}; number=${number%.pid}
  if (( number > FEATURE_WORKERS )); then
    kill "$(cat "$pidfile")" 2>/dev/null || true
    rm -f "$pidfile"
  fi
done
for number in $(seq 1 "$FEATURE_WORKERS"); do
  script=feature_worker.py; pidfile="$PIXIV_BENCH/service_pids/feature_worker_${number}.pid"
  device=${WORKER_DEVICES[$((number-1))]//[[:space:]]/}
  torch_device=$device
  if [[ "$device" =~ ^[0-9]+$ ]]; then torch_device="cuda:$device"; fi
  devicefile="$PIXIV_BENCH/service_pids/feature_worker_${number}.device"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    if [[ -f "$devicefile" ]] && [[ "$(cat "$devicefile")" == "$torch_device" ]]; then continue; fi
    kill "$(cat "$pidfile")" 2>/dev/null || true
  fi
  log="$PIXIV_BENCH/service_logs/feature_worker_${number}.log"
  echo "$torch_device" > "$devicefile"
  setsid -f bash -c 'echo $$ > "$1"; exec env PYTHONPATH="$(pwd)/services" PIXIV_BENCH="$PIXIV_BENCH" SSCD_STATE_DIR="$2" FEATURE_QUEUE_DB="$2/service_queue/features.sqlite3" FEATURE_WORKERS="$3" SSCD_DEVICE="$4" "$5" "services/$6"' _ \
    "$pidfile" "$SSCD_STATE_DIR" "$FEATURE_WORKERS" "$torch_device" "$PYTHON" "$script" > "$log" 2>&1
done
echo 'Services started: http://127.0.0.1:8100/'
