#!/usr/bin/env bash
# Shared Compose environment loading for start_services.sh/stop_services.sh.
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_DIR"
COMPOSE_ENV_ARGS=()
if [[ -n "${COMPOSE_ENV_FILE:-}" ]]; then
  [[ -f "$COMPOSE_ENV_FILE" ]] || { echo "Missing COMPOSE_ENV_FILE" >&2; exit 2; }
  COMPOSE_ENV_ARGS=(--env-file "$COMPOSE_ENV_FILE")
  SSCD_ENV_FILE=$COMPOSE_ENV_FILE
elif [[ -f .env ]]; then
  COMPOSE_ENV_ARGS=(--env-file .env)
  SSCD_ENV_FILE=.env
fi
if [[ -n "${SSCD_ENV_FILE:-}" ]]; then
  # Deployment env files use shell-compatible KEY=value assignments.
  set -a
  source "$SSCD_ENV_FILE"
  set +a
fi
export SSCD_STATE_DIR=${SSCD_STATE_DIR:-./data/state}
if [[ -f "$SSCD_STATE_DIR/seaweedfs/credentials.env" ]]; then
  set -a
  source "$SSCD_STATE_DIR/seaweedfs/credentials.env"
  set +a
fi
compose(){ docker compose "${COMPOSE_ENV_ARGS[@]}" "$@"; }
