#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
cd "$PROJECT_DIR"

embed_repo=${EMBED_REPO_DIR:-../embed}
utils_repo=${UTILS_REPO_DIR:-../utils}
# All tests, including mocked embed workers, run in containers.
docker build \
  --build-context "embed-src=$embed_repo" \
  --build-context "utils-src=$utils_repo" \
  -f tests/Dockerfile -t truehero-tests:local .
redis_container=
test_network="truehero-tests-$$"
cleanup(){
  if [[ -n "$redis_container" ]]; then docker rm -f "$redis_container" >/dev/null; fi
  docker network rm "$test_network" >/dev/null
}
docker network create "$test_network" >/dev/null
trap cleanup EXIT
if [[ -z "${TRUEHERO_TEST_REDIS_URL:-}" ]]; then
  redis_container=$(docker run -d --rm --network "$test_network" --network-alias test-redis redis:7.4-alpine redis-server --save '' --appendonly no)
  TRUEHERO_TEST_REDIS_URL=redis://test-redis:6379/0
  for _ in $(seq 1 30); do
    if docker exec "$redis_container" redis-cli ping >/dev/null 2>&1; then break; fi
    sleep .1
  done
fi
docker run --rm --network "$test_network" -e TRUEHERO_TEST_REDIS_URL="$TRUEHERO_TEST_REDIS_URL" truehero-tests:local
