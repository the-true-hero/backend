#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/scripts/runtime.sh"

compose up -d --build --wait --wait-timeout 180

echo 'truehero services and containerized GPU worker are ready: http://127.0.0.1:8100/'
