#!/usr/bin/env bash
set -euo pipefail
_root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${_root}/scripts/loadRepoDotenv.sh"
cd "${_root}/neural-runtime"
exec go run ./cmd/orionruntime -addr :8080 -model ../storage/models/active/model.orion
