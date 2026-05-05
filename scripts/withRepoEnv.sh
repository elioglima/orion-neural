#!/usr/bin/env bash
set -euo pipefail
_root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${_root}/scripts/loadRepoDotenv.sh"
cd "${_root}/neural-core"
exec "$@"
