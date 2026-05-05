#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"
echo "[train:all] Todos os .jsonl em storage/datasets/approved/ (ordem por nome de ficheiro)"
cd "${root}/neural-core"
./pyvenv/bin/python -m orion_neural.training.runTraining --from-approved-all --extend-vocab "$@"
cd "${root}"
python3 scripts/bumpModelArtifactVersion.py
