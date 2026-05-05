#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"
cd "$root"
pending_count="$(find storage/datasets/pending -maxdepth 1 -type f -name '*.jsonl' 2>/dev/null | wc -l | tr -d '[:space:]')"
if [[ "${pending_count}" != "0" ]]; then
  echo "[train] Usando ${pending_count} ficheiro(s) .jsonl na raiz de storage/datasets/pending/ (após sucesso: move para approved/)"
  cd "${root}/neural-core"
  ./pyvenv/bin/python -m orion_neural.training.runTraining --from-pending --promote-pending --extend-vocab "$@"
else
  echo "[train] Nenhum .jsonl em pending; usando storage/datasets/approved/toyDataset.jsonl"
  cd "${root}/neural-core"
  ./pyvenv/bin/python -m orion_neural.training.runTraining --dataset toyDataset.jsonl --extend-vocab "$@"
fi
cd "${root}"
if [[ "${ORION_TRAIN_NO_BUMP:-}" != "1" ]]; then
  python3 scripts/bumpModelArtifactVersion.py
fi
