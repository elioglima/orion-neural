#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"
ORION_TRAIN_NO_BUMP=1 bash "${root}/scripts/trainFromPendingOrDefault.sh" "$@"
ver_raw="$(python3 "${root}/scripts/bumpModelArtifactVersion.py" --print-version-id)" || exit $?
read -r ver <<< "${ver_raw}"
if [[ -n "${ver}" ]]; then
  bash "${root}/scripts/setActiveModelVersion.sh" "${ver}"
  echo "[train:autoAndVersion] Versão ativa: ${ver} (active/model.orion)"
else
  echo "[train:autoAndVersion] Sem nova versão (bump ignorado); active/ inalterado." >&2
fi
