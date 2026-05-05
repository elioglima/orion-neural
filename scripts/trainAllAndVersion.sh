#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"

truthy() {
  case "${1:-}" in
  1 | true | TRUE | yes | YES) return 0 ;;
  *) return 1 ;;
  esac
}

pending_dir="${root}/storage/datasets/pending"
mkdir -p "${pending_dir}"
echo "[train:allAndVersion] repo_root=${root}" >&2
echo "[train:allAndVersion] pending_dir=${pending_dir} (usa storage/datasets/pending, não datasets/pending na raiz)" >&2
shopt -s nullglob
_pending_files=( "${pending_dir}"/*.jsonl )
if [[ ${#_pending_files[@]} -gt 0 ]]; then
  echo "[train:allAndVersion] ficheiros .jsonl em pending:" >&2
  ls -la "${_pending_files[@]}" >&2
else
  echo "[train:allAndVersion] nenhum .jsonl em pending (lista vazia)." >&2
fi
shopt -u nullglob
pending_count="$(
  find "${pending_dir}" -maxdepth 1 -type f -name '*.jsonl' 2>/dev/null | wc -l | tr -d '[:space:]'
)"

if truthy "${ORION_TRAIN_SYNC_APPROVED:-}"; then
  bash "${root}/scripts/syncApprovedJsonlToPending.sh"
  echo "[train:allAndVersion] ORION_TRAIN_SYNC_APPROVED: approved/ copiado para pending/ antes do treino." >&2
elif [[ "${pending_count}" != "0" ]]; then
  echo "[train:allAndVersion] A treinar ${pending_count} ficheiro(s) .jsonl na raiz de pending/ (sem copiar approved)." >&2
else
  echo "[train:allAndVersion] Erro: não há ficheiros .jsonl em ${pending_dir}/" >&2
  echo "  → Coloque os datasets novos na raiz de pending/ (sem subpastas), ou" >&2
  echo "  → ORION_TRAIN_SYNC_APPROVED=1 npm run train:allAndVersion -- --epochs 80" >&2
  echo "     (copia tudo de approved/ para pending/ e depois treina)." >&2
  exit 1
fi

promote_args=(--promote-pending --promote-pending-replace)
if truthy "${ORION_TRAIN_NO_PROMOTE:-}"; then
  promote_args=()
  echo "[train:allAndVersion] ORION_TRAIN_NO_PROMOTE: a saltar promote pending→approved após treino" >&2
fi

echo "[train:allAndVersion] pending/*.jsonl; dedupe (conversationDatabase.json); warm-start do checkpoint activo/melhor run; --extend-vocab; promote — ORION_TRAIN_NO_WARM_START=1 treina do zero; ORION_SKIP_VERSION_BUMP=1 sem nova versão" >&2
echo "[train:allAndVersion] logs extra: ORION_TRAIN_VERBOSE=1 ou npm run train:allAndVersion -- --verbose --epochs 80" >&2
cd "${root}/neural-core"
./pyvenv/bin/python -m orion_neural.training.runTraining \
  --from-pending \
  --extend-vocab \
  "${promote_args[@]}" \
  "$@"
cd "${root}"
ver_raw="$(python3 "${root}/scripts/bumpModelArtifactVersion.py" --print-version-id)" || exit $?
read -r ver <<< "${ver_raw}"
if [[ -n "${ver}" ]]; then
  bash "${root}/scripts/setActiveModelVersion.sh" "${ver}"
  echo "[train:allAndVersion] Versão ativa: ${ver} (active/model.orion + promptCheckpoint)"
else
  echo "[train:allAndVersion] Sem nova versão (bump ignorado); active/ inalterado." >&2
fi
