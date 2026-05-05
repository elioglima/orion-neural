#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
vocab="${root}/storage/vocab/vocabulary.json"

echo "[reset] A limpar artefactos de modelo (treino, versões, active); a manter ${vocab}"

if [[ ! -f "${vocab}" ]]; then
  echo "[reset] Aviso: ${vocab} não existe ainda." >&2
fi

find "${root}/storage/models/training" -maxdepth 1 -type d -name 'run_*' -exec rm -rf {} + 2>/dev/null || true
rm -f "${root}/storage/models/training/.last_run_dir.txt"

for d in "${root}/storage/models/versions"/v*; do
  [[ -d "${d}" ]] || continue
  rm -rf "${d}"
done

mkdir -p "${root}/storage/models/versions"
printf '%s\n' '{"sequence": 0, "entries": []}' > "${root}/storage/models/versions/registry.json"

rm -f "${root}/storage/models/active/model.orion" "${root}/storage/models/active/promptCheckpoint.txt" 2>/dev/null || true

for sub in staging archive; do
  p="${root}/storage/models/${sub}"
  if [[ -d "${p}" ]]; then
    find "${p}" -mindepth 1 -maxdepth 1 -exec rm -rf {} + 2>/dev/null || true
  fi
done

echo "[reset] Concluído. Vocabulário não foi apagado."
echo "[reset] Nota: use --extend-vocab no runTraining para manter o vocabulary.json e acrescentar palavras ou símbolos novos ao fim (vocabulário incremental)."
