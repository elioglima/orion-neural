#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"
if [[ $# -lt 1 ]] || [[ -z "${1// }" ]]; then
  echo "Uso: npm run model:active -- <versão>" >&2
  echo "Exemplo: npm run model:active -- v0001" >&2
  exit 1
fi
ver_raw="$1"
if [[ "${ver_raw}" == *"/"* ]] || [[ "${ver_raw}" == *".."* ]] || [[ "${ver_raw}" == "." ]] || [[ "${ver_raw}" == ".." ]]; then
  echo "Versão inválida: ${ver_raw}" >&2
  exit 1
fi
vdir="${root}/storage/models/versions/${ver_raw}"
src="${vdir}/model.orion"
ckpt="${vdir}/checkpoint.pt"

if [[ -f "${src}" ]]; then
  :
elif [[ -f "${ckpt}" ]]; then
  if [[ -z "${ORION_MODEL_AES_KEY:-}" ]]; then
    echo "Falta model.orion em ${vdir} e não há ORION_MODEL_AES_KEY no ambiente." >&2
    echo "Gere uma chave (hex 64) e repita, por exemplo:" >&2
    echo "  export ORION_MODEL_AES_KEY=\$(python3 -c \"import secrets; print(secrets.token_hex(32))\")" >&2
    echo "  npm run model:active -- ${ver_raw}" >&2
    echo "Ou: npm run export:orion -- --checkpoint ${ckpt} --output ${src}" >&2
    exit 1
  fi
  echo "[model:active] A exportar model.orion a partir de checkpoint.pt..."
  (cd "${root}/neural-core" && ./pyvenv/bin/python -m orion_neural.serialization.runExportOrion \
    --checkpoint "${ckpt}" \
    --output "${src}")
else
  echo "Não existe ${src} nem ${ckpt} em ${vdir}." >&2
  exit 1
fi

mkdir -p "${root}/storage/models/active"
cp "${src}" "${root}/storage/models/active/model.orion"
printf '%s\n' "${ckpt}" > "${root}/storage/models/active/promptCheckpoint.txt"
echo "active=model.orion <- versions/${ver_raw}/"
echo "promptCheckpoint=${ckpt}"
