#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${root}/scripts/loadRepoDotenv.sh"
cd "$root/neural-core"
if [[ $# -lt 1 ]]; then
  echo "Uso: npm run prompt -- \"texto da pergunta\"" >&2
  echo "Exemplo: npm run prompt -- \"Bom dia\"" >&2
  echo "Opcional: ORION_CHECKPOINT=/caminho/checkpoint.pt npm run prompt -- \"olá\"" >&2
  echo "Ou: ORION_PROMPT_USE_BEST_VALLOSS=1 para ignorar a versão ativa e usar menor valLoss." >&2
  echo "Resumo automático no stderr (aprender o fluxo); calar: ORION_PROMPT_LOG=0" >&2
  echo "Passo a passo: ORION_INFER_VERBOSE=1 no .env (ou na linha de comando) antes de npm run prompt" >&2
  exit 1
fi
if [[ -n "${ORION_CHECKPOINT:-}" ]]; then
  CKPT="$ORION_CHECKPOINT"
elif [[ "${ORION_PROMPT_USE_BEST_VALLOSS:-}" == "1" ]]; then
  RUN="$(python3 "$root/scripts/selectBestTrainingRun.py")"
  CKPT="$RUN/checkpoint.pt"
else
  CKPT="$(bash "$root/scripts/resolvePromptCheckpoint.sh")"
fi
if [[ ! -f "$CKPT" ]]; then
  echo "Checkpoint inválido: $CKPT" >&2
  exit 1
fi
infer_extra=()
case "${ORION_INFER_VERBOSE:-}" in
  1 | true | TRUE | yes | YES) infer_extra+=(--verbose) ;;
esac
exec ./pyvenv/bin/python -m orion_neural.inference.runGenerate \
  --checkpoint "$CKPT" \
  --prompt "$*" \
  --device cpu \
  "${infer_extra[@]}"
