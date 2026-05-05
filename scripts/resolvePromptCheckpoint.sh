#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
marker="${root}/storage/models/active/promptCheckpoint.txt"
if [[ -f "${marker}" ]]; then
  ckpt="$(head -n 1 "${marker}" | tr -d '\r\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
  if [[ -n "${ckpt}" && -f "${ckpt}" ]]; then
    printf '%s' "${ckpt}"
    exit 0
  fi
fi
run_dir="$(python3 "${root}/scripts/selectBestTrainingRun.py")"
printf '%s' "${run_dir}/checkpoint.pt"
