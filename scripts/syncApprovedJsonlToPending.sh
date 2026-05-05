#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
approved="${root}/storage/datasets/approved"
pending="${root}/storage/datasets/pending"
mkdir -p "${pending}"
n=0
shopt -s nullglob
for f in "${approved}"/*.jsonl; do
  cp -f "$f" "${pending}/"
  n=$((n + 1))
done
echo "[syncApprovedToPending] Copied ${n} file(s) from approved/ to pending/"
