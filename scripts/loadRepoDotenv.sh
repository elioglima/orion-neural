#!/usr/bin/env bash
_orion_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_orion_root="$(cd "${_orion_script_dir}/.." && pwd)"
if [[ -f "${_orion_root}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${_orion_root}/.env"
  set +a
fi
unset _orion_script_dir _orion_root
