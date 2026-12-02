#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${ROBOT_LAB_PYTHON:-$PWD/.venv/bin/python}" -m modal "$@"
