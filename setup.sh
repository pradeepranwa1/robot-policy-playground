#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
robot_lab_python="${1:-python3.12}"
"$robot_lab_python" -c 'import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12), "Use Python 3.11 or 3.12 for the pinned local dependencies."'
"$robot_lab_python" -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
echo "Local environment ready. Sign in with: .venv/bin/python -m modal token new"
