#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
robot_lab_root="$PWD"
robot_lab_python="${ROBOT_LAB_PYTHON:-$robot_lab_root/.venv/bin/python}"
if [ ! -x "$robot_lab_python" ]; then
  echo "Set up the local environment first: bash setup.sh" >&2
  exit 1
fi
case "${1:-}" in
  pi) robot_lab_directory=pi-lab; robot_lab_app=pi_app.py ;;
  safety) robot_lab_directory=safety-lab; robot_lab_app=isaac_app.py ;;
  groot) robot_lab_directory=groot-lab; robot_lab_app=groot_app.py ;;
  humanoid) robot_lab_directory=humanoid-lab; robot_lab_app=humanoid_app.py ;;
  *) echo "Usage: bash run.sh {pi|safety|groot|humanoid} [serve|test|prepare|check|login-modal]" >&2; exit 2 ;;
esac
cd "$robot_lab_directory"
case "${2:-serve}" in
  serve) exec "$robot_lab_python" -u server.py ;;
  login-modal) exec "$robot_lab_python" -m modal token new ;;
  test)
    "$robot_lab_python" -m unittest discover -s . -p 'test_*.py' -v
    for robot_lab_ui_test in test_ui.cjs test_viewer.cjs; do
      if [ -f "$robot_lab_ui_test" ]; then node "$robot_lab_ui_test"; fi
    done
    ;;
  prepare|check)
    case "$robot_lab_directory" in
      groot-lab|humanoid-lab) ;;
      *) echo "This lab prepares its environment when you start a session in the viewer." >&2; exit 2 ;;
    esac
    if [ "$2" = prepare ]; then
      exec "$robot_lab_python" -m modal run "$robot_lab_app"
    else
      exec "$robot_lab_python" -c 'import json; from access import check_accounts; print(json.dumps(check_accounts(), indent=2))'
    fi
    ;;
  *) echo "Unknown command: $2" >&2; exit 2 ;;
esac
