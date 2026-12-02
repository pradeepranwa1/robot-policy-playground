#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if curl --silent --fail http://127.0.0.1:8768/api/state >/dev/null; then
    open http://127.0.0.1:8768
    exit 0
fi
bash run.sh serve &
pi_lab_pid=$!
trap 'kill "$pi_lab_pid" 2>/dev/null || true' EXIT
for attempt in {1..50}; do
    if curl --silent --fail http://127.0.0.1:8768/api/state >/dev/null; then
        open http://127.0.0.1:8768
        break
    fi
    sleep 0.2
done
wait "$pi_lab_pid"
