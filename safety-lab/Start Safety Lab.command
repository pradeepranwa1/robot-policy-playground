#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if ! curl --silent --fail http://127.0.0.1:8769/api/state >/dev/null; then
  bash run.sh serve > /tmp/isaac-safety-server.log 2>&1 &
  for attempt in {1..30}; do
    if curl --silent --fail http://127.0.0.1:8769/api/state >/dev/null; then break; fi
    sleep 1
  done
fi
open http://127.0.0.1:8769
wait
