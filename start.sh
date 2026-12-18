#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Missing .venv. Run: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-5003}"
exec .venv/bin/python run.py --host "$HOST" --port "$PORT"
