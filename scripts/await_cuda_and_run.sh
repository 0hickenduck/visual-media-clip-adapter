#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
while ! "$ROOT/.venv/bin/python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; do
  sleep 30
done
exec bash "$ROOT/scripts/run_all.sh"
