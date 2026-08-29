#!/usr/bin/env bash
set -euo pipefail

if [ ! -f .env ]; then
  cp configs/development.env .env
fi

python -m uvicorn mental_backend.app:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8090}"
