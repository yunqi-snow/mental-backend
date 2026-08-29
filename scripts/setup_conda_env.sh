#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${1:-mental_health_py312}"
CONDA_BIN="${CONDA_BIN:-conda}"

"${CONDA_BIN}" create -y -n "${ENV_NAME}" python=3.12
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install --upgrade pip
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install -r requirements.txt
