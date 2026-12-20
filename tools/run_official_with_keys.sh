#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Supply provider keys through your own protected environment or service configuration.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "${YINGZHI_PYTHON:-$PWD/runtime/venv_official/bin/python}" "$@"
