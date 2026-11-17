#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
echo "============="

python -m venv venv
source venv/bin/activate

pip install torch==2.14.1 \
  --index-url https://download.pytorch.org/whl/cu126

pip install numpy nvtx "transformers==4.57.6" \
  "datasets==3.6.0" \
  "nvidia-ml-py>=12,<14"

exec python run.py "$@"
