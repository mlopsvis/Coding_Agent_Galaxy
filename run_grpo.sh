#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source ~/refactor-agent/.venv-train/bin/activate
export HF_HOME=~/refactor-agent/hf_cache
export MODEL_PATH=~/refactor-agent/models/Qwen3-8B
export HF_HUB_DISABLE_XET=1
python train_grpo.py 2>&1 | tee -a grpo.log
