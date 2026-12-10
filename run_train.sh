#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source ~/refactor-agent/.venv-train/bin/activate
export HF_HOME=~/refactor-agent/hf_cache
python train_sft.py 2>&1 | tee -a train.log
