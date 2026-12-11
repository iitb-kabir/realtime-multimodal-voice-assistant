#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${CUDA_VISIBLE_DEVICES:=1}"
export CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "${PYTHON:-/data1/nasiruddink/miniconda3/envs/qwen25vl/bin/python}" server.py
