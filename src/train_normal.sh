#!/usr/bin/env bash
set -euo pipefail

config=$1
cuda=$2
port=$3
IFS=',' read -r -a devices <<< "$cuda"
nproc=${#devices[@]}

CUDA_VISIBLE_DEVICES="$cuda" \
torchrun \
    --nnodes=1 \
    --nproc_per_node="$nproc" \
    --master_addr=localhost \
    --master_port="$port" \
    ./train.py \
    --config "$config" \
    --trainer normal
