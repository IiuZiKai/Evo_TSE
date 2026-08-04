#!/usr/bin/env bash
set -euo pipefail

config=$1
cuda=$2
port=$3
IFS=',' read -r -a devices <<< "$cuda"
nproc=${#devices[@]}

launch_args=(
    --num_machines=1
    --num_processes="$nproc"
    --gpu_ids="$cuda"
    --main_process_port="$port"
)
if (( nproc > 1 )); then
    launch_args+=(--multi_gpu)
fi

accelerate launch "${launch_args[@]}" ./train.py --config "$config" --trainer normal
