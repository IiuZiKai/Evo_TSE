
config=$1
cuda=$2
port=$3
CUDA_VISIBLE_DEVICES=$cuda \
torchrun \
    --nnodes=1 \
    --nproc_per_node=4 \
    --master_addr=localhost \
    --master_port=$port \
    ./train.py \
    --config $config \
    --trainer normal
