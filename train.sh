#!/bin/bash
# Train MoSTE on 4 GPUs. Edit the paths in the config first (see README).
#   bash train.sh                          # FF++ c23 protocol
#   CONFIG=./config/train_df40.yaml bash train.sh   # DF40 FS+FR protocol
CONFIG=${CONFIG:-./config/train.yaml}
NGPU=${NGPU:-4}

torchrun --nproc_per_node="${NGPU}" train.py \
  --config_path "${CONFIG}" \
  --ddp
