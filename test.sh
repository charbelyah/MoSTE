#!/bin/bash
# Evaluate a MoSTE checkpoint on the test sets listed in the config.
#   WEIGHTS=./weights/moste_ffpp.pth bash test.sh
CONFIG=${CONFIG:-./config/test.yaml}
WEIGHTS=${WEIGHTS:?set WEIGHTS=/path/to/ckpt_best.pth}

python test.py \
  --config_path "${CONFIG}" \
  --weights_path "${WEIGHTS}" \
  --output "./results/$(basename "${WEIGHTS}" .pth).json"
