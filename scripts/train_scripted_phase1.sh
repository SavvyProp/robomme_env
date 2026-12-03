#!/usr/bin/env bash
# Phase 1 System 1 SFT: Full fine-tuning warm-started from Yinpei/perceptual-framesamp-modul
# with compiled macro-scripts (max_token_len=256) and built-in SeqVLA-style done_head.
#
# Prerequisites on the GPU machine:
#   1. Compact dataset built via scripts/build_scripted_phase1_data.sh
#   2. Pretrained checkpoint downloaded to $INIT_CKPT_PARAMS
#      (e.g. git clone https://huggingface.co/Yinpei/perceptual-framesamp-modul runs/ckpts/mme_vla_suite/perceptual-framesamp-modul)
#   3. Reference norm_stats copied:
#      mkdir -p runs/assets/mme_vla_suite_scripted/robomme
#      cp assets/norm_stats.json runs/assets/mme_vla_suite_scripted/robomme/norm_stats.json
#
# Hardware: 1x H100 80GB (FSDP_DEVICES=1) or 4x A40 40GB (FSDP_DEVICES=4).

set -euo pipefail

EXP_NAME="${EXP_NAME:-phase1_scripted_200_fullft}"
DATASET_PATH="${DATASET_PATH:-data/robomme_scripted_200}"
INIT_CKPT_PARAMS="${INIT_CKPT_PARAMS:-runs/ckpts/mme_vla_suite/perceptual-framesamp-modul/79999/params}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
FSDP_DEVICES="${FSDP_DEVICES:-4}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_STEPS="${NUM_STEPS:-8000}"
WANDB_FLAG="${WANDB_FLAG:---wandb-enabled}"

mkdir -p runs/assets/mme_vla_suite_scripted/robomme
if [ ! -f runs/assets/mme_vla_suite_scripted/robomme/norm_stats.json ]; then
    cp assets/norm_stats.json runs/assets/mme_vla_suite_scripted/robomme/norm_stats.json
fi

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
uv run scripts/train.py mme_vla_suite_scripted \
    --exp-name="${EXP_NAME}" \
    --dataset-path="${DATASET_PATH}" \
    --init-ckpt-path="${INIT_CKPT_PARAMS}" \
    --batch-size="${BATCH_SIZE}" \
    --fsdp-devices="${FSDP_DEVICES}" \
    --num-train-steps="${NUM_STEPS}" \
    --save-interval=2000 \
    --keep-period=2000 \
    --skip-tentative-run \
    ${WANDB_FLAG}
