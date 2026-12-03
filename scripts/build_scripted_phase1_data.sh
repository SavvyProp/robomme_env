#!/usr/bin/env bash
# Build the disk-lean (~8.5 GB) Option A stratified 200-episode Phase 1 dataset on the GPU machine.
# Prerequisites:
#   1. Raw HDF5 files decompressed under $RAW_DATA_PATH (default: data/robomme_data_h5)
#   2. OPENPI_DATA_HOME set with pi05_vision_encoder downloaded
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/build_scripted_phase1_data.sh
#   TARGET_EPISODES=0 bash scripts/build_scripted_phase1_data.sh   # full 1,600 episodes (~66 GB)

set -euo pipefail

RAW_DATA_PATH="${RAW_DATA_PATH:-data/robomme_data_h5}"
OUTPUT_DIR="${OUTPUT_DIR:-data/robomme_scripted_200}"
TARGET_EPISODES="${TARGET_EPISODES:-200}"
REVEAL_MODE="${REVEAL_MODE:-split}"
SEED="${SEED:-42}"
BUILD_RETRIEVAL="${BUILD_RETRIEVAL:-1}"

echo "=== [1/3] Building compact 4x4 + JPEG dataset + scripts_manifest.json ==="
uv run python -m scripted_control.data.build_compact_dataset \
    --raw-data-path "${RAW_DATA_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --target-total-episodes "${TARGET_EPISODES}" \
    --reveal-mode "${REVEAL_MODE}" \
    --done-window-frames 5 \
    --jpeg-quality 95 \
    --seed "${SEED}" \
    --overwrite

echo "=== [2/3] Inspecting audit report (${OUTPUT_DIR}/meta/audit_samples.txt) ==="
head -n 60 "${OUTPUT_DIR}/meta/audit_samples.txt"

if [ "${BUILD_RETRIEVAL}" == "1" ]; then
    echo "=== [3/3] Seeding Turn-0 retrieval index (RGB descriptor for zero-VRAM client lookup) ==="
    uv run python -m scripted_control.data.build_retrieval_index \
        --dataset-dir "${OUTPUT_DIR}" \
        --output-store-dir "${OUTPUT_DIR}/retrieval_index" \
        --descriptor-mode rgb
fi

echo "=== Dataset ready at ${OUTPUT_DIR} ==="
du -sh "${OUTPUT_DIR}"
