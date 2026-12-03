#!/usr/bin/env bash
# Phase 1 Frozen-Clock Evaluation (dual-provider Gemini or OpenAI + built-in done_head + stall triggers).
#
# Run in two terminals OR let this script launch both server + eval in tmux (mirrors scripts/eval.sh).
#
# Examples:
#   PROVIDER=gemini GEMINI_API_KEY=... CKPT_DIR=runs/ckpts/mme_vla_suite_scripted/phase1_scripted_200_fullft/7999 bash scripts/eval_scripted_phase1.sh
#   PROVIDER=openai OPENAI_API_KEY=... MODEL_NAME=gpt-4o bash scripts/eval_scripted_phase1.sh
#   PURE_ONE_TURN=1 bash scripts/eval_scripted_phase1.sh

set -euo pipefail

PROVIDER="${PROVIDER:-gemini}"         # "gemini" or "openai"
MODEL_NAME="${MODEL_NAME:-}"           # empty -> gemini-2.5-pro / gpt-4o
POLICY_NAME="${POLICY_NAME:-phase1_scripted_200_fullft}"
CKPT_ID="${CKPT_ID:-7999}"
CKPT_DIR="${CKPT_DIR:-runs/ckpts/mme_vla_suite_scripted/${POLICY_NAME}/${CKPT_ID}}"
SEED="${SEED:-7}"
PORT="${PORT:-8021}"
GPU_SERVER="${GPU_SERVER:-0}"
GPU_CLIENT="${GPU_CLIENT:-1}"
ONLY_TASKS="${ONLY_TASKS:-}"
PURE_ONE_TURN="${PURE_ONE_TURN:-0}"
USE_RETRIEVAL="${USE_RETRIEVAL:-0}"
RETRIEVAL_DIR="${RETRIEVAL_DIR:-data/robomme_scripted_200/retrieval_index}"

EXTRA_ARGS="--args.use-scripted --args.scripted-provider=${PROVIDER}"
if [ -n "${MODEL_NAME}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --args.scripted-model-name=${MODEL_NAME}"
fi
if [ -n "${ONLY_TASKS}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --args.only-tasks=${ONLY_TASKS}"
fi
if [ "${PURE_ONE_TURN}" == "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --args.pure-one-turn"
fi
if [ "${USE_RETRIEVAL}" == "1" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --args.use-retrieval --args.retrieval-store-dir=${RETRIEVAL_DIR}"
fi

SESSION="scripted_${PROVIDER}_${POLICY_NAME}_ckpt${CKPT_ID}_p${PORT}"
echo "Starting tmux session: ${SESSION}"
echo "  Server GPU: ${GPU_SERVER} | Client GPU: ${GPU_CLIENT} | Port: ${PORT}"
echo "  Checkpoint: ${CKPT_DIR}"
echo "  Eval args:  ${EXTRA_ARGS}"

tmux new-session -d -s "${SESSION}" -n "serve_policy"
tmux send-keys -t "${SESSION}:serve_policy" \
    "CUDA_VISIBLE_DEVICES=${GPU_SERVER} uv run scripts/serve_policy.py --seed=${SEED} --port=${PORT} policy:checkpoint --policy.dir=${CKPT_DIR} --policy.config=mme_vla_suite_scripted" Enter

sleep 25

tmux new-window -t "${SESSION}" -n "eval"
tmux send-keys -t "${SESSION}:eval" "micromamba activate robomme" Enter
tmux send-keys -t "${SESSION}:eval" \
    "CUDA_VISIBLE_DEVICES=${GPU_CLIENT} python examples/robomme/eval.py --args.model-seed=${SEED} --args.port=${PORT} --args.policy-name=${POLICY_NAME} --args.model-ckpt-id=${CKPT_ID} ${EXTRA_ARGS}; tmux wait-for -S scripted-eval-done" Enter

tmux wait-for scripted-eval-done
tmux kill-session -t "${SESSION}" 2>/dev/null || true
