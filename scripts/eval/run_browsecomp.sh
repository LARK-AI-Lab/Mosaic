#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
source scripts/models/qwen3.5-4B.sh

: "${HF_CHECKPOINT:?Set HF_CHECKPOINT to a local Hugging Face checkpoint directory}"
MODE=${MODE:-compact}
EVAL_DATASET_PATH=${EVAL_DATASET_PATH:-outputs/browsecomp/test.jsonl}
NUM_EXAMPLES=${NUM_EXAMPLES:-1266}
NUM_GPUS=${NUM_GPUS:-8}

[[ -f "$HF_CHECKPOINT/config.json" ]] || { echo "Missing $HF_CHECKPOINT/config.json" >&2; exit 1; }
[[ -f "$EVAL_DATASET_PATH" ]] || { echo "Missing $EVAL_DATASET_PATH. Run scripts/eval/prepare_browsecomp.py." >&2; exit 1; }
[[ "$NUM_EXAMPLES" =~ ^[1-9][0-9]*$ && "$NUM_EXAMPLES" -le 1266 ]] || { echo "NUM_EXAMPLES must be 1 to 1266" >&2; exit 1; }
[[ "$NUM_GPUS" =~ ^(2|4|8)$ ]] || { echo "NUM_GPUS must be 2, 4 or 8" >&2; exit 1; }

export SA_MAX_CONSECUTIVE_MALFORMED_TOOL_CALLS=8
export SA_SESSION_IG_ENABLED=0
case "$MODE" in
    single|compact)
        AGENT=examples.search_agent_compact_rl
        export SA_COMPACT_ENABLED=false
        if [[ "$MODE" == compact ]]; then
            export SA_COMPACT_ENABLED=true
        fi
        export SA_COMPACT_MAX_CONTEXT_TOKENS=131072
        export SA_COMPACT_RESERVE_TOKENS=16384
        export SA_COMPACT_MAX_COMPACTIONS=10
        export SA_SUMMARIZER_MODE=on_policy
        export SA_SUMMARIZER_TRAIN_SUMMARY_SESSION="$SA_COMPACT_ENABLED"
        export SA_SUMMARIZER_OFF_POLICY_MAX_TOKENS=16384
        export SA_SUMMARIZER_TEMPERATURE=0.1
        ;;
    subagent)
        AGENT=examples.search_agent_subagent_rl
        export SA_MAX_CONTEXT_TOKENS=131072
        export SA_RESERVE_TOKENS=16384
        export SA_MAX_NEW_TOKENS=16384
        export SA_FORK_MAX_SUBAGENTS=3
        export SA_MAX_FORK_CALLS_PER_ROLLOUT=10
        ;;
    *)
        echo "MODE must be single, compact or subagent" >&2
        exit 1
        ;;
esac

: "${JUDGE_API_KEY:?}" "${JUDGE_BASE_URL:?}" "${SERPER_API_KEY:?}" "${JINA_API_KEY:?}"
export JUDGE_MODEL=${JUDGE_MODEL:-deepseek-v4-flash}
export JUDGE_MAX_CONCURRENCY=${JUDGE_MAX_CONCURRENCY:-8}
export JUDGE_TIMEOUT_SECONDS=${JUDGE_TIMEOUT_SECONDS:-120}
export JUDGE_MAX_RETRIES=${JUDGE_MAX_RETRIES:-1}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${MEGATRON_LM_PATH:-}" ]]; then
    megatron_import=$(mktemp -d)
    trap 'rm -f "$megatron_import/megatron"; rmdir "$megatron_import"' EXIT
    ln -s "$(realpath -e "$MEGATRON_LM_PATH/megatron")" "$megatron_import/megatron"
    export PYTHONPATH="$megatron_import:$PYTHONPATH"
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_ADDRESS=local

HF_CHECKPOINT=$(realpath "$HF_CHECKPOINT")
EVAL_DATASET_PATH=$(realpath "$EVAL_DATASET_PATH")
OUTPUT_DIR=${OUTPUT_DIR:-outputs/browsecomp/$(basename "$HF_CHECKPOINT")/$MODE/$NUM_EXAMPLES}
mkdir -p "$OUTPUT_DIR"
export SA_EVAL_OUTPUT_DIR="$(realpath "$OUTPUT_DIR")"
export SA_EVAL_MODE="$MODE"
export SA_EVAL_NUM_EXAMPLES="$NUM_EXAMPLES"

python3 train.py \
    "${MODEL_ARGS[@]}" \
    --custom-config-path <(printf '%s\n' 'sglang_data_parallel_size: 1' 'sglang_pipeline_parallel_size: 1' 'sglang_expert_parallel_size: 1') \
    --hf-checkpoint "$HF_CHECKPOINT" \
    --debug-rollout-only --num-rollout 0 --eval-interval 1 \
    --rollout-batch-size 1 --n-samples-per-eval-prompt 1 \
    --eval-prompt-data browsecomp "${EVAL_DATASET_PATH}@[0:${NUM_EXAMPLES}]" \
    --eval-input-key prompt --eval-label-key label --metadata-key metadata \
    --apply-chat-template \
    --rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 \
    --rollout-max-response-len 16384 --eval-max-response-len 16384 \
    --rollout-max-context-len 131072 \
    --actor-num-nodes 1 --actor-num-gpus-per-node "$NUM_GPUS" \
    --rollout-num-gpus "$NUM_GPUS" --rollout-num-gpus-per-engine 2 \
    --sglang-server-concurrency "${SGLANG_SERVER_CONCURRENCY:-128}" \
    --sglang-mem-fraction-static 0.65 --sglang-context-length 262144 \
    --sglang-disable-custom-all-reduce --sglang-disable-overlap-schedule --sglang-disable-cuda-graph \
    --custom-generate-function-path "$AGENT.runtime.generate.generate_on_policy" \
    --custom-eval-rollout-log-function-path examples.search_agent_compact_rl.eval.logging.log_search_agent_eval_rollout_data
