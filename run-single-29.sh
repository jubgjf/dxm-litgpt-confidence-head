#!/bin/bash

# ==============================================================================
# Ray Cluster Configuration
# ==============================================================================
export RAY_ADDRESS="http://base-llm-litgpt-ray-1-1-telmarket-test-once-382804.itdd.aiinfra.dxmkj01-int.com"

# ==============================================================================
# WandB Configuration
# ==============================================================================
WANDB_BASE_URL="http://base-llm-wandbserver-1-telmarket-test-once-382550.itdd.aiinfra.dxmkj01-int.com"
WANDB_API_KEY="local-edd0dea2857d73fd7ded554cc8478e914c430e7c"

# ==============================================================================
# Hardware Configuration
# ==============================================================================
num_gpus_per_node=8

# ==============================================================================
# Common Training Configuration (Same-Question Paired QR Data)
# ==============================================================================
CHECKPOINT_BASE_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints"

# Same-Question Paired QR format data:
# - Each row is a pre-paired (correct_response, incorrect_response) from SAME question
# - No random pairing needed, cleaner training signal
# NOTE: Generate with:
#   python scripts/convert_to_paired_qr_parquet.py --input <stage1_samples.jsonl> --output <output.parquet> --max_pairs_per_question 1
TRAIN_DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/train_30352x5_paired_qr.parquet"
VAL_DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000x5_paired_qr.parquet"

TOKENIZER_DIR="/var/s3fs/public-models/Qwen/Qwen3-8B"
BASE_OUT_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-jy-conf-lit"

# Pairwise config:
# Each batch contains B pairs (chosen + rejected)
# Effective batch size = GLOBAL_BATCH_SIZE pairs = 2 * GLOBAL_BATCH_SIZE sequences
GLOBAL_BATCH_SIZE=1536
MICRO_BATCH_SIZE=8
LR_WARMUP_FRACTION=0.1
EPOCHS=2
MAX_SEQ_LENGTH=$((1024 * 14))
LOG_INTERVAL=2
SAVE_INTERVAL=10000
EVAL_INTERVAL=1
EVAL_MAX_ITERS=200
LOSS_TYPE="bt"  # Bradley-Terry Pairwise Loss
LOGGER_NAME="wandb"

WEIGHT_DECAY=0.01
BETAS="[0.9, 0.95]"
LEARNING_RATE="0.001"
RANKING_MARGIN=0.1

# Hyperparameter search: Head Architecture
# Supported: linear, mlp-v1, mlp-v2, gated, gated-v2, gated-v3, llama-mlp
HEAD_TYPES=(
    "linear"
    "mlp-v1"
    "mlp-v2"
    "gated"
    "gated-v2"
    "gated-v3"
    "llama-mlp"
)


# Pooling Mode (Using last as standard baseline)
POOLING_MODE="last"

# Use raw scores (no sigmoid during training, fixes collapse problem)
USE_RAW_SCORES="true"

# Use same-question pairs (pre-paired data with cleaner signal)
SAME_QUESTION_PAIRS="true"

# ==============================================================================
# Submit Jobs
# ==============================================================================
BASE_TIMESTAMP=$(date +%Y%m%d-%H%M%S)

for head_type in "${HEAD_TYPES[@]}"; do
    EXP_NAME="${BASE_TIMESTAMP}-${head_type}-bt-lr-${LEARNING_RATE}-margin-${RANKING_MARGIN}-pool-${POOLING_MODE}-raw-samepair"
    WANDB_RUN_NAME="${EXP_NAME}"
    CHECKPOINT_DIR="${CHECKPOINT_BASE_DIR}/Qwen3-8B-jy-conf-${head_type}-lit"
    OUT_DIR="${BASE_OUT_DIR}-${head_type}--${EXP_NAME}"

    echo "======================================================================"
    echo "Submitting experiment: ${EXP_NAME}"
    echo "  Head Type: ${head_type}"
    echo "  Learning Rate: ${LEARNING_RATE}"
    echo "  Ranking Margin: ${RANKING_MARGIN}"
    echo "  Pooling Mode: ${POOLING_MODE}"
    echo "  Loss Type: ${LOSS_TYPE}"
    echo "  Use Raw Scores: ${USE_RAW_SCORES}"
    echo "  Same Question Pairs: ${SAME_QUESTION_PAIRS}"
    echo "  Timestamp: ${BASE_TIMESTAMP}"
    echo "  Output Dir: ${OUT_DIR}"
    echo "======================================================================"

    ray job submit \
        --runtime-env-json="{
            \"env_vars\": {
                \"OMP_NUM_THREADS\": \"8\",
                \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\",
                \"WANDB_BASE_URL\": \"${WANDB_BASE_URL}\",
                \"WANDB_API_KEY\": \"${WANDB_API_KEY}\",
                \"WANDB_RUN_NAME\": \"${WANDB_RUN_NAME}\"
            }
        }" \
        --working-dir . \
        --no-wait \
        --entrypoint-num-gpus ${num_gpus_per_node} \
        -- \
        torchrun \
            --nproc_per_node ${num_gpus_per_node} \
            --nnodes=1 \
            --node_rank=0 \
            --master_addr='localhost' \
            litgpt/finetune/confidence.py \
            "${CHECKPOINT_DIR}" \
            "${TRAIN_DATA_PATH}" \
            --tokenizer_dir "${TOKENIZER_DIR}" \
            --val_data_path "${VAL_DATA_PATH}" \
            --out_dir "${OUT_DIR}" \
            --devices ${num_gpus_per_node} \
            --num_nodes 1 \
            --train.global_batch_size ${GLOBAL_BATCH_SIZE} \
            --train.micro_batch_size ${MICRO_BATCH_SIZE} \
            --train.lr_warmup_fraction ${LR_WARMUP_FRACTION} \
            --train.epochs ${EPOCHS} \
            --train.max_seq_length ${MAX_SEQ_LENGTH} \
            --train.log_interval ${LOG_INTERVAL} \
            --train.save_interval ${SAVE_INTERVAL} \
            --train.max_norm 30.0 \
            --eval.interval ${EVAL_INTERVAL} \
            --eval.max_iters ${EVAL_MAX_ITERS} \
            --validation_before_train true \
            --loss_type ${LOSS_TYPE} \
            --pairwise true \
            --same_question_pairs ${SAME_QUESTION_PAIRS} \
            --use_raw_scores ${USE_RAW_SCORES} \
            --ranking_margin ${RANKING_MARGIN} \
            --pooling_mode ${POOLING_MODE} \
            --optimizer "{\"class_path\": \"torch.optim.AdamW\", \"init_args\": {\"lr\": ${LEARNING_RATE}, \"weight_decay\": ${WEIGHT_DECAY}, \"betas\": ${BETAS}}}" \
            --logger_name ${LOGGER_NAME}

    echo ""
done

echo "======================================================================"
echo "Submitted Head Architecture search experiments for BT Loss Pairwise Training"
echo "Learning Rate: ${LEARNING_RATE}"
echo "Ranking Margin: ${RANKING_MARGIN}"
echo "Pooling Mode: ${POOLING_MODE}"
echo "Loss Type: ${LOSS_TYPE}"
echo "Use Raw Scores: ${USE_RAW_SCORES}"
echo "Same Question Pairs: ${SAME_QUESTION_PAIRS}"
echo "Head Types: ${HEAD_TYPES[*]}"
echo "======================================================================"
