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
TRAIN_DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/train_30352x5_paired_qr.parquet"
VAL_DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000x5_paired_qr.parquet"

TOKENIZER_DIR="/var/s3fs/public-models/Qwen/Qwen3-8B"
BASE_OUT_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-jy-conf-lit"

# Pairwise config:
GLOBAL_BATCH_SIZE=1536
MICRO_BATCH_SIZE=8
LR_WARMUP_FRACTION=0.1
EPOCHS=2
MAX_SEQ_LENGTH=$((1024 * 14))
LOG_INTERVAL=2
SAVE_INTERVAL=10000
EVAL_INTERVAL=1
EVAL_MAX_ITERS=200
LOSS_TYPE="bt"
LOGGER_NAME="wandb"

WEIGHT_DECAY=0.01
BETAS="[0.9, 0.95]"

# Hyperparameter search: Learning rates
LEARNING_RATES=(
    "0.0003"
    "0.0005"
    "0.0008"
    "0.001"
    "0.003"
    "0.005"
    "0.008"
    "0.01"
)

# Fixed Head Type
HEAD_TYPE="linear"

# Pooling Mode: MEAN
POOLING_MODE="mean"

# BT Loss margin (using 0.2 as distinct from 29's usage, or default 0.1? 
# run-single-28 searched 0.2-0.5, run-single-29 uses 0.1.
# I'll stick to 0.1 as a safe default unless user specified otherwise.
RANKING_MARGIN=0.1

# Use raw scores (no sigmoid during training)
USE_RAW_SCORES="true"

# Use same-question pairs
SAME_QUESTION_PAIRS="true"

# ==============================================================================
# Submit Jobs
# ==============================================================================
BASE_TIMESTAMP=$(date +%Y%m%d-%H%M%S)

for lr in "${LEARNING_RATES[@]}"; do
    EXP_NAME="${BASE_TIMESTAMP}-${HEAD_TYPE}-bt-lr-${lr}-pool-${POOLING_MODE}-raw-samepair"
    WANDB_RUN_NAME="${EXP_NAME}"
    CHECKPOINT_DIR="${CHECKPOINT_BASE_DIR}/Qwen3-8B-jy-conf-${HEAD_TYPE}-lit"
    OUT_DIR="${BASE_OUT_DIR}-${HEAD_TYPE}--${EXP_NAME}"

    echo "======================================================================"
    echo "Submitting experiment: ${EXP_NAME}"
    echo "  Head Type: ${HEAD_TYPE}"
    echo "  Learning Rate: ${lr}"
    echo "  Pooling Mode: ${POOLING_MODE}"
    echo "  Loss Type: ${LOSS_TYPE}"
    echo "  Ranking Margin: ${RANKING_MARGIN}"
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
            --optimizer "{\"class_path\": \"torch.optim.AdamW\", \"init_args\": {\"lr\": ${lr}, \"weight_decay\": ${WEIGHT_DECAY}, \"betas\": ${BETAS}}}" \
            --logger_name ${LOGGER_NAME}

    echo ""
done

echo "======================================================================"
echo "Submitted Learning Rate search experiments (Mean Pooling)"
echo "Head Type: ${HEAD_TYPE}"
echo "Pooling Mode: ${POOLING_MODE}"
echo "Learning Rates: ${LEARNING_RATES[*]}"
echo "======================================================================"
