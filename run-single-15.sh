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
# Common Training Configuration
# ==============================================================================
CHECKPOINT_BASE_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints"
DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/train_30352x32_01_eos_grouped_nothink_preprocessed"
VAL_DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000x32_01_eos_grouped_nothink_preprocessed"
TOKENIZER_DIR="/var/s3fs/public-models/Qwen/Qwen3-8B"
BASE_OUT_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-jy-conf-lit"

# Listwise config: 
# 128 questions per global batch. 
# Each question has ~32 answers.
# Total effective sequences = 128 * 32 = 4096 (comparable to 3840 in pointwise)
GLOBAL_BATCH_SIZE=128
MICRO_BATCH_SIZE=1 # Must be small because each "sample" is actually K=32 sequences
LR_WARMUP_FRACTION=0.1
EPOCHS=1
MAX_SEQ_LENGTH=$((1024 * 14))
LOG_INTERVAL=2
SAVE_INTERVAL=10000
EVAL_INTERVAL=1
EVAL_MAX_ITERS=200
LOSS_TYPE="info_nce" # Listwise Loss
LOGGER_NAME="wandb"
MAX_LIST_SIZE=8
TEMPERATURE=0.5

WEIGHT_DECAY=0.01
BETAS="[0.9, 0.95]"

# Learning Rates to sweep
LEARNING_RATES=(
    "0.000001"
    "0.000003"
    "0.000005"
    "0.000008"
    "0.00001"
    "0.00003"
    "0.00005"
    "0.0001"
)

# Fixed Head Type
HEAD_TYPE="linear"

# ==============================================================================
# Submit Jobs
# ==============================================================================
BASE_TIMESTAMP=$(date +%Y%m%d-%H%M%S)

for learning_rate in "${LEARNING_RATES[@]}"; do
    EXP_NAME="${BASE_TIMESTAMP}-${HEAD_TYPE}-info_nce-lr-${learning_rate}-temp-${TEMPERATURE}-eos-listwise-nothink"
    WANDB_RUN_NAME="${EXP_NAME}"
    CHECKPOINT_DIR="${CHECKPOINT_BASE_DIR}/Qwen3-8B-jy-conf-${HEAD_TYPE}-lit"
    OUT_DIR="${BASE_OUT_DIR}-${HEAD_TYPE}--${EXP_NAME}"

    echo "======================================================================"
    echo "Submitting experiment: ${EXP_NAME}"
    echo "  Head Type: ${HEAD_TYPE}"
    echo "  Learning Rate: ${learning_rate}"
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
            "${DATA_PATH}" \
            --val_data_path \
            "${VAL_DATA_PATH}" \
            --tokenizer_dir "${TOKENIZER_DIR}" \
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
            --train.max_norm 1.0 \
            --eval.interval ${EVAL_INTERVAL} \
            --eval.max_iters ${EVAL_MAX_ITERS} \
            --validation_before_train true \
            --loss_type ${LOSS_TYPE} \
            --max_list_size ${MAX_LIST_SIZE} \
            --temperature ${TEMPERATURE} \
            --optimizer "{\"class_path\": \"torch.optim.AdamW\", \"init_args\": {\"lr\": ${learning_rate}, \"weight_decay\": ${WEIGHT_DECAY}, \"betas\": ${BETAS}}}" \
            --logger_name ${LOGGER_NAME}

    echo ""
done

echo "======================================================================"
echo "Submitted LR search experiments for head type: ${HEAD_TYPE}"
echo "Learning Rates: ${LEARNING_RATES[*]}"
echo "======================================================================"
