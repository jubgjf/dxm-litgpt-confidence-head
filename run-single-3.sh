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
# Checkpoint and data paths
CHECKPOINT_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-conf-lit"
DATA_PATH="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000x32_preprocessed"
TOKENIZER_DIR="/var/s3fs/public-models/Qwen/Qwen3-8B"
BASE_OUT_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-conf-lit"

# Training hyperparameters (shared across all experiments)
GLOBAL_BATCH_SIZE=3840
MICRO_BATCH_SIZE=12
LR_WARMUP_FRACTION=0.1
EPOCHS=5
MAX_SEQ_LENGTH=$((1024 * 14))
LOG_INTERVAL=2
SAVE_INTERVAL=10000
EVAL_INTERVAL=1
EVAL_MAX_ITERS=100
LOSS_TYPE="bce_ranking"
LOGGER_NAME="wandb"

# Optimizer configuration (learning rate fixed across sweeps)
LEARNING_RATE=0.000005
WEIGHT_DECAY=0.01
BETAS="[0.9, 0.95]"

# ==============================================================================
# Hyperparameter Search Space
# ==============================================================================
# Search over ranking-specific parameters while keeping learning rate fixed
RANKING_LAMBDAS=(0.1 0.2)
RANKING_MARGINS=(0.1 0.2)

# ==============================================================================
# Submit Jobs for Each Hyperparameter Configuration
# ==============================================================================
# Generate base timestamp once for all experiments (ensures multi-node consistency)
BASE_TIMESTAMP=$(date +%Y%m%d-%H%M%S)

for ranking_lambda in "${RANKING_LAMBDAS[@]}"; do
    for ranking_margin in "${RANKING_MARGINS[@]}"; do
        # Generate unique experiment identifier with timestamp and hyperparameters
        # Format: {timestamp}-bce_rank-lr-{value}-lambda-{value}-margin-{value}
        EXP_NAME="${BASE_TIMESTAMP}-bce_rank-lambda-${ranking_lambda}-margin-${ranking_margin}"
        WANDB_RUN_NAME="${EXP_NAME}"
        OUT_DIR="${BASE_OUT_DIR}--${EXP_NAME}"

        echo "======================================================================"
        echo "Submitting experiment: ${EXP_NAME}"
        echo "  Timestamp: ${BASE_TIMESTAMP}"
        echo "  Learning Rate: ${LEARNING_RATE}"
        echo "  Ranking Lambda: ${ranking_lambda}"
        echo "  Ranking Margin: ${ranking_margin}"
        echo "  WandB Run: ${WANDB_RUN_NAME}"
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
            --entrypoint-num-gpus $num_gpus_per_node \
            -- \
            torchrun \
                --nproc_per_node $num_gpus_per_node \
                --nnodes=1 \
                --node_rank=0 \
                --master_addr='localhost' \
                litgpt/finetune/confidence.py \
                "${CHECKPOINT_DIR}" \
                "${DATA_PATH}" \
                --tokenizer_dir "${TOKENIZER_DIR}" \
                --out_dir "${OUT_DIR}" \
                --devices $num_gpus_per_node \
                --num_nodes 1 \
                --train.global_batch_size ${GLOBAL_BATCH_SIZE} \
                --train.micro_batch_size ${MICRO_BATCH_SIZE} \
                --train.lr_warmup_fraction ${LR_WARMUP_FRACTION} \
                --train.epochs ${EPOCHS} \
                --train.max_seq_length ${MAX_SEQ_LENGTH} \
                --train.log_interval ${LOG_INTERVAL} \
                --train.save_interval ${SAVE_INTERVAL} \
                --eval.interval ${EVAL_INTERVAL} \
                --eval.max_iters ${EVAL_MAX_ITERS} \
                --loss_type ${LOSS_TYPE} \
                --ranking_lambda ${ranking_lambda} \
                --ranking_margin ${ranking_margin} \
                --optimizer "{\"class_path\": \"torch.optim.AdamW\", \"init_args\": {\"lr\": ${LEARNING_RATE}, \"weight_decay\": ${WEIGHT_DECAY}, \"betas\": ${BETAS}}}" \
                --logger_name ${LOGGER_NAME}

        echo ""
    done
done

TOTAL_EXPERIMENTS=$((${#RANKING_LAMBDAS[@]} * ${#RANKING_MARGINS[@]}))
echo "======================================================================"
echo "All experiments submitted successfully!"
echo "Total experiments: ${TOTAL_EXPERIMENTS}"
echo "======================================================================"
