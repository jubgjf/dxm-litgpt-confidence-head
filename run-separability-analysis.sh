#!/bin/bash

# ==============================================================================
# 8-GPU Data Parallel Hidden State Separability Analysis
# ==============================================================================
# Runs ALL combinations of pooling modes and analysis modes
# ==============================================================================

export RAY_ADDRESS="http://base-llm-litgpt-ray-1-1-telmarket-test-once-382804.itdd.aiinfra.dxmkj01-int.com"

# ==============================================================================
# Configuration
# ==============================================================================
CHECKPOINT_BASE_DIR="/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints"
NUM_GPUS=8

# Dataset 1: Label-based (0/1) - "easy" task
DATASET1="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000_sys_extra_str.parquet"
# Dataset 2: Correctness-based (model correct/incorrect) - "hard" task
DATASET2="/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000_paired_qr.parquet"

# Output directory
OUTPUT_BASE_DIR="/nfs-159/guanjiannan/code/litgpt-confidence-head/separability_analysis"

# Analysis parameters
MAX_SAMPLES=2000
BATCH_SIZE=4  # Per GPU batch size
PRECISION="bf16-true"

# Tokenizer
# TOKENIZER_DIR="/var/s3fs/public-models/Qwen/Qwen3-8B"
TOKENIZER_DIR="/var/s3fs/public-models/seed_ai/seed-oss-36B-instruct"

# ==============================================================================
# All combinations to test
# ==============================================================================
POOLING_MODES=("last" "mean")
ANALYSIS_MODES=("layer_probe" "single")

# ==============================================================================
# Checkpoints to Analyze
# ==============================================================================
    # "Qwen3-8B-jy:/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-jy-lit"
CHECKPOINTS=(
    "SeedOSS-36B-jy:/var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/SeedOSS-36B-jy-lit"
)

# ==============================================================================
# Submit Jobs for ALL combinations
# ==============================================================================
BASE_TIMESTAMP=$(date +%Y%m%d-%H%M%S)

echo "======================================================================"
echo "Separability Analysis - ALL COMBINATIONS"
echo "Timestamp: ${BASE_TIMESTAMP}"
echo "GPUs: ${NUM_GPUS}"
echo "Pooling Modes: ${POOLING_MODES[*]}"
echo "Analysis Modes: ${ANALYSIS_MODES[*]}"
echo "Total runs per checkpoint: $((${#POOLING_MODES[@]} * ${#ANALYSIS_MODES[@]}))"
echo "======================================================================"

JOB_COUNT=0

for checkpoint_entry in "${CHECKPOINTS[@]}"; do
    CHECKPOINT_NAME="${checkpoint_entry%%:*}"
    CHECKPOINT_PATH="${checkpoint_entry##*:}"
    
    for POOLING_MODE in "${POOLING_MODES[@]}"; do
        for ANALYSIS_MODE in "${ANALYSIS_MODES[@]}"; do
            ((JOB_COUNT++))
            
            # Create unique output directory for each combination
            OUTPUT_DIR="${OUTPUT_BASE_DIR}/${CHECKPOINT_NAME}-${BASE_TIMESTAMP}/pool-${POOLING_MODE}_mode-${ANALYSIS_MODE}"
            
            echo ""
            echo "----------------------------------------------------------------------"
            echo "Job ${JOB_COUNT}: ${CHECKPOINT_NAME}"
            echo "  Pooling: ${POOLING_MODE}"
            echo "  Analysis: ${ANALYSIS_MODE}"
            echo "  Output: ${OUTPUT_DIR}"
            echo "----------------------------------------------------------------------"
            
            ray job submit \
                --working-dir . \
                --no-wait \
                --entrypoint-num-gpus ${NUM_GPUS} \
                -- \
                torchrun \
                    --nproc_per_node ${NUM_GPUS} \
                    --nnodes 1 \
                    --node_rank 0 \
                    --master_addr localhost \
                    scripts/analyze_hidden_state_separability.py \
                    --checkpoint_dir "${CHECKPOINT_PATH}" \
                    --tokenizer_dir "${TOKENIZER_DIR}" \
                    --dataset1 "${DATASET1}" \
                    --dataset2 "${DATASET2}" \
                    --max_samples ${MAX_SAMPLES} \
                    --output_dir "${OUTPUT_DIR}" \
                    --batch_size ${BATCH_SIZE} \
                    --pooling ${POOLING_MODE} \
                    --precision ${PRECISION} \
                    --devices ${NUM_GPUS} \
                    --analysis_mode ${ANALYSIS_MODE} \
                    --use_fsdp

            echo "Job submitted: pool-${POOLING_MODE}_mode-${ANALYSIS_MODE}"
        done
    done
done

echo ""
echo "======================================================================"
echo "All ${JOB_COUNT} jobs submitted!"
echo ""
echo "Combinations:"
echo "  - pool-last_mode-single"
echo "  - pool-last_mode-layer_probe"
echo "  - pool-mean_mode-single"
echo "  - pool-mean_mode-layer_probe"
echo ""
echo "Monitor:"
echo "  ray job list"
echo "  ray job logs <job_id>"
echo "======================================================================"
