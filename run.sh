export RAY_ADDRESS="http://base-llm-litgpt-ray-1-telmarket-test-once-382582.itdd.aiinfra.dxmkj01-int.com"

# iter = step * gradient_accumulation
# train.log_interval    -> iter -> 反向传播一次
# train.save_interval   -> step -> 更新一次
# eval.interval         -> step

WANDB_BASE_URL="http://base-llm-wandbserver-1-telmarket-test-once-382550.itdd.aiinfra.dxmkj01-int.com"
WANDB_API_KEY="local-edd0dea2857d73fd7ded554cc8478e914c430e7c"

WANDB_RUN_NAME="debug"

num_nodes=$(ray list nodes | grep -c "ALIVE")
num_gpus_per_node=8

for rank in $(seq 0 $((num_nodes - 1))); do
    ray job submit \
        --runtime-env-json="{
            \"env_vars\": {
                \"OMP_NUM_THREADS\": \"8\",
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
            --nnodes='$WORLD_SIZE' \
            --node_rank=${rank} \
            --master_addr='$MASTER_ADDR' \
            litgpt/finetune/confidence.py \
            /var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-conf-lit \
            /nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000x32_preprocessed \
            --tokenizer_dir /var/s3fs/public-models/Qwen/Qwen3-8B \
            --out_dir /var/s3fs/guanjiannan/litgpt-confidence-head-checkpoints/Qwen3-8B-conf-lit--debug \
            --devices $num_gpus_per_node \
            --num_nodes '$WORLD_SIZE' \
            --train.global_batch_size 4096 \
            --train.micro_batch_size 16 \
            --train.lr_warmup_fraction 0.1 \
            --train.epochs 5 \
            --train.max_seq_length $((1024 * 14)) \
            --train.log_interval 2 \
            --train.save_interval 10 \
            --train.max_norm 1.0 \
            --eval.interval 1 \
            --eval.max_iters 100 \
            --optimizer '{"class_path": "torch.optim.AdamW", "init_args": {"lr": 0.00002, "weight_decay": 0.01, "betas": [0.9, 0.95]}}' \
            --logger_name wandb
done
