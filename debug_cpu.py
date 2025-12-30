#!/usr/bin/env python3
"""CPU Debug Script for Confidence Head Training."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from scripts.preprocess_confidence_data import preprocess_confidence_data


def create_tiny_debug_dataset(
    output_path: str = "data/debug_data.jsonl", num_samples: int = 10, listwise: bool = False
) -> Path:
    """Create a tiny dataset for CPU debugging."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Creating debug dataset with {num_samples} samples (Listwise: {listwise})...")

    samples = []
    for i in range(num_samples):
        if listwise:
            # Grouped format
            answers = []
            # Create 4 answers per question
            for k in range(4):
                is_correct = k == 0  # First one correct
                answers.append(
                    {
                        "content": f"Answer variant {k} for question {i}. Correct? {is_correct}",
                        "label": 1.0 if is_correct else 0.0,
                    }
                )

            sample = {
                "question_idx": i,
                "messages": [{"role": "user", "content": f"Test question {i}: What is {i} + {i}?"}],
                "answers": answers,
            }
        else:
            # Standard format
            confidence = 0.5 + (i % 5) * 0.1  # Vary between 0.5-0.9
            sample = {
                "messages": [
                    {"role": "user", "content": f"Test question {i}: What is {i} + {i}?"},
                    {"role": "assistant", "content": f"The answer is {i + i}."},
                ],
                "confidence_score": confidence,
            }
        samples.append(sample)

    # Write to file
    with open(output_path, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"✓ Created debug dataset: {output_path}")
    return output_path


def preprocess_debug_dataset(
    jsonl_path: Path,
    tokenizer_dir: Path,
    destination_path: Path,
    max_seq_length: int = 128,
    num_workers: int = 1,
    chunk_size: int = 64,
    listwise: bool = False,
) -> Path:
    """Preprocess the tiny dataset using the streaming pipeline."""

    destination_path = Path(destination_path)
    if destination_path.exists():
        shutil.rmtree(destination_path)
    destination_path.mkdir(parents=True, exist_ok=True)

    print("\nPreprocessing debug dataset...")
    preprocess_confidence_data(
        source_path=jsonl_path,
        tokenizer_path=tokenizer_dir,
        destination_path=destination_path,
        max_seq_length=max_seq_length,
        num_workers=num_workers,
        chunk_size=chunk_size,
        grouped=listwise,
    )
    print("✓ Debug dataset preprocessing completed")
    return destination_path


def create_pairwise_debug_parquet(output_path: str = "data/debug_pairwise.parquet", num_samples: int = 20) -> Path:
    """Create a tiny parquet dataset for pairwise (BT loss) debugging.

    Creates samples with 'prompt' and 'reward_model.ground_truth' fields,
    similar to the OpenRLHF format.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for pairwise mode. Install with: pip install pandas pyarrow")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Creating pairwise debug parquet with {num_samples} samples...")

    samples = []
    for i in range(num_samples):
        # Alternate between good (0) and bad (1) labels
        label = i % 2
        prompt = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Test question {i}: Is this a good sample? Label={label}"},
        ]
        sample = {
            "prompt": prompt,
            "reward_model": {"ground_truth": str(label)},
        }
        samples.append(sample)

    df = pd.DataFrame(samples)
    df.to_parquet(output_path, index=False)

    print(f"✓ Created pairwise debug parquet: {output_path}")
    print(f"  - Label 0 (chosen): {sum(1 for s in samples if s['reward_model']['ground_truth'] == '0')}")
    print(f"  - Label 1 (rejected): {sum(1 for s in samples if s['reward_model']['ground_truth'] == '1')}")
    return output_path


def run_real_data_test(
    train_parquet: str = "data/train_30352_sys_extra_str.parquet",
    val_parquet: str = "data/validation_2000_sys_extra_str.parquet",
    max_seq_length: int = 512,
    max_train_iters: int = 10,
    max_eval_iters: int = 5,
    pooling_mode: str = "last",
):
    """Run pairwise training with real parquet data for a few iterations.

    Args:
        train_parquet: Path to training parquet file
        val_parquet: Path to validation parquet file
        max_seq_length: Maximum sequence length
        max_train_iters: Number of training iterations
        max_eval_iters: Number of eval iterations
        pooling_mode: Pooling mode (last/mean/gated)
    """
    import subprocess

    # Check if files exist
    train_path = Path(train_parquet)
    val_path = Path(val_parquet)

    if not train_path.exists():
        print(f"❌ Train file not found: {train_path}")
        return 1
    if not val_path.exists():
        print(f"❌ Validation file not found: {val_path}")
        return 1

    print(f"✓ Train data: {train_path}")
    print(f"✓ Val data: {val_path}")

    # Find checkpoint
    checkpoint_choices = [
        "checkpoints/qwen3-tiny-random-conf-llama-mlp-lit",
        "checkpoints/out/debug_cpu/final",
    ]
    checkpoint_dir = None
    for cp in checkpoint_choices:
        if Path(cp).exists():
            checkpoint_dir = Path(cp)
            break

    if not checkpoint_dir:
        base_cp_dir = Path("checkpoints")
        if base_cp_dir.exists():
            for d in base_cp_dir.iterdir():
                if d.is_dir() and (d / "lit_model.pth").exists():
                    checkpoint_dir = d
                    break

    if not checkpoint_dir:
        print("❌ No checkpoint found")
        return 1

    tokenizer_dir = Path("checkpoints/qwen3-tiny-random")
    if not tokenizer_dir.exists():
        if (checkpoint_dir / "tokenizer.json").exists():
            tokenizer_dir = checkpoint_dir
        else:
            print("❌ Tokenizer directory not found")
            return 1

    print(f"✓ Checkpoint: {checkpoint_dir}")
    print(f"✓ Tokenizer: {tokenizer_dir}")

    # Calculate training steps
    # global_batch_size=4, micro_batch_size=2, so gradient_accum=2
    # max_train_iters of 10 means ~5 steps

    print(f"\n{'=' * 50}")
    print(f"Running Pairwise BT Loss Test with Real Data")
    print(f"{'=' * 50}\n")

    cmd = [
        "python",
        "litgpt/finetune/confidence.py",
        str(checkpoint_dir),
        str(train_path),
        "--tokenizer_dir",
        str(tokenizer_dir),
        "--val_data_path",
        str(val_path),
        "--out_dir",
        "out/debug_real_pairwise",
        "--devices",
        "1",
        "--num_nodes",
        "1",
        "--train.global_batch_size",
        "4",
        "--train.micro_batch_size",
        "2",
        "--train.epochs",
        "1",
        "--train.max_steps",
        str(max_train_iters // 2),  # steps = iters / grad_accum
        "--train.max_seq_length",
        str(max_seq_length),
        "--train.log_interval",
        "1",
        "--train.save_interval",
        "1000",
        "--eval.interval",
        "3",
        "--eval.max_iters",
        str(max_eval_iters),
        "--optimizer",
        '{"class_path": "torch.optim.AdamW", "init_args": {"lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.95]}}',
        "--precision",
        "32-true",
        "--loss_type",
        "bt",
        "--pairwise",
        "true",
        "--validation_before_train",
        "true",
        "--pooling_mode",
        pooling_mode,
    ]

    print("Command:")
    print(" ".join(cmd))
    print()

    try:
        subprocess.run(cmd, check=True)
        print("\n✓ Real data training completed successfully!")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Training failed with error code {e.returncode}")
        return 1
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        return 1


def run_cpu_training(
    num_samples: int,
    max_seq_length: int,
    validation_before_train: bool,
    listwise: bool = False,
    pairwise: bool = False,
    pooling_mode: str = "last",
):
    """Run training on CPU with minimal configuration."""

    import subprocess

    # Check if checkpoint exists
    checkpoint_choices = [
        # "checkpoints/qwen3-tiny-random-conf-lit",
        "checkpoints/qwen3-tiny-random-conf-llama-mlp-lit",
        "checkpoints/out/debug_cpu/final",  # Add previously generated checkpoint as valid source
    ]

    checkpoint_dir = None
    for cp in checkpoint_choices:
        path_cp = Path(cp)
        if path_cp.exists():
            checkpoint_dir = path_cp
            break

    # Fallback to local user path if specific env
    if not checkpoint_dir:
        # Try finding ANY valid checkpoint dir in checkpoints/
        base_cp_dir = Path("checkpoints")
        if base_cp_dir.exists():
            for d in base_cp_dir.iterdir():
                if d.is_dir() and (d / "lit_model.pth").exists():
                    checkpoint_dir = d
                    break

    if not checkpoint_dir:
        print("\n❌ No checkpoint found. Please download a model first:")
        print("  litgpt download EleutherAI/pythia-160m")
        return

    tokenizer_dir = Path("checkpoints/qwen3-tiny-random")
    if not tokenizer_dir.exists():
        # Try to use the checkpoint dir itself if tokenizer files exist there
        if (checkpoint_dir / "tokenizer.json").exists():
            tokenizer_dir = checkpoint_dir
        else:
            print("\n❌ Tokenizer directory not found:", tokenizer_dir)
            print("Please download or convert a checkpoint that provides tokenizer files.")
            return

    # Create dataset
    if pairwise:
        # Pairwise mode: create parquet directly (no preprocessing needed)
        data_path = create_pairwise_debug_parquet(output_path="data/debug_pairwise.parquet", num_samples=num_samples)
    elif listwise:
        jsonl_path = create_tiny_debug_dataset(
            output_path="data/debug_listwise.jsonl", num_samples=num_samples, listwise=True
        )
        # Preprocess listwise data (now required)
        data_path = preprocess_debug_dataset(
            jsonl_path=jsonl_path,
            tokenizer_dir=tokenizer_dir,
            destination_path=Path("data/debug_listwise_preprocessed"),
            max_seq_length=max_seq_length,
            num_workers=1,
            chunk_size=32,
            listwise=True,
        )
    else:
        # Create and preprocess the debug dataset end-to-end
        jsonl_path = create_tiny_debug_dataset(num_samples=num_samples, listwise=False)
        data_path = preprocess_debug_dataset(
            jsonl_path=jsonl_path,
            tokenizer_dir=tokenizer_dir,
            destination_path=Path("data/debug_preprocessed"),
            max_seq_length=max_seq_length,
            num_workers=1,
            chunk_size=32,
        )

    # Run training
    mode_str = "Pairwise" if pairwise else ("Listwise" if listwise else "Pointwise")
    print(f"\n{'=' * 50}")
    print(f"Starting CPU Training (Debug Mode) - {mode_str}")
    print(f"{'=' * 50}\n")

    cmd = [
        "python",
        "litgpt/finetune/confidence.py",
        str(checkpoint_dir),
        str(data_path),
        "--tokenizer_dir",
        str(tokenizer_dir),
        "--out_dir",
        "out/debug_cpu",
        "--devices",
        "1",
        "--num_nodes",
        "1",
        "--train.global_batch_size",
        "2",
        "--train.micro_batch_size",
        "1",
        "--train.epochs",
        "1",
        "--train.max_seq_length",
        str(max_seq_length),
        "--train.log_interval",
        "1",
        "--train.save_interval",
        "1000",
        "--eval.interval",
        "2",
        "--eval.max_iters",
        "2",
        "--optimizer",
        '{"class_path": "torch.optim.AdamW", "init_args": {"lr": 0.02, "weight_decay": 0.01, "betas": [0.9, 0.95]}}',
        "--precision",
        "32-true",  # CPU doesn't support bf16
    ]

    if pairwise:
        # Pairwise mode: use existing parquet file for both train/val
        cmd.extend(["--val_data_path", str(data_path)])
        cmd.extend(["--loss_type", "bt"])
        cmd.extend(["--pairwise", "true"])
    elif listwise:
        # For listwise, we point val_data_path to the same file for debugging
        cmd.extend(["--val_data_path", str(data_path)])
        cmd.extend(["--loss_type", "info_nce"])

    if validation_before_train:
        cmd.extend(["--validation_before_train", "true"])

    # Add pooling mode
    cmd.extend(["--pooling_mode", pooling_mode])

    print("Command:")
    print(" ".join(cmd))
    print()

    try:
        subprocess.run(cmd, check=True)
        print("\n✓ Training completed successfully!")
        print(f"Results saved to: out/debug_cpu/")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Training failed with error code {e.returncode}")
        return 1
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        return 1

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a quick CPU fine-tune sanity check.")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of synthetic samples to generate.")
    parser.add_argument(
        "--max_seq_length", type=int, default=128, help="Max sequence length for preprocessing and training."
    )
    parser.add_argument(
        "--skip_initial_validation",
        action="store_true",
        help="Disable the validation pass before the first training iteration.",
    )
    parser.add_argument(
        "--listwise",
        action="store_true",
        help="Run in listwise ranking mode (InfoNCE verification).",
    )
    parser.add_argument(
        "--pairwise",
        action="store_true",
        help="Run in pairwise BT loss mode (OpenRLHF style).",
    )
    parser.add_argument(
        "--pooling_mode",
        type=str,
        default="last",
        choices=["last", "mean", "gated"],
        help="Pooling mode for confidence head input (last token, mean pooling, or gated attention).",
    )
    parser.add_argument(
        "--real_data",
        action="store_true",
        help="Run pairwise test with real parquet data files.",
    )
    return parser.parse_args()


def main():
    print("=" * 60)
    print("Confidence Head Training - CPU Debug Mode")
    print("=" * 60)
    print()

    # Check if running on CPU
    if torch.cuda.is_available():
        print("⚠️  GPU detected but running in CPU mode for debugging")
        print("   Set CUDA_VISIBLE_DEVICES='' to force CPU")
    else:
        print("✓ Running on CPU (no GPU detected)")

    print()

    args = parse_args()

    # Check for real data test mode
    if args.real_data:
        return run_real_data_test(
            max_seq_length=args.max_seq_length,
            pooling_mode=args.pooling_mode,
        )

    # Run training with synthetic data
    return run_cpu_training(
        num_samples=args.num_samples,
        max_seq_length=args.max_seq_length,
        validation_before_train=not args.skip_initial_validation,
        listwise=args.listwise,
        pairwise=args.pairwise,
        pooling_mode=args.pooling_mode,
    )


if __name__ == "__main__":
    sys.exit(main())
