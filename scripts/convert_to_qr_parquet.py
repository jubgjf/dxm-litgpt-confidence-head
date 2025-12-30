"""
Convert stage1 raw samples to question+response parquet format for pairwise training.

This script:
1. Reads stage1 raw samples (JSONL format with 32 samples per question)
2. Takes the first valid sample per question (or first sample if none valid)
3. Formats as [system, user, assistant] messages with thinking in assistant
4. Saves as parquet for pairwise BT loss training

Label semantics:
- --label_source correctness (default): 
    - Label 0 (chosen) = model answered CORRECTLY, high confidence
    - Label 1 (rejected) = model answered INCORRECTLY, low confidence
- --label_source ground_truth:
    - Label 0 = original ground_truth label (for compatibility)

Usage:
    python scripts/convert_to_qr_parquet.py \\
        --input data/validation_2000x32_stage1_raw_samples.jsonl \\
        --output data/validation_2000_qr.parquet \\
        --label_source correctness
"""

import argparse
import json

import pandas as pd
from tqdm.auto import tqdm


def main():
    parser = argparse.ArgumentParser(description="Convert stage1 samples to question+response parquet")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input stage1 JSONL file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output parquet file")
    parser.add_argument(
        "--sample_strategy",
        type=str,
        default="first_valid",
        choices=["first_valid", "first", "random_valid"],
        help="Strategy for selecting sample: first_valid (default), first, random_valid",
    )
    parser.add_argument(
        "--label_source",
        type=str,
        default="correctness",
        choices=["correctness", "ground_truth"],
        help="Label source: correctness (model correct=0, wrong=1) or ground_truth (original label)",
    )
    parser.add_argument(
        "--include_thinking", action="store_true", default=True, help="Include thinking in assistant message"
    )
    parser.add_argument("--no-thinking", action="store_false", dest="include_thinking", help="Exclude thinking")

    args = parser.parse_args()

    print(f"Converting {args.input} to question+response format...")
    print(f"Sample strategy: {args.sample_strategy}")
    print(f"Label source: {args.label_source}")
    print(f"Include thinking: {args.include_thinking}")

    if args.label_source == "correctness":
        print("  → Label 0 (chosen) = model answered CORRECTLY")
        print("  → Label 1 (rejected) = model answered INCORRECTLY")
    else:
        print("  → Using original ground_truth labels")

    records = []
    stats = {"correct": 0, "incorrect": 0, "invalid": 0}

    with open(args.input) as f:
        for line in tqdm(f, desc="Processing"):
            data = json.loads(line.strip())

            # Original messages: [system, user]
            messages = data["messages"]
            ground_truth = data["ground_truth"]
            samples = data.get("samples", [])

            # Select sample based on strategy
            selected_sample = None

            if args.sample_strategy == "first_valid":
                # Find first valid sample
                for s in samples:
                    if s.get("valid", False):
                        selected_sample = s
                        break
                # Fallback to first sample if none valid
                if selected_sample is None and samples:
                    selected_sample = samples[0]

            elif args.sample_strategy == "first":
                if samples:
                    selected_sample = samples[0]

            elif args.sample_strategy == "random_valid":
                import random

                valid_samples = [s for s in samples if s.get("valid", False)]
                if valid_samples:
                    selected_sample = random.choice(valid_samples)
                elif samples:
                    selected_sample = samples[0]

            if selected_sample is None:
                print(f"Warning: No samples for question_idx={data.get('question_idx')}, skipping")
                continue

            # Determine label based on label_source
            if args.label_source == "correctness":
                # Based on whether model's answer is correct
                is_correct = selected_sample.get("correct", False)
                is_valid = selected_sample.get("valid", False)

                if not is_valid:
                    # Invalid response = incorrect
                    label = "1"
                    stats["invalid"] += 1
                elif is_correct:
                    label = "0"  # Correct = chosen (high confidence)
                    stats["correct"] += 1
                else:
                    label = "1"  # Incorrect = rejected (low confidence)
                    stats["incorrect"] += 1
            else:
                # Use original ground_truth
                label = str(ground_truth)

            # Build assistant content
            thinking = selected_sample.get("thinking", "")
            content = selected_sample.get("content", "")

            if args.include_thinking and thinking:
                # Format: <think>...</think>final_content
                assistant_content = f"<think>{thinking}</think>\n{content}"
            else:
                assistant_content = content

            # Create new messages with assistant
            new_messages = messages.copy()
            new_messages.append({"role": "assistant", "content": assistant_content})

            # Build record in same format as original parquet
            record = {
                "prompt": new_messages,  # [system, user, assistant]
                "reward_model": {"ground_truth": label},
            }

            records.append(record)

    print(f"\nConverted {len(records)} questions")

    # Save as parquet
    df = pd.DataFrame(records)
    df.to_parquet(args.output, index=False)
    print(f"Saved to {args.output}")

    # Stats
    print(f"\nDataset statistics:")
    gt_values = [r["reward_model"]["ground_truth"] for r in records]
    print(f"  Total: {len(records)}")
    print(f"  Label 0 (chosen): {sum(1 for g in gt_values if str(g) == '0')}")
    print(f"  Label 1 (rejected): {sum(1 for g in gt_values if str(g) == '1')}")

    if args.label_source == "correctness":
        print(f"\nCorrectness breakdown:")
        print(f"  Correct responses: {stats['correct']}")
        print(f"  Incorrect responses: {stats['incorrect']}")
        print(f"  Invalid responses: {stats['invalid']}")


if __name__ == "__main__":
    main()
