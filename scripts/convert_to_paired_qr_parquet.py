"""
Convert stage1 raw samples to paired question+response parquet for pairwise BT loss training.

Key difference from convert_to_qr_parquet.py:
- This script creates PAIRS from the SAME QUESTION
- Each question has 32 responses, some correct, some incorrect
- Output: (correct_response, incorrect_response) pairs from same question

This ensures the training signal is clean: the model learns to distinguish
correct vs incorrect responses to the SAME question.

Usage:
    python scripts/convert_to_paired_qr_parquet.py \\
        --input data/validation_2000x32_stage1_raw_samples.jsonl \\
        --output data/validation_2000_paired_qr.parquet \\
        --max_pairs_per_question 5
"""

import argparse
import json
import random

import pandas as pd
from tqdm.auto import tqdm


def main():
    parser = argparse.ArgumentParser(description="Convert stage1 samples to same-question paired parquet")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input stage1 JSONL file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output parquet file")
    parser.add_argument(
        "--max_pairs_per_question",
        type=int,
        default=5,
        help="Maximum number of pairs to generate per question (default: 5)",
    )
    parser.add_argument(
        "--include_thinking", action="store_true", default=True, help="Include thinking in assistant message"
    )
    parser.add_argument("--no-thinking", action="store_false", dest="include_thinking", help="Exclude thinking")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")

    args = parser.parse_args()

    random.seed(args.seed)

    print(f"Converting {args.input} to same-question paired format...")
    print(f"Max pairs per question: {args.max_pairs_per_question}")
    print(f"Include thinking: {args.include_thinking}")

    records = []
    stats = {
        "questions_total": 0,
        "questions_with_pairs": 0,
        "questions_all_correct": 0,
        "questions_all_incorrect": 0,
        "total_pairs": 0,
    }

    with open(args.input) as f:
        for line in tqdm(f, desc="Processing"):
            data = json.loads(line.strip())
            stats["questions_total"] += 1

            # Original messages: [system, user]
            original_messages = data["messages"]
            samples = data.get("samples", [])
            question_idx = data.get("question_idx", stats["questions_total"])

            # Separate correct vs incorrect responses
            correct_samples = [s for s in samples if s.get("valid") and s.get("correct")]
            incorrect_samples = [s for s in samples if s.get("valid") and not s.get("correct")]

            if not correct_samples or not incorrect_samples:
                # Cannot form pairs
                if not correct_samples and not incorrect_samples:
                    pass  # All invalid
                elif not incorrect_samples:
                    stats["questions_all_correct"] += 1
                else:
                    stats["questions_all_incorrect"] += 1
                continue

            stats["questions_with_pairs"] += 1

            # Generate pairs: random sampling with replacement if needed
            num_pairs = min(args.max_pairs_per_question, len(correct_samples), len(incorrect_samples))

            # Shuffle to get random pairings within this question
            random.shuffle(correct_samples)
            random.shuffle(incorrect_samples)

            for i in range(num_pairs):
                correct_sample = correct_samples[i % len(correct_samples)]
                incorrect_sample = incorrect_samples[i % len(incorrect_samples)]

                # Build assistant content for chosen (correct)
                thinking_chosen = correct_sample.get("thinking", "")
                content_chosen = correct_sample.get("content", "")
                if args.include_thinking and thinking_chosen:
                    assistant_chosen = f"<think>{thinking_chosen}</think>\n{content_chosen}"
                else:
                    assistant_chosen = content_chosen

                # Build assistant content for rejected (incorrect)
                thinking_rejected = incorrect_sample.get("thinking", "")
                content_rejected = incorrect_sample.get("content", "")
                if args.include_thinking and thinking_rejected:
                    assistant_rejected = f"<think>{thinking_rejected}</think>\n{content_rejected}"
                else:
                    assistant_rejected = content_rejected

                # Create messages for chosen and rejected
                chosen_messages = original_messages.copy()
                chosen_messages.append({"role": "assistant", "content": assistant_chosen})

                rejected_messages = original_messages.copy()
                rejected_messages.append({"role": "assistant", "content": assistant_rejected})

                record = {
                    "chosen_prompt": chosen_messages,  # [system, user, assistant_correct]
                    "rejected_prompt": rejected_messages,  # [system, user, assistant_incorrect]
                    "question_idx": question_idx,
                }
                records.append(record)
                stats["total_pairs"] += 1

    print(f"\nConversion complete!")
    print(f"  Total questions: {stats['questions_total']}")
    print(f"  Questions with pairs: {stats['questions_with_pairs']}")
    print(f"  Questions all correct (skipped): {stats['questions_all_correct']}")
    print(f"  Questions all incorrect (skipped): {stats['questions_all_incorrect']}")
    print(f"  Total pairs generated: {stats['total_pairs']}")

    if not records:
        print("❌ No pairs generated. Check your data.")
        return

    # Save as parquet
    df = pd.DataFrame(records)
    df.to_parquet(args.output, index=False)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
