"""
Stage 2: 计算置信度分数并生成训练数据

这个脚本用于处理 stage1 采样的原始数据，计算置信度分数，生成适合训练的格式。
支持多种数据集（GPQA、MMLU 等）。

用法:
    python stage2_compute_confidence.py --input <input_file> --output <output_file> [options]
    
示例:
    # GPQA
    python stage2_compute_confidence.py \
        --input data/gpqa_diamond/gpqa_diamond_stage1_raw_samples.jsonl \
        --output data/gpqa_diamond/gpqa_diamond_stage2_grouped.jsonl
    
    # MMLU
    python stage2_compute_confidence.py \
        --input data/mmlu/mmlu_stage1_raw_samples.jsonl \
        --output data/mmlu/mmlu_stage2_grouped.jsonl
"""

import argparse
import json
import os


def compute_confidence_score(samples):
    """
    计算置信度分数：基于所有有效样本的平均正确率

    Args:
        samples: 样本列表，每个样本包含 valid 和 correct 字段

    Returns:
        float: 0.0 到 1.0 之间的置信度分数
    """
    valid_samples = [s for s in samples if s["valid"]]

    if not valid_samples:
        return 0.0

    correct_count = sum(1 for s in valid_samples if s["correct"])
    return correct_count / len(valid_samples)


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: 计算置信度分数并生成训练数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python stage2_compute_confidence.py \\
        --input data/gpqa_diamond/gpqa_diamond_stage1_raw_samples.jsonl \\
        --output data/gpqa_diamond/gpqa_diamond_stage2_grouped.jsonl
        """,
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Stage1 原始采样数据文件路径 (jsonl格式)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="输出文件路径 (jsonl格式)",
    )
    parser.add_argument(
        "--n_valid_samples",
        type=int,
        default=32,
        help="每个问题最多保存多少个样本 (default: 32)",
    )
    parser.add_argument(
        "--grouped",
        action="store_true",
        default=True,
        help="是否以分组格式输出 (default: True)",
    )
    parser.add_argument(
        "--no-grouped",
        action="store_false",
        dest="grouped",
        help="使用扁平格式输出（每行一个回答）",
    )
    parser.add_argument(
        "--add_thinking",
        action="store_true",
        default=True,
        help="是否添加 thinking 内容 (default: True)",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_false",
        dest="add_thinking",
        help="不添加 thinking 内容",
    )

    args = parser.parse_args()

    input_file = args.input
    output_file = args.output
    n_valid_samples = args.n_valid_samples
    grouped_output = args.grouped
    add_thinking = args.add_thinking

    print(f"阶段 2: 计算置信度分数")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"分组输出: {grouped_output}")
    print(f"添加thinking: {add_thinking}\n")

    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        print("请先运行 stage1_sample_*.py 生成原始采样数据")
        return

    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    total_questions = 0
    total_samples_saved = 0
    skipped_questions = 0
    confidence_scores = []

    # Store questions with fewer than 2 distinct labels for grouped mode statistics
    skipped_grouped_low_variance = 0

    with open(output_file, "w") as outf:
        with open(input_file, "r") as inf:
            for line in inf:
                question = json.loads(line)
                total_questions += 1

                # 计算该问题的置信度分数（基于所有有效样本的正确率）
                confidence_score = compute_confidence_score(question["samples"])
                confidence_scores.append(confidence_score)

                # 仅使用有效样本构造训练数据
                valid_samples = [s for s in question["samples"] if s["valid"]]
                if not valid_samples:
                    skipped_questions += 1
                    continue

                samples_to_save = valid_samples[:n_valid_samples]

                if grouped_output:
                    # 分组模式：一行一个问题，包含多个回答
                    answers = []
                    labels = []

                    for sample in samples_to_save:
                        # 合并 thinking 和 content
                        assistant_content = sample["content"]
                        if add_thinking and sample.get("thinking"):
                            assistant_content = f"<think>{sample['thinking']}</think>{assistant_content}"

                        label = 1.0 if sample.get("correct", False) else 0.0
                        answers.append({"content": assistant_content, "label": label})
                        labels.append(label)

                    # 检查 label 是否有差异 (对于 listwise ranking，全 0 或全 1 意义不大，但在 InfoNCE 里可能还需要保留)
                    # 这里我们保留所有至少有 1 个样本的问题，但在训练时可能进一步过滤
                    # 为了 strict ranking，最好至少有一个正例和一个负例
                    unique_labels = set(labels)
                    variance_ok = len(unique_labels) > 1

                    if not variance_ok:
                        skipped_grouped_low_variance += 1
                        # Option: continue here if we want to strictly filter
                        # continue

                    record = {
                        "question_idx": question["question_idx"],
                        "messages": question["messages"],
                        "answers": answers,
                    }
                    outf.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_samples_saved += 1

                else:
                    # 扁平模式：一行一个回答
                    for sample in samples_to_save:
                        # 构建完整的 messages
                        messages = question["messages"].copy()

                        # 合并 thinking 和 content
                        assistant_content = sample["content"]
                        if sample.get("thinking"):
                            assistant_content = f"<think>{sample['thinking']}</think>{assistant_content}"

                        messages.append({"role": "assistant", "content": assistant_content})

                        label = 1.0 if sample.get("correct", False) else 0.0

                        # 创建训练记录（样本级 0/1 标签）
                        record = {
                            "question_idx": question["question_idx"],  # 添加问题ID
                            "messages": messages,
                            "confidence_score": label,
                        }

                        outf.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_samples_saved += 1

                # 每1000个问题打印一次进度
                if total_questions % 1000 == 0:
                    avg_conf = sum(confidence_scores) / len(confidence_scores)
                    print(f"处理了 {total_questions} 个问题，平均置信度: {avg_conf:.3f}")

    # 最终统计
    print(f"\n{'=' * 60}")
    print("阶段 2 完成！")
    print(f"处理的问题数: {total_questions}")
    if grouped_output:
        print(f"保存的问题数 (Grouped): {total_samples_saved}")
        print(f"单一标签(全对/全错)的问题数: {skipped_grouped_low_variance}")
    else:
        print(f"保存的样本数: {total_samples_saved}")

    if skipped_questions:
        print(f"由于没有有效样本而跳过的问题数: {skipped_questions}")

    if confidence_scores:
        avg_confidence = sum(confidence_scores) / len(confidence_scores)
        min_confidence = min(confidence_scores)
        max_confidence = max(confidence_scores)

        print(f"\n置信度分数统计:")
        print(f"  平均值: {avg_confidence:.3f}")
        print(f"  最小值: {min_confidence:.3f}")
        print(f"  最大值: {max_confidence:.3f}")

        # 分布统计
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
        bin_counts = [0] * (len(bins) - 1)
        for score in confidence_scores:
            for i in range(len(bins) - 1):
                if bins[i] <= score < bins[i + 1] or (i == len(bins) - 2 and score == 1.0):
                    bin_counts[i] += 1
                    break

        print(f"\n置信度分布:")
        for i in range(len(bins) - 1):
            percentage = bin_counts[i] / len(confidence_scores) * 100
            print(f"  [{bins[i]:.1f}, {bins[i + 1]:.1f}): {bin_counts[i]} ({percentage:.1f}%)")

    print(f"\n输出文件: {output_file}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
