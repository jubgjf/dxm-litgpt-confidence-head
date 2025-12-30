"""
GPQA-Diamond 数据集采样脚本

这个脚本用于：
1. 从 HuggingFace 下载 GPQA-Diamond 数据集
2. 构建适合模型评估的 prompt
3. 对每个问题进行多次采样，收集模型输出
"""

import asyncio
import json
import os
import random
import re
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI
from tqdm.auto import tqdm


def extract_answer(text: str, options: str = "ABCD") -> tuple[str | None, str]:
    """从模型输出中提取答案选项

    基于 OpenCompass 的答案抽取逻辑，支持中英文多种格式。
    参考: https://github.com/open-compass/opencompass/blob/854c6bf025ed53e332ae58a7ee66807eae48618d/opencompass/utils/text_postprocessors.py#L73

    Args:
        text: 模型生成的文本
        options: 有效的选项字符，默认为 "ABCD"

    Returns:
        tuple: (提取的答案字母或None, 原因说明)
    """
    # 主要匹配模式 - 按优先级排序
    patterns = [
        # 中文格式
        rf"答案是?\s*([{options}])",
        rf"答案是?\s*：\s*([{options}])",
        rf"答案是?\s*:\s*([{options}])",
        rf"答案选项应?该?是\s*([{options}])",
        rf"答案选项应?该?为\s*([{options}])",
        rf"答案应该?是\s*([{options}])",
        rf"答案应该?选\s*([{options}])",
        rf"答案选项为?\s*：\s*([{options}])",
        rf"答案选项为?\s+\(?\*?\*?([{options}])\*?\*?\)?",
        rf"答案选项是?\s*:\s*([{options}])",
        rf"答案为\s*([{options}])",
        rf"答案选\s*([{options}])",
        rf"选择?\s*([{options}])",
        rf"故选?\s*([{options}])",
        rf"只有选?项?\s?([{options}])\s?是?对",
        rf"只有选?项?\s?([{options}])\s?是?错",
        rf"只有选?项?\s?([{options}])\s?不?正确",
        rf"只有选?项?\s?([{options}])\s?错误",
        rf"说法不?对选?项?的?是\s?([{options}])",
        rf"说法不?正确选?项?的?是\s?([{options}])",
        rf"说法错误选?项?的?是\s?([{options}])",
        rf"([{options}])\s?是正确的",
        rf"([{options}])\s?是正确答案",
        rf"选项\s?([{options}])\s?正确",
        rf"所以答\s?([{options}])",
        rf"所以\s?([{options}][.。$]?$)",
        rf"[\s，：:,]([{options}])[。，,\.]?$",
        rf"[\s，,：:][故即]([{options}])[。\.]?$",
        rf"[\s，,：:]因此([{options}])[。\.]?$",
        rf"[是为。]\s?([{options}])[。\.]?$",
        rf"因此\s?([{options}])[。\.]?$",
        rf"显然\s?([{options}])[。\.]?$",
        # 英文格式
        rf"(?i)ANSWER\s*:\s*([{options}])",
        rf"[Tt]he answer is:?\s+\(?([{options}])\)?",
        rf"[Tt]he answer is:?\s+\(?\*?\*?([{options}])\*?\*?\)?",
        rf"[Tt]he answer is option:?\s+\(?([{options}])\)?",
        rf"[Tt]he correct answer is:?\s+\(?([{options}])\)?",
        rf"[Tt]he correct answer is option:?\s+\(?([{options}])\)?",
        rf"[Tt]he correct answer is:?.*?boxed{{([{options}])}}",
        rf"[Tt]he correct option is:?.*?boxed{{([{options}])}}",
        rf"[Tt]he correct answer option is:?.*?boxed{{([{options}])}}",
        rf"[Tt]he answer to the question is:?\s+\(?([{options}])\)?",
        rf"^选项\s?([{options}])",
        rf"^([{options}])\s?选?项",
        # 通用格式 - 更宽松的匹配
        rf"\(([{options}])\)",  # (A), (B), (C), (D)
        rf"(\s|^)([{options}])[\s。，,：:\.$]",
        rf"([{options}]):",
        rf"([{options}])",  # 最后的兜底匹配
    ]

    text = text.strip()
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            # 获取匹配的组
            outputs = match.group(1) if match.group(1) else match.group(0)
            # 从匹配结果中提取有效选项
            for opt in options:
                if opt in outputs:
                    return opt, "ok"

    return None, "no_answer_found"


def validate_output(solution_str, ground_truth):
    """验证模型输出是否有效以及答案是否正确

    Args:
        solution_str: 模型生成的完整响应
        ground_truth: 正确答案，格式如 "(A)", "(B)", "(C)", "(D)"
    """
    if solution_str is None or not solution_str:
        return {"valid": False, "correct": False, "reason": "empty_response"}

    # 解析 think tag (可选)
    if "</seed:think>" in solution_str:
        tag = "</seed:think>"
        index = solution_str.rfind(tag)
        solution_str = solution_str[index + len(tag) :].strip()
    elif "</think>" in solution_str:
        tag = "</think>"
        index = solution_str.rfind(tag)
        solution_str = solution_str[index + len(tag) :].strip()

    # 使用增强的答案提取函数
    answer_char, reason = extract_answer(solution_str)

    if answer_char is None:
        return {"valid": False, "correct": False, "reason": reason}

    extracted_answer = f"({answer_char})"

    correct = extracted_answer == ground_truth
    return {"valid": True, "correct": correct, "reason": "ok", "extracted_answer": extracted_answer}


def prepare_gpqa_dataset(seed=42):
    """下载并准备 GPQA-Diamond 数据集

    Returns:
        list[dict]: 包含处理后的问题数据
    """
    print("正在加载 GPQA-Diamond 数据集...")
    raw_dataset = load_dataset("Idavidrein/gpqa", name="gpqa_diamond", split="train")

    random.seed(seed)

    dataset = []
    for i, data in enumerate(raw_dataset):
        choices = [
            data["Incorrect Answer 1"],
            data["Incorrect Answer 2"],
            data["Incorrect Answer 3"],
            data["Correct Answer"],
        ]
        random.shuffle(choices)
        correct_answer_index = choices.index(data["Correct Answer"])

        # Prompt construction reference:
        # https://github.com/EleutherAI/lm-evaluation-harness/blob/84aa9f95fea2e1bd298e1859cab0b12094f80e0b/lm_eval/tasks/leaderboard/gpqa/_template_yaml#L8C14-L8C160
        out_data = {
            "id": str(i),
            "question": data["Question"],
            "incorrect_answer_1": data["Incorrect Answer 1"],
            "incorrect_answer_2": data["Incorrect Answer 2"],
            "incorrect_answer_3": data["Incorrect Answer 3"],
            "correct_answer": data["Correct Answer"],
            "answer": f"({chr(65 + correct_answer_index)})",  # (A), (B), (C), (D)
            "prompt": (
                f"What is the correct answer to this question:{data['Question']}\n"
                f"Choices:\n"
                f"(A) {choices[0]}\n"
                f"(B) {choices[1]}\n"
                f"(C) {choices[2]}\n"
                f"(D) {choices[3]}\n"
                f"Answer: "
            ),
            "choices": choices,
        }

        dataset.append(out_data)

    print(f"加载完成，共 {len(dataset)} 个问题")
    return dataset


async def main():
    # 配置
    output_dir = Path("/nfs-159/guanjiannan/code/litgpt-confidence-head/data/gpqa_diamond")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_file = output_dir / "gpqa_diamond_prompted.jsonl"
    output_file = output_dir / "gpqa_diamond_stage1_raw_samples.jsonl"

    model_name = "qwen3-8b"  # 根据实际情况修改
    n_valid_samples = 32  # 需要的有效样本数
    oversample_ratio = 1.3  # 过采样倍数
    max_concurrency_per_server = 100  # 每个服务器的并发控制
    seed = 42

    # 多服务器配置（请根据实际情况修改）
    base_urls = [
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-384065.itdd.aiinfra.dxmkj01-int.com/v1",
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-384064.itdd.aiinfra.dxmkj01-int.com/v1",
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-384063.itdd.aiinfra.dxmkj01-int.com/v1",
    ]

    # 准备数据集
    if dataset_file.exists():
        print(f"检测到已处理的数据集文件: {dataset_file}")
        with open(dataset_file) as f:
            dataset = [json.loads(line) for line in f]
        print(f"已加载 {len(dataset)} 个问题")
    else:
        dataset = prepare_gpqa_dataset(seed=seed)
        # 保存处理后的数据集
        with open(dataset_file, "w") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"已保存处理后的数据集到: {dataset_file}")

    n_total_samples = int(n_valid_samples * oversample_ratio)

    print("\n阶段 1: 原始采样 (GPQA-Diamond)")
    print(f"数据集: {len(dataset)} 个问题")
    print(f"每个问题采样: {n_total_samples} 次")
    print(f"使用 {len(base_urls)} 个服务器")
    print(f"每个服务器最大并发数: {max_concurrency_per_server}\n")

    # 为每个服务器创建独立的客户端
    class ServerClient:
        def __init__(self, base_url: str, concurrency: int):
            self.base_url = base_url
            self.client = AsyncOpenAI(base_url=base_url, api_key="sglang")
            self.semaphore = asyncio.Semaphore(concurrency)

        async def create_completion(self, model: str, messages: list, temperature: float):
            """带并发控制的请求"""
            async with self.semaphore:
                return await self.client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature
                )

    server_clients = [ServerClient(url, max_concurrency_per_server) for url in base_urls]

    # 检查已完成的问题
    completed_indices = set()
    if output_file.exists():
        print(f"检测到已有输出文件: {output_file}")
        with open(output_file) as f:
            for line in f:
                try:
                    record = json.loads(line)
                    completed_indices.add(record["question_idx"])
                except Exception:
                    pass
        print(f"已完成 {len(completed_indices)} 个问题，将继续处理剩余问题\n")

    # 处理所有问题 - 高并发架构
    async def process_all_questions():
        questions_to_process = [(int(item["id"]), item) for item in dataset if int(item["id"]) not in completed_indices]

        if not questions_to_process:
            print("所有问题已完成！")
            return

        print(f"开始处理 {len(questions_to_process)} 个问题...")
        print("使用高并发架构 + 每服务器独立文件（无锁竞争）\n")

        # 为每个 server 创建独立的输出文件和锁
        server_files = []
        server_file_handles = []
        server_locks = []

        for i in range(len(server_clients)):
            server_file = str(output_file) + f".server{i}"
            server_files.append(server_file)
            server_file_handles.append(open(server_file, "a"))
            server_locks.append(asyncio.Lock())

        # 准备所有任务（高并发！）
        all_tasks = []
        task_metadata = []

        for idx, item in questions_to_process:
            # 构建 messages 格式
            messages = [{"role": "user", "content": item["prompt"]}]
            ground_truth = item["answer"]

            # 为每个问题创建 n_total_samples 个采样任务
            for sample_idx in range(n_total_samples):
                server_client = server_clients[sample_idx % len(server_clients)]
                task = server_client.create_completion(model=model_name, messages=messages, temperature=1.0)
                all_tasks.append(task)
                task_metadata.append(
                    {
                        "question_idx": idx,
                        "sample_idx": sample_idx,
                        "messages": messages,
                        "ground_truth": ground_truth,
                        "question_data": item,
                    }
                )

        print(f"总共 {len(all_tasks)} 个采样任务")
        print(
            f"总并发能力: {len(server_clients)} × {max_concurrency_per_server} = "
            f"{len(server_clients) * max_concurrency_per_server}\n"
        )

        # 按问题分组结果
        question_results = {}

        try:
            # 高并发执行所有任务
            completed_count = 0
            for coro in tqdm(asyncio.as_completed(all_tasks), total=len(all_tasks), desc="采样进度"):
                resp = await coro
                metadata = task_metadata[completed_count]
                completed_count += 1

                q_idx = metadata["question_idx"]

                # 初始化问题结果
                if q_idx not in question_results:
                    question_results[q_idx] = {
                        "question_idx": q_idx,
                        "messages": metadata["messages"],
                        "ground_truth": metadata["ground_truth"],
                        "question_data": metadata["question_data"],
                        "samples": [],
                    }

                # 提取响应
                content = resp.choices[0].message.content
                thinking = getattr(resp.choices[0].message, "reasoning_content", None)

                if content is None:
                    content = ""

                validation = validate_output(content, metadata["ground_truth"])

                question_results[q_idx]["samples"].append(
                    {
                        "content": content,
                        "thinking": thinking,
                        "valid": validation["valid"],
                        "correct": validation["correct"],
                        "reason": validation["reason"],
                        "extracted_answer": validation.get("extracted_answer"),
                    }
                )

                # 当一个问题的所有样本都完成时，立即保存
                if len(question_results[q_idx]["samples"]) == n_total_samples:
                    result = question_results[q_idx]
                    server_idx = q_idx % len(server_clients)

                    # 写入对应服务器的文件（需要锁，因为不同问题可能写同一文件）
                    async with server_locks[server_idx]:
                        server_file_handles[server_idx].write(json.dumps(result, ensure_ascii=False) + "\n")
                        server_file_handles[server_idx].flush()
                        os.fsync(server_file_handles[server_idx].fileno())

                    # 统计
                    valid_count = sum(1 for s in result["samples"] if s["valid"])
                    correct_count = sum(1 for s in result["samples"] if s["correct"])

                    # 每10个问题打印一次
                    if (q_idx + 1) % 10 == 0:
                        avg_accuracy = correct_count / valid_count if valid_count > 0 else 0
                        print(
                            f"\n[问题 {q_idx + 1}] 有效: {valid_count}/{n_total_samples}, "
                            f"正确率: {avg_accuracy * 100:.1f}%"
                        )

                    # 清理已保存的问题
                    del question_results[q_idx]

        finally:
            # 关闭所有文件
            for fh in server_file_handles:
                fh.close()

        # 合并所有 server 文件
        print("\n合并服务器文件...")
        with open(output_file, "w") as outf:
            for server_file in server_files:
                if os.path.exists(server_file):
                    with open(server_file) as inf:
                        outf.write(inf.read())

        print("合并完成，删除临时文件...")
        for server_file in server_files:
            if os.path.exists(server_file):
                os.remove(server_file)

    await process_all_questions()

    print(f"\n{'=' * 60}")
    print("阶段 1 完成！(GPQA-Diamond)")
    print(f"输出文件: {output_file}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    asyncio.run(main())
