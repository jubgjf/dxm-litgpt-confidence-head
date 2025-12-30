import asyncio
import json
import os
import re

import pandas as pd
from openai import AsyncOpenAI
from tqdm.auto import tqdm


def validate_output(solution_str, ground_truth):
    """验证模型输出是否有效以及答案是否正确"""
    # 检查空响应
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

    # 解析 md json
    if "```json" not in solution_str:
        return {"valid": False, "correct": False, "reason": "no_json_block"}

    match = re.search(r"```json(.*?)(?=```|$)", solution_str, re.DOTALL)
    if not match:
        return {"valid": False, "correct": False, "reason": "json_parse_error"}

    extracted_json = match.group(1).strip()

    # 比对gt
    try:
        json_result = json.loads(extracted_json.replace("\n", ""))
        conclusion = json_result.get("结论", "")
        gt = float(ground_truth)

        if conclusion == "批准放款" and gt == 0:
            correct = True
        elif conclusion == "拒绝放款" and gt == 1:
            correct = True
        else:
            correct = False

        return {"valid": True, "correct": correct, "reason": "ok"}
    except Exception as e:
        return {"valid": False, "correct": False, "reason": f"exception_{str(e)}"}


async def main():
    # 配置
    train_file = "/nfs-159/guanjiannan/code/litgpt-confidence-head/data/train_30352_sys_extra_str.parquet"
    # val_file = "/nfs-159/guanjiannan/code/litgpt-confidence-head/data/validation_2000_sys_extra_str.parquet"
    output_file = "/nfs-159/guanjiannan/code/litgpt-confidence-head/data/train_30352x32_stage1_raw_samples.jsonl"
    model_name = "qwen3-8b"
    n_valid_samples = 32  # 需要的有效样本数
    oversample_ratio = 1.3  # 过采样倍数
    max_concurrency_per_server = 250  # 每个服务器的并发控制

    # 多服务器配置
    base_urls = [
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-382631.itdd.aiinfra.dxmkj01-int.com/v1",
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-382630.itdd.aiinfra.dxmkj01-int.com/v1",
        "http://base-llm-qwen8b-srv-1-1-1-dxtoc-test-once-382629.itdd.aiinfra.dxmkj01-int.com/v1",
    ]

    # 读取数据集
    df = pd.read_parquet(train_file)
    # df = df.head(10)  # 测试时使用

    n_total_samples = int(n_valid_samples * oversample_ratio)

    print("阶段 1: 原始采样")
    print(f"数据集: {len(df)} 个问题")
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
    if os.path.exists(output_file):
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
        questions_to_process = [(idx, row) for idx, row in df.iterrows() if idx not in completed_indices]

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
            server_file = f"{output_file}.server{i}"
            server_files.append(server_file)
            server_file_handles.append(open(server_file, "a"))
            server_locks.append(asyncio.Lock())

        # 准备所有任务（高并发！）
        all_tasks = []
        task_metadata = []

        for idx, row in questions_to_process:
            messages = row["prompt"].tolist()
            ground_truth = row["reward_model"]["ground_truth"]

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
                    }
                )

        print(f"总共 {len(all_tasks)} 个采样任务")
        print(
            f"总并发能力: {len(server_clients)} × {max_concurrency_per_server} = {len(server_clients) * max_concurrency_per_server}\n"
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
    print("阶段 1 完成！")
    print(f"输出文件: {output_file}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    asyncio.run(main())
