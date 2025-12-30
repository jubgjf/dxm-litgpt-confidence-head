import torch
import torch.multiprocessing as mp
import os


def preallocate_gpu_memory(device, target_fraction=0.95, chunk_mb=512):
    """Fill most of the GPU memory with tensors to stress VRAM usage."""
    reserved_tensors = []
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    bytes_per_chunk = chunk_mb * 1024 * 1024
    element_size = torch.finfo(torch.float32).bits // 8

    with torch.cuda.device(device):
        total_mem = torch.cuda.get_device_properties(device).total_memory
        target_bytes = int(total_mem * target_fraction)

        allocated_bytes = 0
        while True:
            free_mem, _ = torch.cuda.mem_get_info()
            used_bytes = total_mem - free_mem
            remaining_bytes = target_bytes - used_bytes
            if remaining_bytes <= element_size:
                break

            chunk_bytes = min(bytes_per_chunk, remaining_bytes)
            numel = max(chunk_bytes // element_size, 1)
            try:
                tensor = torch.empty(numel, dtype=torch.float32, device=device)
                reserved_tensors.append(tensor)
                allocated_bytes += tensor.numel() * element_size
            except RuntimeError:
                # Out of memory: stop allocating further chunks
                break

    allocated_gb = allocated_bytes / (1024 ** 3)
    print(
        f"GPU {device_index} pre-allocated ~{allocated_gb:.2f} GB "
        f"({target_fraction * 100:.0f}% target) to stress VRAM."
    )
    return reserved_tensors


def burn_gpu(gpu_id, size=8192, memory_fraction=0.95, chunk_mb=512):
    try:
        # 设置目标设备
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        print(f"Starting burn on GPU {gpu_id}...")
        
        # 预分配数据 (避免循环中重复申请内存，专注计算)
        # float32 是最通用的压力测试精度
        x = torch.randn(size, size, device=device)
        y = torch.randn(size, size, device=device)

        # 填充剩余显存，进一步拉高显存占用
        reserved_tensors = preallocate_gpu_memory(
            device, target_fraction=memory_fraction, chunk_mb=chunk_mb
        )  # 保留引用避免显存被回收
        
        # 死循环计算
        while True:
            # 矩阵乘法是计算密集型操作
            torch.mm(x, y)
            
    except KeyboardInterrupt:
        print(f"GPU {gpu_id} stopped.")

if __name__ == '__main__':
    # 获取可用 GPU 数量
    num_gpus = torch.cuda.device_count()
    
    if num_gpus == 0:
        print("No GPUs found!")
        exit()

    print(f"Found {num_gpus} GPUs. Launching burn processes...")
    
    processes = []
    # 为每张卡启动一个独立的进程
    for i in range(num_gpus):
        p = mp.Process(target=burn_gpu, args=(i,))
        p.start()
        processes.append(p)

    # 等待直到用户手动停止 (Ctrl+C)
    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\nStopping all processes...")
        for p in processes:
            p.terminate()
