#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


def main() -> None:
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    num_gpus = torch.cuda.device_count()
    gpu_id = rank % num_gpus
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    symm_mem.set_backend(os.environ.get("UNIVERSAL_GEMM_SYMM_MEM_BACKEND", "NVSHMEM"))

    print(f"Rank {rank}/{world_size} running on GPU {gpu_id}/{num_gpus}")

    dist.barrier()

    size = 1024
    tensor = symm_mem.empty((size,), dtype=torch.float32, device=device)
    hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD.group_name)
    hdl.barrier(channel=0)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
