#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem


def _env_int(name: str) -> int:
    val = os.environ.get(name)
    if val is None:
        raise RuntimeError(f"Missing required env var: {name}")
    return int(val)


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = _env_int("WORLD_SIZE")
    local_rank = int(os.environ.get("LOCAL_RANK", rank))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    symm_mem.set_backend(os.environ.get("UNIVERSAL_GEMM_SYMM_MEM_BACKEND", "NVSHMEM"))
    tensor = symm_mem.empty((1,), dtype=torch.float32, device=device)
    hdl = symm_mem.rendezvous(tensor, group=dist.group.WORLD.group_name)
    hdl.barrier(channel=0)
    print(f"Symmetric Memory initialized on rank {rank}/{world_size}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
