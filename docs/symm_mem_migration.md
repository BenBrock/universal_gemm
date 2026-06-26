# Symmetric Memory communication migration

## Objective

Move `universal_gemm` off direct `nvshmem4py` / NVSHMEM usage and perform communication through PyTorch Symmetric Memory APIs.

## Initial repository state

- `universal_gemm` started from `main` and this work is on branch `symm_mem-comm`.
- PyTorch is on branch `dtensor-symm-mem-ua`.
- PyTorch branch has untracked local files `build.out` and `build_pytorch.sh`; these were present before this work.
- `pytorch-test` conda environment exists but initially did not have `torch` installed.

## Current direct NVSHMEM usage in `universal_gemm`

Primary code paths:

- `dtensor_utils.py`
  - Imports `nvshmem.core` and CUDA Python stream objects.
  - Frees peer tensors with `nvshmem.free_tensor`.
  - Allocates/fetches scratch tiles through `NvshmemHeap`.
  - Fetches remote tiles with `nvshmem.get(..., remote_pe=owner_rank, stream=...)`.
  - Uses `dt.nvshmem_base()` to access the symmetric base allocation.
  - Maps remote C storage with `nvshmem.get_peer_tensor(...)` for remote atomic accumulation.
- `dtensor_scratch.py`
  - Allocates scratch with `nvshmem.tensor(...)`.
  - Builds CUDA Python `Buffer` handles for NVSHMEM get destinations.
  - Frees scratch with `nvshmem.free_tensor(...)`.
- `dtensor_example.py` and `benchmark/matmul_bench_worker.py`
  - Manually initialize/finalize NVSHMEM through `nvshmem4py`.
  - Synchronize with `nvshmem.barrier_all(...)`.
  - Explicitly free `dt_*.nvshmem_base()` tensors.
- `benchmark/run_matmul_experiments.py`
  - Sets `TORCH_DTENSOR_USE_NVSHMEM=1` for stationary methods.

Secondary examples/tests also import direct NVSHMEM (`nvshmem_example.py`, `nvshmem_init_only.py`, `dtensor_async_test.py`, `get_tile_async_test.py`). These are not on the main benchmark path but should either be ported, retired, or clearly marked legacy.

## Relevant PyTorch Symmetric Memory API observed on `dtensor-symm-mem-ua`

Python API:

- `torch.distributed._symmetric_memory.set_backend("NVSHMEM")`
- `torch.distributed._symmetric_memory.empty(...)`
- `torch.distributed._symmetric_memory.rendezvous(tensor, group=...)`
- `torch.distributed._symmetric_memory.get_mem_pool(device)`
- `torch.distributed.tensor.experimental.use_symmetric_memory(enabled=True)`
- `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY=1` configures DTensor construction APIs to allocate eligible CUDA local tensors from Symmetric Memory.

Handle API exposed by the C++ class:

- `hdl.get_buffer(rank, sizes, dtype, storage_offset=0)` returns a local tensor view of a rank's symmetric allocation at an element offset.
- `hdl.get_remote_tensor(peer, sizes, dtype)` returns a remote tensor view at the same storage offset as the tensor used for rendezvous.
- `hdl.barrier(channel, timeout_ms)`, `hdl.put_signal(...)`, and `hdl.wait_signal(...)` provide synchronization primitives.
- `hdl.rank` and `hdl.world_size` are available from Python binding behavior used in-tree.

DTensor integration observed in PyTorch:

- `torch.distributed.config.dtensor_use_symmetric_memory` is controlled by `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY`.
- DTensor factory/distribution paths call `copy_to_symmetric_memory(...)` / `empty_symmetric_memory_local_tensor(...)` when enabled.
- The old app-side `TORCH_DTENSOR_USE_NVSHMEM` environment variable should be replaced in `universal_gemm` with the PyTorch branch's `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY`.

## Migration plan

Likely out-of-tree only:

1. Replace direct NVSHMEM init/finalize/barrier/free in examples and benchmark worker with PyTorch Symmetric Memory backend selection and `dist.barrier()`/handle barriers as needed.
2. Replace `NvshmemHeap` with a Symmetric Memory-backed scratch heap, allocated via `symm_mem.empty(...)` or the Symmetric Memory mempool.
3. Add a small cache in `dtensor_utils.py` mapping a DTensor local base/storage pointer and group name to a rendezvous handle.
4. Replace remote tile fetch with `scratch.copy_(handle.get_buffer(owner_rank, max_shape, dtype, storage_offset=0))` on a chosen CUDA stream.
5. Replace remote accumulate peer mapping with `handle.get_buffer(owner_rank, max_shape, dtype, storage_offset=0)` and keep the existing Triton atomic add kernel.
6. Replace `dt.nvshmem_base()` assumptions with local tensor storage plus Symmetric Memory rendezvous. If DTensor local tensors are views into larger symmetric base allocations, rendezvous must be called on a tensor whose storage base is the symmetric allocation; otherwise `rendezvous(local_tensor, group=...)` may still work because PyTorch rendezvous uses the storage data pointer and the returned handle records the tensor storage offset.
7. Update docs and environment instructions.

Possible PyTorch changes if out-of-tree migration is insufficient:

- A public helper to expose a DTensor local symmetric base allocation and maximum local shape would reduce reliance on storage pointer/offset assumptions.
- A more explicit Python API for peer views at arbitrary byte offset may be useful, though current `get_buffer(..., storage_offset=...)` appears sufficient.
- A stream-aware one-sided get/put primitive may be needed for optimal async behavior. Initial migration can use PyTorch tensor `copy_` from peer views on CUDA streams.

## Build/demo plan

1. Build PyTorch in `pytorch-test` using `/docker-mount/pytorch/build_pytorch.sh` unless an existing build can be imported.
2. Run a small Symmetric Memory example under `torchrun` to verify backend availability and rendezvous.
3. Run the current `universal_gemm` stationary example before migration if direct `nvshmem4py` is installed and usable.
4. After migration, run a small `stationary_c` and `stationary_b` case with `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY=1`.

## Validation log

Validated on 2026-06-26 in conda environment `pytorch-test` after building PyTorch from branch `dtensor-symm-mem-ua`.

Successful checks:

- `torch` editable import from `/docker-mount/pytorch` with CUDA 13.0 and 8 visible GPUs.
- PyTorch Symmetric Memory reports NVSHMEM backend availability through PyTorch's API.
- `symm_mem_example.py` 2-rank rendezvous smoke test.
- `dtensor_example.py` 2-rank `stationary_c` and `stationary_b` 64x64x64 smoke tests with `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY=1`.
- Benchmark launcher/worker smoke run: 3/3 tiny cases succeeded.

No in-tree PyTorch source changes were required for this migration.
