# Progress

## 2026-06-26

- Created branch `symm_mem-comm` in `universal_gemm`.
- Inspected PyTorch branch `dtensor-symm-mem-ua` and found DTensor Symmetric Memory integration controlled by `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY` / `torch.distributed.tensor.experimental.use_symmetric_memory`.
- Identified the main direct NVSHMEM use sites: `dtensor_utils.py`, `dtensor_scratch.py`, `dtensor_example.py`, `benchmark/matmul_bench_worker.py`, and `benchmark/run_matmul_experiments.py`.
- Confirmed PyTorch exposes `symm_mem.rendezvous(...)` handles with `get_buffer(...)`, `get_remote_tensor(...)`, and barrier/signal methods, which should be enough for an out-of-tree first migration.
- Added `docs/symm_mem_migration.md` with the initial assessment and implementation plan.

## Open items

- Build PyTorch in the `pytorch-test` conda environment.
- Demonstrate the pre-migration code path if direct `nvshmem4py` is available after the PyTorch build.
- Replace direct `nvshmem4py` usage in the main stationary paths with PyTorch Symmetric Memory.
- Decide what to do with legacy NVSHMEM-only examples/tests after the main path is migrated.

## Implementation notes

- Replaced the main stationary-path direct `nvshmem4py` imports with PyTorch Symmetric Memory APIs.
- `dtensor_scratch.py` now allocates scratch with `torch.distributed._symmetric_memory.empty`.
- `dtensor_utils.py` now rendezvous DTensor local tensors through PyTorch Symmetric Memory and obtains peer views with `hdl.get_buffer(...)`.
- Remote tile fetches now use CUDA tensor `copy_` from Symmetric Memory peer views.
- Remote accumulation now uses the existing Triton atomic-add kernel against Symmetric Memory peer views.
- Example and benchmark entry points now require `TORCH_DTENSOR_USE_SYMMETRIC_MEMORY=1` instead of `TORCH_DTENSOR_USE_NVSHMEM=1`.
- Legacy standalone scripts (`nvshmem_example.py`, `nvshmem_init_only.py`, `get_tile_async_test.py`, `dtensor_async_test.py`) were ported away from direct `nvshmem4py` imports.
- PyTorch source has not been modified so far.
