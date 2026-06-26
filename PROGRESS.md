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
