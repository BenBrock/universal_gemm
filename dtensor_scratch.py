import math
from typing import Tuple

import torch
import torch.distributed._symmetric_memory as symm_mem


class SymmetricMemoryHeap:
    """
    Simple bump allocator backed by a single Symmetric Memory tensor.
    """

    def __init__(self, capacity_elements: int, dtype: torch.dtype) -> None:
        if capacity_elements <= 0:
            raise ValueError("capacity_elements must be positive")
        self._dtype = dtype
        self._capacity = capacity_elements
        device = torch.device("cuda", torch.cuda.current_device())
        self._buffer = symm_mem.empty(capacity_elements, dtype=dtype, device=device)
        self._heap_ptr = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def reset(self) -> None:
        self._heap_ptr = 0

    def alloc(self, shape: Tuple[int, int] | Tuple[int, ...]) -> torch.Tensor:
        numel = int(math.prod(shape))
        if numel == 0:
            return self._buffer.narrow(0, 0, 0).view(shape)
        end = self._heap_ptr + numel
        if end > self._capacity:
            # Wrap to the start of the heap (no deallocation tracking yet).
            self._heap_ptr = 0
            end = numel
        if end > self._capacity:
            raise RuntimeError(
                f"SymmetricMemoryHeap exhausted: requested={numel} elements, "
                f"capacity={self._capacity} elements"
            )
        view = self._buffer[self._heap_ptr:end].view(shape)
        self._heap_ptr = end
        return view

    def close(self) -> None:
        self._buffer = None


NvshmemHeap = SymmetricMemoryHeap
