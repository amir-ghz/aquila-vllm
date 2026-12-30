# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-copy GPU row cache and PCIe puller for UVA-offloaded ReLU^2 w2 weights."""

import weakref

import torch

from vllm import _custom_ops as ops

# Shared compact miss buffer per (device, row_bytes, miss_cap), automatically
# reclaimed when all HostRows instances referencing it are garbage-collected.
_DEFAULT_MISS_BUF_BYTES = 128 << 20  # 128 MiB (vs 1.28 GiB full staging)
_miss_bufs: weakref.WeakValueDictionary[tuple, torch.Tensor] = (
    weakref.WeakValueDictionary()
)


class HostRows:
    """Zero-copy PCIe puller + on-GPU CLOCK row cache for channel-major w2t in
    pinned host memory (UVA). Supports BF16/FP16, FP8, and NVFP4."""

    def __init__(
        self,
        w2t: torch.Tensor,
        cache_fraction: float,
        miss_cap: int | None = None,
    ) -> None:
        num_experts, inter, width = w2t.shape
        row_bytes = width * w2t.element_size()
        n_rows = num_experts * inter
        device = w2t.device

        if miss_cap is None:
            miss_cap = min(n_rows, max(4096, _DEFAULT_MISS_BUF_BYTES // row_bytes))
        miss_cap = max(1, min(n_rows, miss_cap))

        key = (device, row_bytes, miss_cap)
        miss_buf = _miss_bufs.get(key)
        if miss_buf is None:
            miss_buf = torch.empty(
                (miss_cap, row_bytes), dtype=torch.uint8, device=device
            )
            _miss_bufs[key] = miss_buf
        self.miss_buf = miss_buf

        slots = int(cache_fraction * n_rows)
        self.gpu_cache = torch.empty(
            (slots, row_bytes), dtype=torch.uint8, device=device
        )
        self.row_slot = torch.empty((n_rows,), dtype=torch.int32, device=device)
        self.slot_row = torch.empty((max(slots, 1),), dtype=torch.int32, device=device)
        self.cache_state = torch.empty((2,), dtype=torch.int32, device=device)
        self.reset()

    def reset(self) -> None:
        """Invalidate cached rows after w2 weights are reloaded."""
        self.row_slot.fill_(-1)
        self.slot_row.fill_(-1)
        self.cache_state.zero_()

    def apply_down(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        w2t: torch.Tensor,
        expert_ids: torch.Tensor,
        topk_weights: torch.Tensor | None,
        w2_group_scale: torch.Tensor | None = None,
        w2_out_scale: torch.Tensor | None = None,
    ) -> None:
        """Pull cache misses over PCIe once and run sparse down-projection."""
        ops.moe_offload_down(
            out,
            x,
            w2t,
            expert_ids,
            topk_weights,
            self.gpu_cache,
            self.miss_buf,
            self.row_slot,
            self.slot_row,
            self.cache_state,
            w2_group_scale,
            w2_out_scale,
        )
