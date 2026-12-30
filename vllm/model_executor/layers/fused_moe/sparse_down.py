# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in channel-major copy of quantized w2 for `ops.moe_sparse_down` and
zero-copy host-pinned `w2t` for UVA-offloaded `ops.moe_offload_down`.

Marlin repacks w2 in tiles of 16 channels, so its down-projection cannot skip
single channels. With `KernelConfig.moe_sparse_down_copy` (or when w2 is UVA-
offloaded to host memory), ReLU^2 experts keep a channel-major w2t (FP8 or
NVFP4) that skips zero channels; when UVA-offloaded, w2t stays in pinned host
memory while tiny NVFP4 group scales and output scales remain on GPU.
"""

import torch
from torch.nn.functional import pad

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform

_NAMES = ("_sparse_down_w2t", "_sparse_down_group_scale", "_sparse_down_out_scale")
_MAX_SPARSE_DOWN_INTERMEDIATE = 32768


def _is_uva_offloaded(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and bool(getattr(tensor, "_vllm_is_uva_offloaded", False))


def wants_sparse_down_copy(
    layer: torch.nn.Module, w2: torch.Tensor | None = None
) -> bool:
    if not (
        current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and layer.moe_config.activation == MoEActivation.RELU2_NO_MUL
        and layer.expert_map is None
        and not layer.moe_config.moe_parallel_config.enable_eplb
    ):
        return False
    if _is_uva_offloaded(w2):
        return True
    return get_current_vllm_config().kernel_config.moe_sparse_down_copy


def keep_fp8_copy(
    layer: torch.nn.Module, w2: torch.Tensor, w2_scale: torch.Tensor, padded_i: int
) -> None:
    """w2: [E, H, I] float8_e4m3fn with a per-tensor ([E], [E, 1], [E, 1, 1]) or
    per-channel ([E, H], [E, H, 1]) scale. Block-scaled w2 is left without a copy.
    `padded_i` is I as Marlin pads it: the activations have this width, with
    zeros in the padding."""
    E, H, intermediate = w2.shape
    offload = _is_uva_offloaded(w2)
    h_align = 16 if offload else 8
    if (
        w2.dtype != torch.float8_e4m3fn
        or padded_i > _MAX_SPARSE_DOWN_INTERMEDIATE
        or padded_i % 8 != 0
        or H % h_align != 0
        or w2_scale.shape not in ((E,), (E, 1), (E, 1, 1), (E, H), (E, H, 1))
    ):
        return
    w2t = pad(w2, (0, padded_i - intermediate)).transpose(1, 2)
    out_scale = w2_scale.float().reshape(E, -1).expand(E, H)
    _keep(layer, w2t, None, out_scale, offload_w2t=offload)


def keep_nvfp4_copy(
    layer: torch.nn.Module,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    padded_i: int,
) -> None:
    """w2: [E, H, I / 2] uint8, two e2m1 values per byte along I (low nibble
    first); w2_scale: [E, H, I / 16] e4m3 (not swizzled); w2_scale_2: [E] global
    scale (or one for all experts); `padded_i` as in `keep_fp8_copy`. The copy
    packs two values per byte along H."""
    E, H, half_i = w2.shape
    offload = _is_uva_offloaded(w2)
    h_align = 32 if offload else 8
    if (
        padded_i > _MAX_SPARSE_DOWN_INTERMEDIATE
        or padded_i % 16 != 0
        or H % h_align != 0
    ):
        return
    codes = torch.stack((w2 & 0xF, w2 >> 4), dim=-1).view(E, H, 2 * half_i)
    codes = pad(codes, (0, padded_i - 2 * half_i)).transpose(1, 2)
    w2t = codes[..., 0::2] | (codes[..., 1::2] << 4)
    group_scale = pad(w2_scale, (0, (padded_i - 2 * half_i) // 16))
    group_scale = group_scale.view(torch.float8_e4m3fn).transpose(1, 2)
    out_scale = w2_scale_2.float().reshape(-1, 1).expand(E, H)
    _keep(layer, w2t, group_scale, out_scale, offload_w2t=offload)


def _keep(
    layer: torch.nn.Module,
    w2t: torch.Tensor,
    group_scale: torch.Tensor | None,
    out_scale: torch.Tensor,
    offload_w2t: bool = False,
) -> None:
    # Clones, because Marlin's tensors are written into the loaded parameters'
    # storage. Refilled in place on weight reloads: captured CUDA graphs keep
    # reading them. When UVA-offloaded, w2t stays in pinned host memory (UVA
    # GPU view) while small scales stay on GPU.
    if offload_w2t:
        existing = getattr(layer, "_sparse_down_w2t", None)
        w2t_contig = w2t.contiguous()
        if (
            existing is not None
            and _is_uva_offloaded(existing)
            and existing.shape == w2t_contig.shape
            and existing.dtype == w2t_contig.dtype
        ):
            existing.copy_(w2t_contig)
        else:
            cpu_w2t = torch.empty(
                w2t_contig.shape, dtype=w2t_contig.dtype, pin_memory=True
            )
            cpu_w2t.copy_(w2t_contig)
            uva_view = current_platform.get_accelerator_view_from_cpu_tensor(cpu_w2t)
            uva_view._vllm_is_uva_offloaded = True
            layer._sparse_down_w2t = uva_view
        for name, value in zip(_NAMES[1:], (group_scale, out_scale)):
            if value is not None:
                value = value.clone(memory_format=torch.contiguous_format)
            refill_derived(layer, name, value)
        return

    for name, value in zip(_NAMES, (w2t, group_scale, out_scale)):
        if value is not None:
            value = value.clone(memory_format=torch.contiguous_format)
        refill_derived(layer, name, value)


def sparse_down_copy(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """(w2t, group_scale, out_scale) kept on `layer`, or None."""
    w2t, group_scale, out_scale = (getattr(layer, n, None) for n in _NAMES)
    return None if w2t is None else (w2t, group_scale, out_scale)
