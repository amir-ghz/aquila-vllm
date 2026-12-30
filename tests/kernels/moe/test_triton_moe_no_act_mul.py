# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for MoE with non-gated activations (*_no_mul).

These tests verify that MoE layers work correctly with activations like
silu_no_mul, gelu_no_mul, relu2_no_mul where the activation output dimension
equals N (not N // 2 like gated activations).
"""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import (
    KernelConfig,
    OffloadConfig,
    UVAOffloadConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    convert_to_nvfp4_moe_kernel_format,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    convert_to_unquantized_kernel_format,
)
from vllm.model_executor.layers.fused_moe.sparse_down import (
    keep_fp8_copy,
    sparse_down_copy,
    wants_sparse_down_copy,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

DEVICE = current_platform.device_type

pytestmark = [
    pytest.mark.skipif(
        not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
        reason="Triton MoE kernels require a CUDA-alike or XPU device.",
    ),
    pytest.mark.skipif(
        current_platform.is_cuda_alike()
        and not current_platform.has_device_capability(80),
        reason="Triton MoE kernels require compute capability >= 8.0 on CUDA/ROCm.",
    ),
]

# Test parameters
M_SIZES = [1, 16, 64]
N_SIZES = [128, 256]
K_SIZES = [64, 128]
TOPK_VALUES = [1, 2]
NUM_EXPERTS = 8
NO_MUL_ACTIVATIONS = [
    MoEActivation.SILU_NO_MUL,
    MoEActivation.GELU_NO_MUL,
    MoEActivation.RELU2_NO_MUL,
]


def test_apply_moe_activation_supported_contract():
    supported = {
        activation
        for activation in MoEActivation
        if apply_moe_activation_supported(activation)
    }

    assert supported == set(MoEActivation) - {MoEActivation.RELU2}


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "activation",
    [
        activation
        for activation in MoEActivation
        if apply_moe_activation_supported(activation)
    ],
)
@torch.inference_mode()
def test_supported_apply_moe_activation_executes(activation: MoEActivation):
    output_width = 64
    input_width = output_width * 2 if activation.is_gated else output_width
    input = torch.randn(2, input_width, device="cuda", dtype=torch.bfloat16)
    output = torch.empty(2, output_width, device="cuda", dtype=torch.bfloat16)
    activation_config = ApplyMoEActivationConfig()
    if activation == MoEActivation.SITU:
        activation_config = ApplyMoEActivationConfig(activation_situ_beta=1.0)
    elif activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        activation_config = ApplyMoEActivationConfig(clamp_limit=7.0)

    apply_moe_activation(activation, output, input, activation_config=activation_config)

    assert torch.isfinite(output).all()


@pytest.mark.parametrize("activation", list(MoEActivation))
def test_triton_activation_metadata_tracks_shared_apply(activation: MoEActivation):
    assert TritonExperts._supports_activation(
        activation
    ) == apply_moe_activation_supported(activation)


def make_test_tensors(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    topk: int,
    dtype: torch.dtype = torch.bfloat16,
    device: str = DEVICE,
):
    """Create test tensors for MoE with non-gated activation.

    For non-gated activations (*_no_mul):
    - w1: (E, N, K) - projects from K to N
    - w2: (E, K, N) - projects from N back to K (note: N, not N//2)
    """
    hidden_states = torch.randn(m, k, dtype=dtype, device=device)

    # For non-gated: w1 projects K -> N, w2 projects N -> K
    w1 = torch.randn(num_experts, n, k, dtype=dtype, device=device) * 0.1
    w2 = torch.randn(num_experts, k, n, dtype=dtype, device=device) * 0.1

    topk_weights = torch.ones(m, topk, dtype=torch.float32, device=device) / topk
    topk_ids = torch.randint(0, num_experts, (m, topk), device=device)

    return hidden_states, w1, w2, topk_weights, topk_ids


@pytest.mark.parametrize("m", M_SIZES)
@pytest.mark.parametrize("n", N_SIZES)
@pytest.mark.parametrize("k", K_SIZES)
@pytest.mark.parametrize("topk", TOPK_VALUES)
@pytest.mark.parametrize("activation", NO_MUL_ACTIVATIONS)
@torch.inference_mode()
def test_triton_experts_no_mul_activation(
    m: int,
    n: int,
    k: int,
    topk: int,
    activation: MoEActivation,
):
    hidden_states, w1, w2, topk_weights, topk_ids = make_test_tensors(
        m, n, k, NUM_EXPERTS, topk
    )

    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    ws1_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M=m,
        N=n,
        K=k,
        topk=topk,
        global_num_experts=NUM_EXPERTS,
        local_num_experts=NUM_EXPERTS,
        expert_tokens_meta=None,
        activation=activation,
    )

    # Verify workspace shapes are correct for no_mul activation
    # workspace1 should handle activation_out_dim = N (not N//2)
    assert ws1_shape == (m, topk, max(n, k)), (
        f"workspace1 shape mismatch: expected {(m, topk, max(n, k))}, got {ws1_shape}"
    )
    # workspace2 should handle max(N, K) for intermediate_cache1/cache3
    assert ws2_shape == (m, topk, max(n, k)), (
        f"workspace2 shape mismatch: expected {(m, topk, max(n, k))}, got {ws2_shape}"
    )
    assert out_shape == (m, k), (
        f"output shape mismatch: expected {(m, k)}, got {out_shape}"
    )

    workspace1 = torch.empty(
        ws1_shape[0] * ws1_shape[1] * ws1_shape[2],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    workspace2 = torch.empty(
        ws2_shape[0] * ws2_shape[1] * ws2_shape[2],
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    output = torch.zeros(m, k, dtype=hidden_states.dtype, device=hidden_states.device)

    experts.apply(
        output=output,
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=activation,
        global_num_experts=NUM_EXPERTS,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=workspace1,
        workspace2=workspace2,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )

    assert output.shape == (m, k), f"Expected shape {(m, k)}, got {output.shape}"
    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"
    assert output.abs().sum() > 0, "Output is all zeros"


@torch.inference_mode()
def test_workspace_shapes_no_mul_vs_gated():
    """Test that workspace shapes differ correctly between gated and non-gated."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    M, N, K, topk = 64, 256, 128, 2

    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    ws1_no_mul, _, out_no_mul = experts.workspace_shapes(
        M, N, K, topk, 8, 8, None, MoEActivation.SILU_NO_MUL
    )

    ws1_gated, _, out_gated = experts.workspace_shapes(
        M, N, K, topk, 8, 8, None, MoEActivation.SILU
    )

    # For no_mul: activation_out_dim = N
    # For gated: activation_out_dim = N // 2
    # workspace1 should use max(activation_out_dim, K)
    activation_out_dim_no_mul = N
    activation_out_dim_gated = N // 2

    assert ws1_no_mul[2] == max(activation_out_dim_no_mul, K), (
        f"no_mul workspace1 last dim should be max({activation_out_dim_no_mul}, {K})"
    )
    assert ws1_gated[2] == max(activation_out_dim_gated, K), (
        f"gated workspace1 last dim should be max({activation_out_dim_gated}, {K})"
    )

    # Output shapes should be the same
    assert out_no_mul == out_gated == (M, K)


@torch.inference_mode()
def test_adjust_n_for_activation():
    """Test the adjust_N_for_activation method."""
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    N = 256

    # Gated activations should return N // 2
    assert experts.adjust_N_for_activation(N, MoEActivation.SILU) == N // 2
    assert experts.adjust_N_for_activation(N, MoEActivation.GELU) == N // 2

    # Non-gated activations should return N
    assert experts.adjust_N_for_activation(N, MoEActivation.SILU_NO_MUL) == N
    assert experts.adjust_N_for_activation(N, MoEActivation.GELU_NO_MUL) == N
    assert experts.adjust_N_for_activation(N, MoEActivation.RELU2_NO_MUL) == N


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_sparse_down is CUDA")
@pytest.mark.parametrize(
    "m", [1, 8, 32, 64, 72]
)  # 1,8: direct; 32,64: TC (8,16 r/E); 72: Triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_relu2_sparse_down_matches_triton(m: int, dtype: torch.dtype):
    """With w2 stored channel-major, TritonExperts reads only the w2 columns of
    nonzero ReLU^2 channels for up to 16 routes per expert (direct streaming <=3,
    Pull-after-Push Tensor Core <=16). Integer weights keep every sum exact, so
    the result must equal the dense Triton kernel's."""
    n, k, topk, e = 256, 1152, 2, NUM_EXPERTS
    g = torch.Generator(device=DEVICE).manual_seed(0)
    hidden = torch.randint(-1, 2, (m, k), generator=g, device=DEVICE).to(dtype)
    w1 = torch.randint(-1, 2, (e, n, k), generator=g, device=DEVICE).to(dtype)
    w2 = torch.randint(-1, 2, (e, k, n), generator=g, device=DEVICE).to(dtype)
    topk_ids = torch.randint(0, e, (m, topk), generator=g, device=DEVICE).int()
    topk_weights = torch.full((m, topk), 0.5, device=DEVICE)
    experts = TritonExperts(
        moe_config=make_dummy_moe_config(),
        quant_config=FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    def run(w2_layout: torch.Tensor) -> torch.Tensor:
        ws1, ws2, _ = experts.workspace_shapes(
            m, n, k, topk, e, e, None, MoEActivation.RELU2_NO_MUL
        )
        out = torch.zeros(m, k, dtype=dtype, device=DEVICE)
        experts.apply(
            output=out,
            hidden_states=hidden,
            w1=w1,
            w2=w2_layout,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.RELU2_NO_MUL,
            global_num_experts=e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(ws1, dtype=dtype, device=DEVICE).flatten(),
            workspace2=torch.empty(ws2, dtype=dtype, device=DEVICE).flatten(),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return out

    _, channel_major = convert_to_unquantized_kernel_format(
        UnquantizedMoeBackend.TRITON,
        make_dummy_moe_config(activation=MoEActivation.RELU2_NO_MUL),
        w1,
        w2,
    )
    assert channel_major.stride(1) == 1
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        sparse = run(channel_major)
        torch.accelerator.synchronize()
    ev_names = [ev.name for ev in prof.events()]
    ran_sparse = any("moe_sparse_down" in name for name in ev_names)
    assert ran_sparse == (m * topk <= 16 * e)
    if 3 * e < m * topk <= 16 * e:
        assert any("tc_spmm" in name for name in ev_names)
    torch.testing.assert_close(sparse, run(w2), rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_sparse_down is CUDA")
@pytest.mark.parametrize("use_tc", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_moe_sparse_down_edge_cases(use_tc: bool, dtype: torch.dtype):
    """Verify OOB expert IDs (-1, E, E+50), all-zero / -0.0 inputs, k=0-only
    padding sentinel, topk_weights=None, R=0, and S=0 rejection (no SIGFPE)."""
    from vllm import _custom_ops as ops

    e, inter, h = 4, 128, 256
    r = 24 if use_tc else 8  # 24 > 3*4 triggers TC; 8 <= 3*4 triggers direct
    w2t = torch.randint(-2, 3, (e, inter, h), device=DEVICE).to(dtype)

    # 1. Mixed valid + negative + >=E expert IDs; sentinel garbage in out.
    x = torch.zeros((r, inter), dtype=dtype, device=DEVICE)
    x[:, 0] = 2.0  # tests k=0 padding sentinel in TC gather_A
    x[1::2, -1] = -3.0
    ids = torch.tensor(
        [(-1 if i % 4 == 0 else (e + i if i % 4 == 1 else i % e)) for i in range(r)],
        dtype=torch.int32,
        device=DEVICE,
    )
    out = torch.full((r, h), 99.0, dtype=dtype, device=DEVICE)
    ops.moe_sparse_down(out, x, w2t, ids, None)
    ref = torch.zeros((r, h), dtype=torch.float32, device=DEVICE)
    for i in range(r):
        ei = int(ids[i].item())
        if 0 <= ei < e:
            ref[i] = x[i].float() @ w2t[ei].float()
    torch.testing.assert_close(out, ref.to(dtype), rtol=0, atol=0)

    # 2. All-zero and -0.0 activations produce exact zeros.
    out_z = torch.full((r, h), 7.0, dtype=dtype, device=DEVICE)
    ops.moe_sparse_down(out_z, torch.full_like(x, -0.0), w2t, ids, None)
    torch.testing.assert_close(out_z, torch.zeros_like(out_z), rtol=0, atol=0)

    # 3. R = 0 no-op and S = 0 raises RuntimeError instead of SIGFPE.
    ops.moe_sparse_down(
        torch.empty((0, h), dtype=dtype, device=DEVICE),
        torch.empty((0, inter), dtype=dtype, device=DEVICE),
        w2t,
        torch.empty((0,), dtype=torch.int32, device=DEVICE),
        None,
    )
    with pytest.raises(RuntimeError):
        torch.ops._moe_C.moe_sparse_down(
            out,
            x,
            w2t,
            None,
            None,
            ids,
            None,
            torch.empty((0, r, h), dtype=torch.float32, device=DEVICE),
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_sparse_down is CUDA")
@pytest.mark.parametrize("m", [2, 8, 16, 24, 32, 64, 72])
@pytest.mark.parametrize("fmt", ["fp8_tensor", "fp8_channel", "nvfp4"])
@torch.inference_mode()
def test_relu2_sparse_down_matches_marlin(fmt: str, m: int):
    """With `moe_sparse_down_copy`, MarlinExperts uses ops.moe_sparse_down up to
    16 (FP8, with TC above 3 r/E) or 3 (NVFP4) routes/expert on SM80+, falling
    back to Marlin above the ceiling."""
    n, k, topk, e = 240 if fmt == "nvfp4" else 256, 1152, 2, NUM_EXPERTS
    g = torch.Generator(device=DEVICE).manual_seed(0)

    def randint(low: int, high: int, *shape: int) -> torch.Tensor:
        return torch.randint(low, high, shape, generator=g, device=DEVICE)

    layer = torch.nn.Module()
    layer.moe_config = make_dummy_moe_config(activation=MoEActivation.RELU2_NO_MUL)
    layer.expert_map = None
    layer.num_experts, layer.hidden_size = e, k
    layer.intermediate_size_per_partition = n
    layer.orig_dtype = layer.params_dtype = torch.bfloat16
    global_scale1 = global_scale2 = None
    kernel_config = KernelConfig(moe_sparse_down_copy=True)
    with set_current_vllm_config(VllmConfig(kernel_config=kernel_config)):
        if fmt == "nvfp4":
            quant_type = scalar_types.float4_e2m1f
            scale1 = (2.0 ** randint(-1, 2, e, n, k // 16)).to(torch.float8_e4m3fn)
            scale2 = (2.0 ** randint(-1, 2, e, k, n // 16)).to(torch.float8_e4m3fn)
            global_scale = torch.full((e,), 0.25, device=DEVICE)
            w1, scale1, global_scale1, _, w2, scale2, global_scale2, _ = (
                convert_to_nvfp4_moe_kernel_format(
                    nvfp4_backend=NvFp4MoeBackend.MARLIN,
                    layer=layer,
                    w13=randint(0, 256, e, n, k // 2).to(torch.uint8),
                    w13_scale=scale1,
                    w13_scale_2=global_scale,
                    a13_scale=None,
                    w2=randint(0, 256, e, k, n // 2).to(torch.uint8),
                    w2_scale=scale2,
                    w2_scale_2=global_scale,
                    a2_scale=None,
                    is_act_and_mul=False,
                )
            )
        else:
            quant_type = scalar_types.float8_e4m3fn
            per_expert = (1, 1) if fmt == "fp8_tensor" else (k, 1)
            layer.w2_weight_scale = torch.nn.Parameter(
                2.0 ** randint(-1, 2, e, *per_expert), requires_grad=False
            )
            w1, w2, scale1, scale2 = MarlinExperts.prepare_fp8_weights(
                layer,
                randint(-1, 2, e, n, k).to(torch.float8_e4m3fn),
                (randint(-7, 8, e, k, n) / 4).to(torch.float8_e4m3fn),
                torch.ones(e, device=DEVICE),
                layer.w2_weight_scale,
                None,
                None,
            )
            replace_parameter(layer, "w2_weight_scale", scale2)
            scale2 = layer.w2_weight_scale

    hidden = (randint(-1, 2, m, k) * (randint(0, 8, m, k) == 0)).bfloat16()
    topk_ids = randint(0, e, m, topk).int()
    topk_ids[-1] = -1
    topk_weights = torch.full((m, topk), 0.5, device=DEVICE)

    def run(w2_sparse_down):
        return fused_marlin_moe(
            hidden,
            w1,
            w2,
            None,
            None,
            scale1,
            scale2,
            topk_weights,
            topk_ids,
            quant_type_id=quant_type.id,
            activation=MoEActivation.RELU2_NO_MUL,
            global_scale1=global_scale1,
            global_scale2=global_scale2,
            w2_sparse_down=w2_sparse_down,
        )[:-1]

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        sparse = run(sparse_down_copy(layer))
        torch.accelerator.synchronize()
    ev_names = [ev.name for ev in prof.events()]
    max_rpe = 3 if fmt == "nvfp4" else 16
    tc_rpe = 5 if fmt == "nvfp4" else 3
    ran_sparse = any("moe_sparse_down" in name for name in ev_names)
    assert ran_sparse == (m * topk <= max_rpe * e)
    if tc_rpe * e < m * topk <= max_rpe * e:
        assert any("tc_spmm" in name for name in ev_names)
    torch.testing.assert_close(sparse, run(None), rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_sparse_down is CUDA")
@pytest.mark.parametrize("use_tc", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_moe_sparse_down_quant_edge_cases(use_tc: bool, dtype: torch.dtype):
    """Verify subnormal E4M3 weights (FTZ-proof), tiny BF16 activations (<2^-60),
    OOB expert IDs in FP8/NVFP4, and sparse_down.py safety guards."""
    from vllm import _custom_ops as ops

    e, inter, h = 4, 128, 256
    r = 24 if use_tc else 8

    # 1. All E4M3 subnormals (0x01..0x07, 0x81..0x87) + normal weights.
    sub_bytes = torch.tensor(
        [1, 2, 3, 4, 5, 6, 7, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x38, 0x40],
        dtype=torch.uint8,
        device=DEVICE,
    )
    w2_u8 = sub_bytes.repeat((e * inter * h) // 16).view(e, inter, h)
    w2_fp8 = w2_u8.view(torch.float8_e4m3fn)
    oscale = torch.ones((e, h), dtype=torch.float32, device=DEVICE)
    x = torch.zeros((r, inter), dtype=dtype, device=DEVICE)
    x[:, :16] = 1.0
    ids = torch.tensor(
        [(-1 if i % 4 == 0 else (e + i if i % 4 == 1 else i % e)) for i in range(r)],
        dtype=torch.int32,
        device=DEVICE,
    )
    out = torch.full((r, h), 99.0, dtype=dtype, device=DEVICE)
    ops.moe_sparse_down(out, x, w2_fp8, ids, None, None, oscale)
    ref = torch.zeros((r, h), dtype=torch.float32, device=DEVICE)
    for i in range(r):
        ei = int(ids[i].item())
        if 0 <= ei < e:
            ref[i] = x[i].float() @ w2_fp8[ei].float()
    torch.testing.assert_close(out, ref.to(dtype), rtol=1e-2, atol=1e-4)

    # 2. Tiny BF16 activations (1e-25 < 2^-60) must not underflow to zero.
    if dtype == torch.bfloat16:
        x_tiny = torch.zeros((r, inter), dtype=dtype, device=DEVICE)
        x_tiny[:, 0] = 1e-25
        out_tiny = torch.empty((r, h), dtype=dtype, device=DEVICE)
        ops.moe_sparse_down(out_tiny, x_tiny, w2_fp8, ids, None, None, oscale)
        ref_tiny = torch.zeros((r, h), dtype=torch.float32, device=DEVICE)
        for i in range(r):
            ei = int(ids[i].item())
            if 0 <= ei < e:
                ref_tiny[i] = x_tiny[i].float() @ w2_fp8[ei].float()
        torch.testing.assert_close(out_tiny, ref_tiny.to(dtype), rtol=1e-2, atol=0)

    # 3. sparse_down.py guards: EPLB, padded_i > 32768, 3D block scales.
    layer = torch.nn.Module()
    layer.moe_config = make_dummy_moe_config(activation=MoEActivation.RELU2_NO_MUL)
    layer.expert_map = None
    with set_current_vllm_config(
        VllmConfig(kernel_config=KernelConfig(moe_sparse_down_copy=True))
    ):
        layer.moe_config.moe_parallel_config.enable_eplb = True
        assert not wants_sparse_down_copy(layer)
        layer.moe_config.moe_parallel_config.enable_eplb = False
        assert wants_sparse_down_copy(layer)
        # 3D block scale with coincidental numel == E * H must be rejected.
        w_small = torch.zeros((2, 16, 16), dtype=torch.float8_e4m3fn, device=DEVICE)
        bad_block_scale = torch.ones((2, 8, 2), dtype=torch.float32, device=DEVICE)
        keep_fp8_copy(layer, w_small, bad_block_scale, 16)
        assert sparse_down_copy(layer) is None
        # padded_i > 32768 must be rejected.
        keep_fp8_copy(
            layer, w_small, torch.ones((2,), dtype=torch.float32, device=DEVICE), 32784
        )
        assert sparse_down_copy(layer) is None


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_offload_down is CUDA")
@pytest.mark.parametrize("cache_fraction", [0.0, 0.05])
@torch.inference_mode()
def test_host_rows_bf16_matches_gpu(cache_fraction: float):
    """Zero-copy HostRows (BF16) pulls cache misses once over PCIe and matches
    GPU-resident weights across small, TC, and large prefill batches, including
    miss_buf overflow fallback and weight-reload cache reset."""
    n, k, topk, e = 256, 1152, 2, NUM_EXPERTS
    g = torch.Generator(device=DEVICE).manual_seed(0)
    moe_config = make_dummy_moe_config(activation=MoEActivation.RELU2_NO_MUL)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=g, device=DEVICE).bfloat16()

    w1 = randn(e, n, k)
    _, w2 = convert_to_unquantized_kernel_format(
        UnquantizedMoeBackend.TRITON, moe_config, w1, randn(e, k, n)
    )
    host = w2.transpose(1, 2).cpu().pin_memory()
    w2_host = current_platform.get_accelerator_view_from_cpu_tensor(host)
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.expert_map = None
    layer.w2_weight = torch.nn.Parameter(w2_host.transpose(1, 2), requires_grad=False)
    layer.w2_weight._vllm_is_uva_offloaded = True
    offload_config = OffloadConfig(
        uva=UVAOffloadConfig(cpu_offload_row_cache=cache_fraction)
    )
    offloaded = TritonExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    with set_current_vllm_config(VllmConfig(offload_config=offload_config)):
        offloaded.process_weights_after_loading(layer)
    assert offloaded.host_rows is not None

    # EP / EPLB guard: must not allocate HostRows when expert_map or enable_eplb is set.
    layer_ep = torch.nn.Module()
    layer_ep.moe_config = moe_config
    layer_ep.expert_map = torch.arange(e, device=DEVICE, dtype=torch.int32)
    layer_ep.w2_weight = layer.w2_weight
    ep_experts = TritonExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    with set_current_vllm_config(VllmConfig(offload_config=offload_config)):
        ep_experts.process_weights_after_loading(layer_ep)
    assert ep_experts.host_rows is None

    def run(experts: TritonExperts, w2_arg: torch.Tensor, x, ids) -> torch.Tensor:
        m = len(x)
        ws1, ws2, _ = experts.workspace_shapes(
            m, n, k, topk, e, e, None, MoEActivation.RELU2_NO_MUL
        )
        out = torch.zeros(m, k, dtype=torch.bfloat16, device=DEVICE)
        experts.apply(
            output=out,
            hidden_states=x,
            w1=w1,
            w2=w2_arg,
            topk_weights=torch.full((m, topk), 0.5, device=DEVICE),
            topk_ids=ids,
            activation=MoEActivation.RELU2_NO_MUL,
            global_num_experts=e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(ws1, dtype=out.dtype, device=DEVICE).flatten(),
            workspace2=torch.empty(ws2, dtype=out.dtype, device=DEVICE).flatten(),
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return out

    on_gpu = TritonExperts(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
    for m in [1, 8, 32, 64, 160] * 3:
        x = randn(m, k)
        ids = torch.randint(0, e, (m, topk), generator=g, device=DEVICE).int()
        if m > 1:
            ids[-1] = -1
        out = run(offloaded, layer.w2_weight, x, ids)
        ref = run(on_gpu, w2, x, ids)
        torch.testing.assert_close(
            out[: max(m - 1, 1)], ref[: max(m - 1, 1)], atol=2e-2, rtol=2e-2
        )

    # Weight reload invalidates cache so updated host weights take effect immediately.
    host.mul_(-1.0)
    w2.mul_(-1.0)
    offloaded.host_rows.reset()
    x_new = randn(16, k)
    ids_new = torch.randint(0, e, (16, topk), generator=g, device=DEVICE).int()
    torch.testing.assert_close(
        run(offloaded, layer.w2_weight, x_new, ids_new),
        run(on_gpu, w2, x_new, ids_new),
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="moe_offload_down is CUDA")
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "nvfp4"])
@pytest.mark.parametrize("miss_cap", [16, 4096])  # 16 forces kHostFallback overflow
@torch.inference_mode()
def test_moe_offload_down_quant_and_overflow(fmt: str, miss_cap: int):
    """Verify zero-copy moe_offload_down across BF16/FP8/NVFP4, direct & TC16,
    OOB expert IDs (-1 and >=E), and miss_buf overflow UVA fallback."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.host_rows import HostRows

    e, inter, h = 4, 128, 256
    torch.manual_seed(77)
    oscale = torch.ones((e, h), dtype=torch.float32, device=DEVICE)
    gscale = None
    if fmt == "bf16":
        w2t_gpu = torch.randint(-2, 3, (e, inter, h), device=DEVICE).bfloat16()
        oscale = None
    elif fmt == "fp8":
        w2t_gpu = (torch.randint(-7, 8, (e, inter, h), device=DEVICE) / 4.0).to(
            torch.float8_e4m3fn
        )
    else:
        w2t_gpu = torch.randint(
            0, 256, (e, inter, h // 2), device=DEVICE, dtype=torch.uint8
        )
        gscale = (2.0 ** torch.randint(-1, 2, (e, inter // 16, h), device=DEVICE)).to(
            torch.float8_e4m3fn
        )

    host_cpu = w2t_gpu.cpu().pin_memory()
    host_uva = current_platform.get_accelerator_view_from_cpu_tensor(host_cpu)
    hr = HostRows(host_uva, cache_fraction=0.1, miss_cap=miss_cap)

    for r in (8, 32, 8, 32):  # 8 -> direct, 32 -> TC16; repeat to test cache hits
        x = torch.relu(
            torch.randn((r, inter), device=DEVICE, dtype=torch.bfloat16) - 0.8
        )
        ids = torch.tensor(
            [-1 if i % 5 == 0 else (e + i if i % 5 == 1 else i % e) for i in range(r)],
            dtype=torch.int32,
            device=DEVICE,
        )
        tw = torch.full((r,), 0.5, dtype=torch.float32, device=DEVICE)
        out_off = torch.full((r, h), 99.0, dtype=torch.bfloat16, device=DEVICE)
        out_gpu = torch.full((r, h), -99.0, dtype=torch.bfloat16, device=DEVICE)
        hr.apply_down(out_off, x, host_uva, ids, tw, gscale, oscale)
        ops.moe_sparse_down(out_gpu, x, w2t_gpu, ids, tw, gscale, oscale)
        torch.testing.assert_close(out_off, out_gpu, atol=2e-2, rtol=2e-2)
