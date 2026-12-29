# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.gemma3n import Gemma3nMLP
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA sparse MLP kernels only"
)

STD_MULT_95 = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(0.95)).item()


def _reference_gated_sparse_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    std_mult: float,
) -> torch.Tensor:
    gate = F.linear(x, w_gate)
    up = F.linear(x, w_up)
    gate_f = gate.float()
    mean = gate_f.mean(dim=-1, keepdim=True)
    var = ((gate_f - mean) ** 2).mean(dim=-1, keepdim=True)
    mean_r = mean.to(x.dtype).float()
    std_r = torch.sqrt(var).to(x.dtype).float()
    scaled_std = (std_r * std_mult).to(x.dtype).float()
    cutoff = (mean_r + scaled_std).to(x.dtype).float()
    sparse_gate = (gate_f - cutoff).to(x.dtype).float().clamp(min=0.0)
    act = F.gelu(sparse_gate, approximate="tanh").to(x.dtype)
    return F.linear(act * up, w_down)


@pytest.mark.parametrize("t", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("h,i", [(2048, 8192), (3072, 4096), (512, 1024)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_sparse_mlp_matches_reference(t: int, h: int, i: int, dtype: torch.dtype):
    torch.manual_seed(42 + t + h)
    x = torch.randn((t, h), device="cuda", dtype=dtype) * 0.25
    w_gate = torch.randn((i, h), device="cuda", dtype=dtype) * 0.05
    w_up = torch.randn((i, h), device="cuda", dtype=dtype) * 0.05
    w_down = torch.randn((h, i), device="cuda", dtype=dtype) * 0.05
    w_down_t = w_down.t().contiguous()

    ref = _reference_gated_sparse_mlp(x, w_gate, w_up, w_down, STD_MULT_95)
    gate = F.linear(x, w_gate)
    out = ops.gated_sparse_mlp(x, gate, w_up, w_down_t, STD_MULT_95)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("t", [0, 1, 4, 8])
def test_gated_sparse_mlp_edge_cases(t: int):
    h, i = 2048, 4096
    x = torch.randn((t, h), device="cuda", dtype=torch.bfloat16)
    w_up = torch.randn((i, h), device="cuda", dtype=torch.bfloat16) * 0.05
    w_down_t = torch.randn((i, h), device="cuda", dtype=torch.bfloat16) * 0.05

    # Constant gate -> std == 0 -> zero active channels -> exact zero output.
    gate_const = torch.full((t, i), 1.5, device="cuda", dtype=torch.bfloat16)
    out = ops.gated_sparse_mlp(x, gate_const, w_up, w_down_t, STD_MULT_95)
    assert out.shape == (t, h)
    assert torch.equal(out, torch.zeros_like(out))

    # Very negative std_mult -> 100% active channels.
    if t > 0:
        torch.manual_seed(99 + t)
        x_small = torch.randn((t, h), device="cuda", dtype=torch.bfloat16) * 0.05
        w_gate = torch.randn((i, h), device="cuda", dtype=torch.bfloat16) * 0.05
        gate = F.linear(x_small, w_gate)
        out_full = ops.gated_sparse_mlp(x_small, gate, w_up, w_down_t, -10.0)
        ref_full = _reference_gated_sparse_mlp(
            x_small, w_gate, w_up, w_down_t.t(), -10.0
        )
        torch.testing.assert_close(out_full, ref_full, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("t", [0, 1, 2, 4, 8, 16])
@pytest.mark.parametrize("apply_relu2", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_dense_sparse_down_matches_reference(
    t: int, apply_relu2: bool, dtype: torch.dtype
):
    torch.manual_seed(123 + t)
    h, i = 2688, 3712
    x_raw = torch.randn((t, i), device="cuda", dtype=dtype)
    if apply_relu2:
        x_in = x_raw - 1.28
        ref_act = torch.relu(x_in).square().to(dtype)
    else:
        mask = torch.rand((t, i), device="cuda") < 0.08
        x_in = torch.where(mask, x_raw, torch.zeros_like(x_raw))
        if t > 0:
            x_in[0, :16] = -0.0
        ref_act = x_in

    w_down_t = torch.randn((i, h), device="cuda", dtype=dtype) * 0.05
    ref = F.linear(ref_act, w_down_t.t())
    out = ops.dense_sparse_down(x_in, w_down_t, apply_relu2=apply_relu2)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("t", [1, 2, 4, 8])
def test_gemma3n_mlp_sparse_and_reload(t: int):
    torch.manual_seed(7)
    h, i = 2048, 8192
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            local_rank=0,
        )
        initialize_model_parallel(tensor_model_parallel_size=1)
        try:
            with torch.device("cuda"):
                prev_dtype = torch.get_default_dtype()
                torch.set_default_dtype(torch.bfloat16)
                try:
                    mlp = Gemma3nMLP(
                        hidden_size=h,
                        intermediate_size=i,
                        hidden_activation="gelu_pytorch_tanh",
                        activation_sparsity=0.95,
                    )
                finally:
                    torch.set_default_dtype(prev_dtype)

                assert mlp._use_sparse_mlp
                assert mlp.down_proj.weight.t().is_contiguous()

                def _check_with_weights(seed: int):
                    torch.manual_seed(seed)
                    w_gate = (
                        torch.randn((i, h), device="cuda", dtype=torch.bfloat16) * 0.05
                    )
                    w_up = (
                        torch.randn((i, h), device="cuda", dtype=torch.bfloat16) * 0.05
                    )
                    w_down = (
                        torch.randn((h, i), device="cuda", dtype=torch.bfloat16) * 0.05
                    )
                    mlp.gate_up_proj.weight_loader(mlp.gate_up_proj.weight, w_gate, 0)
                    mlp.gate_up_proj.weight_loader(mlp.gate_up_proj.weight, w_up, 1)
                    mlp.down_proj.weight_loader(mlp.down_proj.weight, w_down)
                    assert mlp.down_proj.weight.t().is_contiguous()

                    x = torch.randn((t, h), device="cuda", dtype=torch.bfloat16) * 0.25
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CUDA]
                    ) as prof:
                        out = mlp(x)
                        torch.accelerator.synchronize()
                    ran_sparse = any("sparse_mlp" in ev.name for ev in prof.events())
                    assert ran_sparse == (t <= 2)

                    gate_up, _ = mlp.gate_up_proj(x)
                    ref = F.linear(mlp.act_fn(gate_up), w_down)
                    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

                _check_with_weights(100)
                _check_with_weights(200)
        finally:
            cleanup_dist_env_and_memory()
