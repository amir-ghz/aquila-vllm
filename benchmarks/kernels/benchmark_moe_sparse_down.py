# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Down-projection of ReLU^2 MoE experts: the Triton w2 GEMM vs ops.moe_sparse_down.

Both run as TritonExperts runs them, with w2 stored channel-major; the Triton
kernel's expert assignment is not timed. Activations are ReLU^2-like: each channel
is nonzero with a skewed probability averaging --density. Timed with CUDA graphs;
the cold L2 needs cupti-python (FlashInfer warns and times a warm L2 without it).
"""

import argparse

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

import vllm._custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    invoke_fused_moe_triton_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk
from vllm.triton_utils import tl


def bench_us(fn) -> float:
    times = bench_gpu_time_with_cupti(fn, cold_l2_cache=True, use_cuda_graph=True)
    return sorted(times)[len(times) // 2] * 1e3


def run(m: int, w2: torch.Tensor, p: torch.Tensor, topk: int) -> tuple[float, float]:
    num_experts, hidden, inter = w2.shape
    h = torch.randn(m, hidden, dtype=torch.bfloat16, device="cuda")
    gating = torch.randn(m, num_experts, device="cuda")
    weights, ids, _ = fused_topk(h, gating, topk, renormalize=True)
    fires = torch.rand(m * topk, inter, device="cuda") < p[ids.flatten().long()]
    x = (torch.randn(m * topk, inter, device="cuda").square() * fires).bfloat16()
    config = try_get_optimal_moe_config(
        (num_experts, inter, hidden), w2.shape, topk, None, m
    )
    sorted_ids, expert_ids, ntpp = _prepare_expert_assignment(
        ids, config, m, topk, num_experts, None
    )
    out_t = torch.empty(m, topk, hidden, dtype=torch.bfloat16, device="cuda")
    out_s = torch.empty(m * topk, hidden, dtype=torch.bfloat16, device="cuda")

    def triton_w2():
        invoke_fused_moe_triton_kernel(
            x, w2, out_t, None, None, weights, sorted_ids, expert_ids, ntpp,
            True, 1, config, compute_type=tl.bfloat16, use_fp8_w8a8=False,
            use_int8_w8a8=False, use_int8_w8a16=False, use_int4_w4a16=False,
            per_channel_quant=False,
        )  # fmt: skip

    def sparse_down():
        ops.moe_sparse_down(
            out_s, x, w2.transpose(1, 2), ids.view(-1), weights.view(-1)
        )

    triton_w2()
    sparse_down()
    torch.testing.assert_close(out_s, out_t.view(-1, hidden), rtol=2e-2, atol=2e-2)
    return bench_us(triton_w2), bench_us(sparse_down)


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    num_experts, inter = args.num_experts, args.intermediate_size
    w2 = torch.randn(
        num_experts, inter, args.hidden_size, dtype=torch.bfloat16, device="cuda"
    ).transpose(1, 2)
    # Per-channel firing probability: lognormal profile scaled to the mean density.
    profile = torch.randn(num_experts, inter, device="cuda").exp()
    p = (profile * args.density / profile.mean(1, keepdim=True)).clamp(max=1)
    print(f"{args}\ntokens  triton_us  sparse_us  speedup")
    for m in args.num_tokens:
        t, s = run(m, w2, p, args.topk)
        print(f"{m:6d}  {t:9.1f}  {s:9.1f}  {t / s:6.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=2688)
    parser.add_argument("--intermediate-size", type=int, default=1856)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--density", type=float, default=0.1)
    parser.add_argument(
        "--num-tokens",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 85, 128, 170, 224, 256],
    )
    main(parser.parse_args())
