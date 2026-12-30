# Aquila-vLLM

GPU SpMM kernels and vLLM integration bringing the graph-level tiling and dataflow ideas from our MICRO '25 paper, **Aquila** (*Rethinking Tiling and Dataflow for SpMM Acceleration: A Graph Transformation Framework*), to sparse LLM inference on NVIDIA GPUs.

This repository is a development fork of [vllm-project/vllm](https://github.com/vllm-project/vllm) (see [README_VLLM.md](README_VLLM.md) for upstream vLLM documentation). All kernel work is kept isolated from vLLM's core scheduler/engine/model-runner paths and split into clean single-commit branches so changes can be upstreamed to `vllm-project/vllm` one PR at a time.

---

## Background

In [Aquila (MICRO '25)](https://doi.org/10.1145/3725843.3756128), we studied why standard SpMM dataflows (inner-product, outer-product, Gustavson) leave bandwidth and compute unused on irregular sparsity. Casting SpMM as a bipartite graph traversal rather than fixed matrix loops yields three primitives that carry over well:

- **Vertex decomposition & Adaptive Depth Traversal (ADT):** adapt traversal depth to local connectivity instead of forcing one fixed tiling schedule across every batch size and sparsity level.
- **Pull-after-Push (PaP) dataflow:** group consumers that share dense operands so each live weight row is fetched once per tile without output-side synchronization bottlenecks.
- **Non-contiguous compaction:** compact active inner-dimension indices on the fly instead of streaming zero channels through dense tiles.

Aquila originally targeted a custom accelerator and Bidirectional Fiber Tree (BFT) format. This repository is the GPU kernel follow-up: adapting the pieces of that abstraction that actually pay off on NVIDIA GPUs (SM80+ Tensor Cores, HBM, and PCIe UVA offload) directly inside vLLM, with no format-conversion step, no CPU/GPU synchronization, and full CUDA graph support.

We also keep track of what did *not* pay off on GPUs. Weight-stationary outer-product tiling lost to output-stationary register accumulation due to L2 FP32 atomic contention, and on-GPU sparse NVFP4 loses its bandwidth advantage above ~3 routes/expert because 4-bit weights are small enough for Marlin's dense GEMM to catch up. Those measurements directly set the dispatch cutoffs in the code.

---

## Repository & Branch Layout

Modern ReLU² MoEs (`Nemotron-3-Nano-30B-A3B`, `Nemotron-3.5-Lightning-30B-A3B`) leave ~90% of activations entering each expert's down-projection (`w2`) at exact zero during decode, yet dense GEMMs still read 100% of `w2`. Every branch below touches **0 vLLM core files** (`v1/engine/core.py`, `v1/core/sched/*`, `v1/worker/gpu/*`):

| Branch | Scope | Extra VRAM | Notes |
|---|---|---|---|
| `aquila-dev` *(default)* | Combined development branch integrating all four kernel branches below plus this README | — | Active development branch |
| `main` | Untouched mirror of upstream `vllm-project/vllm:main` | — | Upstream tracking base |
| [`aquila-adt-bf16`](https://github.com/amir-ghz/aquila-vllm/tree/aquila-adt-bf16) | BF16/FP16 MoE sparse down-projection (`ops.moe_sparse_down`): direct streaming (`<= 3` routes/expert) + SM80+ Pull-after-Push Tensor Core SpMM (`mma.m16n8k16`, 3-stage `cp.async`, FP32 epilogue routing weights) up to `16` routes/expert. On by default. | **0 GiB** | Clean 1-commit branch (upstream PR #1 candidate) |
| [`aquila-adt-quant`](https://github.com/amir-ghz/aquila-vllm/tree/aquila-adt-quant) | Opt-in FP8 & NVFP4 sparse down-projection (`KernelConfig.moe_sparse_down_copy`), with FTZ-proof subnormal-exact `E4M3 -> FP16x2` and register `E2M1` dequantization plus SM80+ Tensor Core SpMM for FP8. | +13.8 GiB (FP8) / +7.8 GiB (NVFP4) | Stacked on `aquila-adt-bf16` |
| [`aquila-offload-v2`](https://github.com/amir-ghz/aquila-vllm/tree/aquila-offload-v2) | Zero-copy sparse CPU offload (`ops.moe_offload_down`, `--cpu-offload-row-cache`) for BF16/FP16, FP8, and NVFP4. Marks live rows, pulls only cache misses once per batch over PCIe into an on-GPU CLOCK cache or a shared 128 MiB miss buffer (no full-tensor staging copy). | Configurable cache fraction (default `0.2`) | Stacked on `aquila-adt-quant` |
| [`aquila-sparse-mlp`](https://github.com/amir-ghz/aquila-vllm/tree/aquila-sparse-mlp) | Graph-split sparse MLP (`ops.gated_sparse_mlp` wired into `Gemma3nMLP` via `torch.ops.vllm.gemma3n_sparse_mlp`, plus `ops.dense_sparse_down` for ReLU/ReLU² dense MLPs and shared experts). | **0 GiB** | Independent off `main` |

---

## Measured Results (NVIDIA A100 80GB PCIe)

All measurements compare compiled vLLM binaries (`torch.compile` + full CUDA graphs, Python 3.14.11, PyTorch 2.14.0+cu130) against unmodified upstream vLLM (`9d96fcd576`).

### 1. Live Serving: BF16 MoE (`aquila-adt-bf16`, 0 extra VRAM)

Live `vllm serve` (Rust frontend on both arms, `--max-model-len 4096 --gpu-memory-utilization 0.9`) + `vllm bench serve`, balanced A/B and B/A across two A100 GPUs per model (`2+2` servers, median reported; server-to-server spread `< 0.5%`):

**Nemotron-3-Nano-30B-A3B-BF16**

| Dataset | Conc | `main` TPOT (ms) | Ours TPOT (ms) | TPOT | `main` TTFT | Ours TTFT | `main` tok/s | Ours tok/s | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random (1024→256) | 1 | 5.47 | 4.76 | **1.15x** | 79 | 79 | 173 | 197 | **1.14x** |
| random (1024→256) | 4 | 11.48 | 8.70 | **1.32x** | 178 | 180 | 330 | 428 | **1.30x** |
| random (1024→256) | 16 | 21.66 | 15.89 | **1.36x** | 328 | 323 | 703 | 938 | **1.33x** |
| random (1024→256) | 64 | 44.73 | 36.08 | **1.24x** | 466 | 459 | 1,371 | 1,690 | **1.23x** |
| random (1024→256) | 128 | 67.31 | 59.37 | **1.13x** | 513 | 507 | 1,824 | 2,073 | **1.14x** |
| random (1024→256) | 200 | 80.90 | 73.49 | **1.10x** | 2,816 | 2,790 | 1,962 | 2,165 | **1.10x** |
| sharegpt | 1 | 5.46 | 4.78 | **1.14x** | 47 | 38 | 178 | 203 | **1.14x** |
| sharegpt | 4 | 11.22 | 8.61 | **1.30x** | 64 | 52 | 335 | 432 | **1.29x** |
| sharegpt | 16 | 22.86 | 16.31 | **1.40x** | 88 | 67 | 639 | 880 | **1.38x** |
| sharegpt | 64 | 41.75 | 32.14 | **1.30x** | 136 | 112 | 1,354 | 1,772 | **1.31x** |
| sharegpt | 128 | 55.47 | 47.24 | **1.17x** | 182 | 161 | 1,983 | 2,414 | **1.22x** |
| sharegpt | 200 | 63.00 | 55.60 | **1.13x** | 2,571 | 2,427 | 2,258 | 2,646 | **1.17x** |

**Nemotron-3.5-Lightning-30B-A3B-BF16**

| Dataset | Conc | `main` TPOT (ms) | Ours TPOT (ms) | TPOT | `main` TTFT | Ours TTFT | `main` tok/s | Ours tok/s | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random (1024→256) | 1 | 5.54 | 4.82 | **1.15x** | 80 | 79 | 171 | 195 | **1.14x** |
| random (1024→256) | 4 | 11.53 | 8.73 | **1.32x** | 179 | 174 | 329 | 428 | **1.30x** |
| random (1024→256) | 16 | 21.85 | 15.99 | **1.37x** | 329 | 324 | 694 | 930 | **1.34x** |
| random (1024→256) | 64 | 45.68 | 36.49 | **1.25x** | 469 | 463 | 1,343 | 1,670 | **1.24x** |
| random (1024→256) | 128 | 68.55 | 59.75 | **1.15x** | 517 | 512 | 1,788 | 2,060 | **1.15x** |
| random (1024→256) | 200 | 82.03 | 73.98 | **1.11x** | 2,844 | 2,822 | 1,930 | 2,150 | **1.11x** |
| sharegpt | 1 | 5.54 | 4.86 | **1.14x** | 48 | 40 | 175 | 200 | **1.14x** |
| sharegpt | 4 | 11.33 | 8.66 | **1.31x** | 65 | 52 | 332 | 429 | **1.29x** |
| sharegpt | 16 | 23.94 | 16.83 | **1.42x** | 91 | 67 | 614 | 856 | **1.39x** |
| sharegpt | 64 | 43.23 | 33.00 | **1.31x** | 141 | 114 | 1,306 | 1,727 | **1.32x** |
| sharegpt | 128 | 56.40 | 47.72 | **1.18x** | 185 | 162 | 1,940 | 2,372 | **1.22x** |
| sharegpt | 200 | 63.85 | 56.09 | **1.14x** | 2,625 | 2,440 | 2,216 | 2,610 | **1.18x** |

Offline decode step latency (ms/step, median of 3 runs, `B=1..224`):
- **Nano-30B BF16:** `5.38 -> 4.68` (**1.15x**, B=1), `11.01 -> 8.99` (**1.23x**, B=16), `28.53 -> 21.00` (**1.36x**, B=64), `42.98 -> 33.31` (**1.29x**, B=128), `56.84 -> 47.35` (**1.20x**, B=224).
- **Lightning-30B BF16:** `5.37 -> 4.69` (**1.15x**, B=1), `10.41 -> 8.47` (**1.23x**, B=16), `26.82 -> 19.87` (**1.35x**, B=64), `40.42 -> 30.94` (**1.31x**, B=128), `54.37 -> 43.96` (**1.24x**, B=224).

**GSM8K accuracy** (`1319` questions, greedy, `max_concurrency=64`, 3 runs per side; 1 SE ~ 0.9 pts):

| Model | Baseline | Ours |
|---|---|---|
| Nemotron-3-Nano-30B-A3B-BF16 (chat) | 88.8 / 88.9 / 89.1 (**88.9%**) | 89.1 / 89.1 / 89.6 (**89.3%**) |
| Nemotron-3.5-Lightning-30B-A3B-BF16 (5-shot) | 85.3 / 85.3 / 85.4 (**85.3%**) | 86.0 / 85.6 / 85.3 (**85.6%**) |
| Nemotron-3-Nano-30B-A3B-FP8 (chat, `aquila-adt-quant`) | 89.3 / 89.1 / 88.7 (**89.0%**) | 88.9 / 88.1 / 89.0 (**88.7%**) |

### 2. Quantized FP8 & NVFP4 (`aquila-adt-quant`, ShareGPT prompts)

| Model | B=1 | B=4 | B=16 | B=32 | B=64 | B=128 | B=170 | B=256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Nano-30B FP8** (`main` -> ours) | 4.59 -> 4.33 (**1.06x**) | 7.61 -> 6.39 (**1.19x**) | 13.84 -> 10.43 (**1.33x**) | — | 25.17 -> 20.31 (**1.24x**) | 33.94 -> 29.49 (**1.15x**) | 38.48 -> 35.16 (**1.09x**) | 47.71 -> 45.92 (**1.04x**) |
| **Nano-30B NVFP4** (`main` -> ours) | 4.30 -> 4.11 (**1.05x**) | 6.27 -> 5.89 (**1.07x**) | 10.27 -> 9.13 (**1.13x**) | 13.85 -> 12.66 (**1.09x**) | 19.39 -> 19.19 (**1.01x**) | Marlin (1.00x) | Marlin (1.00x) | Marlin (1.00x) |

### 3. Zero-Copy Sparse CPU Offload (`aquila-offload-v2`, ShareGPT prompts, `w2_weight` 100% in CPU RAM)

Single A100 80GB PCIe on an exclusive PCIe Gen4 x16 link (`--cpu-offload-params w2_weight`):

| Setup (`Nemotron-3-Nano-30B-A3B`) | Offloaded | GPU Used | KV Cache | B=1 | B=4 | B=16 | B=32 | B=64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM `main` BF16 UVA offload | 27.36 GiB | 31.78 GiB | 39.28 GiB | 59.34 ms | 201.10 ms | 587.41 ms | — | — |
| **Ours BF16** (`--cpu-offload-row-cache 0.2`) | 27.36 GiB | 37.57 GiB | 32.91 GiB | **6.90 ms (8.6x)** | **16.09 ms (12.5x)** | **47.22 ms (12.4x)** | **87.99 ms** | **164.93 ms** |
| **Ours FP8** (`--cpu-offload-row-cache 0.4`) | 13.68 GiB | 22.96 GiB | 47.07 GiB | **5.33 ms (11.1x)** | **8.62 ms (23.3x)** | **19.83 ms (29.6x)** | **30.75 ms** | **53.52 ms** |
| **Ours NVFP4** (`--cpu-offload-row-cache 0.8`) | 6.84 GiB | 18.29 GiB | 51.76 GiB | **4.69 ms (12.7x)** | **6.57 ms (30.6x)** | **10.68 ms (55.0x)** | **15.27 ms** | **24.10 ms** |

At equal ~5.5 GiB row-cache budgets, NVFP4 offload at B=16 runs within 4% of unoffloaded `main` NVFP4 while keeping 51.8 GiB free for KV cache.

### 4. Graph-Split Sparse MLP (`aquila-sparse-mlp`, 0 extra VRAM)

- `unsloth/gemma-3n-E2B-it` E2E decode (bit-identical greedy tokens): `6.86 -> 6.57 ms` (**1.044x**) at B=1, `7.24 -> 7.16 ms` (**1.011x**) at B=2, with dense fallback (`1.00x`, zero regression) for B >= 4.
- Cold-L2 kernel speedups (`ops.gated_sparse_mlp` / `ops.dense_sparse_down`): Gemma-3n **2.71x** (T=1), OPT-13B **4.46x** (T=1), Nemotron-Nano-9B-v2 **2.67x** (T=1), Nemotron-3-Super-120B shared expert **2.08x** (T=1).

---

## Verification

Each PR branch passes vLLM's `pre-commit` checks (`ruff`, `clang-format`, `typos`, SPDX, config/CI checks), multi-arch `nvcc` compilation (`sm_75`, `sm_80`, `sm_89`, `sm_90`), `compute-sanitizer --tool memcheck` (0 errors), full CUDA graph replay under `VLLM_GPU_SYNC_CHECK=error`, weight-reload checks, and the MoE test suites (`1,289` passed across the 4-file MoE suite on A100; the only 3 failures are SM89+ FP8 tests that fail identically on upstream `main`):

```bash
# Kernel & MoE correctness tests
pytest tests/kernels/moe/test_triton_moe_no_act_mul.py -v
pytest tests/kernels/moe/test_sparse_mlp.py -v

# Standalone kernel microbenchmark (Triton vs ops.moe_sparse_down)
python benchmarks/kernels/benchmark_moe_sparse_down.py --num-tokens 1 2 4 8 16 32 64 85 128 170 224 256 341
```

---

## Citation

If you use this repository or build on the Aquila graph/dataflow formulation, please cite our MICRO '25 paper:

```bibtex
@inproceedings{ghazizadeh2025aquila,
  author    = {Ghazizadeh Ahsaei, Amir and Yin, Lingxiang and Tian, Shilin and Ye, Fangzhou and Yao, Fan and Zheng, Hao},
  title     = {Rethinking Tiling and Dataflow for SpMM Acceleration: A Graph Transformation Framework},
  booktitle = {Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture (MICRO '25)},
  year      = {2025},
  doi       = {10.1145/3725843.3756128}
}
```

### Related Prior Work

Sparse activation-driven CPU offloading and hot-row GPU caching also build on ideas from *LLM in a Flash* (arXiv:2312.11514), *PowerInfer* (SOSP '24), *KAIROX* (OSDI '26), and *SpAx* (arXiv:2610.02598).
