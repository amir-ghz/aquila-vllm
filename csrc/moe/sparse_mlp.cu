// Graph-split gated sparse MLP (Gemma-3n GeluAndMulSparse) and input-sparse
// dense down-projection (ReLU / ReLU^2 MLPs and shared experts).
//
// For gated sparse MLPs, the caller computes `gate = x @ W_gate^T` first;
// `gated_sparse_mlp` then thresholds `gate` to find the union of active
// channels across the batch, computes only those rows of `up = x @ W_up^T`,
// and accumulates only those rows of `W_down^T`.
//
// `dense_sparse_down` scans active channels across small token groups
// (Pull-after-Push) so all tokens in the group share one read of each active
// row of `W_down^T`, optionally fusing `ReLU^2` on the input.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cmath>
#include <cstdint>

#include "moe_ops.h"
#include "torch_utils.h"

namespace vllm {
namespace sparse_mlp {

constexpr int kVec = 8;
constexpr int kMaxGatedI = 32768;

template <typename T>
struct Cvt;

template <>
struct Cvt<__nv_bfloat16> {
  using T2 = __nv_bfloat162;
  static __device__ __forceinline__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  static __device__ __forceinline__ float2 to_float2(T2 v) {
    return __bfloat1622float2(v);
  }
  static __device__ __forceinline__ __nv_bfloat16 from_float(float v) {
    return __float2bfloat16_rn(v);
  }
  static __device__ __forceinline__ T2 from_floats(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
  static __device__ __forceinline__ float round_f(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
  }
};

template <>
struct Cvt<half> {
  using T2 = half2;
  static __device__ __forceinline__ float to_float(half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ float2 to_float2(T2 v) {
    return __half22float2(v);
  }
  static __device__ __forceinline__ half from_float(float v) {
    return __float2half_rn(v);
  }
  static __device__ __forceinline__ T2 from_floats(float a, float b) {
    return __floats2half2_rn(a, b);
  }
  static __device__ __forceinline__ float round_f(float v) {
    return __half2float(__float2half_rn(v));
  }
};

__device__ __forceinline__ float gelu_tanh(float x) {
  constexpr float kAlpha = 0.7978845608028654f;  // sqrt(2 / pi)
  constexpr float kBeta = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kAlpha * (x + kBeta * x * x * x)));
}

inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

// Compute per-token Gaussian-topk cutoffs matching `gelu_and_mul_sparse`,
// collect the union of active channels into `k_idx[0..nk-1]`, and emit
// activated gate values `g_val[pos * MaxT + t]`.
template <typename T, int MaxT>
__global__ void gemma_gate_compact_1cta(const T* __restrict__ gate, int T_tok,
                                        int I, float std_mult,
                                        uint16_t* __restrict__ k_idx,
                                        float* __restrict__ g_val,
                                        int* __restrict__ d_nk) {
  using C = Cvt<T>;
  using T2 = typename C::T2;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_words = (I + 31) >> 5;
  const int n_vec = I >> 3;

  __shared__ float s_mean[MaxT];
  __shared__ float s_thr[MaxT];
  __shared__ float s_red[8];
  __shared__ uint32_t s_bm[kMaxGatedI / 32];
  __shared__ int s_off[kMaxGatedI / 32];

  for (int w = tid; w < n_words; w += 256) s_bm[w] = 0u;
  __syncthreads();

  for (int t = 0; t < T_tok; ++t) {
    const uint4* gv = reinterpret_cast<const uint4*>(gate + (size_t)t * I);

    // Pass 1: mean.
    float sum = 0.0f;
    for (int v = tid; v < n_vec; v += 256) {
      const uint4 u = __ldg(gv + v);
      const T2* p = reinterpret_cast<const T2*>(&u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(p[j]);
        sum += f.x + f.y;
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
    if (lane == 0) s_red[warp] = sum;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      s_mean[t] = tot / (float)I;
    }
    __syncthreads();

    // Pass 2: centered population variance (avoids cancellation).
    const float mean = s_mean[t];
    float var_sum = 0.0f;
    for (int v = tid; v < n_vec; v += 256) {
      const uint4 u = __ldg(gv + v);
      const T2* p = reinterpret_cast<const T2*>(&u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(p[j]);
        const float d0 = f.x - mean;
        const float d1 = f.y - mean;
        var_sum += d0 * d0 + d1 * d1;
      }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      var_sum += __shfl_xor_sync(0xFFFFFFFFu, var_sum, d);
    if (lane == 0) s_red[warp] = var_sum;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      // Match input-dtype rounding boundaries in gelu_and_mul_sparse_triton.
      const float mean_r = C::round_f(mean);
      const float std_r = C::round_f(sqrtf(fmaxf(0.0f, tot / (float)I)));
      const float scaled_std = C::round_f(std_r * std_mult);
      s_thr[t] = C::round_f(mean_r + scaled_std);
    }
    __syncthreads();

    // Pass 3: mark union bitmap for channels with rounded (gate - cutoff) > 0.
    const float cutoff = s_thr[t];
    for (int v = tid; v < n_vec; v += 256) {
      const uint4 u = __ldg(gv + v);
      const T2* p = reinterpret_cast<const T2*>(&u);
      uint32_t m8 = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(p[j]);
        if (C::round_f(f.x - cutoff) > 0.0f) m8 |= (1u << (2 * j));
        if (C::round_f(f.y - cutoff) > 0.0f) m8 |= (1u << (2 * j + 1));
      }
      if (m8) atomicOr(&s_bm[v >> 2], m8 << ((v & 3) << 3));
    }
    __syncthreads();
  }

  // Prefix-scan bitmap into compact indices.
  if (warp == 0) {
    int running = 0;
    for (int base = 0; base < n_words; base += 32) {
      const int widx = base + lane;
      const int pc = (widx < n_words) ? __popc(s_bm[widx]) : 0;
      int inc = pc;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d) inc += up;
      }
      if (widx < n_words) s_off[widx] = running + inc - pc;
      running += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    if (lane == 0) *d_nk = running;
  }
  __syncthreads();

  for (int w = tid; w < n_words; w += 256) {
    uint32_t bits = s_bm[w];
    int pos = s_off[w];
    const int base_k = w << 5;
    while (bits) {
      const int b = __ffs(bits) - 1;
      bits &= bits - 1;
      const int k = base_k + b;
      k_idx[pos] = static_cast<uint16_t>(k);
#pragma unroll
      for (int t = 0; t < MaxT; ++t) {
        float act = 0.0f;
        if (t < T_tok) {
          const float gv = C::to_float(__ldg(gate + (size_t)t * I + k));
          const float sg = C::round_f(gv - s_thr[t]);
          if (sg > 0.0f) act = C::round_f(gelu_tanh(sg));
        }
        g_val[(size_t)pos * MaxT + t] = act;
      }
      ++pos;
    }
  }
}

// Fused up + down for T <= 4 and H <= 2048: X stays in registers and each CTA
// streams W_up[k, :] and W_down_T[k, :] once per assigned active channel.
template <typename T, int MaxT>
__global__ void __launch_bounds__(256, 2)
    gemma_fused_up_down_small_h(const T* __restrict__ X,
                                const T* __restrict__ W_up,
                                const T* __restrict__ W_down_T,
                                const uint16_t* __restrict__ k_idx,
                                const float* __restrict__ g_val,
                                const int* __restrict__ d_nk,
                                float* __restrict__ Y_fp32, int T_tok, int H) {
  using C = Cvt<T>;
  using T2 = typename C::T2;

  const int nk = *d_nk;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h0 = tid * kVec;
  const bool active = h0 < H;

  float x_reg[MaxT][kVec];
#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (active && t < T_tok) {
      const uint4 xu =
          __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * H + h0));
      const T2* xp = reinterpret_cast<const T2*>(&xu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(xp[j]);
        x_reg[t][2 * j] = f.x;
        x_reg[t][2 * j + 1] = f.y;
      }
    } else {
#pragma unroll
      for (int j = 0; j < kVec; ++j) x_reg[t][j] = 0.0f;
    }
  }

  float acc[MaxT][kVec];
#pragma unroll
  for (int t = 0; t < MaxT; ++t)
#pragma unroll
    for (int j = 0; j < kVec; ++j) acc[t][j] = 0.0f;

  __shared__ float s_dot[MaxT][8];
  __shared__ float s_scale[MaxT];

  for (int pos = blockIdx.x; pos < nk; pos += gridDim.x) {
    const int k = static_cast<int>(k_idx[pos]);
    float w[kVec] = {};
    uint4 wd = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
      const uint4 wu =
          __ldg(reinterpret_cast<const uint4*>(W_up + (size_t)k * H + h0));
      wd = __ldg(reinterpret_cast<const uint4*>(W_down_T + (size_t)k * H + h0));
      const T2* wp = reinterpret_cast<const T2*>(&wu);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(wp[j]);
        w[2 * j] = f.x;
        w[2 * j + 1] = f.y;
      }
    }

#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
      if (t >= T_tok) break;
      const float gv = __ldg(g_val + (size_t)pos * MaxT + t);
      if (gv != 0.0f) {
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < kVec; ++j) d = fmaf(x_reg[t][j], w[j], d);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
        if (lane == 0) s_dot[t][warp] = d;
      } else if (lane == 0) {
        s_dot[t][warp] = 0.0f;
      }
    }
    __syncthreads();

    if (tid < MaxT) {
      float sc = 0.0f;
      if (tid < T_tok) {
        const float gv = __ldg(g_val + (size_t)pos * MaxT + tid);
        if (gv != 0.0f) {
          float tot = 0.0f;
#pragma unroll
          for (int wi = 0; wi < 8; ++wi) tot += s_dot[tid][wi];
          sc = C::round_f(C::round_f(tot) * gv);
        }
      }
      s_scale[tid] = sc;
    }
    __syncthreads();

    if (active) {
      const T2* dp = reinterpret_cast<const T2*>(&wd);
      float d_f[kVec];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(dp[j]);
        d_f[2 * j] = f.x;
        d_f[2 * j + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < MaxT; ++t) {
        if (t >= T_tok) break;
        const float sc = s_scale[t];
        if (sc != 0.0f) {
#pragma unroll
          for (int j = 0; j < kVec; ++j)
            acc[t][j] = fmaf(sc, d_f[j], acc[t][j]);
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (t >= T_tok) break;
    float* dst = Y_fp32 + (size_t)t * H + h0;
#pragma unroll
    for (int j = 0; j < kVec; ++j) atomicAdd(dst + j, acc[t][j]);
  }
}

// Output-sparse up_proj * g_val -> a_val[pos, t] for general H and T <= 8.
template <typename T, int MaxT>
__global__ void sparse_up_mul_decode(
    const T* __restrict__ X, const T* __restrict__ W_up,
    const uint16_t* __restrict__ k_idx, const float* __restrict__ g_val,
    const int* __restrict__ d_nk, float* __restrict__ a_val, int T_tok, int H) {
  using C = Cvt<T>;
  using T2 = typename C::T2;

  const int nk = *d_nk;
  const int pos = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pos >= nk) return;

  const int k = static_cast<int>(k_idx[pos]);
  float gv[MaxT];
  uint32_t active_mask = 0u;
#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (t < T_tok) {
      gv[t] = __ldg(g_val + (size_t)pos * MaxT + t);
      if (gv[t] != 0.0f) active_mask |= (1u << t);
    } else {
      gv[t] = 0.0f;
    }
  }

  float acc[MaxT] = {};
  const uint4* wr = reinterpret_cast<const uint4*>(W_up + (size_t)k * H);
  const int n_vec = H >> 3;
  for (int v = lane; v < n_vec; v += 32) {
    const uint4 wu = __ldg(wr + v);
    const T2* wp = reinterpret_cast<const T2*>(&wu);
    float w[kVec];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = C::to_float2(wp[j]);
      w[2 * j] = f.x;
      w[2 * j + 1] = f.y;
    }
#pragma unroll
    for (int t = 0; t < MaxT; ++t) {
      if (active_mask & (1u << t)) {
        const uint4 xu =
            __ldg(reinterpret_cast<const uint4*>(X + (size_t)t * H) + v);
        const T2* xp = reinterpret_cast<const T2*>(&xu);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = C::to_float2(xp[j]);
          acc[t] = fmaf(f.x, w[2 * j], acc[t]);
          acc[t] = fmaf(f.y, w[2 * j + 1], acc[t]);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (active_mask & (1u << t)) {
      float s = acc[t];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
      if (lane == 0)
        a_val[(size_t)pos * MaxT + t] = C::round_f(C::round_f(s) * gv[t]);
    } else if (lane == 0) {
      a_val[(size_t)pos * MaxT + t] = 0.0f;
    }
  }
}

// Input-sparse down_proj from compacted (k_idx, a_val) for T <= 8.
template <typename T, int MaxT>
__global__ void __launch_bounds__(128, 4)
    sparse_down_from_compact(const float* __restrict__ a_val,
                             const T* __restrict__ W_down_T,
                             const uint16_t* __restrict__ k_idx,
                             const int* __restrict__ d_nk, T* __restrict__ out,
                             float* __restrict__ out_fp32, int T_tok, int H,
                             int HB, int S) {
  using C = Cvt<T>;
  using T2 = typename C::T2;

  const int hb = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int h0 = hb * HB + tid * kVec;
  const bool active = (tid * kVec < HB) && (h0 < H);
  if (!active) return;

  const int nk = *d_nk;
  const int per_s = (nk + S - 1) / S;
  const int c0 = s * per_s;
  const int c1 = min(nk, c0 + per_s);

  float acc[MaxT][kVec];
#pragma unroll
  for (int t = 0; t < MaxT; ++t)
#pragma unroll
    for (int j = 0; j < kVec; ++j) acc[t][j] = 0.0f;

  for (int pos = c0; pos < c1; pos += 4) {
    const int lim = min(4, c1 - pos);
    uint4 raw[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      if (d < lim) {
        const int k = static_cast<int>(__ldg(k_idx + pos + d));
        raw[d] = __ldg(
            reinterpret_cast<const uint4*>(W_down_T + (size_t)k * H + h0));
      }
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      if (d >= lim) break;
      const T2* wp = reinterpret_cast<const T2*>(&raw[d]);
      float w[kVec];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = C::to_float2(wp[j]);
        w[2 * j] = f.x;
        w[2 * j + 1] = f.y;
      }
#pragma unroll
      for (int t = 0; t < MaxT; ++t) {
        if (t >= T_tok) break;
        const float av = __ldg(a_val + (size_t)(pos + d) * MaxT + t);
        if (av != 0.0f) {
#pragma unroll
          for (int j = 0; j < kVec; ++j) acc[t][j] = fmaf(av, w[j], acc[t][j]);
        }
      }
    }
  }

#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (t >= T_tok) break;
    if (S == 1) {
      T2* dst = reinterpret_cast<T2*>(out + (size_t)t * H + h0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        dst[j] = C::from_floats(acc[t][2 * j], acc[t][2 * j + 1]);
    } else {
      float* dst = out_fp32 + (size_t)t * H + h0;
#pragma unroll
      for (int j = 0; j < kVec; ++j) atomicAdd(dst + j, acc[t][j]);
    }
  }
}

// Pull-after-Push dense sparse down-projection for ungated sparse activations
// (ReLU, ReLU^2, FATReLU, shared experts). Optionally fuses ReLU^2 on input.
template <typename T, int MaxT, bool ApplyRelu2>
__global__ void __launch_bounds__(128, 4)
    fused_dense_sparse_down_pap(const T* __restrict__ x,
                                const T* __restrict__ W_down_T,
                                T* __restrict__ out,
                                float* __restrict__ out_fp32, int T_tok, int I,
                                int H, int HB, int W_slice, int S) {
  using C = Cvt<T>;
  using T2 = typename C::T2;

  const int hb = blockIdx.x;
  const int s = blockIdx.y;
  const int t_base = blockIdx.z * MaxT;
  const int t_cnt = min(MaxT, T_tok - t_base);
  if (t_cnt <= 0) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int h0 = hb * HB + tid * kVec;
  const bool active = (tid * kVec < HB) && (h0 < H);

  const int c0 = s * W_slice;
  const int c1 = min(I, c0 + W_slice);

  __shared__ int32_t s_k[512];
  __shared__ uint8_t s_mask[512];
  __shared__ float s_x[512][MaxT];
  __shared__ int s_nk;

  float acc[MaxT][kVec];
#pragma unroll
  for (int t = 0; t < MaxT; ++t)
#pragma unroll
    for (int j = 0; j < kVec; ++j) acc[t][j] = 0.0f;

  for (int base = c0; base < c1; base += 512) {
    const int end = min(c1, base + 512);
    if (tid == 0) s_nk = 0;
    __syncthreads();

    const int chunk_len = end - base;
    const int chunk_pad = (chunk_len + 127) & ~127;
    for (int k_off = tid; k_off < chunk_pad; k_off += 128) {
      const int k = base + k_off;
      uint8_t m = 0u;
      float vals[MaxT];
      if (k_off < chunk_len) {
#pragma unroll
        for (int t = 0; t < MaxT; ++t) {
          if (t < t_cnt) {
            const T raw_t = __ldg(x + (size_t)(t_base + t) * I + k);
            if constexpr (ApplyRelu2) {
              const float v = C::to_float(raw_t);
              if (v > 0.0f) {
                vals[t] = C::round_f(v * v);
                if (vals[t] > 0.0f) m |= (1u << t);
              } else {
                vals[t] = 0.0f;
              }
            } else {
              const uint16_t bits = *reinterpret_cast<const uint16_t*>(&raw_t);
              if ((bits & 0x7FFFu) != 0u) {
                vals[t] = C::to_float(raw_t);
                m |= (1u << t);
              } else {
                vals[t] = 0.0f;
              }
            }
          } else {
            vals[t] = 0.0f;
          }
        }
      } else {
#pragma unroll
        for (int t = 0; t < MaxT; ++t) vals[t] = 0.0f;
      }

      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, m != 0u);
      int pos = 0;
      if (lane == 0 && ballot != 0u) pos = atomicAdd(&s_nk, __popc(ballot));
      pos = __shfl_sync(0xFFFFFFFFu, pos, 0);
      if (m != 0u) {
        const int idx = pos + __popc(ballot & ((1u << lane) - 1u));
        s_k[idx] = k;
        s_mask[idx] = m;
#pragma unroll
        for (int t = 0; t < MaxT; ++t) s_x[idx][t] = vals[t];
      }
    }
    __syncthreads();

    const int nk = s_nk;
    if (active && nk > 0) {
      for (int i = 0; i < nk; i += 4) {
        const int lim = min(4, nk - i);
        uint4 raw[4];
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          if (d < lim)
            raw[d] = __ldg(reinterpret_cast<const uint4*>(
                W_down_T + (size_t)s_k[i + d] * H + h0));
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          if (d >= lim) break;
          const uint8_t m = s_mask[i + d];
          const T2* wp = reinterpret_cast<const T2*>(&raw[d]);
          float w[kVec];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = C::to_float2(wp[j]);
            w[2 * j] = f.x;
            w[2 * j + 1] = f.y;
          }
#pragma unroll
          for (int t = 0; t < MaxT; ++t) {
            if (m & (1u << t)) {
              const float xv = s_x[i + d][t];
#pragma unroll
              for (int j = 0; j < kVec; ++j)
                acc[t][j] = fmaf(xv, w[j], acc[t][j]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  if (!active) return;
#pragma unroll
  for (int t = 0; t < MaxT; ++t) {
    if (t >= t_cnt) break;
    if (S == 1) {
      T2* dst = reinterpret_cast<T2*>(out + (size_t)(t_base + t) * H + h0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        dst[j] = C::from_floats(acc[t][2 * j], acc[t][2 * j + 1]);
    } else {
      float* dst = out_fp32 + (size_t)(t_base + t) * H + h0;
#pragma unroll
      for (int j = 0; j < kVec; ++j) atomicAdd(dst + j, acc[t][j]);
    }
  }
}

template <typename T>
__global__ void fp32_to_out(const float* __restrict__ src, T* __restrict__ dst,
                            int n2) {
  using C = Cvt<T>;
  using T2 = typename C::T2;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n2) {
    const float2 v = reinterpret_cast<const float2*>(src)[i];
    reinterpret_cast<T2*>(dst)[i] = C::from_floats(v.x, v.y);
  }
}

template <typename T>
void launch_gated(const T* X, const T* gate, const T* W_up, const T* W_down_T,
                  T* out, uint8_t* ws, size_t ws_bytes, int T_tok, int H, int I,
                  float std_mult, cudaStream_t stream) {
  const bool use_fused = (T_tok <= 4) && (H <= 2048);
  const int max_t = use_fused ? 4 : 8;

  size_t off = 0;
  auto* k_idx = reinterpret_cast<uint16_t*>(ws + off);
  off += align16((size_t)I * sizeof(uint16_t));
  auto* g_val = reinterpret_cast<float*>(ws + off);
  off += align16((size_t)I * max_t * sizeof(float));
  float* a_val = nullptr;
  if (!use_fused) {
    a_val = reinterpret_cast<float*>(ws + off);
    off += align16((size_t)I * max_t * sizeof(float));
  }
  auto* d_nk = reinterpret_cast<int*>(ws + off);
  off += align16(sizeof(int));
  auto* out_fp32 = reinterpret_cast<float*>(ws + off);
  off += align16((size_t)T_tok * H * sizeof(float));
  STD_TORCH_CHECK(ws_bytes >= off, "gated_sparse_mlp: workspace too small");

  const size_t out_bytes = (size_t)T_tok * H * sizeof(float);
  if (use_fused) {
    cudaMemsetAsync(out_fp32, 0, out_bytes, stream);
    gemma_gate_compact_1cta<T, 4>
        <<<1, 256, 0, stream>>>(gate, T_tok, I, std_mult, k_idx, g_val, d_nk);
    gemma_fused_up_down_small_h<T, 4><<<64, 256, 0, stream>>>(
        X, W_up, W_down_T, k_idx, g_val, d_nk, out_fp32, T_tok, H);
    const int n2 = (T_tok * H) / 2;
    fp32_to_out<T><<<(n2 + 255) / 256, 256, 0, stream>>>(out_fp32, out, n2);
  } else {
    const int nb = (H + 1023) / 1024;
    const int HB = (((H + nb - 1) / nb + kVec - 1) / kVec) * kVec;
    const int S = std::max(1, std::min(16, 128 / nb));
    if (S > 1) cudaMemsetAsync(out_fp32, 0, out_bytes, stream);
    gemma_gate_compact_1cta<T, 8>
        <<<1, 256, 0, stream>>>(gate, T_tok, I, std_mult, k_idx, g_val, d_nk);
    sparse_up_mul_decode<T, 8><<<(I + 3) / 4, 128, 0, stream>>>(
        X, W_up, k_idx, g_val, d_nk, a_val, T_tok, H);
    sparse_down_from_compact<T, 8><<<dim3(nb, S), 128, 0, stream>>>(
        a_val, W_down_T, k_idx, d_nk, out, out_fp32, T_tok, H, HB, S);
    if (S > 1) {
      const int n2 = (T_tok * H) / 2;
      fp32_to_out<T><<<(n2 + 255) / 256, 256, 0, stream>>>(out_fp32, out, n2);
    }
  }
}

template <typename T>
void launch_dense(const T* x, const T* W_down_T, T* out, uint8_t* ws,
                  size_t ws_bytes, int T_tok, int I, int H, bool apply_relu2,
                  cudaStream_t stream) {
  const int nb = (H + 1023) / 1024;
  const int HB = (((H + nb - 1) / nb + kVec - 1) / kVec) * kVec;
  const int max_t = (T_tok <= 4) ? 4 : 8;
  const int n_tgroups = (T_tok + max_t - 1) / max_t;
  const int max_slices = std::max(1, I / 256);
  const int S = std::max(1, std::min({16, max_slices, 128 / (nb * n_tgroups)}));
  const int W_slice = (((I + S - 1) / S + kVec - 1) / kVec) * kVec;

  float* out_fp32 = nullptr;
  if (S > 1) {
    const size_t out_bytes = (size_t)T_tok * H * sizeof(float);
    STD_TORCH_CHECK(ws_bytes >= out_bytes,
                    "dense_sparse_down: workspace too small");
    out_fp32 = reinterpret_cast<float*>(ws);
    cudaMemsetAsync(out_fp32, 0, out_bytes, stream);
  }

  const dim3 grid(nb, S, n_tgroups);
  if (T_tok <= 4) {
    if (apply_relu2) {
      fused_dense_sparse_down_pap<T, 4, true><<<grid, 128, 0, stream>>>(
          x, W_down_T, out, out_fp32, T_tok, I, H, HB, W_slice, S);
    } else {
      fused_dense_sparse_down_pap<T, 4, false><<<grid, 128, 0, stream>>>(
          x, W_down_T, out, out_fp32, T_tok, I, H, HB, W_slice, S);
    }
  } else {
    if (apply_relu2) {
      fused_dense_sparse_down_pap<T, 8, true><<<grid, 128, 0, stream>>>(
          x, W_down_T, out, out_fp32, T_tok, I, H, HB, W_slice, S);
    } else {
      fused_dense_sparse_down_pap<T, 8, false><<<grid, 128, 0, stream>>>(
          x, W_down_T, out, out_fp32, T_tok, I, H, HB, W_slice, S);
    }
  }

  if (S > 1) {
    const int n2 = (T_tok * H) / 2;
    fp32_to_out<T><<<(n2 + 255) / 256, 256, 0, stream>>>(out_fp32, out, n2);
  }
}

}  // namespace sparse_mlp
}  // namespace vllm

void gated_sparse_mlp(const torch::stable::Tensor& x,
                      const torch::stable::Tensor& gate,
                      const torch::stable::Tensor& w_up,
                      const torch::stable::Tensor& w_down_t,
                      torch::stable::Tensor& out,
                      torch::stable::Tensor& workspace, double std_multiplier) {
  using ST = torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && gate.is_cuda() && w_up.is_cuda() &&
                  w_down_t.is_cuda() && out.is_cuda() && workspace.is_cuda());
  STD_TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() &&
                  w_up.is_contiguous() && w_down_t.is_contiguous() &&
                  out.is_contiguous() && workspace.is_contiguous());
  STD_TORCH_CHECK(x.dim() == 2 && gate.dim() == 2 && w_up.dim() == 2 &&
                  w_down_t.dim() == 2 && out.dim() == 2 &&
                  workspace.dim() == 1);

  const int64_t T_tok = x.size(0);
  const int64_t H = x.size(1);
  const int64_t I = w_up.size(0);
  STD_TORCH_CHECK(gate.size(0) == T_tok && gate.size(1) == I &&
                  w_up.size(1) == H && w_down_t.size(0) == I &&
                  w_down_t.size(1) == H && out.size(0) == T_tok &&
                  out.size(1) == H);
  STD_TORCH_CHECK(T_tok >= 0 && T_tok <= 8,
                  "gated_sparse_mlp supports 0 <= T <= 8");
  STD_TORCH_CHECK(I > 0 && I <= vllm::sparse_mlp::kMaxGatedI && I % 8 == 0 &&
                  H > 0 && H % 8 == 0);
  STD_TORCH_CHECK(workspace.scalar_type() == ST::Byte);
  const ST st = x.scalar_type();
  STD_TORCH_CHECK(st == ST::BFloat16 || st == ST::Half);
  STD_TORCH_CHECK(gate.scalar_type() == st && w_up.scalar_type() == st &&
                  w_down_t.scalar_type() == st && out.scalar_type() == st);
  if (T_tok == 0) return;

  torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  auto* ws = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const size_t ws_bytes = static_cast<size_t>(workspace.size(0));
  const float std_mult = static_cast<float>(std_multiplier);

  if (st == ST::BFloat16) {
    vllm::sparse_mlp::launch_gated<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down_t.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ws, ws_bytes,
        static_cast<int>(T_tok), static_cast<int>(H), static_cast<int>(I),
        std_mult, stream);
  } else {
    vllm::sparse_mlp::launch_gated<half>(
        reinterpret_cast<const half*>(x.data_ptr()),
        reinterpret_cast<const half*>(gate.data_ptr()),
        reinterpret_cast<const half*>(w_up.data_ptr()),
        reinterpret_cast<const half*>(w_down_t.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), ws, ws_bytes,
        static_cast<int>(T_tok), static_cast<int>(H), static_cast<int>(I),
        std_mult, stream);
  }
}

void dense_sparse_down(const torch::stable::Tensor& x,
                       const torch::stable::Tensor& w_down_t,
                       torch::stable::Tensor& out,
                       torch::stable::Tensor& workspace, bool apply_relu2) {
  using ST = torch::headeronly::ScalarType;
  STD_TORCH_CHECK(x.is_cuda() && w_down_t.is_cuda() && out.is_cuda() &&
                  workspace.is_cuda());
  STD_TORCH_CHECK(x.is_contiguous() && w_down_t.is_contiguous() &&
                  out.is_contiguous() && workspace.is_contiguous());
  STD_TORCH_CHECK(x.dim() == 2 && w_down_t.dim() == 2 && out.dim() == 2 &&
                  workspace.dim() == 1);

  const int64_t T_tok = x.size(0);
  const int64_t I = x.size(1);
  const int64_t H = w_down_t.size(1);
  STD_TORCH_CHECK(w_down_t.size(0) == I && out.size(0) == T_tok &&
                  out.size(1) == H);
  STD_TORCH_CHECK(I > 0 && I % 8 == 0 && H > 0 && H % 8 == 0);
  STD_TORCH_CHECK(workspace.scalar_type() == ST::Byte);
  const ST st = x.scalar_type();
  STD_TORCH_CHECK(st == ST::BFloat16 || st == ST::Half);
  STD_TORCH_CHECK(w_down_t.scalar_type() == st && out.scalar_type() == st);
  if (T_tok == 0) return;

  torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  auto* ws = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const size_t ws_bytes = static_cast<size_t>(workspace.size(0));

  if (st == ST::BFloat16) {
    vllm::sparse_mlp::launch_dense<__nv_bfloat16>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down_t.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ws, ws_bytes,
        static_cast<int>(T_tok), static_cast<int>(I), static_cast<int>(H),
        apply_relu2, stream);
  } else {
    vllm::sparse_mlp::launch_dense<half>(
        reinterpret_cast<const half*>(x.data_ptr()),
        reinterpret_cast<const half*>(w_down_t.data_ptr()),
        reinterpret_cast<half*>(out.data_ptr()), ws, ws_bytes,
        static_cast<int>(T_tok), static_cast<int>(I), static_cast<int>(H),
        apply_relu2, stream);
  }
}
