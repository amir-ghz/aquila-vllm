// Zero-copy quantized CPU offload for ReLU^2 MoE expert down-projections.
//
// When w2t lies in pinned host memory (UVA), `moe_offload_down`:
// 1. Marks the unique (expert, channel) rows needed by active channels in `x`.
// 2. Updates an on-GPU CLOCK row cache (`gpu_cache`, 2-hit admission) with
//    zero GPU-to-GPU copies on cache hits, routing misses either into their
//    assigned cache slot or into a compact shared `gpu_miss_buf` (with exact
//    UVA fallback if a single batch overflows `miss_buf`).
// 3. Pulls each missed row over PCIe once (one warp per row, 16-byte loads).
// 4. Runs the sparse down-projection directly from `(gpu_cache, gpu_miss_buf,
//    host_w2t)` via `row_loc[e * I + k]` using either single-route streaming
//    (`direct_slices >= 1`) or SM80+ Pull-after-Push Tensor Core SpMM
//    (`direct_slices == 0`), supporting BF16/FP16, FP8 E4M3, and NVFP4.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "moe_ops.h"
#include "torch_utils.h"

namespace vllm {
namespace moe_offload_down {

constexpr int kVec = 8;
constexpr int kThreads = 128;
constexpr int kDepth = 4;
constexpr int kWindow = 1024;

constexpr int kBM = 16;
constexpr int kBN = 128;
constexpr int kStages = 3;
constexpr int kMaxTcExperts = 1024;

constexpr int kNew = -1;
constexpr int kSeen = -2;
constexpr int kHits = 3;
constexpr int kProbes = 4;
constexpr int kHostFallback = INT_MIN;

enum W2Format { kActDtype = 0, kFp8 = 1, kNvfp4 = 2 };

struct OffloadW2Args {
  const uint8_t* host_w;  // [E, I, row_bytes] pinned host UVA view
  const uint8_t* gpu_cache;
  const uint8_t* gpu_miss_buf;
  const int* row_loc;
  const uint8_t* gscale;  // NVFP4: [E, I / 16, H] e4m3 (GPU-resident)
  const float* oscale;    // [E, H] fp32 or null (GPU-resident)
  size_t row_bytes;
};

template <typename T>
struct Cvt;

template <>
struct Cvt<__nv_bfloat16> {
  using T2 = __nv_bfloat162;
  static __device__ __forceinline__ float2 to_float2(T2 v) {
    return __bfloat1622float2(v);
  }
  static __device__ __forceinline__ T2 from_floats(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
  static __device__ __forceinline__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
  static __device__ __forceinline__ uint16_t e2m1_bits(uint32_t nib) {
    static constexpr uint16_t kMag[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0,
                                         0x4000, 0x4040, 0x4080, 0x40C0};
    return static_cast<uint16_t>(((nib & 8u) << 12) | kMag[nib & 7u]);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static __device__ __forceinline__ T2 mul2(T2 a, T2 b) {
    return __hmul2(a, b);
  }
#endif
};

template <>
struct Cvt<half> {
  using T2 = half2;
  static __device__ __forceinline__ float2 to_float2(T2 v) {
    return __half22float2(v);
  }
  static __device__ __forceinline__ T2 from_floats(float a, float b) {
    return __floats2half2_rn(a, b);
  }
  static __device__ __forceinline__ float to_float(half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ uint16_t e2m1_bits(uint32_t nib) {
    static constexpr uint16_t kMag[8] = {0x0000, 0x3800, 0x3C00, 0x3E00,
                                         0x4000, 0x4100, 0x4200, 0x4300};
    return static_cast<uint16_t>(((nib & 8u) << 12) | kMag[nib & 7u]);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static __device__ __forceinline__ T2 mul2(T2 a, T2 b) {
    return __hmul2(a, b);
  }
#endif
};

__device__ __forceinline__ half2 e4m3x2_to_fp162(uint32_t pair_hi) {
  const uint32_t raw = (pair_hi & 0x80008000u) | ((pair_hi & 0x7F007F00u) >> 1);
  constexpr uint32_t kScale2p8 = 0x5C005C00u;
  return __hmul2(*reinterpret_cast<const half2*>(&raw),
                 *reinterpret_cast<const half2*>(&kScale2p8));
}

template <typename T>
__device__ __forceinline__ typename Cvt<T>::T2 e4m3x2_to_T2(uint32_t pair_hi) {
  const half2 h = e4m3x2_to_fp162(pair_hi);
  if constexpr (std::is_same_v<T, half>) {
    return h;
  } else {
    const float2 f = __half22float2(h);
    return Cvt<__nv_bfloat16>::from_floats(f.x, f.y);
  }
}

template <typename T>
__device__ __forceinline__ void dequant_4_fp8_to_T2(uint32_t q,
                                                    typename Cvt<T>::T2& o01,
                                                    typename Cvt<T>::T2& o23) {
  o01 = e4m3x2_to_T2<T>(__byte_perm(q, 0, 0x1404));
  o23 = e4m3x2_to_T2<T>(__byte_perm(q, 0, 0x3424));
}

__device__ __forceinline__ void dequant_4_fp8_to_f4(uint32_t q, float* out) {
  const float2 f01 = __half22float2(e4m3x2_to_fp162(__byte_perm(q, 0, 0x1404)));
  const float2 f23 = __half22float2(e4m3x2_to_fp162(__byte_perm(q, 0, 0x3424)));
  out[0] = f01.x;
  out[1] = f01.y;
  out[2] = f23.x;
  out[3] = f23.y;
}

__device__ __forceinline__ float2 e2m1_byte_to_f2_scaled(uint32_t b) {
  const uint32_t s = ((b & 0x0Fu) << 9) | ((b & 0xF0u) << 21);
  const uint32_t raw = (s & 0x0E000E00u) | ((s & 0x10001000u) << 3);
  return __half22float2(*reinterpret_cast<const half2*>(&raw));
}

template <typename T>
__device__ __forceinline__ void init_fp4_lut(uint32_t* s_lut, int tid) {
#pragma unroll
  for (int i = tid; i < 256; i += kThreads) {
    const uint16_t lo = Cvt<T>::e2m1_bits(i & 0xFu);
    const uint16_t hi = Cvt<T>::e2m1_bits((i >> 4) & 0xFu);
    s_lut[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  }
}

__device__ __forceinline__ const uint8_t* resolve_row(const OffloadW2Args& a,
                                                      int e, int I, int k,
                                                      bool& is_device) {
  const size_t q = (size_t)e * I + k;
  const int loc = __ldg(a.row_loc + q);
  if (loc >= 0) {
    is_device = true;
    return a.gpu_cache + (size_t)loc * a.row_bytes;
  }
  if (loc != kHostFallback) {
    is_device = true;
    return a.gpu_miss_buf + (size_t)(-loc - 1) * a.row_bytes;
  }
  is_device = false;
  return a.host_w + q * a.row_bytes;
}

// ---------------------------------------------------------------------------
// Phase 1: Zero-Copy PCIe Puller (mark -> list_zero_copy -> pull_misses)
// ---------------------------------------------------------------------------
__global__ void off_reset_step(int* __restrict__ step_counters) {
  if (threadIdx.x < 3) step_counters[threadIdx.x] = 0;
}

__global__ void off_mark(const uint16_t* __restrict__ x,
                         const int* __restrict__ expert_ids,
                         uint8_t* __restrict__ need, int R, int E, int I) {
  const int r = blockIdx.y;
  if (r >= R) return;
  const int e = expert_ids[r];
  if (e < 0 || e >= E) return;
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const int n_vec = I >> 3;
  if (v >= n_vec) return;
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * I) + v);
  if ((u.x | u.y | u.z | u.w) == 0u) return;
  uint8_t* dst = need + (size_t)e * I + (v << 3);
  if (u.x & 0x7FFFu) dst[0] = 1;
  if (u.x & 0x7FFF0000u) dst[1] = 1;
  if (u.y & 0x7FFFu) dst[2] = 1;
  if (u.y & 0x7FFF0000u) dst[3] = 1;
  if (u.z & 0x7FFFu) dst[4] = 1;
  if (u.z & 0x7FFF0000u) dst[5] = 1;
  if (u.w & 0x7FFFu) dst[6] = 1;
  if (u.w & 0x7FFF0000u) dst[7] = 1;
}

__device__ __forceinline__ int take_slot(
    int q, const uint8_t* __restrict__ need, int* __restrict__ row_slot,
    int* __restrict__ slot_row, int* __restrict__ cache_used,
    uint32_t* __restrict__ clock_hand, int cap) {
  if (cap <= 0) return -1;
  if (__ldcg(cache_used) < cap) {
    const int s = atomicAdd(cache_used, 1);
    if (s < cap) {
      slot_row[s] = q * 4;
      return s;
    }
    atomicMin(cache_used, cap);
  }
  for (int p = 0; p < kProbes; ++p) {
    const int s = static_cast<int>(atomicAdd(clock_hand, 1u) %
                                   static_cast<uint32_t>(cap));
    const int old = __ldcg(&slot_row[s]);
    const int old_q = old >> 2;
    if (old < 0 || need[old_q]) continue;
    if ((old & 3) > 0) {
      atomicCAS(&slot_row[s], old, old - 1);
    } else if (atomicCAS(&slot_row[s], old, q * 4) == old) {
      row_slot[old_q] = kNew;
      return s;
    }
  }
  return -1;
}

__global__ void off_list_zero_copy(
    const uint8_t* __restrict__ need, int* __restrict__ row_slot,
    int* __restrict__ slot_row, int* __restrict__ row_loc,
    int* __restrict__ miss_q, int* __restrict__ miss_dst,
    int* __restrict__ step_counters, int* __restrict__ cache_state, int n,
    int cap, int miss_cap) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
  uint64_t flags = 0ull;
  if (i + 7 < n) {
    flags = *reinterpret_cast<const uint64_t*>(need + i);
  } else if (i < n) {
    for (int j = 0; i + j < n; ++j)
      flags |= static_cast<uint64_t>(need[i + j]) << (8 * j);
  }

  int my_hits = 0, my_misses = 0;
  int q_buf[8], dst_buf[8];
  uint64_t f = flags;
  while (f) {
    const int j = (__ffsll(static_cast<long long>(f)) - 1) >> 3;
    f &= ~(0xFFull << (j << 3));
    const int q = i + j;
    const int s = (cap > 0) ? row_slot[q] : kNew;
    if (s >= 0) {
      const int cur = __ldcg(&slot_row[s]);
      if ((cur & 3) < kHits) atomicCAS(&slot_row[s], cur, cur + 1);
      row_loc[q] = s;
      ++my_hits;
    } else {
      int ns = -1;
      if (cap > 0) {
        if (s == kNew) {
          row_slot[q] = kSeen;
        } else {
          ns = take_slot(q, need, row_slot, slot_row, &cache_state[0],
                         reinterpret_cast<uint32_t*>(&cache_state[1]), cap);
        }
      }
      if (ns >= 0) {
        row_slot[q] = ns;
        row_loc[q] = ns;
        q_buf[my_misses] = q;
        dst_buf[my_misses] = ns;
        ++my_misses;
      } else {
        const int mb = atomicAdd(&step_counters[1], 1);
        if (mb < miss_cap) {
          const int loc = -(mb + 1);
          row_loc[q] = loc;
          q_buf[my_misses] = q;
          dst_buf[my_misses] = loc;
          ++my_misses;
        } else {
          row_loc[q] = kHostFallback;
        }
      }
    }
  }

  const int lane = threadIdx.x & 31;
  int inc_m = my_misses, inc_h = my_hits;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int um = __shfl_up_sync(0xFFFFFFFFu, inc_m, d);
    const int uh = __shfl_up_sync(0xFFFFFFFFu, inc_h, d);
    if (lane >= d) {
      inc_m += um;
      inc_h += uh;
    }
  }
  const int wm = __shfl_sync(0xFFFFFFFFu, inc_m, 31);
  const int wh = __shfl_sync(0xFFFFFFFFu, inc_h, 31);
  int bm = 0;
  if (lane == 0) {
    if (wm > 0) bm = atomicAdd(&step_counters[0], wm);
    if (wh > 0) atomicAdd(&step_counters[2], wh);
  }
  bm = __shfl_sync(0xFFFFFFFFu, bm, 0) + inc_m - my_misses;
  for (int k = 0; k < my_misses; ++k) {
    miss_q[bm + k] = q_buf[k];
    miss_dst[bm + k] = dst_buf[k];
  }
}

__global__ void off_pull_misses(const uint4* __restrict__ host_rows,
                                uint4* __restrict__ gpu_cache,
                                uint4* __restrict__ gpu_miss_buf,
                                const int* __restrict__ miss_q,
                                const int* __restrict__ miss_dst,
                                const int* __restrict__ step_counters,
                                int row_vec4) {
  const int n_miss = step_counters[0];
  const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int total_w = (gridDim.x * blockDim.x) >> 5;
  const int lane = threadIdx.x & 31;
  for (int idx = warp_g; idx < n_miss; idx += total_w) {
    const int q = miss_q[idx], dst = miss_dst[idx];
    const uint4* src = host_rows + (size_t)q * row_vec4;
    uint4* out = (dst >= 0) ? (gpu_cache + (size_t)dst * row_vec4)
                            : (gpu_miss_buf + (size_t)(-dst - 1) * row_vec4);
    int v = lane;
    for (; v + 96 < row_vec4; v += 128) {
      const uint4 a0 = __ldg(src + v);
      const uint4 a1 = __ldg(src + v + 32);
      const uint4 a2 = __ldg(src + v + 64);
      const uint4 a3 = __ldg(src + v + 96);
      out[v] = a0;
      out[v + 32] = a1;
      out[v + 64] = a2;
      out[v + 96] = a3;
    }
    for (; v < row_vec4; v += 32) out[v] = __ldg(src + v);
  }
}

// ---------------------------------------------------------------------------
// Phase 2A: Zero-Copy Direct Compute (BF16/FP16, FP8, NVFP4)
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void store4(T* out, const float* a) {
  using C = Cvt<T>;
  const typename C::T2 o0 = C::from_floats(a[0], a[1]),
                       o1 = C::from_floats(a[2], a[3]);
  uint2 v;
  v.x = *reinterpret_cast<const unsigned*>(&o0);
  v.y = *reinterpret_cast<const unsigned*>(&o1);
  *reinterpret_cast<uint2*>(out) = v;
}

template <typename T, int F>
__global__ void __launch_bounds__(kThreads)
    off_route_down(const T* __restrict__ x, OffloadW2Args w2a,
                   const int* __restrict__ expert_ids,
                   const float* __restrict__ topk_w, T* __restrict__ out,
                   float* __restrict__ part, int R, int E, int I, int H, int HB,
                   int S, int W) {
  __shared__ int16_t ks[kWindow];
  __shared__ float xs[kWindow];
  __shared__ int warp_tot[kThreads / 32];

  const int r = blockIdx.x, hb = blockIdx.y, s = blockIdx.z, e = expert_ids[r];
  const bool valid_e = e >= 0 && e < E;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int h0 = threadIdx.x * kVec, h = hb * HB + h0;
  const bool active = h0 < HB && h < H;
  float acc[kVec] = {};
  const int c1 = valid_e ? min(I, (s + 1) * W) : 0;

  for (int w0 = s * W; w0 < c1; w0 += kWindow) {
    const int w1 = min(c1, w0 + kWindow);
    int16_t lk[kVec];
    float lx[kVec];
    int n = 0;
    const int c = w0 + threadIdx.x * kVec;
    if (c < w1) {
      const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)r * I + c);
      const auto* b = reinterpret_cast<const typename Cvt<T>::T2*>(&v);
#pragma unroll
      for (int j = 0; j < kVec; j += 2) {
        const float2 f = Cvt<T>::to_float2(b[j / 2]);
        if (f.x != 0.f) lk[n] = c + j, lx[n++] = f.x;
        if (f.y != 0.f) lk[n] = c + j + 1, lx[n++] = f.y;
      }
    }
    int pos = n;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int u = __shfl_up_sync(0xffffffff, pos, d);
      if (lane >= d) pos += u;
    }
    if (lane == 31) warp_tot[warp] = pos;
    __syncthreads();
    int off = pos - n;
#pragma unroll
    for (int wi = 0; wi < kThreads / 32; ++wi)
      if (wi < warp) off += warp_tot[wi];
    for (int i = 0; i < n; ++i) ks[off + i] = lk[i], xs[off + i] = lx[i];
    __syncthreads();
    int nk = 0;
#pragma unroll
    for (int wi = 0; wi < kThreads / 32; ++wi) nk += warp_tot[wi];

    if (active && nk) {
      if constexpr (F == kActDtype) {
        using T2 = typename Cvt<T>::T2;
        for (int kb = 0; kb < nk; kb += kDepth) {
          uint4 raw[kDepth];
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i < nk) {
              bool is_dev = true;
              const uint8_t* rp = resolve_row(w2a, e, I, ks[kb + i], is_dev);
              raw[i] = __ldg(
                  reinterpret_cast<const uint4*>(rp + (size_t)h * sizeof(T)));
            }
          }
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i >= nk) break;
            const float xv = xs[kb + i];
            const auto* t = reinterpret_cast<const T2*>(&raw[i]);
#pragma unroll
            for (int v = 0; v < kVec; v += 2) {
              const float2 wf = Cvt<T>::to_float2(t[v / 2]);
              acc[v] = fmaf(xv, wf.x, acc[v]);
              acc[v + 1] = fmaf(xv, wf.y, acc[v + 1]);
            }
          }
        }
      } else if constexpr (F == kFp8) {
        for (int kb = 0; kb < nk; kb += kDepth) {
          uint2 raw[kDepth];
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i < nk) {
              bool is_dev = true;
              const uint8_t* rp = resolve_row(w2a, e, I, ks[kb + i], is_dev);
              raw[i] = __ldg(reinterpret_cast<const uint2*>(rp + h));
            }
          }
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i >= nk) break;
            const float xv = xs[kb + i];
            float w[kVec];
            dequant_4_fp8_to_f4(raw[i].x, w);
            dequant_4_fp8_to_f4(raw[i].y, w + 4);
#pragma unroll
            for (int v = 0; v < kVec; ++v) acc[v] = fmaf(xv, w[v], acc[v]);
          }
        }
      } else {
        const uint8_t* gse = w2a.gscale + (size_t)e * (I / 16) * H + h;
        float g[kVec], scale[kVec];
        int group = -1;
        auto flush = [&]() {
#pragma unroll
          for (int v = 0; v < kVec; ++v) acc[v] = fmaf(g[v], scale[v], acc[v]);
        };
        for (int kb = 0; kb < nk; kb += kDepth) {
          uint32_t raw[kDepth];
          uint2 sraw[kDepth];
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i < nk) {
              const int k = ks[kb + i];
              bool is_dev = true;
              const uint8_t* rp = resolve_row(w2a, e, I, k, is_dev);
              raw[i] = __ldg(reinterpret_cast<const uint32_t*>(rp + (h >> 1)));
              if (kb + i == 0 || (k >> 4) != (ks[kb + i - 1] >> 4))
                sraw[i] = __ldg(
                    reinterpret_cast<const uint2*>(gse + (size_t)(k >> 4) * H));
            }
          }
#pragma unroll
          for (int i = 0; i < kDepth; ++i) {
            if (kb + i >= nk) break;
            const int kg = ks[kb + i] >> 4;
            if (kg != group) {
              if (group >= 0) flush();
              group = kg;
              float sc[kVec];
              dequant_4_fp8_to_f4(sraw[i].x, sc);
              dequant_4_fp8_to_f4(sraw[i].y, sc + 4);
#pragma unroll
              for (int v = 0; v < kVec; ++v) {
                scale[v] = sc[v] * 16384.0f;
                g[v] = 0.f;
              }
            }
            const float xv = xs[kb + i];
            const uint32_t wraw = raw[i];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const float2 wf = e2m1_byte_to_f2_scaled(wraw >> (b * 8));
              g[2 * b] = fmaf(xv, wf.x, g[2 * b]);
              g[2 * b + 1] = fmaf(xv, wf.y, g[2 * b + 1]);
            }
          }
        }
        if (group >= 0) flush();
      }
    }
    __syncthreads();
  }

  if (!active) return;
  const float rw = (topk_w && valid_e) ? topk_w[r] : 1.f;
  if (w2a.oscale && valid_e) {
    const float* os = w2a.oscale + (size_t)e * H + h;
    const float4 o0 = __ldg(reinterpret_cast<const float4*>(os));
    const float4 o1 = __ldg(reinterpret_cast<const float4*>(os + 4));
    acc[0] *= rw * o0.x;
    acc[1] *= rw * o0.y;
    acc[2] *= rw * o0.z;
    acc[3] *= rw * o0.w;
    acc[4] *= rw * o1.x;
    acc[5] *= rw * o1.y;
    acc[6] *= rw * o1.z;
    acc[7] *= rw * o1.w;
  } else if (topk_w) {
#pragma unroll
    for (int v = 0; v < kVec; ++v) acc[v] *= rw;
  }

  if (S == 1) {
    store4(out + (size_t)r * H + h, acc);
    store4(out + (size_t)r * H + h + 4, acc + 4);
  } else {
    float* p = part + ((size_t)s * R + r) * H + h;
    *reinterpret_cast<float4*>(p) = {acc[0], acc[1], acc[2], acc[3]};
    *reinterpret_cast<float4*>(p + 4) = {acc[4], acc[5], acc[6], acc[7]};
  }
}

template <typename T>
__global__ void off_slice_sum(const float* __restrict__ part,
                              T* __restrict__ out, size_t n4, int S) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  float a[4] = {};
  for (int s = 0; s < S; ++s) {
    const float4 v = reinterpret_cast<const float4*>(part)[(size_t)s * n4 + i];
    a[0] += v.x, a[1] += v.y, a[2] += v.z, a[3] += v.w;
  }
  store4(out + i * 4, a);
}

// ---------------------------------------------------------------------------
// Phase 2B: Zero-Copy SM80+ Pull-after-Push Tensor Core SpMM
// ---------------------------------------------------------------------------
__global__ void off_build_tiles(const int* __restrict__ expert_ids, int R,
                                int E, int* __restrict__ sorted_routes,
                                int* __restrict__ tile_expert,
                                int* __restrict__ tile_start,
                                int* __restrict__ tile_len,
                                int* __restrict__ d_meta) {
  __shared__ int cnt[kMaxTcExperts];
  __shared__ int off[kMaxTcExperts];
  __shared__ int cur[kMaxTcExperts];
  __shared__ int tile_off[kMaxTcExperts];
  __shared__ int s_has_invalid;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int e = tid; e < E; e += blockDim.x) cnt[e] = 0;
  if (tid == 0) s_has_invalid = 0;
  __syncthreads();

  int invalid = 0;
  for (int r = tid; r < R; r += blockDim.x) {
    const int e = expert_ids[r];
    if (e >= 0 && e < E)
      atomicAdd(&cnt[e], 1);
    else
      invalid = 1;
  }
  if (invalid) atomicOr(&s_has_invalid, 1);
  __syncthreads();

  if (warp == 0) {
    int run_r = 0, run_t = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (int base = 0; base < E; base += 32) {
        const int e = base + lane;
        const int c = (e < E) ? cnt[e] : 0;
        const bool take = (pass == 0) ? (c >= 4) : (c >= 1 && c < 4);
        const int cr = take ? c : 0;
        const int ct = take ? ((c + kBM - 1) / kBM) : 0;
        int ir = cr, it = ct;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int ur = __shfl_up_sync(0xFFFFFFFFu, ir, d);
          const int ut = __shfl_up_sync(0xFFFFFFFFu, it, d);
          if (lane >= d) {
            ir += ur;
            it += ut;
          }
        }
        if (e < E && take) {
          const int ro = run_r + ir - cr;
          const int to = run_t + it - ct;
          off[e] = ro;
          cur[e] = ro;
          tile_off[e] = to;
        }
        run_r += __shfl_sync(0xFFFFFFFFu, ir, 31);
        run_t += __shfl_sync(0xFFFFFFFFu, it, 31);
      }
    }
    if (lane == 0) {
      d_meta[0] = run_t;
      d_meta[1] = s_has_invalid;
    }
  }
  __syncthreads();

  for (int r = tid; r < R; r += blockDim.x) {
    const int e = expert_ids[r];
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&cur[e], 1);
      sorted_routes[pos] = r;
    }
  }
  for (int e = tid; e < E; e += blockDim.x) {
    const int c = cnt[e];
    if (c == 0) continue;
    const int t0 = tile_off[e], s0 = off[e], nt = (c + kBM - 1) / kBM;
    for (int j = 0; j < nt; ++j) {
      tile_expert[t0 + j] = e;
      tile_start[t0 + j] = s0 + j * kBM;
      tile_len[t0 + j] = min(kBM, c - j * kBM);
    }
  }
}

template <typename T>
__global__ void off_zero_invalid_routes(const int* __restrict__ expert_ids,
                                        const int* __restrict__ d_meta,
                                        T* __restrict__ out, int R, int E,
                                        int H) {
  if (d_meta[1] == 0) return;
  const int r = blockIdx.x;
  if (r >= R) return;
  const int e = expert_ids[r];
  if (e >= 0 && e < E) return;
  const int h_vec = H >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * H);
  for (int v = threadIdx.x; v < h_vec; v += blockDim.x)
    dst[v] = make_uint4(0u, 0u, 0u, 0u);
}

// Padding indices repeat k_out[0] (guaranteed active with a valid row_loc),
// while tile_nk_real[t] preserves the exact unpadded channel count for
// gather_A.
template <typename T, int BKPad>
__global__ void off_compact_k(
    const T* __restrict__ x, const int* __restrict__ sorted_routes,
    const int* __restrict__ tile_start, const int* __restrict__ tile_len,
    const int* __restrict__ d_meta, int I, int I_pad, bool build_gs_leader,
    uint16_t* __restrict__ tile_k, uint8_t* __restrict__ tile_gs_leader,
    int* __restrict__ tile_nk, int* __restrict__ tile_nk_real) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int start = tile_start[t];
  const int m = tile_len[t];
  const int n_words = (I + 31) >> 5;

  __shared__ int s_routes[kBM];
  __shared__ uint32_t s_bitmap[1024];
  __shared__ int s_word_off[1024];
  __shared__ int s_nk;

  if (tid < m) s_routes[tid] = sorted_routes[start + tid];
  for (int w = tid; w < n_words; w += 256) s_bitmap[w] = 0u;
  if (tid == 0) s_nk = 0;
  __syncthreads();

  const int n_vec = I >> 3;
  const int n_vec_pad = (n_vec + 31) & ~31;
  for (int r_i = warp; r_i < m; r_i += 8) {
    const uint4* xr =
        reinterpret_cast<const uint4*>(x + (size_t)s_routes[r_i] * I);
    for (int v = lane; v < n_vec_pad; v += 32) {
      uint32_t m8 = 0u;
      if (v < n_vec) {
        const uint4 u = __ldg(xr + v);
        if ((u.x | u.y | u.z | u.w) != 0u) {
          if (u.x & 0x7FFFu) m8 |= 1u;
          if (u.x & 0x7FFF0000u) m8 |= 2u;
          if (u.y & 0x7FFFu) m8 |= 4u;
          if (u.y & 0x7FFF0000u) m8 |= 8u;
          if (u.z & 0x7FFFu) m8 |= 16u;
          if (u.z & 0x7FFF0000u) m8 |= 32u;
          if (u.w & 0x7FFFu) m8 |= 64u;
          if (u.w & 0x7FFF0000u) m8 |= 128u;
        }
      }
      uint32_t wbits = m8 << ((v & 3) << 3);
      wbits |= __shfl_xor_sync(0xFFFFFFFFu, wbits, 1);
      wbits |= __shfl_xor_sync(0xFFFFFFFFu, wbits, 2);
      if ((lane & 3) == 0 && v < n_vec && wbits != 0u)
        atomicOr(&s_bitmap[v >> 2], wbits);
    }
  }
  __syncthreads();

  if (warp == 0) {
    int running = 0;
    for (int base = 0; base < n_words; base += 32) {
      const int widx = base + lane;
      const int pc = (widx < n_words) ? __popc(s_bitmap[widx]) : 0;
      int inc = pc;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xFFFFFFFFu, inc, d);
        if (lane >= d) inc += up;
      }
      if (widx < n_words) s_word_off[widx] = running + inc - pc;
      running += __shfl_sync(0xFFFFFFFFu, inc, 31);
    }
    if (lane == 0) s_nk = running;
  }
  __syncthreads();

  const int nk = s_nk;
  const int nk_pad = (nk + BKPad - 1) & ~(BKPad - 1);
  if (tid == 0) {
    tile_nk[t] = nk_pad;
    tile_nk_real[t] = nk;
  }
  if (nk == 0) return;

  uint16_t* k_out = tile_k + (size_t)t * I_pad;
  for (int w = tid; w < n_words; w += 256) {
    uint32_t bits = s_bitmap[w];
    int pos = s_word_off[w];
    const int base_k = w << 5;
    while (bits) {
      const int b = __ffs(bits) - 1;
      bits &= bits - 1;
      k_out[pos++] = static_cast<uint16_t>(base_k + b);
    }
  }
  __syncthreads();

  const uint16_t pad_k = k_out[0];
  for (int p = nk + tid; p < nk_pad; p += 256) k_out[p] = pad_k;

  if constexpr (BKPad == 32) {
    if (build_gs_leader) {
      __syncthreads();
      uint8_t* gs_out = tile_gs_leader + (size_t)t * I_pad;
      const int n_blks = nk_pad >> 5;
      for (int blk = warp; blk < n_blks; blk += 8) {
        const int k_base = blk << 5;
        const int g = static_cast<int>(k_out[k_base + lane]) >> 4;
        const int prev_g = __shfl_up_sync(0xFFFFFFFFu, g, 1);
        const bool is_new = (lane == 0) || (g != prev_g);
        const uint32_t new_mask = __ballot_sync(0xFFFFFFFFu, is_new);
        const uint32_t upto_me =
            new_mask & ((lane == 31) ? 0xFFFFFFFFu : ((1u << (lane + 1)) - 1u));
        gs_out[k_base + lane] = static_cast<uint8_t>(31 - __clz(upto_me));
      }
    }
  }
}

template <typename T>
__global__ void off_gather_A(
    const T* __restrict__ x, const int* __restrict__ sorted_routes,
    const int* __restrict__ tile_start, const int* __restrict__ tile_len,
    const int* __restrict__ tile_nk, const int* __restrict__ tile_nk_real,
    const int* __restrict__ d_meta, const uint16_t* __restrict__ tile_k,
    T* __restrict__ tile_A, int I, int I_pad) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;
  const int nk_pad = tile_nk[t];
  const int nk_real = tile_nk_real[t];
  const int n_k16 = nk_pad >> 4;
  const int chunk = blockIdx.y;
  if (chunk >= n_k16) return;

  const int tid = threadIdx.x;
  const int start = tile_start[t];
  const int m = tile_len[t];
  __shared__ int s_routes[kBM];
  __shared__ uint16_t s_k[16];
  if (tid < m) s_routes[tid] = sorted_routes[start + tid];
  __syncthreads();

  const uint16_t* tk = tile_k + (size_t)t * I_pad;
  T* A_out = tile_A + (size_t)t * I_pad * kBM;

  const int c = tid & 7;
  const int r_i = tid >> 3;
  const uint16_t* xr =
      (r_i < m)
          ? (reinterpret_cast<const uint16_t*>(x) + (size_t)s_routes[r_i] * I)
          : nullptr;
  for (int blk = chunk; blk < n_k16; blk += gridDim.y) {
    if (tid < 16) s_k[tid] = __ldg(tk + blk * 16 + tid);
    __syncthreads();
    uint16_t u0 = 0, u1 = 0;
    if (r_i < m) {
      const int p0 = blk * 16 + 2 * c;
      const bool v0 = p0 < nk_real;
      const bool v1 = (p0 + 1) < nk_real;
      const int k0 = static_cast<int>(s_k[2 * c]);
      const int k1 = static_cast<int>(s_k[2 * c + 1]);
      if (v0) u0 = __ldg(xr + k0);
      if (v1) u1 = __ldg(xr + k1);
    }
    reinterpret_cast<uint32_t*>(A_out + (size_t)blk * (kBM * 16))[tid] =
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
    __syncthreads();
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr,
                                               const void* gmem_ptr) {
  const uint32_t smem_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr),
               "l"(gmem_ptr));
}
__device__ __forceinline__ void load_16b_dev_or_host(void* smem_ptr,
                                                     const void* ptr,
                                                     bool is_device) {
  if (is_device) {
    cp_async_cg_16(smem_ptr, ptr);
  } else {
    *reinterpret_cast<uint4*>(smem_ptr) =
        __ldg(reinterpret_cast<const uint4*>(ptr));
  }
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1,
                                            uint32_t& r2, uint32_t& r3,
                                            const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t& r2, uint32_t& r3,
                                                  const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a));
}
template <typename T>
__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2,
                                             float& d3, uint32_t a0,
                                             uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint32_t b0,
                                             uint32_t b1);
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <>
__device__ __forceinline__ void mma_m16n8k16<half>(float& d0, float& d1,
                                                   float& d2, float& d3,
                                                   uint32_t a0, uint32_t a1,
                                                   uint32_t a2, uint32_t a3,
                                                   uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz(int row, int ch) { return ch ^ (row & 7); }
#endif

template <typename T, int F>
__global__ void __launch_bounds__(kThreads, 4)
    off_tc_spmm(OffloadW2Args w2a, const uint16_t* __restrict__ tile_k,
                const uint8_t* __restrict__ tile_gs_leader,
                const T* __restrict__ tile_A, const float* __restrict__ topk_w,
                const int* __restrict__ sorted_routes,
                const int* __restrict__ tile_expert,
                const int* __restrict__ tile_start,
                const int* __restrict__ tile_len,
                const int* __restrict__ tile_nk, const int* __restrict__ d_meta,
                T* __restrict__ out, int I, int I_pad, int H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using C = Cvt<T>;
  using T2 = typename C::T2;
  constexpr int kBK = (F == kActDtype) ? 16 : 32;
  constexpr int kSubSteps = kBK / 16;

  const int t = blockIdx.y;
  if (t >= d_meta[0]) return;

  const int nk = tile_nk[t];
  const int m = tile_len[t];
  const int start = tile_start[t];
  const int h_base = blockIdx.x * kBN;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (nk == 0) {
    for (int r_i = warp; r_i < m; r_i += 4) {
      const int route = sorted_routes[start + r_i];
      if (lane < 16)
        reinterpret_cast<uint4*>(out + (size_t)route * H + h_base)[lane] =
            make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  const int e = tile_expert[t];
  const int n_steps = nk / kBK;
  const uint16_t* tk = tile_k + (size_t)t * I_pad;
  const uint8_t* tgs =
      (F == kNvfp4) ? (tile_gs_leader + (size_t)t * I_pad) : nullptr;
  const T* tA = tile_A + (size_t)t * I_pad * kBM;

  __shared__ alignas(16) T s_A[kStages][kSubSteps][kBM][16];
  __shared__ alignas(16) T s_B[F == kActDtype ? kStages : 1][16][kBN];
  __shared__ alignas(16)
      uint8_t s_wraw[F >= kFp8 ? kStages : 1][kBK]
                    [F == kFp8 ? kBN : (F == kNvfp4 ? kBN / 2 : 1)];
  __shared__ alignas(16)
      uint8_t s_gsraw[F == kNvfp4 ? kStages : 1][kBK][F == kNvfp4 ? kBN : 1];
  __shared__ alignas(16) T s_gs_t[F == kNvfp4 ? kBK : 1][F == kNvfp4 ? kBN : 1];
  __shared__ uint8_t s_lead[F == kNvfp4 ? kStages : 1][kBK];
  __shared__ uint32_t s_fp4_lut[F == kNvfp4 ? 256 : 1];

  if constexpr (F == kNvfp4) init_fp4_lut<T>(s_fp4_lut, tid);

  float acc[4][4] = {};

  auto issue_stage = [&](int step, int st) {
  #pragma unroll
    for (int sub = 0; sub < kSubSteps; ++sub) {
      const int k16_blk = step * kSubSteps + sub;
      const T* srcA = tA + (size_t)k16_blk * (kBM * 16);
      if (tid < 32) {
        const int ar = tid >> 1, ac = (tid & 1) << 3;
        cp_async_cg_16(&s_A[st][sub][ar][ac], srcA + tid * 8);
      }
    }
    if constexpr (F == kActDtype) {
      const int r0 = tid >> 4, c0 = tid & 15, r1 = r0 + 8;
      const int k0 = static_cast<int>(__ldg(tk + step * 16 + r0));
      const int k1 = static_cast<int>(__ldg(tk + step * 16 + r1));
      bool dev0 = true, dev1 = true;
      const uint8_t* p0 = resolve_row(w2a, e, I, k0, dev0);
      const uint8_t* p1 = resolve_row(w2a, e, I, k1, dev1);
      const size_t col_off = (size_t)(h_base + c0 * 8) * sizeof(T);
      load_16b_dev_or_host(&s_B[st][r0][swz(r0, c0) * 8], p0 + col_off, dev0);
      load_16b_dev_or_host(&s_B[st][r1][swz(r1, c0) * 8], p1 + col_off, dev1);
    } else if constexpr (F == kFp8) {
      const int r0 = tid >> 3, hc = tid & 7, r1 = r0 + 16;
      const int k0 = static_cast<int>(__ldg(tk + step * 32 + r0));
      const int k1 = static_cast<int>(__ldg(tk + step * 32 + r1));
      bool dev0 = true, dev1 = true;
      const uint8_t* p0 = resolve_row(w2a, e, I, k0, dev0);
      const uint8_t* p1 = resolve_row(w2a, e, I, k1, dev1);
      const size_t col_off = (size_t)(h_base + hc * 16);
      load_16b_dev_or_host(&s_wraw[st][r0][hc * 16], p0 + col_off, dev0);
      load_16b_dev_or_host(&s_wraw[st][r1][hc * 16], p1 + col_off, dev1);
    } else {
      const uint8_t* gs_e = w2a.gscale + (size_t)e * (I >> 4) * H + h_base;
      {
        const int wrow = tid >> 2, wc = tid & 3;
        const int wk = static_cast<int>(__ldg(tk + step * 32 + wrow));
        bool dev = true;
        const uint8_t* wp = resolve_row(w2a, e, I, wk, dev);
        load_16b_dev_or_host(&s_wraw[st][wrow][wc * 16],
                             wp + (h_base >> 1) + wc * 16, dev);
      }
      const int r0 = tid >> 3, hc = tid & 7;
  #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + h * 16;
        const uint8_t lead = __ldg(tgs + step * 32 + row);
        if (hc == 0) s_lead[st][row] = lead;
        if (lead == row) {
          const int g = static_cast<int>(__ldg(tk + step * 32 + row)) >> 4;
          cp_async_cg_16(&s_gsraw[st][row][hc * 16],
                         gs_e + (size_t)g * H + hc * 16);
        }
      }
    }
    cp_async_commit();
  };

  issue_stage(0, 0);
  if (n_steps > 1) issue_stage(1, 1);

  const int warp_chunk = warp * 4;
  for (int step = 0; step < n_steps; ++step) {
    const int st = step % kStages;
    if (step + 2 < n_steps) {
      issue_stage(step + 2, (step + 2) % kStages);
      cp_async_wait<2>();
    } else if (step + 1 < n_steps) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    if constexpr (F == kNvfp4) {
      const int r0 = tid >> 3, hc = tid & 7;
  #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = r0 + h * 16;
        if (s_lead[st][row] == row) {
          const uint4 sraw =
              *reinterpret_cast<const uint4*>(&s_gsraw[st][row][hc * 16]);
          T2 s0, s1, s2, s3, s4, s5, s6, s7;
          dequant_4_fp8_to_T2<T>(sraw.x, s0, s1);
          dequant_4_fp8_to_T2<T>(sraw.y, s2, s3);
          dequant_4_fp8_to_T2<T>(sraw.z, s4, s5);
          dequant_4_fp8_to_T2<T>(sraw.w, s6, s7);
          const uint4 slo = {*reinterpret_cast<uint32_t*>(&s0),
                             *reinterpret_cast<uint32_t*>(&s1),
                             *reinterpret_cast<uint32_t*>(&s2),
                             *reinterpret_cast<uint32_t*>(&s3)};
          const uint4 shi = {*reinterpret_cast<uint32_t*>(&s4),
                             *reinterpret_cast<uint32_t*>(&s5),
                             *reinterpret_cast<uint32_t*>(&s6),
                             *reinterpret_cast<uint32_t*>(&s7)};
          *reinterpret_cast<uint4*>(&s_gs_t[row][hc * 16 + 0]) = slo;
          *reinterpret_cast<uint4*>(&s_gs_t[row][hc * 16 + 8]) = shi;
        }
      }
      __syncthreads();
    }

  #pragma unroll
    for (int sub = 0; sub < kSubSteps; ++sub) {
      if constexpr (F == kFp8) {
        const int r = tid >> 3, hc = tid & 7;
        const uint4 raw =
            *reinterpret_cast<const uint4*>(&s_wraw[st][sub * 16 + r][hc * 16]);
        T2 b0, b1, b2, b3, b4, b5, b6, b7;
        dequant_4_fp8_to_T2<T>(raw.x, b0, b1);
        dequant_4_fp8_to_T2<T>(raw.y, b2, b3);
        dequant_4_fp8_to_T2<T>(raw.z, b4, b5);
        dequant_4_fp8_to_T2<T>(raw.w, b6, b7);
        const uint4 olo = {*reinterpret_cast<uint32_t*>(&b0),
                           *reinterpret_cast<uint32_t*>(&b1),
                           *reinterpret_cast<uint32_t*>(&b2),
                           *reinterpret_cast<uint32_t*>(&b3)};
        const uint4 ohi = {*reinterpret_cast<uint32_t*>(&b4),
                           *reinterpret_cast<uint32_t*>(&b5),
                           *reinterpret_cast<uint32_t*>(&b6),
                           *reinterpret_cast<uint32_t*>(&b7)};
        *reinterpret_cast<uint4*>(&s_B[0][r][swz(r, hc * 2) * 8]) = olo;
        *reinterpret_cast<uint4*>(&s_B[0][r][swz(r, hc * 2 + 1) * 8]) = ohi;
        __syncthreads();
      } else if constexpr (F == kNvfp4) {
        const int r = tid >> 3, hc = tid & 7;
        const int row = sub * 16 + r;
        const int lead = static_cast<int>(s_lead[st][row]);
        const uint2 wraw =
            *reinterpret_cast<const uint2*>(&s_wraw[st][row][hc * 8]);
        const uint4 slo =
            *reinterpret_cast<const uint4*>(&s_gs_t[lead][hc * 16 + 0]);
        const uint4 shi =
            *reinterpret_cast<const uint4*>(&s_gs_t[lead][hc * 16 + 8]);
        const T2* sc_lo = reinterpret_cast<const T2*>(&slo);
        const T2* sc_hi = reinterpret_cast<const T2*>(&shi);
        uint4 olo, ohi;
        T2* ol = reinterpret_cast<T2*>(&olo);
        T2* oh = reinterpret_cast<T2*>(&ohi);
  #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint32_t p_lo = s_fp4_lut[(wraw.x >> (b * 8)) & 0xFFu];
          const uint32_t p_hi = s_fp4_lut[(wraw.y >> (b * 8)) & 0xFFu];
          ol[b] = C::mul2(*reinterpret_cast<const T2*>(&p_lo), sc_lo[b]);
          oh[b] = C::mul2(*reinterpret_cast<const T2*>(&p_hi), sc_hi[b]);
        }
        *reinterpret_cast<uint4*>(&s_B[0][r][swz(r, hc * 2) * 8]) = olo;
        *reinterpret_cast<uint4*>(&s_B[0][r][swz(r, hc * 2 + 1) * 8]) = ohi;
        __syncthreads();
      }

      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, &s_A[st][sub][lane & 15][(lane >> 4) << 3]);

      const int b_row = lane & 15;
      const int b_st = (F == kActDtype) ? st : 0;
  #pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        const int ch = warp_chunk + pair * 2 + (lane >> 4);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1,
                          &s_B[b_st][b_row][swz(b_row, ch) * 8]);
        mma_m16n8k16<T>(acc[pair * 2][0], acc[pair * 2][1], acc[pair * 2][2],
                        acc[pair * 2][3], a0, a1, a2, a3, b0_0, b1_0);
        mma_m16n8k16<T>(acc[pair * 2 + 1][0], acc[pair * 2 + 1][1],
                        acc[pair * 2 + 1][2], acc[pair * 2 + 1][3], a0, a1, a2,
                        a3, b0_1, b1_1);
      }
      __syncthreads();
    }
  }

  const int gid = lane >> 2;
  const int tg = lane & 3;
  const int route0 = (gid < m) ? sorted_routes[start + gid] : -1;
  const int route1 = (gid + 8 < m) ? sorted_routes[start + gid + 8] : -1;
  const float tw0 = (route0 >= 0 && topk_w) ? __ldg(topk_w + route0) : 1.f;
  const float tw1 = (route1 >= 0 && topk_w) ? __ldg(topk_w + route1) : 1.f;
  const float* os_e =
      w2a.oscale ? (w2a.oscale + (size_t)e * H + h_base) : nullptr;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col = warp * 32 + ni * 8 + tg * 2;
    float s0 = 1.f, s1 = 1.f;
    if (os_e) {
      const float2 sc = __ldg(reinterpret_cast<const float2*>(os_e + col));
      s0 = sc.x;
      s1 = sc.y;
    }
    if (route0 >= 0)
      *reinterpret_cast<T2*>(out + (size_t)route0 * H + h_base + col) =
          C::from_floats(acc[ni][0] * (s0 * tw0), acc[ni][1] * (s1 * tw0));
    if (route1 >= 0)
      *reinterpret_cast<T2*>(out + (size_t)route1 * H + h_base + col) =
          C::from_floats(acc[ni][2] * (s0 * tw1), acc[ni][3] * (s1 * tw1));
  }
#endif
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

template <typename T, int F>
void launch_compute(T* out, const T* x, const OffloadW2Args& w2a,
                    const int* expert_ids, const float* topk_w, uint8_t* ws,
                    size_t ws_rem, int R, int E, int I, int H,
                    int direct_slices, cudaStream_t stream) {
  if (direct_slices == 0) {
    constexpr int kBK = (F == kActDtype) ? 16 : 32;
    const int mt = std::min(R, R / kBM + E);
    const int I_pad = (I + kBK - 1) & ~(kBK - 1);

    size_t off = 0;
    auto* sorted_routes = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)R * sizeof(int));
    auto* tile_expert = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)mt * sizeof(int));
    auto* tile_start = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)mt * sizeof(int));
    auto* tile_len = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)mt * sizeof(int));
    auto* tile_nk = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)mt * sizeof(int));
    auto* tile_nk_real = reinterpret_cast<int*>(ws + off);
    off += align256((size_t)mt * sizeof(int));
    auto* d_meta = reinterpret_cast<int*>(ws + off);
    off += align256(2u * sizeof(int));
    auto* tile_k = reinterpret_cast<uint16_t*>(ws + off);
    off += align256((size_t)mt * I_pad * sizeof(uint16_t));
    uint8_t* tile_gs_leader = nullptr;
    if constexpr (F == kNvfp4) {
      tile_gs_leader = ws + off;
      off += align256((size_t)mt * I_pad * sizeof(uint8_t));
    }
    auto* tile_A = reinterpret_cast<T*>(ws + off);
    off += align256((size_t)mt * I_pad * kBM * sizeof(T));
    STD_TORCH_CHECK(ws_rem >= off, "moe_offload_down: TC workspace too small");

    off_build_tiles<<<1, 512, 0, stream>>>(expert_ids, R, E, sorted_routes,
                                           tile_expert, tile_start, tile_len,
                                           d_meta);
    off_zero_invalid_routes<T>
        <<<R, 256, 0, stream>>>(expert_ids, d_meta, out, R, E, H);
    off_compact_k<T, kBK><<<mt, 256, 0, stream>>>(
        x, sorted_routes, tile_start, tile_len, d_meta, I, I_pad, (F == kNvfp4),
        tile_k, tile_gs_leader, tile_nk, tile_nk_real);
    off_gather_A<T><<<dim3(mt, 8), 128, 0, stream>>>(
        x, sorted_routes, tile_start, tile_len, tile_nk, tile_nk_real, d_meta,
        tile_k, tile_A, I, I_pad);
    off_tc_spmm<T, F><<<dim3(H / kBN, mt), kThreads, 0, stream>>>(
        w2a, tile_k, tile_gs_leader, tile_A, topk_w, sorted_routes, tile_expert,
        tile_start, tile_len, tile_nk, d_meta, out, I, I_pad, H);
  } else {
    const int S = direct_slices;
    float* part = nullptr;
    if (S > 1) {
      const size_t part_bytes = (size_t)S * R * H * sizeof(float);
      STD_TORCH_CHECK(ws_rem >= part_bytes,
                      "moe_offload_down: direct partials workspace too small");
      part = reinterpret_cast<float*>(ws);
    }
    const int nb = (H + kThreads * kVec - 1) / (kThreads * kVec);
    const int HB = (((H + nb - 1) / nb + kVec - 1) / kVec) * kVec;
    const int W = (((I + S - 1) / S + kVec - 1) / kVec) * kVec;
    off_route_down<T, F><<<dim3(R, nb, S), kThreads, 0, stream>>>(
        x, w2a, expert_ids, topk_w, out, part, R, E, I, H, HB, S, W);
    if (S > 1) {
      const size_t n4 = (size_t)R * H / 4;
      off_slice_sum<T><<<(n4 + 255) / 256, 256, 0, stream>>>(part, out, n4, S);
    }
  }
}

template <typename T>
void dispatch_compute(int fmt, T* out, const T* x, const OffloadW2Args& w2a,
                      const int* expert_ids, const float* topk_w, uint8_t* ws,
                      size_t ws_rem, int R, int E, int I, int H,
                      int direct_slices, cudaStream_t stream) {
  if (fmt == kActDtype)
    launch_compute<T, kActDtype>(out, x, w2a, expert_ids, topk_w, ws, ws_rem, R,
                                 E, I, H, direct_slices, stream);
  else if (fmt == kFp8)
    launch_compute<T, kFp8>(out, x, w2a, expert_ids, topk_w, ws, ws_rem, R, E,
                            I, H, direct_slices, stream);
  else
    launch_compute<T, kNvfp4>(out, x, w2a, expert_ids, topk_w, ws, ws_rem, R, E,
                              I, H, direct_slices, stream);
}

}  // namespace moe_offload_down
}  // namespace vllm

void moe_offload_down(
    torch::stable::Tensor& out, const torch::stable::Tensor& x,
    const torch::stable::Tensor& host_w2t,
    const std::optional<torch::stable::Tensor>& w2_group_scale,
    const std::optional<torch::stable::Tensor>& w2_out_scale,
    const torch::stable::Tensor& expert_ids,
    const std::optional<torch::stable::Tensor>& topk_weights,
    torch::stable::Tensor& gpu_cache, torch::stable::Tensor& gpu_miss_buf,
    torch::stable::Tensor& row_slot, torch::stable::Tensor& slot_row,
    torch::stable::Tensor& cache_state, torch::stable::Tensor& workspace,
    int64_t direct_slices) {
  using namespace vllm::moe_offload_down;
  using ST = torch::headeronly::ScalarType;

  const int64_t R64 = x.size(0);
  const int64_t I64 = x.size(1);
  const int64_t E64 = host_w2t.size(0);
  const int64_t H64 = out.size(1);
  const int64_t n64 = E64 * I64;
  const ST st = x.scalar_type();
  STD_TORCH_CHECK(st == ST::BFloat16 || st == ST::Half,
                  "moe_offload_down: bf16 or fp16 activations required");
  STD_TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && out.dim() == 2 &&
                      out.is_contiguous() && out.size(0) == R64 &&
                      out.scalar_type() == st && host_w2t.dim() == 3 &&
                      host_w2t.is_contiguous() && host_w2t.size(1) == I64 &&
                      E64 > 0 && I64 > 0 && I64 <= 32768 && I64 % kVec == 0 &&
                      H64 > 0 && H64 % kVec == 0 && n64 > 0 &&
                      n64 < (1LL << 29),
                  "moe_offload_down: unsupported shapes or layouts");

  int fmt = kActDtype;
  size_t row_bytes = 0;
  if (host_w2t.scalar_type() == st) {
    STD_TORCH_CHECK(!w2_group_scale && host_w2t.size(2) == H64,
                    "moe_offload_down: w2t shape mismatch");
    fmt = kActDtype;
    row_bytes = static_cast<size_t>(H64) * 2;
  } else if (host_w2t.scalar_type() == ST::Float8_e4m3fn) {
    STD_TORCH_CHECK(!w2_group_scale && host_w2t.size(2) == H64,
                    "moe_offload_down: FP8 w2t shape mismatch");
    fmt = kFp8;
    row_bytes = static_cast<size_t>(H64);
  } else if (host_w2t.scalar_type() == ST::Byte) {
    STD_TORCH_CHECK(
        w2_group_scale && host_w2t.size(2) * 2 == H64 && I64 % 16 == 0 &&
            w2_group_scale->dim() == 3 && w2_group_scale->is_contiguous() &&
            w2_group_scale->scalar_type() == ST::Float8_e4m3fn &&
            w2_group_scale->size(0) == E64 &&
            w2_group_scale->size(1) == I64 / 16 &&
            w2_group_scale->size(2) == H64,
        "moe_offload_down: NVFP4 w2t/w2_group_scale shape mismatch");
    fmt = kNvfp4;
    row_bytes = static_cast<size_t>(H64 / 2);
  } else {
    STD_TORCH_CHECK(false, "moe_offload_down: unsupported host_w2t dtype");
  }
  STD_TORCH_CHECK(row_bytes % 16 == 0,
                  "moe_offload_down: row byte width must be a multiple of 16");
  STD_TORCH_CHECK(
      !w2_out_scale ||
          (w2_out_scale->dim() == 2 && w2_out_scale->is_contiguous() &&
           w2_out_scale->scalar_type() == ST::Float &&
           w2_out_scale->size(0) == E64 && w2_out_scale->size(1) == H64),
      "moe_offload_down: w2_out_scale must be contiguous fp32 [E, H]");
  STD_TORCH_CHECK(expert_ids.scalar_type() == ST::Int &&
                      expert_ids.is_contiguous() && expert_ids.numel() == R64,
                  "moe_offload_down: expert_ids must be contiguous int32 [R]");
  STD_TORCH_CHECK(!topk_weights || (topk_weights->scalar_type() == ST::Float &&
                                    topk_weights->is_contiguous() &&
                                    topk_weights->numel() == R64),
                  "moe_offload_down: topk_weights must be contiguous fp32 [R]");

  const int cap = static_cast<int>(gpu_cache.size(0));
  const int miss_cap = static_cast<int>(gpu_miss_buf.size(0));
  STD_TORCH_CHECK(
      gpu_cache.dim() == 2 && gpu_cache.is_contiguous() &&
          gpu_cache.scalar_type() == ST::Byte &&
          static_cast<size_t>(gpu_cache.size(1)) == row_bytes &&
          gpu_miss_buf.dim() == 2 && gpu_miss_buf.is_contiguous() &&
          gpu_miss_buf.scalar_type() == ST::Byte && miss_cap >= 1 &&
          static_cast<size_t>(gpu_miss_buf.size(1)) == row_bytes,
      "moe_offload_down: gpu_cache/gpu_miss_buf must be contiguous uint8 "
      "[rows, row_bytes]");
  STD_TORCH_CHECK(
      row_slot.is_contiguous() && row_slot.scalar_type() == ST::Int &&
          row_slot.numel() == n64 && slot_row.is_contiguous() &&
          slot_row.scalar_type() == ST::Int &&
          slot_row.numel() >= std::max(cap, 1) && cache_state.is_contiguous() &&
          cache_state.scalar_type() == ST::Int && cache_state.numel() == 2 &&
          workspace.dim() == 1 && workspace.is_contiguous() &&
          workspace.scalar_type() == ST::Byte,
      "moe_offload_down: invalid cache metadata or workspace");

  const int R = static_cast<int>(R64);
  const int E = static_cast<int>(E64);
  const int I = static_cast<int>(I64);
  const int H = static_cast<int>(H64);
  const int n = static_cast<int>(n64);
  STD_TORCH_CHECK(direct_slices >= 0, "moe_offload_down: direct_slices < 0");
  if (direct_slices == 0) {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                           x.get_device_index());
    STD_TORCH_CHECK(H % kBN == 0 && E <= kMaxTcExperts && cc_major >= 8,
                    "moe_offload_down: TC path requires SM80+, H % 128 == 0, "
                    "and E <= 1024");
  }
  if (R == 0) return;

  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                         x.get_device_index());

  auto* ws_base = reinterpret_cast<uint8_t*>(workspace.data_ptr());
  const size_t ws_total = static_cast<size_t>(workspace.size(0));
  size_t off = 0;
  auto* need_p = ws_base + off;
  off += align256(static_cast<size_t>(n));
  auto* row_loc_p = reinterpret_cast<int*>(ws_base + off);
  off += align256(static_cast<size_t>(n) * sizeof(int));
  auto* miss_q_p = reinterpret_cast<int*>(ws_base + off);
  off += align256(static_cast<size_t>(n) * sizeof(int));
  auto* miss_dst_p = reinterpret_cast<int*>(ws_base + off);
  off += align256(static_cast<size_t>(n) * sizeof(int));
  auto* step_cnt_p = reinterpret_cast<int*>(ws_base + off);
  off += align256(4u * sizeof(int));
  STD_TORCH_CHECK(ws_total >= off,
                  "moe_offload_down: pull workspace too small");

  const int* eids = reinterpret_cast<const int*>(expert_ids.const_data_ptr());
  const float* tw =
      topk_weights
          ? reinterpret_cast<const float*>(topk_weights->const_data_ptr())
          : nullptr;
  auto* cache_p = reinterpret_cast<uint8_t*>(gpu_cache.data_ptr());
  auto* miss_p = reinterpret_cast<uint8_t*>(gpu_miss_buf.data_ptr());
  const auto* host_p =
      reinterpret_cast<const uint8_t*>(host_w2t.const_data_ptr());

  cudaMemsetAsync(need_p, 0, n, stream);
  off_reset_step<<<1, 32, 0, stream>>>(step_cnt_p);
  off_mark<<<dim3(((I >> 3) + 127) / 128, R), 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(x.const_data_ptr()), eids, need_p, R, E,
      I);
  const int n_vec8 = (n + 7) / 8;
  off_list_zero_copy<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(
      need_p, reinterpret_cast<int*>(row_slot.data_ptr()),
      reinterpret_cast<int*>(slot_row.data_ptr()), row_loc_p, miss_q_p,
      miss_dst_p, step_cnt_p, reinterpret_cast<int*>(cache_state.data_ptr()), n,
      cap, miss_cap);
  off_pull_misses<<<4 * sms, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(host_p), reinterpret_cast<uint4*>(cache_p),
      reinterpret_cast<uint4*>(miss_p), miss_q_p, miss_dst_p, step_cnt_p,
      static_cast<int>(row_bytes / 16));

  const OffloadW2Args w2a{
      host_p,
      cache_p,
      miss_p,
      row_loc_p,
      w2_group_scale
          ? reinterpret_cast<const uint8_t*>(w2_group_scale->const_data_ptr())
          : nullptr,
      w2_out_scale
          ? reinterpret_cast<const float*>(w2_out_scale->const_data_ptr())
          : nullptr,
      row_bytes,
  };
  if (st == ST::BFloat16) {
    dispatch_compute<__nv_bfloat16>(
        fmt, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), w2a, eids,
        tw, ws_base + off, ws_total - off, R, E, I, H,
        static_cast<int>(direct_slices), stream);
  } else {
    dispatch_compute<half>(fmt, reinterpret_cast<half*>(out.data_ptr()),
                           reinterpret_cast<const half*>(x.const_data_ptr()),
                           w2a, eids, tw, ws_base + off, ws_total - off, R, E,
                           I, H, static_cast<int>(direct_slices), stream);
  }
}
