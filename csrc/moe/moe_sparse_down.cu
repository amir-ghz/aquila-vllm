// Down-projection of MoE experts whose activation leaves most entries at
// exactly zero (ReLU^2): for every route r (token * topk + j) of expert e,
//   out[r, :] = w[r] * oscale[e, :] * sum_k x[r, k] * w2[e, :, k]
// where w = router weight (or 1) and oscale = optional per-channel/expert
// output scale (or 1). Only the w2 columns of channels that are nonzero are
// read. w2t is w2 stored channel-major, [E, I, H]: in the activation dtype
// (BF16/FP16), FP8 E4M3, or NVFP4 ([E, I, H / 2] uint8 packed along H with
// [E, I / 16, H] E4M3 group scales).
//
// Adaptive dispatch (stateless workspace):
// - Direct path (workspace is fp32 [S, R, H]): route_down assigns one CTA per
//   (route, hidden block, channel slice); slice_sum adds slices in order.
// - Tensor Core path (SM80+, workspace is 1D uint8): groups routes by expert
//   into <=16-route tiles in 2-bucket LPT order, compacts each tile's union of
//   active channels, gathers tile activations, and streams live w2 rows once
//   through a 3-stage cp.async pipeline into mma.m16n8k16.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "moe_ops.h"
#include "torch_utils.h"

namespace vllm {
namespace moe_sparse_down {

constexpr int kVec = 8;        // hidden elements per thread (direct path)
constexpr int kThreads = 128;  // 4 warps
constexpr int kDepth = 8;      // weight rows in flight per thread (direct path)
constexpr int kWindow = 1024;  // channels scanned per window (direct path)

constexpr int kBM = 16;   // routes per expert tile (TC path)
constexpr int kBN = 128;  // hidden cols per CTA (TC path)
constexpr int kStages = 3;
constexpr int kMaxTcExperts = 1024;

enum W2Format { kActDtype = 0, kFp8 = 1, kNvfp4 = 2 };

struct W2Args {
  const void* w;          // [E, I, H] or [E, I, H / 2] bytes for NVFP4
  const uint8_t* gscale;  // NVFP4: [E, I / 16, H] e4m3
  const float* oscale;    // [E, H] fp32 or null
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

// Exact SM80+ E4M3 -> FP16x2 conversion for every finite E4M3 value (zeros,
// all subnormals 2^-9..7*2^-9, and normals up to 448). FP16 mul never flushes
// subnormals, avoiding BF16/FP32 FTZ pitfalls and activation rescaling limits.
__device__ __forceinline__ half2 e4m3x2_to_fp162(uint32_t pair_hi) {
  const uint32_t raw = (pair_hi & 0x80008000u) | ((pair_hi & 0x7F007F00u) >> 1);
  constexpr uint32_t kScale2p8 = 0x5C005C00u;  // (256.0h, 256.0h)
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
  // Maps two 4-bit E2M1 nibbles in the low byte of b to exact FP16 * 2^-14
  // and converts to FP32 without FTZ (FP16 0x0200 -> FP32 normal 2^-15).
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

template <typename T, int F>
struct W2Rows;

template <typename T>
struct W2Rows<T, kActDtype> {
  using Raw = uint4;
  const T* p;
  int H;
  __device__ W2Rows(const W2Args& a, int e, int I, int H_, int h)
      : p(reinterpret_cast<const T*>(a.w) + (size_t)e * I * H_ + h), H(H_) {}
  __device__ Raw load(int k) const {
    return __ldg(reinterpret_cast<const uint4*>(p + (size_t)k * H));
  }
  static __device__ void decode(const Raw& r, float* o) {
    const auto* t = reinterpret_cast<const typename Cvt<T>::T2*>(&r);
#pragma unroll
    for (int v = 0; v < kVec; v += 2) {
      const float2 f = Cvt<T>::to_float2(t[v / 2]);
      o[v] = f.x;
      o[v + 1] = f.y;
    }
  }
};

template <typename T>
struct W2Rows<T, kFp8> {
  using Raw = uint2;
  const uint8_t* p;
  int H;
  __device__ W2Rows(const W2Args& a, int e, int I, int H_, int h)
      : p(reinterpret_cast<const uint8_t*>(a.w) + (size_t)e * I * H_ + h),
        H(H_) {}
  __device__ Raw load(int k) const {
    return __ldg(reinterpret_cast<const uint2*>(p + (size_t)k * H));
  }
  static __device__ void decode(const Raw& r, float* o) {
    dequant_4_fp8_to_f4(r.x, o);
    dequant_4_fp8_to_f4(r.y, o + 4);
  }
};

template <typename T>
struct W2Rows<T, kNvfp4> {
  using Raw = uint32_t;
  const uint8_t *p, *g;
  int H;
  __device__ W2Rows(const W2Args& a, int e, int I, int H_, int h)
      : p(reinterpret_cast<const uint8_t*>(a.w) + (size_t)e * I * (H_ / 2) +
          h / 2),
        g(a.gscale + (size_t)e * (I / 16) * H_ + h),
        H(H_) {}
  __device__ Raw load(int k) const {
    return __ldg(reinterpret_cast<const uint32_t*>(p + (size_t)k * (H / 2)));
  }
  __device__ uint2 load_scale(int group) const {
    return __ldg(reinterpret_cast<const uint2*>(g + (size_t)group * H));
  }
};

// acc[:] += sum_i xs[i] * w2t[ks[i], h : h + kVec] over nk ascending channels.
template <typename T, int F>
__device__ __forceinline__ void add_rows(const W2Rows<T, F>& rows,
                                         const int16_t* ks, const float* xs,
                                         int nk, float* acc) {
  if constexpr (F == kNvfp4) {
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
          raw[i] = rows.load(k);
          if (kb + i == 0 || (k >> 4) != (ks[kb + i - 1] >> 4))
            sraw[i] = rows.load_scale(k >> 4);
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
  } else {
    for (int kb = 0; kb < nk; kb += kDepth) {
      typename W2Rows<T, F>::Raw raw[kDepth];
#pragma unroll
      for (int i = 0; i < kDepth; ++i)
        if (kb + i < nk) raw[i] = rows.load(ks[kb + i]);
#pragma unroll
      for (int i = 0; i < kDepth; ++i) {
        if (kb + i >= nk) break;
        const float xv = xs[kb + i];
        float w[kVec];
        W2Rows<T, F>::decode(raw[i], w);
#pragma unroll
        for (int v = 0; v < kVec; ++v) acc[v] = fmaf(xv, w[v], acc[v]);
      }
    }
  }
}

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

// Channels [s * W, (s + 1) * W) are slice s. A route with expert id outside
// [0, E) reads nothing and stores zeros.
template <typename T, int F>
__global__ void __launch_bounds__(kThreads)
    route_down(const T* __restrict__ x, W2Args w2a,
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
  const W2Rows<T, F> rows(w2a, valid_e ? e : 0, I, H, active ? h : 0);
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
    for (int w = 0; w < kThreads / 32; ++w)
      if (w < warp) off += warp_tot[w];
    for (int i = 0; i < n; ++i) ks[off + i] = lk[i], xs[off + i] = lx[i];
    __syncthreads();
    int nk = 0;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) nk += warp_tot[w];
    if (active && nk) add_rows<T, F>(rows, ks, xs, nk, acc);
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
__global__ void slice_sum(const float* __restrict__ part, T* __restrict__ out,
                          size_t n4, int S) {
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
// SM80+ Pull-after-Push Tensor Core Path (BF16 / FP16 / FP8 / NVFP4)
// ---------------------------------------------------------------------------

// Group valid routes (0 <= e < E) by expert into <=kBM tiles in 2-bucket LPT
// order (cnt >= 4 before 1..3). Sets d_meta[0] = num_tiles, d_meta[1] = 1 iff
// any route has an expert id outside [0, E).
__global__ void build_tiles(const int* __restrict__ expert_ids, int R, int E,
                            int* __restrict__ sorted_routes,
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
__global__ void zero_invalid_routes(const int* __restrict__ expert_ids,
                                    const int* __restrict__ d_meta,
                                    T* __restrict__ out, int R, int E, int H) {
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

// Compute union of nonzero channels per tile and compact into sorted uint16_t
// indices padded to a multiple of BKPad (16 for BF16/FP16, 32 for FP8/NVFP4).
// When build_gs_leader is true (NVFP4), also emits the within-32-row group
// leader index for deduplicated FP8 group-scale loads and dequantization.
template <typename T, int BKPad>
__global__ void compact_k(const T* __restrict__ x,
                          const int* __restrict__ sorted_routes,
                          const int* __restrict__ tile_start,
                          const int* __restrict__ tile_len,
                          const int* __restrict__ d_meta, int I, int I_pad,
                          bool build_gs_leader, uint16_t* __restrict__ tile_k,
                          uint8_t* __restrict__ tile_gs_leader,
                          int* __restrict__ tile_nk) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int start = tile_start[t];
  const int m = tile_len[t];
  const int n_words = (I + 31) >> 5;

  __shared__ int s_routes[kBM];
  __shared__ uint32_t s_bitmap[1024];  // up to I = 32768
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
  if (tid == 0) tile_nk[t] = nk_pad;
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
  for (int p = nk + tid; p < nk_pad; p += 256) k_out[p] = 0;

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
__global__ void gather_A(const T* __restrict__ x,
                         const int* __restrict__ sorted_routes,
                         const int* __restrict__ tile_start,
                         const int* __restrict__ tile_len,
                         const int* __restrict__ tile_nk,
                         const int* __restrict__ d_meta,
                         const uint16_t* __restrict__ tile_k,
                         T* __restrict__ tile_A, int I, int I_pad) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;
  const int nk_pad = tile_nk[t];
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
      const int k0 = static_cast<int>(s_k[2 * c]);
      const int k1 = static_cast<int>(s_k[2 * c + 1]);
      const bool v0 = (k0 != 0) || (blk == 0 && c == 0);
      const bool v1 = (k1 != 0);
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

// Pull-after-Push Tensor Core SpMM: each CTA computes a [<=16, 128] tile for
// one expert, reading each active w2t row once across all routes in the tile.
// BF16/FP16 uses BK=16; FP8 and NVFP4 use BK=32 (2 MMA sub-steps per barrier).
template <typename T, int F>
__global__ void __launch_bounds__(kThreads, 4)
    tc_spmm(W2Args w2a, const uint16_t* __restrict__ tile_k,
            const uint8_t* __restrict__ tile_gs_leader,
            const T* __restrict__ tile_A, const float* __restrict__ topk_w,
            const int* __restrict__ sorted_routes,
            const int* __restrict__ tile_expert,
            const int* __restrict__ tile_start,
            const int* __restrict__ tile_len, const int* __restrict__ tile_nk,
            const int* __restrict__ d_meta, T* __restrict__ out, int I,
            int I_pad, int H) {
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
      const T* w_e =
          reinterpret_cast<const T*>(w2a.w) + (size_t)e * I * H + h_base;
      const int r0 = tid >> 4, c0 = tid & 15, r1 = r0 + 8;
      const int k0 = static_cast<int>(__ldg(tk + step * 16 + r0));
      const int k1 = static_cast<int>(__ldg(tk + step * 16 + r1));
      cp_async_cg_16(&s_B[st][r0][swz(r0, c0) * 8],
                     w_e + (size_t)k0 * H + c0 * 8);
      cp_async_cg_16(&s_B[st][r1][swz(r1, c0) * 8],
                     w_e + (size_t)k1 * H + c0 * 8);
    } else if constexpr (F == kFp8) {
      const uint8_t* w_e =
          reinterpret_cast<const uint8_t*>(w2a.w) + (size_t)e * I * H + h_base;
      const int r0 = tid >> 3, hc = tid & 7, r1 = r0 + 16;
      const int k0 = static_cast<int>(__ldg(tk + step * 32 + r0));
      const int k1 = static_cast<int>(__ldg(tk + step * 32 + r1));
      cp_async_cg_16(&s_wraw[st][r0][hc * 16], w_e + (size_t)k0 * H + hc * 16);
      cp_async_cg_16(&s_wraw[st][r1][hc * 16], w_e + (size_t)k1 * H + hc * 16);
    } else {
      const uint8_t* w_e = reinterpret_cast<const uint8_t*>(w2a.w) +
                           (size_t)e * I * (H >> 1) + (h_base >> 1);
      const uint8_t* gs_e = w2a.gscale + (size_t)e * (I >> 4) * H + h_base;
      {
        const int wrow = tid >> 2, wc = tid & 3;
        const int wk = static_cast<int>(__ldg(tk + step * 32 + wrow));
        cp_async_cg_16(&s_wraw[st][wrow][wc * 16],
                       w_e + (size_t)wk * (H >> 1) + wc * 16);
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
void launch_direct(T* out, const T* x, const W2Args& w2a, const int* expert_ids,
                   const float* topk_w, float* part, int R, int E, int I, int H,
                   int S, cudaStream_t stream) {
  const int nb = (H + kThreads * kVec - 1) / (kThreads * kVec);
  const int HB = (((H + nb - 1) / nb + kVec - 1) / kVec) * kVec;
  const int W = (((I + S - 1) / S + kVec - 1) / kVec) * kVec;
  route_down<T, F><<<dim3(R, nb, S), kThreads, 0, stream>>>(
      x, w2a, expert_ids, topk_w, out, part, R, E, I, H, HB, S, W);
  if (S > 1) {
    const size_t n4 = (size_t)R * H / 4;
    slice_sum<T><<<(n4 + 255) / 256, 256, 0, stream>>>(part, out, n4, S);
  }
}

template <typename T, int F>
void launch_tc(T* out, const T* x, const W2Args& w2a, const int* expert_ids,
               const float* topk_w, uint8_t* ws, size_t ws_bytes, int R, int E,
               int I, int H, cudaStream_t stream) {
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
  STD_TORCH_CHECK(ws_bytes >= off, "moe_sparse_down: TC workspace too small");

  build_tiles<<<1, 512, 0, stream>>>(expert_ids, R, E, sorted_routes,
                                     tile_expert, tile_start, tile_len, d_meta);
  zero_invalid_routes<T>
      <<<R, 256, 0, stream>>>(expert_ids, d_meta, out, R, E, H);
  compact_k<T, kBK><<<mt, 256, 0, stream>>>(
      x, sorted_routes, tile_start, tile_len, d_meta, I, I_pad, (F == kNvfp4),
      tile_k, tile_gs_leader, tile_nk);
  gather_A<T><<<dim3(mt, 8), 128, 0, stream>>>(x, sorted_routes, tile_start,
                                               tile_len, tile_nk, d_meta,
                                               tile_k, tile_A, I, I_pad);
  tc_spmm<T, F><<<dim3(H / kBN, mt), kThreads, 0, stream>>>(
      w2a, tile_k, tile_gs_leader, tile_A, topk_w, sorted_routes, tile_expert,
      tile_start, tile_len, tile_nk, d_meta, out, I, I_pad, H);
}

template <typename T>
void dispatch_format(bool use_tc, int fmt, T* out, const T* x,
                     const W2Args& w2a, const int* expert_ids,
                     const float* topk_w, torch::stable::Tensor& partials,
                     int R, int E, int I, int H, cudaStream_t stream) {
  if (use_tc) {
    auto* ws = reinterpret_cast<uint8_t*>(partials.data_ptr());
    const size_t ws_bytes = static_cast<size_t>(partials.size(0));
    if (fmt == kActDtype)
      launch_tc<T, kActDtype>(out, x, w2a, expert_ids, topk_w, ws, ws_bytes, R,
                              E, I, H, stream);
    else if (fmt == kFp8)
      launch_tc<T, kFp8>(out, x, w2a, expert_ids, topk_w, ws, ws_bytes, R, E, I,
                         H, stream);
    else
      launch_tc<T, kNvfp4>(out, x, w2a, expert_ids, topk_w, ws, ws_bytes, R, E,
                           I, H, stream);
  } else {
    const int S = static_cast<int>(partials.size(0));
    auto* part = reinterpret_cast<float*>(partials.data_ptr());
    if (fmt == kActDtype)
      launch_direct<T, kActDtype>(out, x, w2a, expert_ids, topk_w, part, R, E,
                                  I, H, S, stream);
    else if (fmt == kFp8)
      launch_direct<T, kFp8>(out, x, w2a, expert_ids, topk_w, part, R, E, I, H,
                             S, stream);
    else
      launch_direct<T, kNvfp4>(out, x, w2a, expert_ids, topk_w, part, R, E, I,
                               H, S, stream);
  }
}

}  // namespace moe_sparse_down
}  // namespace vllm

void moe_sparse_down(torch::stable::Tensor& out, const torch::stable::Tensor& x,
                     const torch::stable::Tensor& w2t,
                     const std::optional<torch::stable::Tensor>& w2_group_scale,
                     const std::optional<torch::stable::Tensor>& w2_out_scale,
                     const torch::stable::Tensor& expert_ids,
                     const std::optional<torch::stable::Tensor>& topk_weights,
                     torch::stable::Tensor& partials) {
  using namespace vllm::moe_sparse_down;
  using ST = torch::headeronly::ScalarType;

  const int R = x.size(0), I = x.size(1), E = w2t.size(0), H = out.size(1);
  const ST st = x.scalar_type();
  STD_TORCH_CHECK(st == ST::BFloat16 || st == ST::Half,
                  "moe_sparse_down: bf16 or fp16 activations required");
  STD_TORCH_CHECK(
      x.dim() == 2 && x.is_contiguous() && out.dim() == 2 &&
          out.is_contiguous() && out.size(0) == R && out.scalar_type() == st &&
          w2t.dim() == 3 && w2t.is_contiguous() && w2t.size(1) == I && E > 0 &&
          I > 0 && I <= 32768 && I % kVec == 0 && H > 0 && H % kVec == 0,
      "moe_sparse_down: unsupported shapes or layouts");

  int fmt = kActDtype;
  if (w2t.scalar_type() == st) {
    STD_TORCH_CHECK(!w2_group_scale && w2t.size(2) == H,
                    "moe_sparse_down: w2t shape mismatch");
    fmt = kActDtype;
  } else if (w2t.scalar_type() == ST::Float8_e4m3fn) {
    STD_TORCH_CHECK(!w2_group_scale && w2t.size(2) == H,
                    "moe_sparse_down: FP8 w2t shape mismatch");
    fmt = kFp8;
  } else if (w2t.scalar_type() == ST::Byte) {
    STD_TORCH_CHECK(
        w2_group_scale && w2t.size(2) * 2 == H && I % 16 == 0 &&
            w2_group_scale->dim() == 3 && w2_group_scale->is_contiguous() &&
            w2_group_scale->scalar_type() == ST::Float8_e4m3fn &&
            w2_group_scale->size(0) == E && w2_group_scale->size(1) == I / 16 &&
            w2_group_scale->size(2) == H,
        "moe_sparse_down: NVFP4 w2t/w2_group_scale shape mismatch");
    fmt = kNvfp4;
  } else {
    STD_TORCH_CHECK(false, "moe_sparse_down: unsupported w2t dtype");
  }

  STD_TORCH_CHECK(
      !w2_out_scale ||
          (w2_out_scale->dim() == 2 && w2_out_scale->is_contiguous() &&
           w2_out_scale->scalar_type() == ST::Float &&
           w2_out_scale->size(0) == E && w2_out_scale->size(1) == H),
      "moe_sparse_down: w2_out_scale must be contiguous fp32 [E, H]");
  STD_TORCH_CHECK(expert_ids.scalar_type() == ST::Int &&
                      expert_ids.is_contiguous() && expert_ids.numel() == R,
                  "moe_sparse_down: expert_ids must be contiguous int32 [R]");
  STD_TORCH_CHECK(!topk_weights || (topk_weights->scalar_type() == ST::Float &&
                                    topk_weights->is_contiguous() &&
                                    topk_weights->numel() == R),
                  "moe_sparse_down: topk_weights must be contiguous fp32 [R]");

  const bool use_tc = partials.scalar_type() == ST::Byte;
  if (use_tc) {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                           x.get_device_index());
    STD_TORCH_CHECK(partials.dim() == 1 && partials.is_contiguous() &&
                        H % kBN == 0 && E <= kMaxTcExperts && cc_major >= 8,
                    "moe_sparse_down: TC path requires SM80+, H % 128 == 0, "
                    "E <= 1024, and contiguous uint8 workspace");
  } else {
    STD_TORCH_CHECK(partials.dim() == 3 && partials.is_contiguous() &&
                        partials.scalar_type() == ST::Float &&
                        partials.size(0) >= 1 && partials.size(1) == R &&
                        partials.size(2) == H,
                    "moe_sparse_down: partials must be contiguous fp32 "
                    "[S >= 1, R, H]");
  }
  if (R == 0) return;

  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  const W2Args w2a{
      w2t.const_data_ptr(),
      w2_group_scale
          ? reinterpret_cast<const uint8_t*>(w2_group_scale->const_data_ptr())
          : nullptr,
      w2_out_scale
          ? reinterpret_cast<const float*>(w2_out_scale->const_data_ptr())
          : nullptr,
  };
  const int* eids = reinterpret_cast<const int*>(expert_ids.const_data_ptr());
  const float* tw =
      topk_weights
          ? reinterpret_cast<const float*>(topk_weights->const_data_ptr())
          : nullptr;

  if (st == ST::BFloat16) {
    dispatch_format<__nv_bfloat16>(
        use_tc, fmt, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x.const_data_ptr()), w2a, eids,
        tw, partials, R, E, I, H, stream);
  } else {
    dispatch_format<half>(use_tc, fmt, reinterpret_cast<half*>(out.data_ptr()),
                          reinterpret_cast<const half*>(x.const_data_ptr()),
                          w2a, eids, tw, partials, R, E, I, H, stream);
  }
}
