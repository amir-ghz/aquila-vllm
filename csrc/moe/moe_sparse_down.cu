// Down-projection of MoE experts whose activation leaves most entries at
// exactly zero (ReLU^2): for every route r (token * topk + j) of expert e,
//   out[r, :] = w[r] * sum_k x[r, k] * w2[e, :, k],  w = router weight or 1.
// Only the w2 columns of channels that are nonzero are read. w2t is w2 stored
// channel-major, [E, I, H], which the Triton kernel reads at the same speed.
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
constexpr int kBK = 16;   // compacted channels per MMA step (TC path)
[[maybe_unused]] constexpr int kStages = 3;
constexpr int kMaxTcExperts = 1024;

template <typename T>
struct Cvt;
template <>
struct Cvt<__nv_bfloat16> {
  using T2 = __nv_bfloat162;
  static __device__ float2 to_float2(T2 v) { return __bfloat1622float2(v); }
  static __device__ T2 from_floats(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
  static __device__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
  }
};
template <>
struct Cvt<half> {
  using T2 = half2;
  static __device__ float2 to_float2(T2 v) { return __half22float2(v); }
  static __device__ T2 from_floats(float a, float b) {
    return __floats2half2_rn(a, b);
  }
  static __device__ float to_float(half v) { return __half2float(v); }
};

// acc[:] += sum_i xs[i] * w2[ks[i] * H : ks[i] * H + kVec] over nk channels.
template <typename T>
__device__ __forceinline__ void add_rows(const T* w2, int H, const uint16_t* ks,
                                         const float* xs, int nk, float* acc) {
  using T2 = typename Cvt<T>::T2;
  for (int kb = 0; kb < nk; kb += kDepth) {
    uint4 raw[kDepth];
#pragma unroll
    for (int i = 0; i < kDepth; ++i)
      if (kb + i < nk)
        raw[i] =
            __ldg(reinterpret_cast<const uint4*>(w2 + (size_t)ks[kb + i] * H));
#pragma unroll
    for (int i = 0; i < kDepth; ++i) {
      if (kb + i >= nk) break;
      const float xv = xs[kb + i];
#pragma unroll
      for (int v = 0; v < kVec; v += 2) {
        const float2 w =
            Cvt<T>::to_float2(reinterpret_cast<const T2*>(&raw[i])[v / 2]);
        acc[v] += xv * w.x, acc[v + 1] += xv * w.y;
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
template <typename T>
__global__ void __launch_bounds__(kThreads)
    route_down(const T* __restrict__ x, const T* __restrict__ w2t,
               const int* __restrict__ expert_ids,
               const float* __restrict__ topk_w, T* __restrict__ out,
               float* __restrict__ part, int R, int E, int I, int H, int HB,
               int S, int W) {
  __shared__ uint16_t ks[kWindow];
  __shared__ float xs[kWindow];
  __shared__ int warp_tot[kThreads / 32];
  const int r = blockIdx.x, hb = blockIdx.y, s = blockIdx.z, e = expert_ids[r];
  const bool valid_e = e >= 0 && e < E;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int h0 = threadIdx.x * kVec, h = hb * HB + h0;
  const bool active = h0 < HB && h < H;
  const T* w2 = w2t + (size_t)(valid_e ? e : 0) * I * H + h;
  float acc[kVec] = {};
  const int c1 = valid_e ? min(I, (s + 1) * W) : 0;
  for (int w0 = s * W; w0 < c1; w0 += kWindow) {
    const int w1 = min(c1, w0 + kWindow);
    int nk = 0;
    for (int cb = w0; cb < w1; cb += blockDim.x * 8) {
      const int c = cb + threadIdx.x * 8;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (c < w1) v = *reinterpret_cast<const uint4*>(x + (size_t)r * I + c);
      const uint16_t* b = reinterpret_cast<const uint16_t*>(&v);
      unsigned m = 0;  // nonzero channels, -0 counts as zero
#pragma unroll
      for (int i = 0; i < 8; ++i) m |= ((b[i] & 0x7fff) != 0) << i;
      const int n = __popc(m);
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, incl, o);
        if (lane >= o) incl += y;
      }
      if (lane == 31) warp_tot[warp] = incl;
      __syncthreads();
      int off = nk + incl - n;
      for (int w = 0; w < warp; ++w) off += warp_tot[w];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (m >> i & 1) {
          ks[off] = static_cast<uint16_t>(c + i);
          xs[off++] = Cvt<T>::to_float(reinterpret_cast<const T*>(&v)[i]);
        }
      for (int w = 0; w < (int)blockDim.x / 32; ++w) nk += warp_tot[w];
      __syncthreads();
    }
    if (active) add_rows(w2, H, ks, xs, nk, acc);
    __syncthreads();
  }
  if (!active) return;
  const float w = valid_e ? (topk_w ? topk_w[r] : 1.f) : 0.f;
#pragma unroll
  for (int v = 0; v < kVec; ++v) acc[v] *= w;
#pragma unroll
  for (int v = 0; v < kVec; v += 4)
    if (S == 1)
      store4(out + (size_t)r * H + h + v, acc + v);
    else
      *reinterpret_cast<float4*>(part + ((size_t)s * R + r) * H + h + v) =
          make_float4(acc[v], acc[v + 1], acc[v + 2], acc[v + 3]);
}

// out = sum over the S slices of part, [S, n], in slice order.
template <typename T>
__global__ void slice_sum(const float* __restrict__ part, T* __restrict__ out,
                          size_t n, int S) {
  const size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float a[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < S; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(part + s * n + i);
    a[0] += v.x, a[1] += v.y, a[2] += v.z, a[3] += v.w;
  }
  store4(out + i, a);
}

// ---------------------------------------------------------------------------
// Pull-after-Push Expert-Grouped Tensor Core SpMM (SM80+, BF16 & FP16)
// ---------------------------------------------------------------------------
__global__ void build_tiles(const int* __restrict__ expert_ids, int R, int E,
                            int* __restrict__ sorted_routes,
                            int* __restrict__ tile_expert,
                            int* __restrict__ tile_start,
                            int* __restrict__ tile_len,
                            int* __restrict__ d_meta) {
  __shared__ int cnt[kMaxTcExperts], off[kMaxTcExperts], cur[kMaxTcExperts],
      tile_off[kMaxTcExperts];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int e = tid; e < E; e += blockDim.x) cnt[e] = 0;
  if (tid == 0) d_meta[1] = 0;
  __syncthreads();

  int inv = 0;
  for (int r = tid; r < R; r += blockDim.x) {
    const int e = expert_ids[r];
    if (e >= 0 && e < E)
      atomicAdd(&cnt[e], 1);
    else
      inv = 1;
  }
  if (__any_sync(0xffffffffu, inv) && lane == 0) atomicOr(&d_meta[1], 1);
  __syncthreads();

  // 2-bucket LPT ordering: heavy experts (>=4 routes) first to avoid tail skew.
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
          const int ur = __shfl_up_sync(0xffffffffu, ir, d);
          const int ut = __shfl_up_sync(0xffffffffu, it, d);
          if (lane >= d) {
            ir += ur;
            it += ut;
          }
        }
        if (e < E && take) {
          const int ro = run_r + ir - cr;
          off[e] = ro;
          cur[e] = ro;
          tile_off[e] = run_t + it - ct;
        }
        run_r += __shfl_sync(0xffffffffu, ir, 31);
        run_t += __shfl_sync(0xffffffffu, it, 31);
      }
    }
    if (lane == 0) d_meta[0] = run_t;
  }
  __syncthreads();

  for (int r = tid; r < R; r += blockDim.x) {
    const int e = expert_ids[r];
    if (e >= 0 && e < E) sorted_routes[atomicAdd(&cur[e], 1)] = r;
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
__global__ void zero_invalid_routes(T* __restrict__ out,
                                    const int* __restrict__ expert_ids,
                                    const int* __restrict__ d_meta, int R,
                                    int E, int H) {
  if (d_meta[1] == 0) return;
  const int r = blockIdx.x;
  if (r >= R) return;
  const int e = expert_ids[r];
  if (e >= 0 && e < E) return;
  const int n_vec = H >> 3;
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * H);
  for (int v = threadIdx.x; v < n_vec; v += blockDim.x)
    dst[v] = make_uint4(0, 0, 0, 0);
}

__global__ void compact_k(const uint16_t* __restrict__ x,
                          const int* __restrict__ sorted_routes,
                          const int* __restrict__ tile_start,
                          const int* __restrict__ tile_len,
                          const int* __restrict__ d_meta, int I, int I_pad,
                          uint16_t* __restrict__ tile_k_idx,
                          int* __restrict__ tile_nk) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int start = tile_start[t], m = tile_len[t], n_words = (I + 31) >> 5;
  __shared__ int s_routes[kBM];
  __shared__ uint32_t s_bitmap[1024];
  __shared__ int s_word_off[1024];
  __shared__ int s_nk;

  if (tid < m) s_routes[tid] = sorted_routes[start + tid];
  for (int w = tid; w < n_words; w += 256) s_bitmap[w] = 0;
  if (tid == 0) s_nk = 0;
  __syncthreads();

  const int n_vec = I >> 3, n_vec_pad = (n_vec + 31) & ~31;
  for (int r_i = warp; r_i < m; r_i += 8) {
    const uint4* xr =
        reinterpret_cast<const uint4*>(x + (size_t)s_routes[r_i] * I);
    for (int v = lane; v < n_vec_pad; v += 32) {
      uint32_t m8 = 0;
      if (v < n_vec) {
        const uint4 u = __ldg(xr + v);
        if ((u.x | u.y | u.z | u.w) != 0u) {
          if (u.x & 0x7fffu) m8 |= 1u;
          if (u.x & 0x7fff0000u) m8 |= 2u;
          if (u.y & 0x7fffu) m8 |= 4u;
          if (u.y & 0x7fff0000u) m8 |= 8u;
          if (u.z & 0x7fffu) m8 |= 16u;
          if (u.z & 0x7fff0000u) m8 |= 32u;
          if (u.w & 0x7fffu) m8 |= 64u;
          if (u.w & 0x7fff0000u) m8 |= 128u;
        }
      }
      uint32_t wbits = m8 << ((v & 3) << 3);
      wbits |= __shfl_xor_sync(0xffffffffu, wbits, 1);
      wbits |= __shfl_xor_sync(0xffffffffu, wbits, 2);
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
        const int up = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += up;
      }
      if (widx < n_words) s_word_off[widx] = running + inc - pc;
      running += __shfl_sync(0xffffffffu, inc, 31);
    }
    if (lane == 0) s_nk = running;
  }
  __syncthreads();

  const int nk = s_nk, nk_pad = (nk + kBK - 1) & ~(kBK - 1);
  if (tid == 0) tile_nk[t] = nk_pad;
  if (nk == 0) return;

  uint16_t* k_out = tile_k_idx + (size_t)t * I_pad;
  for (int w = tid; w < n_words; w += 256) {
    uint32_t bits = s_bitmap[w];
    int pos = s_word_off[w];
    const int base_k = w << 5;
    while (bits) {
      const int b = __ffs(bits) - 1;
      bits &= bits - 1;
      k_out[pos++] = (uint16_t)(base_k + b);
    }
  }
  for (int p = nk + tid; p < nk_pad; p += 256) k_out[p] = 0;
}

template <typename T>
__global__ void gather_A(const T* __restrict__ x,
                         const int* __restrict__ sorted_routes,
                         const int* __restrict__ tile_start,
                         const int* __restrict__ tile_len,
                         const int* __restrict__ tile_nk,
                         const int* __restrict__ d_meta,
                         const uint16_t* __restrict__ tile_k_idx,
                         T* __restrict__ tile_A, int I, int I_pad) {
  const int t = blockIdx.x;
  if (t >= d_meta[0]) return;
  const int n_k16 = tile_nk[t] >> 4;
  const int chunk = blockIdx.y;
  if (chunk >= n_k16) return;
  const int tid = threadIdx.x, start = tile_start[t], m = tile_len[t];
  __shared__ int s_routes[kBM];
  __shared__ uint16_t s_k[16];
  if (tid < m) s_routes[tid] = sorted_routes[start + tid];
  __syncthreads();
  const uint16_t* tk = tile_k_idx + (size_t)t * I_pad;
  T* A_out = tile_A + (size_t)t * I_pad * kBM;
  const int r_i = tid >> 3, c = tid & 7;
  const uint16_t* xr =
      (r_i < m)
          ? (reinterpret_cast<const uint16_t*>(x) + (size_t)s_routes[r_i] * I)
          : nullptr;
  for (int blk = chunk; blk < n_k16; blk += gridDim.y) {
    if (tid < 16) s_k[tid] = __ldg(tk + blk * 16 + tid);
    __syncthreads();
    uint16_t u0 = 0, u1 = 0;
    if (r_i < m) {
      const int k0 = (int)s_k[2 * c], k1 = (int)s_k[2 * c + 1];
      // k_idx is strictly ascending, so k == 0 is padding except at index 0.
      const bool v0 = (k0 != 0) || (blk == 0 && c == 0);
      const bool v1 = (k1 != 0);
      if (v0) u0 = __ldg(xr + k0);
      if (v1) u1 = __ldg(xr + k1);
    }
    reinterpret_cast<uint32_t*>(A_out + (size_t)blk * 256)[tid] =
        static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
    __syncthreads();
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* s, const void* g) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(s));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(a), "l"(g));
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
#endif

__device__ __forceinline__ int swz(int r, int c) { return c ^ (r & 7); }

template <typename T>
__global__ void __launch_bounds__(kThreads, 4)
    tc_spmm(const T* __restrict__ w2t, const uint16_t* __restrict__ tile_k_idx,
            const T* __restrict__ tile_A, const float* __restrict__ topk_w,
            const int* __restrict__ sorted_routes,
            const int* __restrict__ tile_expert,
            const int* __restrict__ tile_start,
            const int* __restrict__ tile_len, const int* __restrict__ tile_nk,
            const int* __restrict__ d_meta, T* __restrict__ out, int I,
            int I_pad, int H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int t = blockIdx.y;
  if (t >= d_meta[0]) return;
  const int nk = tile_nk[t], m = tile_len[t], start = tile_start[t];
  const int h_base = blockIdx.x * kBN;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (nk == 0) {
    for (int r_i = warp; r_i < m; r_i += 4) {
      const int route = sorted_routes[start + r_i];
      if (lane < 16)
        reinterpret_cast<uint4*>(out + (size_t)route * H + h_base)[lane] =
            make_uint4(0, 0, 0, 0);
    }
    return;
  }

  const int e = tile_expert[t], n_steps = nk >> 4;
  const uint16_t* tk = tile_k_idx + (size_t)t * I_pad;
  const T* tA = tile_A + (size_t)t * I_pad * kBM;
  const T* we = w2t + (size_t)e * I * H + h_base;

  __shared__ alignas(16) T s_A[kStages][kBM][kBK];
  __shared__ alignas(16) T s_B[kStages][kBK][kBN];

  float acc[4][4] = {};
  auto issue_stage = [&](int step, int st) {
    if (tid < 32)
      cp_async_cg_16(&s_A[st][tid >> 1][(tid & 1) << 3],
                     tA + (size_t)step * 256 + tid * 8);
    const int r0 = tid >> 4, c0 = tid & 15, r1 = r0 + 8;
    cp_async_cg_16(&s_B[st][r0][swz(r0, c0) * 8],
                   we + (size_t)__ldg(tk + step * 16 + r0) * H + c0 * 8);
    cp_async_cg_16(&s_B[st][r1][swz(r1, c0) * 8],
                   we + (size_t)__ldg(tk + step * 16 + r1) * H + c0 * 8);
    cp_async_commit();
  };

  issue_stage(0, 0);
  if (n_steps > 1) issue_stage(1, 1);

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

    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3, &s_A[st][lane & 15][(lane >> 4) << 3]);
    const int b_row = lane & 15;
  #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      const int ch = warp * 4 + pair * 2 + (lane >> 4);
      uint32_t b0_0, b1_0, b0_1, b1_1;
      ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1,
                        &s_B[st][b_row][swz(b_row, ch) * 8]);
      mma_m16n8k16<T>(acc[pair * 2 + 0][0], acc[pair * 2 + 0][1],
                      acc[pair * 2 + 0][2], acc[pair * 2 + 0][3], a0, a1, a2,
                      a3, b0_0, b1_0);
      mma_m16n8k16<T>(acc[pair * 2 + 1][0], acc[pair * 2 + 1][1],
                      acc[pair * 2 + 1][2], acc[pair * 2 + 1][3], a0, a1, a2,
                      a3, b0_1, b1_1);
    }
    __syncthreads();
  }

  const int gid = lane >> 2, tg = lane & 3;
  const int r0 = (gid < m) ? sorted_routes[start + gid] : -1;
  const int r1 = (gid + 8 < m) ? sorted_routes[start + gid + 8] : -1;
  const float tw0 = (r0 >= 0 && topk_w) ? __ldg(topk_w + r0) : 1.f;
  const float tw1 = (r1 >= 0 && topk_w) ? __ldg(topk_w + r1) : 1.f;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int col = h_base + warp * 32 + ni * 8 + tg * 2;
    if (r0 >= 0)
      *reinterpret_cast<typename Cvt<T>::T2*>(out + (size_t)r0 * H + col) =
          Cvt<T>::from_floats(acc[ni][0] * tw0, acc[ni][1] * tw0);
    if (r1 >= 0)
      *reinterpret_cast<typename Cvt<T>::T2*>(out + (size_t)r1 * H + col) =
          Cvt<T>::from_floats(acc[ni][2] * tw1, acc[ni][3] * tw1);
  }
#endif
}

inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

}  // namespace moe_sparse_down
}  // namespace vllm

void moe_sparse_down(torch::stable::Tensor& out, const torch::stable::Tensor& x,
                     const torch::stable::Tensor& w2t,
                     const torch::stable::Tensor& expert_ids,
                     const std::optional<torch::stable::Tensor>& topk_weights,
                     torch::stable::Tensor& partials) {
  using namespace vllm::moe_sparse_down;
  using ST = torch::headeronly::ScalarType;
  const int R = x.size(0), I = x.size(1), H = out.size(1), E = w2t.size(0);
  STD_TORCH_CHECK(w2t.scalar_type() == x.scalar_type() && w2t.dim() == 3 &&
                      w2t.is_contiguous() && w2t.size(1) == I &&
                      w2t.size(2) == H,
                  "moe_sparse_down: w2t must be contiguous [E, I, H] in x's "
                  "dtype");
  STD_TORCH_CHECK(
      x.is_contiguous() && out.is_contiguous() && out.size(0) == R,
      "moe_sparse_down: x [R, I] and out [R, H] must be contiguous");
  STD_TORCH_CHECK(
      E > 0 && I > 0 && H > 0 && I % 8 == 0 && H % 8 == 0 && I <= 32768,
      "moe_sparse_down: unsupported sizes");
  STD_TORCH_CHECK(expert_ids.scalar_type() == ST::Int &&
                      expert_ids.is_contiguous() && expert_ids.numel() == R,
                  "moe_sparse_down: expert_ids must be contiguous int32 with "
                  "one expert per route");
  if (topk_weights.has_value())
    STD_TORCH_CHECK(topk_weights->scalar_type() == ST::Float &&
                        topk_weights->is_contiguous() &&
                        topk_weights->numel() == R,
                    "moe_sparse_down: topk_weights must be contiguous fp32 "
                    "with one weight per route");

  const bool tc_mode = partials.scalar_type() == ST::Byte;
  const int S = tc_mode ? 0 : partials.size(0);
  const int mt = tc_mode ? std::min(R, R / kBM + E) : 0;
  const int I_pad = (I + kBK - 1) & ~(kBK - 1);
  size_t off_te = 0, off_ts = 0, off_tl = 0, off_tnk = 0, off_meta = 0,
         off_tk = 0, off_tA = 0, req_bytes = 0;
  if (tc_mode) {
    STD_TORCH_CHECK(
        H % kBN == 0 && E <= kMaxTcExperts && partials.is_contiguous(),
        "moe_sparse_down: TC mode requires H % 128 == 0, E <= "
        "1024, and contiguous uint8 workspace");
    off_te = align256((size_t)R * sizeof(int));
    off_ts = off_te + align256((size_t)mt * sizeof(int));
    off_tl = off_ts + align256((size_t)mt * sizeof(int));
    off_tnk = off_tl + align256((size_t)mt * sizeof(int));
    off_meta = off_tnk + align256((size_t)mt * sizeof(int));
    off_tk = off_meta + align256(2 * sizeof(int));
    off_tA = off_tk + align256((size_t)mt * I_pad * sizeof(uint16_t));
    req_bytes = off_tA + align256((size_t)mt * I_pad * kBM * 2);
    STD_TORCH_CHECK((size_t)partials.numel() >= req_bytes,
                    "moe_sparse_down: uint8 workspace too small");
  } else {
    STD_TORCH_CHECK(
        partials.is_contiguous() && partials.scalar_type() == ST::Float &&
            S >= 1 && (S == 1 || partials.numel() == (int64_t)S * R * H),
        "moe_sparse_down: partials must be contiguous fp32 [slices, R, H]");
  }

  if (R == 0) return;
  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  const float* wp =
      topk_weights
          ? reinterpret_cast<const float*>(topk_weights->const_data_ptr())
          : nullptr;
  const int* eid = reinterpret_cast<const int*>(expert_ids.const_data_ptr());

  if (tc_mode) {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                           x.get_device_index());
    STD_TORCH_CHECK(cc_major >= 8,
                    "moe_sparse_down: TC mode requires SM80 or newer");
    auto* ws = reinterpret_cast<uint8_t*>(partials.data_ptr());
    int* sr = reinterpret_cast<int*>(ws);
    int* te = reinterpret_cast<int*>(ws + off_te);
    int* ts = reinterpret_cast<int*>(ws + off_ts);
    int* tl = reinterpret_cast<int*>(ws + off_tl);
    int* tnk = reinterpret_cast<int*>(ws + off_tnk);
    int* meta = reinterpret_cast<int*>(ws + off_meta);
    uint16_t* tk = reinterpret_cast<uint16_t*>(ws + off_tk);
    void* tA = ws + off_tA;

    build_tiles<<<1, 512, 0, stream>>>(eid, R, E, sr, te, ts, tl, meta);
    compact_k<<<mt, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.const_data_ptr()), sr, ts, tl, meta,
        I, I_pad, tk, tnk);
    auto launch_tc = [&](auto* tag) {
      using T = std::remove_pointer_t<decltype(tag)>;
      const T* xp = reinterpret_cast<const T*>(x.const_data_ptr());
      const T* w2 = reinterpret_cast<const T*>(w2t.const_data_ptr());
      T* op = reinterpret_cast<T*>(out.data_ptr());
      T* tAp = reinterpret_cast<T*>(tA);
      zero_invalid_routes<T><<<R, 256, 0, stream>>>(op, eid, meta, R, E, H);
      gather_A<T><<<dim3(mt, 8), 128, 0, stream>>>(xp, sr, ts, tl, tnk, meta,
                                                   tk, tAp, I, I_pad);
      tc_spmm<T><<<dim3(H / kBN, mt), kThreads, 0, stream>>>(
          w2, tk, tAp, wp, sr, te, ts, tl, tnk, meta, op, I, I_pad, H);
    };
    if (x.scalar_type() == ST::BFloat16)
      launch_tc(static_cast<__nv_bfloat16*>(nullptr));
    else if (x.scalar_type() == ST::Half)
      launch_tc(static_cast<half*>(nullptr));
    else
      STD_TORCH_CHECK(false, "moe_sparse_down: x must be bf16 or fp16");
    return;
  }

  constexpr int kHidden = kThreads * kVec;
  const int nb = (H + kHidden - 1) / kHidden,
            HB = ((H + nb - 1) / nb + 7) / 8 * 8;
  const int W = ((I + S - 1) / S + 7) / 8 * 8;
  auto* pa = reinterpret_cast<float*>(partials.data_ptr());

  auto launch = [&](auto* tag) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const T* xp = reinterpret_cast<const T*>(x.const_data_ptr());
    const T* w2 = reinterpret_cast<const T*>(w2t.const_data_ptr());
    T* op = reinterpret_cast<T*>(out.data_ptr());
    route_down<T><<<dim3(R, nb, S), (HB / kVec + 31) / 32 * 32, 0, stream>>>(
        xp, w2, eid, wp, op, pa, R, E, I, H, HB, S, W);
    if (S > 1) {
      const size_t n = (size_t)R * H;
      slice_sum<T><<<(n + 1023) / 1024, 256, 0, stream>>>(pa, op, n, S);
    }
  };
  if (x.scalar_type() == ST::BFloat16)
    launch(static_cast<__nv_bfloat16*>(nullptr));
  else if (x.scalar_type() == ST::Half)
    launch(static_cast<half*>(nullptr));
  else
    STD_TORCH_CHECK(false, "moe_sparse_down: x must be bf16 or fp16");
}
