/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Qsa.h"

#include "hip_arch_compat.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hipep::gguf::qsa {

namespace {

__device__ inline float warpSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_xor(v, offset);
  return v;
}

__device__ inline float blockSum(float v, float *scratch) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  v = warpSum(v);
  __syncthreads();
  if (lane == 0)
    scratch[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < warps; ++w)
    total += scratch[w];
  return total;
}

int64_t ceilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Block j - first new pool: one pool, a thread a value (blockDim.x >= D).
__global__ void updatePoolsKernel(const float *raw, float *pooled,
                                  const float *w, const int64_t *pos, int64_t T,
                                  int64_t kpool, int64_t D, int64_t nRot,
                                  float base, float eps) {
  extern __shared__ float vals[];
  __shared__ float scratch[32];
  const int64_t pos0 = *pos;
  if (pos0 + T < kpool)
    return;
  const int64_t lo = pos0 / kpool;
  const int64_t hi = (pos0 + T - kpool) / kpool;
  const int64_t j = lo + blockIdx.x;
  if (j > hi)
    return;
  const int d = threadIdx.x;
  float v = 0.0f;
  if (d < D) {
    for (int64_t m = 0; m < kpool; ++m)
      v += raw[(j * kpool + m) * D + d];
    v /= static_cast<float>(kpool);
  }
  const float sum = blockSum(d < D ? v * v : 0.0f, scratch);
  const float scale = rsqrtf(sum / static_cast<float>(D) + eps);
  if (d < D)
    vals[d] = v * scale * w[d];
  __syncthreads();
  if (d >= D)
    return;
  float y = vals[d];
  const int64_t half = nRot / 2;
  if (d < nRot) {
    const int64_t i = d < half ? d : d - half;
    const float theta = static_cast<float>(j * kpool) *
                        powf(powf(base, -2.0f / static_cast<float>(nRot)),
                             static_cast<float>(i));
    const float c = cosf(theta), sn = sinf(theta);
    const float x0 = vals[i], x1 = vals[i + half];
    y = d < half ? x0 * c - x1 * sn : x0 * sn + x1 * c;
  }
  pooled[j * D + d] = y;
}

constexpr int kScoreTokens = 8;
constexpr int kScorePools = 64;

// Block (pool tile x, token tile y); D values a head, H heads.
template <int D>
__global__ void scorePoolsKernel(const float *q, const float *pooled,
                                 float *scores, int64_t ld, const int64_t *pos,
                                 int64_t T, int64_t H, int64_t kpool) {
  extern __shared__ float smem[];
  float *qs = smem;                           // [kScoreTokens][H * D]
  float *ps = smem + kScoreTokens * H * D;    // [kScorePools][D + 1]
  const int64_t pos0 = *pos;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kScoreTokens;
  const int64_t j0 = static_cast<int64_t>(blockIdx.x) * kScorePools;
  const int64_t tLast = min(t0 + kScoreTokens, T) - 1;
  const int64_t nvMax = (pos0 + tLast + 1) / kpool;
  if (j0 >= nvMax)
    return;
  for (int64_t i = threadIdx.x; i < kScoreTokens * H * D; i += blockDim.x) {
    const int64_t tt = i / (H * D);
    qs[i] = t0 + tt < T ? q[(t0 + tt) * H * D + i % (H * D)] : 0.0f;
  }
  for (int64_t i = threadIdx.x; i < kScorePools * D; i += blockDim.x) {
    const int64_t jj = i / D;
    ps[jj * (D + 1) + i % D] = j0 + jj < nvMax ? pooled[(j0 + jj) * D + i % D] : 0.0f;
  }
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(D));
  for (int pair = threadIdx.x; pair < kScoreTokens * kScorePools;
       pair += blockDim.x) {
    const int tt = pair / kScorePools;
    const int jj = pair % kScorePools;
    const int64_t t = t0 + tt, j = j0 + jj;
    if (t >= T || j >= (pos0 + t + 1) / kpool)
      continue;
    const float *pr = ps + jj * (D + 1);
    float total = 0.0f;
    for (int64_t h = 0; h < H; ++h) {
      const float *qr = qs + tt * H * D + h * D;
      float dot = 0.0f;
#pragma unroll 8
      for (int d = 0; d < D; ++d)
        dot += qr[d] * pr[d];
      total += fmaxf(dot, 0.0f);
    }
    scores[t * ld + j] = total * scale;
  }
}

// Block t: the budget highest of nv non-negative scores by an 8-bit radix
// select on their bits (non-negative floats order as their bits). Scores at
// the threshold are taken from the lowest pool up: a score of exactly zero
// (every head's product negative) ties often, and the selection must not
// depend on the order the threads run in.
__global__ void selectPoolsKernel(const float *scores, int64_t ld,
                                  uint32_t *sel, int64_t words,
                                  const int64_t *pos, int64_t kpool,
                                  int64_t budget) {
  extern __shared__ uint32_t bits[]; // [words], then tied [words]
  uint32_t *tied = bits + words;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t chosen, need;
  const int64_t t = blockIdx.x;
  const int64_t nv = (*pos + t + 1) / kpool;
  for (int64_t i = threadIdx.x; i < words; i += blockDim.x) {
    bits[i] = 0;
    tied[i] = 0;
  }
  __syncthreads();
  const float *row = scores + t * ld;
  if (nv <= budget) {
    for (int64_t j = threadIdx.x; j < nv; j += blockDim.x)
      atomicOr(&bits[j / 32], 1u << (j % 32));
  } else {
    uint32_t prefix = 0, prefixMask = 0;
    if (threadIdx.x == 0)
      need = static_cast<uint32_t>(budget);
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (int i = threadIdx.x; i < 256; i += blockDim.x)
        hist[i] = 0;
      __syncthreads();
      for (int64_t j = threadIdx.x; j < nv; j += blockDim.x) {
        const uint32_t b = __float_as_uint(row[j]);
        if ((b & prefixMask) == prefix)
          atomicAdd(&hist[(b >> shift) & 255u], 1u);
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        uint32_t above = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
          if (above + hist[bin] >= need)
            break;
          above += hist[bin];
        }
        chosen = static_cast<uint32_t>(bin);
        need -= above;
      }
      __syncthreads();
      prefix |= chosen << shift;
      prefixMask |= 255u << shift;
    }
    for (int64_t j = threadIdx.x; j < nv; j += blockDim.x) {
      const uint32_t b = __float_as_uint(row[j]);
      if (b > prefix)
        atomicOr(&bits[j / 32], 1u << (j % 32));
      else if (b == prefix)
        atomicOr(&tied[j / 32], 1u << (j % 32));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t room = need;
      for (int64_t w = 0; w < words && room > 0; ++w) {
        uint32_t ties = tied[w];
        const uint32_t count = __popc(ties);
        if (count > room) {
          uint32_t lowest = 0;
          for (; room > 0; --room) {
            lowest |= ties & (0u - ties);
            ties &= ties - 1u;
          }
          ties = lowest;
        } else {
          room -= count;
        }
        bits[w] |= ties;
      }
    }
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < words; i += blockDim.x)
    sel[t * words + i] = bits[i];
}

// One block: the tile's union of pools, compacted in ascending order.
__global__ void unionPoolsKernel(const uint32_t *sel, int64_t words,
                                 const int64_t *pos, int64_t first,
                                 int64_t count, int64_t kpool, int32_t *pools,
                                 int64_t *lastRow) {
  __shared__ int32_t partial[1024];
  const int64_t rFirst = *pos + first;
  const int64_t rLast = rFirst + count - 1;
  const int64_t tailFrom = rFirst / kpool;
  const int64_t P = rLast / kpool + 1; // pools up to the one rLast is in
  const int64_t per = (P + blockDim.x - 1) / blockDim.x;
  const int64_t p0 = threadIdx.x * per;
  int32_t n = 0;
  for (int64_t p = p0; p < min(p0 + per, P); ++p) {
    bool in = p >= tailFrom;
    for (int64_t tt = 0; tt < count && !in; ++tt)
      in = (sel[(first + tt) * words + p / 32] >> (p % 32)) & 1u;
    n += in;
  }
  partial[threadIdx.x] = n;
  __syncthreads();
  // Inclusive scan (Hillis-Steele) over the threads' counts.
  for (int offset = 1; offset < static_cast<int>(blockDim.x); offset *= 2) {
    const int32_t v = threadIdx.x >= offset ? partial[threadIdx.x - offset] : 0;
    __syncthreads();
    partial[threadIdx.x] += v;
    __syncthreads();
  }
  int32_t at = partial[threadIdx.x] - n;
  for (int64_t p = p0; p < min(p0 + per, P); ++p) {
    bool in = p >= tailFrom;
    for (int64_t tt = 0; tt < count && !in; ++tt)
      in = (sel[(first + tt) * words + p / 32] >> (p % 32)) & 1u;
    if (in)
      pools[at++] = static_cast<int32_t>(p);
  }
  if (threadIdx.x == blockDim.x - 1)
    *lastRow = static_cast<int64_t>(partial[threadIdx.x]) * kpool - 1;
}

// Rows u < (lastRow + 1): the u-th cell of the union, its keys and values.
__global__ void gatherCellsKernel(const int32_t *pools, int32_t *cells,
                                  const uint4 *kCache, const uint4 *vCache,
                                  uint4 *kc, uint4 *vc, int64_t rowVecs,
                                  const int64_t *lastRow, int64_t kpool) {
  const int64_t rows = *lastRow + 1;
  for (int64_t u = blockIdx.x; u < rows; u += gridDim.x) {
    const int64_t cell = static_cast<int64_t>(pools[u / kpool]) * kpool + u % kpool;
    if (threadIdx.x == 0)
      cells[u] = static_cast<int32_t>(cell);
    for (int64_t i = threadIdx.x; i < rowVecs; i += blockDim.x) {
      kc[u * rowVecs + i] = kCache[cell * rowVecs + i];
      vc[u * rowVecs + i] = vCache[cell * rowVecs + i];
    }
  }
}

// Block (tt, column chunk): token tt's mask row over the compact cache, the
// columns past the union masked up to the next key tile.
__global__ void tileMaskKernel(const uint32_t *sel, int64_t words,
                               const int64_t *pos, int64_t first,
                               int64_t kpool, int64_t budget,
                               const int32_t *cells, const int64_t *lastRow,
                               __half *mask, int64_t cap) {
  const int64_t tt = blockIdx.y;
  const int64_t r = *pos + first + tt;
  const int64_t nv = (r + 1) / kpool;
  const bool all = nv <= budget;
  const int64_t rows = *lastRow + 1;
  const int64_t width = min(cap, (rows + 255) / 256 * 256);
  const uint32_t *bits = sel + (first + tt) * words;
  for (int64_t u = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       u < width; u += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    bool keep = false;
    if (u < rows) {
      const int64_t c = cells[u];
      const int64_t p = c / kpool;
      keep = c <= r && (p >= nv || all || ((bits[p / 32] >> (p % 32)) & 1u));
    }
    mask[tt * cap + u] = keep ? __float2half(0.0f) : __float2half(-INFINITY);
  }
}

// The sparse attention kernel: 64 query rows (TT tokens x R query heads of one
// KV head), each row's D values split between 4 threads; key batches of
// kBatchPools pools staged in LDS.
constexpr int kAttendRows = 64;
constexpr int kAttendThreads = 256;
constexpr int kBatchPools = 8;
constexpr int kMaxPools = 12288; // pools a union may list (LDS budget)

template <int D, int R, int KPOOL>
__global__ void __launch_bounds__(kAttendThreads)
    attendKernel(const float *q, const __half *kCache, const __half *vCache,
                 const uint32_t *sel, int64_t words, const int64_t *pos,
                 int64_t T, int64_t H, int64_t G, float scale, float *out) {
  constexpr int TT = kAttendRows / R;
  constexpr int Q = D / 4;                     // values a thread holds
  constexpr int KEYS = kBatchPools * KPOOL;
  __shared__ __half ks[KEYS][D + 8];
  __shared__ __half vs[KEYS][D + 8];
  __shared__ uint8_t keep[TT][KEYS];
  __shared__ uint16_t list[kMaxPools];
  __shared__ int32_t counts[kAttendThreads];
  __shared__ int32_t listSize;

  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * TT;
  const int64_t g = blockIdx.y;
  const int64_t pos0 = *pos;
  const int64_t tokens = min(static_cast<int64_t>(TT), T - t0);
  const int64_t rFirst = pos0 + t0, rLast = rFirst + tokens - 1;
  const int64_t P = rLast / KPOOL + 1;        // pools up to rLast's
  const int64_t tailFrom = rFirst / KPOOL;

  // The union: pools some token selected, and the pools the tails are in.
  {
    const int64_t per = (P + kAttendThreads - 1) / kAttendThreads;
    const int64_t p0 = threadIdx.x * per;
    const int64_t p1 = min(p0 + per, P);
    auto inUnion = [&](int64_t p) {
      if (p >= tailFrom)
        return true;
      uint32_t bit = 0;
      for (int64_t tt = 0; tt < tokens; ++tt)
        bit |= sel[(t0 + tt) * words + p / 32] >> (p % 32);
      return (bit & 1u) != 0;
    };
    int32_t n = 0;
    for (int64_t p = p0; p < p1; ++p)
      n += inUnion(p);
    counts[threadIdx.x] = n;
    __syncthreads();
    for (int offset = 1; offset < kAttendThreads; offset *= 2) {
      const int32_t v = threadIdx.x >= offset ? counts[threadIdx.x - offset] : 0;
      __syncthreads();
      counts[threadIdx.x] += v;
      __syncthreads();
    }
    int32_t at = counts[threadIdx.x] - n;
    for (int64_t p = p0; p < p1; ++p)
      if (inUnion(p) && at < kMaxPools)
        list[at++] = static_cast<uint16_t>(p);
    if (threadIdx.x == kAttendThreads - 1)
      listSize = min(counts[threadIdx.x], kMaxPools);
    __syncthreads();
  }

  // This thread's row (token tt, query head g * R + h) and quarter of D.
  const int row = threadIdx.x / 4;
  const int quarter = threadIdx.x % 4;
  const int tt = row / R;
  const int h = row % R;
  const bool live = tt < tokens;
  const int64_t r = rFirst + tt;
  const int64_t nv = (r + 1) / KPOOL;
  float qv[Q], acc[Q];
  const float *qr = q + ((t0 + tt) * H + g * R + h) * D + quarter * Q;
#pragma unroll
  for (int i = 0; i < Q; ++i) {
    qv[i] = live ? qr[i] * scale : 0.0f;
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  const int64_t rowStride = G * D; // halves a cache row

  for (int b0 = 0; b0 < listSize; b0 += kBatchPools) {
    const int nb = min(kBatchPools, listSize - b0);
    __syncthreads();
    // Keys and values of the batch's cells, 8 halves a load.
    for (int i = threadIdx.x; i < KEYS * D / 8; i += kAttendThreads) {
      const int key = i / (D / 8);
      const int part = i % (D / 8);
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (key / KPOOL < nb) {
        const int64_t cell = static_cast<int64_t>(list[b0 + key / KPOOL]) * KPOOL + key % KPOOL;
        kv = reinterpret_cast<const uint4 *>(kCache + cell * rowStride + g * D)[part];
        vv = reinterpret_cast<const uint4 *>(vCache + cell * rowStride + g * D)[part];
      }
      *reinterpret_cast<uint4 *>(&ks[key][part * 8]) = kv;
      *reinterpret_cast<uint4 *>(&vs[key][part * 8]) = vv;
    }
    for (int i = threadIdx.x; i < TT * KEYS; i += kAttendThreads) {
      const int t = i / KEYS;
      const int key = i % KEYS;
      bool k = false;
      if (t < tokens && key / KPOOL < nb) {
        const int64_t p = list[b0 + key / KPOOL];
        const int64_t cell = p * KPOOL + key % KPOOL;
        const int64_t rt = rFirst + t;
        const int64_t nvt = (rt + 1) / KPOOL;
        k = cell <= rt &&
            (p >= nvt || ((sel[(t0 + t) * words + p / 32] >> (p % 32)) & 1u));
      }
      keep[t][key] = k;
    }
    __syncthreads();

    float s[KEYS];
    float mb = -INFINITY;
#pragma unroll
    for (int key = 0; key < KEYS; ++key) {
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < Q; ++i)
        dot += qv[i] * __half2float(ks[key][quarter * Q + i]);
      dot += __shfl_xor(dot, 1);
      dot += __shfl_xor(dot, 2);
      s[key] = live && keep[tt][key] ? dot : -INFINITY;
      mb = fmaxf(mb, s[key]);
    }
    const float mNew = fmaxf(m, mb);
    if (mNew == -INFINITY)
      continue; // nothing kept yet for this row
    const float corr = __expf(m - mNew);
    l *= corr;
#pragma unroll
    for (int i = 0; i < Q; ++i)
      acc[i] *= corr;
#pragma unroll
    for (int key = 0; key < KEYS; ++key) {
      const float p = __expf(s[key] - mNew);
      l += p;
#pragma unroll
      for (int i = 0; i < Q; ++i)
        acc[i] += p * __half2float(vs[key][quarter * Q + i]);
    }
    m = mNew;
  }
  if (!live)
    return;
  float *o = out + ((t0 + tt) * H + g * R + h) * D + quarter * Q;
  const float inv = 1.0f / l;
#pragma unroll
  for (int i = 0; i < Q; ++i)
    o[i] = acc[i] * inv;
}

// The WMMA kernel (gfx11 wave32 layouts): a workgroup of 4 waves takes two
// consecutive tokens' R = 8 query heads of one KV head - one 16-row M tile -
// over the union of the two tokens' selections (at most 2 * budget pools plus
// the tails'), masked per token. Per chunk of 16 keys each wave multiplies 64
// of the D values (S partials summed in LDS), every wave keeps the softmax,
// and each multiplies P by its 64 columns of V (staged transposed in LDS).
constexpr int kWmmaMaxList = 1040;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

__global__ void __launch_bounds__(128)
    attendWmmaKernelEntry(const float *q, const __half *kCache,
                          const __half *vCache, const uint32_t *sel,
                          int64_t words, const int64_t *pos, int64_t T,
                          int64_t H, int64_t G, float scale, float *out) {
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
  constexpr int D = 256, R = 8, KPOOL = 4, KEYS = 16;
  __shared__ uint16_t list[kWmmaMaxList];
  __shared__ uint8_t picks[kWmmaMaxList];  // bit j: token j selected the pool
  __shared__ int32_t counts[128];
  __shared__ int32_t listSize;
  __shared__ float sPart[4][16][16];
  __shared__ __align__(16) _Float16 vT[D][KEYS + 8];
  __shared__ __align__(16) _Float16 pT[16][KEYS + 8];

  const int tid = threadIdx.x;
  const int wave = tid / 32, lane = tid % 32, col = lane % 16, half = lane / 16;
  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * 2;
  const int64_t g = blockIdx.y;
  const int64_t tokens = min<int64_t>(2, T - t0);
  const int64_t rFirst = *pos + t0, rLast = rFirst + tokens - 1;
  const int64_t P = rLast / KPOOL + 1;
  const int64_t tailFrom = rFirst / KPOOL;
  const int64_t nw = (P + 31) / 32;

  // The union of the two selections and the tails' pools, ascending.
  {
    const int64_t per = (nw + 127) / 128;
    const int64_t w0 = tid * per, w1 = min(w0 + per, nw);
    auto word = [&](int64_t w, uint32_t &a, uint32_t &b) {
      a = sel[t0 * words + w];
      b = tokens > 1 ? sel[(t0 + 1) * words + w] : 0u;
      uint32_t u = a | b;
      const int64_t base = w * 32;
      if (base + 31 >= tailFrom) // the tails' pools are always in
        u |= tailFrom <= base ? ~0u : ~0u << (tailFrom - base);
      if (base + 32 > P) // nothing past rLast's pool
        u &= (P - base) >= 32 ? ~0u : (1u << (P - base)) - 1u;
      return u;
    };
    int32_t n = 0;
    for (int64_t w = w0; w < w1; ++w) {
      uint32_t a, b;
      n += __popc(word(w, a, b));
    }
    counts[tid] = n;
    __syncthreads();
    for (int offset = 1; offset < 128; offset *= 2) {
      const int32_t v = tid >= offset ? counts[tid - offset] : 0;
      __syncthreads();
      counts[tid] += v;
      __syncthreads();
    }
    int32_t at = counts[tid] - n;
    for (int64_t w = w0; w < w1; ++w) {
      uint32_t a, b;
      uint32_t u = word(w, a, b);
      while (u && at < kWmmaMaxList) {
        const int bit = __ffs(u) - 1;
        u &= u - 1;
        list[at] = static_cast<uint16_t>(w * 32 + bit);
        picks[at] = static_cast<uint8_t>(((a >> bit) & 1u) | (((b >> bit) & 1u) << 1));
        ++at;
      }
    }
    if (tid == 127)
      listSize = min(counts[127], kWmmaMaxList);
    __syncthreads();
  }

  // Q as A fragments: row `col` (token col / 8, head col % 8), the wave's four
  // 16-value k steps.
  Half16 qa[4];
  {
    const int64_t tj = t0 + col / R;
    const bool live = col / R < tokens;
    const float *qr = q + (tj * H + g * R + col % R) * D + wave * 64;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int i = 0; i < 16; ++i)
        qa[kk][i] = static_cast<_Float16>(live ? qr[kk * 16 + i] : 0.0f);
  }
  // Rows of this lane's accumulator entries: 2i + half.
  int64_t rowR[8], rowNv[8];
  bool rowLive[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = 2 * i + half;
    rowLive[i] = row / R < tokens;
    rowR[i] = rFirst + row / R;
    rowNv[i] = (rowR[i] + 1) / KPOOL;
  }
  Float8 o[4] = {};
  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0f;
  }
  const int64_t rowStride = G * D;

  const int chunks = (listSize * KPOOL + KEYS - 1) / KEYS;
  // The cell of key `ki` of the list (cell 0, finite and masked, past it).
  auto cellOf = [&](int ki) -> int64_t {
    const int e = ki / KPOOL;
    return e < listSize ? static_cast<int64_t>(list[e]) * KPOOL + ki % KPOOL : 0;
  };
  // A chunk's loads, issued a chunk ahead: this lane's key's four 16-value
  // slices of the wave's D range, and V for two (key pair, part) slots - keys
  // 2kp, 2kp+1, values part*8.. - so the transposed stores pair the keys.
  Half16 kNext[4];
  uint4 vNext[2][2];
  auto prefetch = [&](int c) {
    const int64_t kc = cellOf(c * KEYS + col);
    const __half *kr = kCache + kc * rowStride + g * D + wave * 64;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      kNext[kk] = *reinterpret_cast<const Half16 *>(kr + kk * 16);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int slot = tid + j * 128;
      const int kp = slot / (D / 8), part = slot % (D / 8);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int64_t vc = cellOf(c * KEYS + 2 * kp + e);
        vNext[j][e] = reinterpret_cast<const uint4 *>(vCache + vc * rowStride + g * D)[part];
      }
    }
  };
  if (chunks > 0)
    prefetch(0);

  for (int c = 0; c < chunks; ++c) {
    Half16 kCur[4];
    uint4 vCur[2][2];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      kCur[kk] = kNext[kk];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        vCur[j][e] = vNext[j][e];
    if (c + 1 < chunks)
      prefetch(c + 1);

    // This lane's key (column): cell of entry (c * 16 + col) / 4.
    const int keyIndex = c * KEYS + col;
    const int entry = keyIndex / KPOOL;
    const bool inList = entry < listSize;
    const int64_t pool = inList ? list[entry] : 0;
    const int64_t cell = pool * KPOOL + keyIndex % KPOOL;
    const uint8_t pick = inList ? picks[entry] : 0;

    Float8 s = {};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], kCur[kk], s);
    __syncthreads(); // the previous chunk's readers of sPart, vT and pT
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sPart[wave][2 * i + half][col] = s[i];
    // V of the chunk, transposed: vT[d][key], two keys a 32-bit store.
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int slot = tid + j * 128;
      const int kp = slot / (D / 8), part = slot % (D / 8);
      const uint16_t *a = reinterpret_cast<const uint16_t *>(&vCur[j][0]);
      const uint16_t *b = reinterpret_cast<const uint16_t *>(&vCur[j][1]);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        *reinterpret_cast<uint32_t *>(&vT[part * 8 + e][2 * kp]) =
            static_cast<uint32_t>(a[e]) | (static_cast<uint32_t>(b[e]) << 16);
    }
    __syncthreads();

    // The full scores, masked, and the online softmax of each row.
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 2 * i + half;
      float v = (sPart[0][row][col] + sPart[1][row][col] + sPart[2][row][col] +
                 sPart[3][row][col]) * scale;
      const int j = row / R;
      const bool keepKey = inList && rowLive[i] && cell <= rowR[i] &&
                           (pool >= rowNv[i] || ((pick >> j) & 1));
      v = keepKey ? v : -INFINITY;
      float mx = v;
#pragma unroll
      for (int offset = 8; offset > 0; offset /= 2)
        mx = fmaxf(mx, __shfl_xor(mx, offset));
      const float mNew = fmaxf(m[i], mx);
      const float corr = mNew == -INFINITY ? 1.0f : __expf(m[i] - mNew);
      p[i] = mNew == -INFINITY ? 0.0f : __expf(v - mNew);
      float sum = p[i];
#pragma unroll
      for (int offset = 8; offset > 0; offset /= 2)
        sum += __shfl_xor(sum, offset);
      l[i] = l[i] * corr + sum;
      m[i] = mNew;
#pragma unroll
      for (int n = 0; n < 4; ++n)
        o[n][i] *= corr;
    }
    if (wave == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        pT[2 * i + half][col] = static_cast<_Float16>(p[i]);
    }
    __syncthreads();
    // P (rows x keys) as an A fragment, V's columns as B fragments; LDS rows
    // are 48 bytes, so each fragment is two 16-byte reads.
    const Half16 pa = *reinterpret_cast<const Half16 *>(&pT[col][0]);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int d = wave * 64 + n * 16 + col;
      const Half16 vb = *reinterpret_cast<const Half16 *>(&vT[d][0]);
      o[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o[n]);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (!rowLive[i] || l[i] == 0.0f)
      continue;
    const int row = 2 * i + half;
    const int64_t tj = t0 + row / R;
    float *orow = out + (tj * H + g * R + row % R) * D + wave * 64;
    const float inv = 1.0f / l[i];
#pragma unroll
    for (int n = 0; n < 4; ++n)
      orow[n * 16 + col] = o[n][i] * inv;
  }
#else
  __builtin_trap(); // launched only where useWmma() holds
#endif
}

// Eight tokens a workgroup: 8 waves, 64 rows (8 tokens x R = 8 query heads
// of one KV head, four 16-row M tiles) over the union of the eight
// selections and tails. Wave w multiplies M tile w % 4 by the keys over half
// w / 4 of D (the halves' S partials summed in LDS) and by V over the same
// half of D. A chunk's keys and values, staged once in LDS, serve all eight
// tokens, which is what the two-token kernel spends its time re-reading.
constexpr int kWide = 8;                       // tokens a workgroup
constexpr int kWideMaxList = kWide * 512 + 16; // the budget's pools, the tails

__global__ void __launch_bounds__(256)
    attendWideKernel(const float *q, const __half *kCache, const __half *vCache,
                     const uint32_t *sel, int64_t words, const int64_t *pos,
                     int64_t T, int64_t H, int64_t G, float scale, float *out) {
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
  constexpr int D = 256, R = 8, KPOOL = 4, KEYS = 16;
  __shared__ uint16_t list[kWideMaxList];
  __shared__ uint8_t picks[kWideMaxList]; // bit j: token j selected the pool
  __shared__ int32_t counts[256];
  __shared__ int32_t listSize;
  __shared__ __align__(16) _Float16 ks[KEYS][D + 8];
  __shared__ __align__(16) _Float16 vT[D][KEYS + 8];
  __shared__ float sPart[8][16][16];
  __shared__ __align__(16) _Float16 pT[4][16][KEYS + 8];

  const int tid = threadIdx.x;
  const int wave = tid / 32, lane = tid % 32, col = lane % 16, half = lane / 16;
  const int mt = wave % 4, kh = wave / 4;
  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kWide;
  const int64_t g = blockIdx.y;
  const int64_t tokens = min<int64_t>(kWide, T - t0);
  const int64_t rFirst = *pos + t0, rLast = rFirst + tokens - 1;
  const int64_t P = rLast / KPOOL + 1;
  const int64_t tailFrom = rFirst / KPOOL;
  const int64_t nw = (P + 31) / 32;

  {
    const int64_t per = (nw + 255) / 256;
    const int64_t w0 = tid * per, w1 = min(w0 + per, nw);
    auto word = [&](int64_t w, uint32_t *b) {
      uint32_t u = 0;
#pragma unroll
      for (int j = 0; j < kWide; ++j) {
        b[j] = j < tokens ? sel[(t0 + j) * words + w] : 0u;
        u |= b[j];
      }
      const int64_t base = w * 32;
      if (base + 31 >= tailFrom)
        u |= tailFrom <= base ? ~0u : ~0u << (tailFrom - base);
      if (base + 32 > P)
        u &= (P - base) >= 32 ? ~0u : (1u << (P - base)) - 1u;
      return u;
    };
    uint32_t b[kWide];
    int32_t n = 0;
    for (int64_t w = w0; w < w1; ++w)
      n += __popc(word(w, b));
    counts[tid] = n;
    __syncthreads();
    for (int offset = 1; offset < 256; offset *= 2) {
      const int32_t v = tid >= offset ? counts[tid - offset] : 0;
      __syncthreads();
      counts[tid] += v;
      __syncthreads();
    }
    int32_t at = counts[tid] - n;
    for (int64_t w = w0; w < w1; ++w) {
      uint32_t u = word(w, b);
      while (u && at < kWideMaxList) {
        const int bit = __ffs(u) - 1;
        u &= u - 1;
        uint8_t pk = 0;
#pragma unroll
        for (int j = 0; j < kWide; ++j)
          pk |= static_cast<uint8_t>(((b[j] >> bit) & 1u) << j);
        list[at] = static_cast<uint16_t>(w * 32 + bit);
        picks[at] = pk;
        ++at;
      }
    }
    if (tid == 255)
      listSize = min(counts[255], kWideMaxList);
    __syncthreads();
  }

  // Q of M tile mt (row = mt * 16 + col: token row / 8, head row % 8), the
  // eight 16-value k steps of half kh of D.
  Half16 qa[8];
  {
    const int row = mt * 16 + col;
    const bool live = row / R < tokens;
    const float *qr = q + ((t0 + row / R) * H + g * R + row % R) * D + kh * 128;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
      for (int i = 0; i < 16; ++i)
        qa[kk][i] = static_cast<_Float16>(live ? qr[kk * 16 + i] : 0.0f);
  }
  int32_t rowR[8], rowNv[8], rowTok[8];
  bool rowLive[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = mt * 16 + 2 * i + half;
    rowTok[i] = row / R;
    rowLive[i] = rowTok[i] < tokens;
    rowR[i] = static_cast<int32_t>(rFirst + rowTok[i]);
    rowNv[i] = (rowR[i] + 1) / KPOOL;
  }
  Float8 o[8] = {};
  float m[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0f;
  }
  const int64_t rowStride = G * D;
  auto cellOf = [&](int ki) -> int64_t {
    const int e = ki / KPOOL;
    return e < listSize ? static_cast<int64_t>(list[e]) * KPOOL + ki % KPOOL : 0;
  };
  // A chunk's loads, a chunk ahead: K row tid / 32's part tid % 32 twice
  // over (16 keys x 32 parts = 512 = 2 per thread), V for (key pair, part)
  // slot tid: keys 2kp, 2kp + 1.
  uint4 kNext[2], vNext[2];
  auto prefetch = [&](int c) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int slot = tid + j * 256;
      const int key = slot / 32, part = slot % 32;
      kNext[j] = reinterpret_cast<const uint4 *>(
          kCache + cellOf(c * KEYS + key) * rowStride + g * D)[part];
    }
    const int kp = tid / 32, part = tid % 32;
#pragma unroll
    for (int e = 0; e < 2; ++e)
      vNext[e] = reinterpret_cast<const uint4 *>(
          vCache + cellOf(c * KEYS + 2 * kp + e) * rowStride + g * D)[part];
  };
  const int chunks = (listSize * KPOOL + KEYS - 1) / KEYS;
  if (chunks > 0)
    prefetch(0);

  for (int c = 0; c < chunks; ++c) {
    __syncthreads(); // the previous chunk's readers of ks, vT, sPart and pT
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int slot = tid + j * 256;
      *reinterpret_cast<uint4 *>(&ks[slot / 32][(slot % 32) * 8]) = kNext[j];
    }
    {
      const int kp = tid / 32, part = tid % 32;
      const uint16_t *a = reinterpret_cast<const uint16_t *>(&vNext[0]);
      const uint16_t *b = reinterpret_cast<const uint16_t *>(&vNext[1]);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        *reinterpret_cast<uint32_t *>(&vT[part * 8 + e][2 * kp]) =
            static_cast<uint32_t>(a[e]) | (static_cast<uint32_t>(b[e]) << 16);
    }
    __syncthreads();
    if (c + 1 < chunks)
      prefetch(c + 1);

    Float8 s = {};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const Half16 kb = *reinterpret_cast<const Half16 *>(&ks[col][kh * 128 + kk * 16]);
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], kb, s);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sPart[wave][2 * i + half][col] = s[i];
    __syncthreads();

    const int keyIndex = c * KEYS + col;
    const int entry = keyIndex / KPOOL;
    const bool inList = entry < listSize;
    const int32_t pool = inList ? list[entry] : 0;
    const int32_t cell = pool * KPOOL + keyIndex % KPOOL;
    const uint8_t pick = inList ? picks[entry] : 0;
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = 2 * i + half;
      float v = (sPart[mt][r][col] + sPart[mt + 4][r][col]) * scale;
      const bool keepKey = inList && rowLive[i] && cell <= rowR[i] &&
                           (pool >= rowNv[i] || ((pick >> rowTok[i]) & 1));
      v = keepKey ? v : -INFINITY;
      float mx = v;
#pragma unroll
      for (int offset = 8; offset > 0; offset /= 2)
        mx = fmaxf(mx, __shfl_xor(mx, offset));
      const float mNew = fmaxf(m[i], mx);
      const float corr = mNew == -INFINITY ? 1.0f : __expf(m[i] - mNew);
      p[i] = mNew == -INFINITY ? 0.0f : __expf(v - mNew);
      float sum = p[i];
#pragma unroll
      for (int offset = 8; offset > 0; offset /= 2)
        sum += __shfl_xor(sum, offset);
      l[i] = l[i] * corr + sum;
      m[i] = mNew;
#pragma unroll
      for (int n = 0; n < 8; ++n)
        o[n][i] *= corr;
    }
    if (kh == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        pT[mt][2 * i + half][col] = static_cast<_Float16>(p[i]);
    }
    __syncthreads();
    const Half16 pa = *reinterpret_cast<const Half16 *>(&pT[mt][col][0]);
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const Half16 vb = *reinterpret_cast<const Half16 *>(&vT[kh * 128 + n * 16 + col][0]);
      o[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, o[n]);
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (!rowLive[i] || l[i] == 0.0f)
      continue;
    const int row = mt * 16 + 2 * i + half;
    float *orow = out + ((t0 + row / R) * H + g * R + row % R) * D + kh * 128;
    const float inv = 1.0f / l[i];
#pragma unroll
    for (int n = 0; n < 8; ++n)
      orow[n * 16 + col] = o[n][i] * inv;
  }
#else
  __builtin_trap();
#endif
}

// gfx11's wave32 WMMA layouts, which attendWmmaKernelEntry assumes.
bool useWmma() {
  static const bool gfx11 = [] {
    int device = 0;
    hipDeviceProp_t props;
    if (hipGetDevice(&device) != hipSuccess ||
        hipGetDeviceProperties(&props, device) != hipSuccess)
      return false;
    return std::strncmp(props.gcnArchName, "gfx11", 5) == 0;
  }();
  return gfx11;
}

} // namespace

hipError_t attend(hipStream_t s, const float *q, const void *kCache,
                  const void *vCache, const uint32_t *sel, int64_t words,
                  const int64_t *pos, int64_t T, int64_t H, int64_t G,
                  int64_t D, int64_t kpool, float scale, float *out,
                  int64_t visiblePools, int64_t wideBelowPools) {
  if (D != 256 || H / G != 8 || kpool != 4 || H % G != 0)
    return hipErrorInvalidValue;
  constexpr int TT = kAttendRows / 8;
  (void)hipGetLastError();
  // Eight tokens share keys best while their selections overlap: a step of
  // many tokens over at most wideBelowPools visible pools. Past that (or a
  // step of a few) the eight's union outgrows what sharing saves.
  if (useWmma() && T >= 64 && visiblePools <= wideBelowPools) {
    hipLaunchKernelGGL(attendWideKernel,
                       dim3(static_cast<unsigned>(ceilDiv(T, kWide)),
                            static_cast<unsigned>(G)),
                       dim3(256), 0, s, q, static_cast<const __half *>(kCache),
                       static_cast<const __half *>(vCache), sel, words, pos, T,
                       H, G, scale, out);
    return hipGetLastError();
  }
  if (useWmma()) {
    hipLaunchKernelGGL(attendWmmaKernelEntry,
                       dim3(static_cast<unsigned>(ceilDiv(T, 2)),
                            static_cast<unsigned>(G)),
                       dim3(128), 0, s, q, static_cast<const __half *>(kCache),
                       static_cast<const __half *>(vCache), sel, words, pos, T,
                       H, G, scale, out);
    return hipGetLastError();
  }
  hipLaunchKernelGGL((attendKernel<256, 8, 4>),
                     dim3(static_cast<unsigned>(ceilDiv(T, TT)),
                          static_cast<unsigned>(G)),
                     dim3(kAttendThreads), 0, s, q,
                     static_cast<const __half *>(kCache),
                     static_cast<const __half *>(vCache), sel, words, pos, T, H,
                     G, scale, out);
  return hipGetLastError();
}

hipError_t updatePools(hipStream_t s, const float *raw, float *pooled,
                       const float *w, const int64_t *pos, int64_t T,
                       int64_t kpool, int64_t D, int64_t nRot, float base,
                       float eps) {
  if (D > 1024)
    return hipErrorInvalidValue;
  const int threads = static_cast<int>(ceilDiv(D, 64) * 64);
  (void)hipGetLastError();
  hipLaunchKernelGGL(updatePoolsKernel,
                     dim3(static_cast<unsigned>(T / kpool + 2)), dim3(threads),
                     D * sizeof(float), s, raw, pooled, w, pos, T, kpool, D,
                     nRot, base, eps);
  return hipGetLastError();
}

hipError_t scorePools(hipStream_t s, const float *q, const float *pooled,
                      float *scores, int64_t ld, const int64_t *pos, int64_t T,
                      int64_t H, int64_t D, int64_t kpool, int64_t maxPools) {
  if (D != 128 || maxPools <= 0)
    return maxPools <= 0 ? hipSuccess : hipErrorInvalidValue;
  const size_t lds = (kScoreTokens * H * D + kScorePools * (D + 1)) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(ceilDiv(maxPools, kScorePools)),
                  static_cast<unsigned>(ceilDiv(T, kScoreTokens)));
  (void)hipGetLastError();
  hipLaunchKernelGGL(scorePoolsKernel<128>, grid, dim3(256), lds, s, q, pooled,
                     scores, ld, pos, T, H, kpool);
  return hipGetLastError();
}

hipError_t selectPools(hipStream_t s, const float *scores, int64_t ld,
                       uint32_t *sel, int64_t words, const int64_t *pos,
                       int64_t T, int64_t kpool, int64_t budget) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(selectPoolsKernel, dim3(static_cast<unsigned>(T)),
                     dim3(256), 2 * words * sizeof(uint32_t), s, scores, ld,
                     sel, words, pos, kpool, budget);
  return hipGetLastError();
}

hipError_t compactTile(hipStream_t s, const uint32_t *sel, int64_t words,
                       const int64_t *pos, int64_t first, int64_t count,
                       int64_t kpool, int64_t budget, int32_t *pools,
                       int32_t *cells, const void *kCache, const void *vCache,
                       void *kc, void *vc, int64_t rowHalves, int64_t *lastRow,
                       void *mask, int64_t cap) {
  if (rowHalves % 8 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(unionPoolsKernel, dim3(1), dim3(1024), 0, s, sel, words,
                     pos, first, count, kpool, pools, lastRow);
  hipLaunchKernelGGL(gatherCellsKernel, dim3(1024), dim3(64), 0, s, pools, cells,
                     static_cast<const uint4 *>(kCache),
                     static_cast<const uint4 *>(vCache), static_cast<uint4 *>(kc),
                     static_cast<uint4 *>(vc), rowHalves / 8, lastRow, kpool);
  hipLaunchKernelGGL(tileMaskKernel,
                     dim3(static_cast<unsigned>(ceilDiv(cap, 256 * 8)),
                          static_cast<unsigned>(count)),
                     dim3(256), 0, s, sel, words, pos, first, kpool, budget,
                     cells, lastRow, static_cast<__half *>(mask), cap);
  return hipGetLastError();
}

} // namespace hipep::gguf::qsa
