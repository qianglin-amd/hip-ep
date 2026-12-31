/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Qsa.h"

#include "KvPageRows.h"

#include "hip_arch_compat.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hipep::gguf::qsa {

namespace {

// The WMMA kernels' types. gfx11 wave32 layouts: lane `col` of operand A
// holds 16 K values of row col, of operand B 16 K values of column col (both
// halves of the wave alike), and element i of the result in lane (col, half)
// is row 2 i + half by column col.
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Word4 = uint32_t __attribute__((ext_vector_type(4)));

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
__global__ void updatePoolsKernel(PagedRows raw, PagedRows pooled,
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
    // A pool's cells are in one page.
    const float *cells = pagedRowOf<const float>(raw, j * kpool, D);
    for (int64_t m = 0; m < kpool; ++m)
      v += cells[m * D + d];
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
  pagedRowOf<__half>(pooled, j, D)[d] = __float2half(y);
}

constexpr int kScoreTokens = 8;
constexpr int kScorePools = 64;

// Block (pool tile x, token tile y); D values a head, H heads.
template <int D>
__global__ void scorePoolsKernel(const __half *q, PagedRows pooledRows,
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
  // The block's pools are in one page (scorePools() checks).
  const __half *pooled = pagedRowOf<const __half>(pooledRows, j0, D) - j0 * D;
  for (int64_t i = threadIdx.x; i < kScoreTokens * H * D; i += blockDim.x) {
    const int64_t tt = i / (H * D);
    qs[i] = t0 + tt < T ? __half2float(q[(t0 + tt) * H * D + i % (H * D)]) : 0.0f;
  }
  for (int64_t i = threadIdx.x; i < kScorePools * D; i += blockDim.x) {
    const int64_t jj = i / D;
    ps[jj * (D + 1) + i % D] =
        j0 + jj < nvMax ? __half2float(pooled[(j0 + jj) * D + i % D]) : 0.0f;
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

// The WMMA scores: a workgroup of one wave takes eight consecutive tokens -
// two 16-row tiles of (token, head) rows, held in registers as operand A -
// over a segment of the pools, sixteen a step, read in place as operand B.
// Lane (col, half) then holds pool col against rows 2 i + half, a token's
// four heads two elements in each half of the wave.
constexpr int kScoreSegment = 1024; // pools a workgroup scores
constexpr int kScoreStep = 16;

__global__ void __launch_bounds__(32)
    scorePoolsWmmaKernel(const __half *q, PagedRows pooledRows, float *scores,
                         int64_t ld, const int64_t *pos, int64_t T,
                         int64_t kpool) {
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
  constexpr int D = 128, H = 4, TILES = 2, CHUNKS = D / 16;
  const int col = threadIdx.x % 16, half = threadIdx.x / 16;
  const int64_t pos0 = *pos;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * (TILES * 4);
  const int64_t j0 = static_cast<int64_t>(blockIdx.x) * kScoreSegment;
  const int64_t tLast = min(t0 + TILES * 4, T) - 1;
  const int64_t jEnd = min((pos0 + tLast + 1) / kpool, j0 + kScoreSegment);
  if (j0 >= jEnd)
    return;
  // The segment's pools are in one page (scorePools() checks).
  const __half *pooled = pagedRowOf<const __half>(pooledRows, j0, D) - j0 * D;
  Half16 qa[TILES][CHUNKS];
#pragma unroll
  for (int m = 0; m < TILES; ++m) {
    const int64_t t = t0 + 4 * m + col / H;
    const __half *qr = q + (t * H + col % H) * D;
#pragma unroll
    for (int kk = 0; kk < CHUNKS; ++kk)
      qa[m][kk] = t < T ? *reinterpret_cast<const Half16 *>(qr + kk * 16)
                        : Half16{};
  }
  // The tokens this lane stores: two of each tile's four.
  int64_t nv[TILES][2];
  float *row[TILES][2];
#pragma unroll
  for (int m = 0; m < TILES; ++m)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int64_t t = t0 + 4 * m + 2 * half + e;
      nv[m][e] = t < T ? (pos0 + t + 1) / kpool : 0;
      row[m][e] = scores + t * ld + col;
    }
  const float scale = rsqrtf(static_cast<float>(D));
  for (int64_t j = j0; j < jEnd; j += kScoreStep) {
    const __half *pr = pooled + (j + col) * D;
    Float8 s[TILES];
#pragma unroll
    for (int m = 0; m < TILES; ++m)
      s[m] = Float8{};
#pragma unroll
    for (int kk = 0; kk < CHUNKS; ++kk) {
      const Half16 pb = *reinterpret_cast<const Half16 *>(pr + kk * 16);
#pragma unroll
      for (int m = 0; m < TILES; ++m)
        s[m] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[m][kk], pb, s[m]);
    }
#pragma unroll
    for (int m = 0; m < TILES; ++m) {
      float total[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        total[k] = fmaxf(s[m][2 * k], 0.0f) + fmaxf(s[m][2 * k + 1], 0.0f);
        total[k] += __shfl_xor(total[k], 16);
      }
#pragma unroll
      for (int e = 0; e < 2; ++e)
        if (j + col < nv[m][e])
          row[m][e][j] = (half ? total[2 + e] : total[e]) * scale;
    }
  }
#else
  __builtin_trap(); // launched only where useWmma() holds
#endif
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

// The sparse attention kernel: 64 query rows (TT tokens x R query heads of one
// KV head), each row's D values split between 4 threads; key batches of
// kBatchPools pools staged in LDS.
constexpr int kAttendRows = 64;
constexpr int kAttendThreads = 256;
constexpr int kBatchPools = 8;
constexpr int kMaxPools = 12288; // pools a union may list (LDS budget)

template <int D, int R, int KPOOL>
__global__ void __launch_bounds__(kAttendThreads)
    attendKernel(const float *q, PagedRows kCache, PagedRows vCache,
                 const uint32_t *sel, int64_t words, const int64_t *pos,
                 int64_t T, int64_t H, int64_t G, float scale, float *out,
                 int groupTokens) {
  constexpr int TT = kAttendRows / R; // the most tokens of a workgroup
  constexpr int Q = D / 4;                     // values a thread holds
  constexpr int KEYS = kBatchPools * KPOOL;
  __shared__ __half ks[KEYS][D + 8];
  __shared__ __half vs[KEYS][D + 8];
  __shared__ uint8_t keep[TT][KEYS];
  __shared__ uint16_t list[kMaxPools];
  __shared__ int32_t counts[kAttendThreads];
  __shared__ int32_t listSize;

  const int64_t t0 = static_cast<int64_t>(blockIdx.x) * groupTokens;
  const int64_t g = blockIdx.y;
  const int64_t pos0 = *pos;
  const int64_t tokens = min(static_cast<int64_t>(groupTokens), T - t0);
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
        kv = reinterpret_cast<const uint4 *>(
            pagedRowOf<const __half>(kCache, cell, rowStride) + g * D)[part];
        vv = reinterpret_cast<const uint4 *>(
            pagedRowOf<const __half>(vCache, cell, rowStride) + g * D)[part];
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

// Pools a pair of tokens may list, in whole steps of four: both selections
// and the two pools their tails can be in.
constexpr int kPairList = 1040;
constexpr int kPairBudget = (kPairList - 2) / 2;
// Workgroups of the pair kernel at most that look a step ahead
// (attendPairKernel): a grid of so few does not fill the device.
constexpr int64_t kAheadWorkgroups = 64;

// Block (pool - the step's first pool, g): the pool's values of KV head g in
// the order operand B reads them,
// vPool[pool][g][col][n][key] = V[cell 4 pool + key][g][16 n + col]:
// 16 keys of a value column are four pools' 8-byte groups, and what a lane
// reads of a pool is contiguous.
__global__ void poolValuesKernel(PagedRows vCache, PagedRows vPool,
                                 const int64_t *pos, int64_t T, int64_t cells,
                                 int64_t G) {
  constexpr int D = 256, KPOOL = 4;
  const int64_t pos0 = *pos;
  const int64_t pool = pos0 / KPOOL + blockIdx.x;
  if (pool > (pos0 + T - 1) / KPOOL)
    return;
  const int64_t g = blockIdx.y;
  const int d = threadIdx.x, col = d % 16, n = d / 16;
  __half *dst = pagedRowOf<__half>(vPool, pool, G * D * KPOOL) +
                g * (D * KPOOL) + col * 64 + n * 4;
  // A pool's cells are in one page.
  const __half *src = pagedRowOf<const __half>(vCache, pool * KPOOL, G * D);
#pragma unroll
  for (int key = 0; key < KPOOL; ++key) {
    const int64_t cell = pool * KPOOL + key;
    dst[key] = cell < cells ? src[(key * G + g) * D + d] : __float2half(0.0f);
  }
}

__device__ __forceinline__ _Float16 saturateHalf(float v) {
  return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// The WMMA kernel: a workgroup takes two consecutive tokens' (or, with
// groupTokens 1, one token's) R = 8 query heads of one KV head - a 16-row
// tile - over the union of the two tokens' selections and the tails' pools,
// masked per token, four pools (16 keys) a
// step. It is a pipeline of two waves, so that Q and the output each have a
// wave's registers and the caches are read in place.
//
// Wave 0 holds Q and makes a step's probabilities. With the keys as operand
// A and the queries as operand B, lane (col, half) holds query row col
// against keys 2 i + half, so a row's online softmax stays in its two lanes.
// Wave 1 holds the output and multiplies the previous step's probabilities,
// rows by keys as operand A, by the values of the pool-major cache. A step
// crosses in shared memory: two buffers, one barrier a step.
//
// A step reads rows of the caches that its pools name, so their pages'
// addresses are between it and every read. Ahead: a step looks up the pages
// of the next step's rows, and the table's answer is back by the time that
// step starts - what a grid of a few workgroups, which waits on each load in
// turn, is slower without. A grid that fills the device is not waiting but
// held by what its waves keep in registers, and looks a step's own rows up.
template <bool Ahead>
__global__ void __launch_bounds__(64)
    attendPairKernel(const float *q, PagedRows kCache, PagedRows vPool,
                     const uint32_t *sel, int64_t words, const int64_t *pos,
                     int64_t T, int64_t H, int64_t G, float scale, float *out,
                     int groupTokens) {
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
  constexpr int D = 256, R = 8, KPOOL = 4;
  // Entry: the pool, bit 24 + j set when token j selected it.
  __shared__ __align__(16) uint32_t list[kPairList];
  __shared__ int listCount;
  // A step's probabilities [buffer][key parity][row][8 keys], the rows'
  // rescales [buffer][row parity][8 rows], and the rows' sums at the end.
  __shared__ __align__(16) _Float16 probs[2][2][16][8];
  __shared__ __align__(16) float rescale[2][2][8];
  __shared__ __align__(16) float sums[2][8];

  const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int col = lane % 16, half = lane / 16;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * groupTokens;
  const int64_t g = blockIdx.x;
  const int tokens = static_cast<int>(min<int64_t>(groupTokens, T - t0));
  const int64_t rFirst = *pos + t0, rLast = rFirst + tokens - 1;
  const int64_t rowStride = G * D;

  if (wave == 0) {
    // The union, ascending: each lane a run of the selections' words.
    const int64_t P = rLast / KPOOL + 1; // pools up to rLast's
    const int64_t tailFrom = rFirst / KPOOL;
    const int64_t nw = (P + 31) / 32;
    const int64_t per = (nw + 31) / 32;
    const int64_t w0 = lane * per, w1 = min(w0 + per, nw);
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
    int n = 0;
    for (int64_t w = w0; w < w1; ++w) {
      uint32_t a, b;
      n += __popc(word(w, a, b));
    }
    int upTo = n;
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
      const int before = __shfl_up(upTo, offset);
      if (lane >= offset)
        upTo += before;
    }
    if (lane == 31)
      listCount = min(upTo, kPairList);
    int at = upTo - n;
    for (int64_t w = w0; w < w1; ++w) {
      uint32_t a, b;
      uint32_t u = word(w, a, b);
      while (u && at < kPairList) {
        const int bit = __ffs(u) - 1;
        u &= u - 1;
        list[at++] = static_cast<uint32_t>(w * 32 + bit) |
                     (((a >> bit) & 1u) << 24) | (((b >> bit) & 1u) << 25);
      }
    }
  }
  __syncthreads();
  const int listSize = listCount;
  const int steps = (listSize + KPOOL - 1) / KPOOL;

  // A step's pools: entry j's, or pool 0 (cells that are there, masked) past
  // the list.
  auto poolsOf = [&](int c, int32_t *pool, uint32_t *pick, bool *inList) {
    const Word4 entries = *reinterpret_cast<const Word4 *>(&list[4 * c]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      inList[j] = 4 * c + j < listSize;
      pool[j] = inList[j] ? static_cast<int32_t>(entries[j] & 0xffffffu) : 0;
      pick[j] = inList[j] ? entries[j] >> 24 : 0u;
    }
  };
  // The step whose rows a step looks up.
  auto lookedUp = [&](int c) {
    return !Ahead ? c : c + 1 < steps ? c + 1 : c;
  };

  if (wave == 0) {
    const int tok = col / R;
    const bool rowLive = tok < tokens;
    const int32_t rowR = static_cast<int32_t>(rFirst + tok);
    const int32_t rowNv = (rowR + 1) / KPOOL;
    // Q row col (token col / R, head col % R), scaled: operand B's sixteen
    // k steps.
    Half16 qb[16];
    {
      const float *qr = q + ((t0 + tok) * H + g * R + col % R) * D;
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float f[16] = {};
        if (rowLive)
          __builtin_memcpy(f, qr + kk * 16, sizeof(f));
#pragma unroll
        for (int i = 0; i < 16; ++i)
          qb[kk][i] = saturateHalf(f[i] * scale);
      }
    }
    float m = -INFINITY, l = 0.0f;
    // Operand A: this lane's key of a step is `col`, cell col % 4 of pool
    // col / 4.
    auto keyRow = [&](int c) {
      int32_t pool[4];
      uint32_t pick[4];
      bool inList[4];
      poolsOf(c, pool, pick, inList);
      int32_t myPool = pool[0];
#pragma unroll
      for (int j = 1; j < 4; ++j)
        myPool = col / 4 == j ? pool[j] : myPool;
      return pagedRowOf<const __half>(
                 kCache, static_cast<int64_t>(myPool) * KPOOL + col % 4,
                 rowStride) +
             g * D;
    };
    const __half *kr = Ahead ? keyRow(0) : nullptr;
    for (int c = 0; c < steps; ++c) {
      int32_t pool[4];
      uint32_t pick[4];
      bool inList[4];
      poolsOf(c, pool, pick, inList);
      const __half *looked = keyRow(lookedUp(c));
      if (!Ahead)
        kr = looked;
      Float8 s = {};
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const Half16 ka = *reinterpret_cast<const Half16 *>(kr + kk * 16);
        s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka, qb[kk], s);
      }
      float v[8];
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = 2 * i + half, j = i / 2;
        const int32_t cell = pool[j] * KPOOL + key % 4;
        const bool keep = inList[j] && rowLive && cell <= rowR &&
                          (pool[j] >= rowNv || ((pick[j] >> tok) & 1u));
        v[i] = keep ? s[i] : -INFINITY;
        mx = fmaxf(mx, v[i]);
      }
      mx = fmaxf(mx, __shfl_xor(mx, 16));
      const float mNew = fmaxf(m, mx);
      const bool none = mNew == -INFINITY; // nothing kept yet for this row
      const float corr = none ? 1.0f : __expf(m - mNew);
      Half8 p;
      float sum = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float e = none ? 0.0f : __expf(v[i] - mNew);
        sum += e;
        p[i] = static_cast<_Float16>(e);
      }
      sum += __shfl_xor(sum, 16);
      l = l * corr + sum;
      m = mNew;
      __builtin_memcpy(&probs[c % 2][half][col][0], &p, sizeof(p));
      rescale[c % 2][col % 2][col / 2] = corr;
      __syncthreads();
      kr = looked;
    }
    sums[col % 2][col / 2] = l;
    __syncthreads();
    return;
  }

  Float8 o[16];
#pragma unroll
  for (int n = 0; n < 16; ++n)
    o[n] = Float8{};
  // A step's four pools' values of this lane's column.
  auto valueRows = [&](int c, const __half **rows) {
    int32_t pool[4];
    uint32_t pick[4];
    bool inList[4];
    poolsOf(c, pool, pick, inList);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      rows[j] = pagedRowOf<const __half>(vPool, pool[j], G * D * KPOOL) +
                g * (D * KPOOL) + col * 64;
  };
  const __half *vr[4] = {};
  if (Ahead)
    valueRows(0, vr);
  __syncthreads(); // step 0 is being made
  for (int c = 0; c < steps; ++c) {
    int32_t pool[4];
    uint32_t pick[4];
    bool inList[4];
    poolsOf(c, pool, pick, inList);
    const __half *looked[4];
    valueRows(lookedUp(c), looked);
    if (!Ahead) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        vr[j] = looked[j];
    }
    // A cell no token of the workgroup attends to - one past the last
    // token's, or of no listed pool - has a probability of zero, and its
    // value still reached the sums' rounding: it goes in as +0, so that what
    // such a cell holds (a later token's row, a rejected draft's) is nothing
    // to the tokens before it. Only the last steps have any.
    uint64_t live[4];
    bool dead = false;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      live[j] = 0;
#pragma unroll
      for (int k = 0; k < KPOOL; ++k)
        if (inList[j] && static_cast<int64_t>(pool[j]) * KPOOL + k <= rLast)
          live[j] |= 0xffffull << (16 * k);
      dead = dead || live[j] != ~0ull;
    }
    // The rows' maxima rarely rise once the nearest pools are in.
    Float8 cv;
    __builtin_memcpy(&cv, &rescale[c % 2][half][0], sizeof(cv));
    bool rose = false;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      rose = rose || cv[i] != 1.0f;
    if (rose) {
#pragma unroll
      for (int n = 0; n < 16; ++n)
        o[n] *= cv;
    }
    Half8 even, odd;
    __builtin_memcpy(&even, &probs[c % 2][0][col][0], sizeof(even));
    __builtin_memcpy(&odd, &probs[c % 2][1][col][0], sizeof(odd));
    const Half16 pa = __builtin_shufflevector(even, odd, 0, 8, 1, 9, 2, 10, 3,
                                              11, 4, 12, 5, 13, 6, 14, 7, 15);
#pragma unroll
    for (int gn = 0; gn < 4; ++gn) {
      uint64_t quads[4][4]; // [pool][n]: the pool's four keys of a column
#pragma unroll
      for (int j = 0; j < 4; ++j)
        __builtin_memcpy(quads[j], vr[j] + gn * 16, sizeof(quads[j]));
      if (dead) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int x = 0; x < 4; ++x)
            quads[j][x] &= live[j];
      }
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        uint64_t keys[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          keys[j] = quads[j][x];
        Half16 vb;
        __builtin_memcpy(&vb, keys, sizeof(vb));
        o[4 * gn + x] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            pa, vb, o[4 * gn + x]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      vr[j] = looked[j];
  }
  Float8 total;
  __builtin_memcpy(&total, &sums[half][0], sizeof(total));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = 2 * i + half;
    if (row / R >= tokens || total[i] == 0.0f)
      continue;
    float *orow = out + ((t0 + row / R) * H + g * R + row % R) * D;
    const float inv = 1.0f / total[i];
#pragma unroll
    for (int n = 0; n < 16; ++n)
      orow[n * 16 + col] = o[n][i] * inv;
  }
#else
  __builtin_trap(); // launched only where useWmma() holds
#endif
}

// gfx11's wave32 WMMA layouts, which the WMMA kernels assume.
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

bool poolMajorValues() { return useWmma(); }

hipError_t poolValues(hipStream_t s, const PagedRows &vCache,
                      const PagedRows &vPool, const int64_t *pos, int64_t T,
                      int64_t cells, int64_t G, int64_t D, int64_t kpool) {
  if (D != 256 || kpool != 4)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(poolValuesKernel,
                     dim3(static_cast<unsigned>(ceilDiv(T, kpool) + 1),
                          static_cast<unsigned>(G)),
                     dim3(256), 0, s, vCache, vPool, pos, T, cells, G);
  return hipGetLastError();
}

hipError_t attend(hipStream_t s, const float *q, const PagedRows &kCache,
                  const PagedRows &vCache, const PagedRows *vPool,
                  const uint32_t *sel, int64_t words, const int64_t *pos,
                  int64_t T, int64_t H, int64_t G, int64_t D, int64_t kpool,
                  int64_t budget, float scale, float *out, bool alone) {
  if (D != 256 || H / G != 8 || kpool != 4 || H % G != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  if (vPool && useWmma() && budget <= kPairBudget) {
    const int groupTokens = alone ? 1 : 2;
    const int64_t groups = ceilDiv(T, groupTokens);
    // Blocks start in the grid's x order, and a group's key heads read the
    // same rows of both caches: they are that x, so those rows' pages are
    // looked up and fetched by blocks in flight together. With the groups
    // along x a micro-batch's attention takes a quarter longer.
    const dim3 grid(static_cast<unsigned>(G), static_cast<unsigned>(groups));
    // A pass's rows leave the device room; a micro-batch's fill it.
    if (groups * G <= kAheadWorkgroups)
      hipLaunchKernelGGL(attendPairKernel<true>, grid, dim3(64), 0, s, q,
                         kCache, *vPool, sel, words, pos, T, H, G, scale, out,
                         groupTokens);
    else
      hipLaunchKernelGGL(attendPairKernel<false>, grid, dim3(64), 0, s, q,
                         kCache, *vPool, sel, words, pos, T, H, G, scale, out,
                         groupTokens);
    return hipGetLastError();
  }
  constexpr int TT = kAttendRows / 8;
  if (TT * (budget + 1) > kMaxPools)
    return hipErrorInvalidValue;
  const int groupTokens = alone ? 1 : TT;
  hipLaunchKernelGGL((attendKernel<256, 8, 4>),
                     dim3(static_cast<unsigned>(ceilDiv(T, groupTokens)),
                          static_cast<unsigned>(G)),
                     dim3(kAttendThreads), 0, s, q, kCache, vCache, sel, words,
                     pos, T, H, G, scale, out, groupTokens);
  return hipGetLastError();
}

hipError_t updatePools(hipStream_t s, const PagedRows &raw,
                       const PagedRows &pooled, const float *w,
                       const int64_t *pos, int64_t T, int64_t kpool, int64_t D,
                       int64_t nRot, float base, float eps) {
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

hipError_t scorePools(hipStream_t s, const void *q, const PagedRows &pooled,
                      float *scores, int64_t ld, const int64_t *pos, int64_t T,
                      int64_t H, int64_t D, int64_t kpool, int64_t maxPools) {
  if (D != 128 || maxPools <= 0)
    return maxPools <= 0 ? hipSuccess : hipErrorInvalidValue;
  const __half *q16 = static_cast<const __half *>(q);
  // A block's pools are read from one page.
  const int64_t pagePools = int64_t{1} << pooled.shift;
  (void)hipGetLastError();
  if (useWmma() && H == 4) {
    if (pagePools % kScoreSegment != 0)
      return hipErrorInvalidValue;
    const dim3 grid(static_cast<unsigned>(ceilDiv(maxPools, kScoreSegment)),
                    static_cast<unsigned>(ceilDiv(T, 8)));
    hipLaunchKernelGGL(scorePoolsWmmaKernel, grid, dim3(32), 0, s, q16, pooled,
                       scores, ld, pos, T, kpool);
    return hipGetLastError();
  }
  if (pagePools % kScorePools != 0)
    return hipErrorInvalidValue;
  const size_t lds = (kScoreTokens * H * D + kScorePools * (D + 1)) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(ceilDiv(maxPools, kScorePools)),
                  static_cast<unsigned>(ceilDiv(T, kScoreTokens)));
  hipLaunchKernelGGL(scorePoolsKernel<128>, grid, dim3(256), lds, s, q16,
                     pooled, scores, ld, pos, T, H, kpool);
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

} // namespace hipep::gguf::qsa
