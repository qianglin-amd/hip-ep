/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Kernels.h"

#include "GgufFile.h"
#include "KvPageRows.h"
#include "StepWeights.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <type_traits>

namespace hipep::gguf::kernels {

namespace {

constexpr int kBlock = 256;

__device__ inline float warpSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_xor(v, offset);
  return v;
}

__device__ inline float warpMax(float v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v = fmaxf(v, __shfl_xor(v, offset));
  return v;
}

// The sum over the block; every thread gets it. `scratch` holds a float per
// warp.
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

__device__ inline float blockMax(float v, float *scratch) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  v = warpMax(v);
  __syncthreads();
  if (lane == 0)
    scratch[warp] = v;
  __syncthreads();
  float m = -INFINITY;
  for (int w = 0; w < warps; ++w)
    m = fmaxf(m, scratch[w]);
  return m;
}

__device__ inline float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ inline float siluf(float x) { return x / (1.0f + __expf(-x)); }
__device__ inline float softplusf(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

// The value of the lane `M` away (lane ^ M) within a 16-lane row, moved on
// the VALU; __shfl_xor goes by shared memory's path.
template <int M> __device__ __forceinline__ float rowXor(float v) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__GFX11__) || defined(__GFX12__))
  static_assert(M > 0 && M < 16, "within a 16-lane row");
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v),
                                         0x160 | M, 0xF, 0xF, false));
#else
  return __shfl_xor(v, M);
#endif
}

unsigned blocksFor(int64_t n, int block = kBlock) {
  return static_cast<unsigned>((n + block - 1) / block);
}

hipError_t launched() { return hipGetLastError(); }

// --------------------------------------------------------------------------

__global__ void repeatStreamsKernel(const float *x, float *res, int64_t T,
                                    int64_t hc, int64_t E) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * hc * E)
    return;
  const int64_t e = i % E;
  const int64_t t = i / (hc * E);
  res[i] = x[t * E + e];
}

__global__ void rmsNormRowsKernel(const float *in, int64_t inStride,
                                  const float *gamma, int64_t gammaRows,
                                  float *out, int64_t outStride, int64_t width,
                                  float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x;
  const float *x = in + row * inStride;
  float sum = 0.0f;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    sum += x[i] * x[i];
  sum = blockSum(sum, scratch);
  const float scale = rsqrtf(sum / static_cast<float>(width) + eps);
  const float *g = gamma ? gamma + (row % gammaRows) * width : nullptr;
  float *y = out + row * outStride;
  for (int64_t i = threadIdx.x; i < width; i += blockDim.x)
    y[i] = g ? x[i] * scale * g[i] : x[i] * scale;
}

__global__ void hcLowRankKernel(const float *x, int64_t ld, float *lo,
                                float *injw, int64_t T, int64_t lowRank,
                                int64_t hc, float scale) {
  const int64_t width = lowRank + (injw ? hc : 0);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * width)
    return;
  const int64_t t = i / width;
  const int64_t c = i % width;
  const float v = x[t * ld + c] * scale;
  if (c < lowRank)
    lo[t * lowRank + c] = siluf(v);
  else
    injw[t * hc + (c - lowRank)] = 2.0f * sigmoidf(v);
}

// A Q8_0 block: an F16 scale, then 32 int8 values, 34 bytes 2-aligned. A
// thread reads it as the products of a few rows do (StepWeights.h): its
// loads together, then every token's row against it.
using step::Q8_0Values;
constexpr int kQ8_0Bytes = Q8_0Values::kBytes;

// Block c: column c over K split between the block's threads. MaxTokens
// bounds T: a token's sums are the same whatever the bound, and a step of
// one token does not carry the registers of eight.
template <int MaxTokens>
__global__ void hcDownQ8_0Kernel(const float *xn, const uint8_t *w, float *lo,
                                 float *injw, int64_t T, int64_t K,
                                 int64_t lowRank, int64_t hc, float scale) {
  __shared__ float scratch[32];
  const int64_t c = blockIdx.x;
  const int64_t blocks = K / 32;
  const uint8_t *row = w + c * blocks * kQ8_0Bytes;
  float acc[MaxTokens] = {};
  for (int64_t b = threadIdx.x; b < blocks; b += blockDim.x) {
    const Q8_0Values::Raw raw = Q8_0Values::fetch(row + b * kQ8_0Bytes);
    const step::Row first = step::fetchRow(xn + b * 32);
    float values[step::kValues];
    const float d = Q8_0Values::decode(raw, values);
    acc[0] += step::dotValues(values, first) * d;
#pragma unroll
    for (int m = 1; m < MaxTokens; ++m)
      if (m < T)
        acc[m] +=
            step::dotValues(values, step::fetchRow(xn + m * K + b * 32)) * d;
  }
  for (int m = 0; m < MaxTokens; ++m) {
    if (m >= T)
      break;
    const float v = blockSum(acc[m], scratch) * scale;
    if (threadIdx.x == 0) {
      if (c < lowRank)
        lo[m * lowRank + c] = siluf(v);
      else
        injw[m * hc + (c - lowRank)] = 2.0f * sigmoidf(v);
    }
  }
}

// hcDownQ8_0Kernel where a column's K is a block's threads of 32 values
// each: Group columns a block, a token's row loaded once for them, and the
// tokens' sums shared between the threads as the step products' are
// (step::sumWeightRow, whose additions are blockSum's).
template <int MaxTokens, int Group>
__global__ void hcDownRowsKernel(const float *xn, const uint8_t *w, float *lo,
                                 float *injw, int64_t T, int64_t N, int64_t K,
                                 int64_t lowRank, int64_t hc, float scale) {
  __shared__ float part[Group][step::kMaxWaves][MaxTokens];
  const int b = threadIdx.x;
  const int64_t c0 = static_cast<int64_t>(blockIdx.x) * Group;
  Q8_0Values::Raw raw[Group];
#pragma unroll
  for (int r = 0; r < Group; ++r) {
    // A column past the last reads the last, and writes nothing.
    const int64_t c = c0 + r < N ? c0 + r : N - 1;
    raw[r] = Q8_0Values::fetch(w + (c * kBlock + b) * kQ8_0Bytes);
  }
  const step::Row first = step::fetchRow(xn + b * 32);
  float values[Group][step::kValues], d[Group];
  float acc[Group][MaxTokens] = {};
#pragma unroll
  for (int r = 0; r < Group; ++r) {
    d[r] = Q8_0Values::decode(raw[r], values[r]);
    acc[r][0] += step::dotValues(values[r], first) * d[r];
  }
#pragma unroll
  for (int m = 1; m < MaxTokens; ++m)
    if (m < T) {
      const step::Row row = step::fetchRow(xn + m * K + b * 32);
#pragma unroll
      for (int r = 0; r < Group; ++r)
        acc[r][m] += step::dotValues(values[r], row) * d[r];
    }
  step::Held held = {};
#pragma unroll
  for (int r = 0; r < Group; ++r)
    held = step::sumWeightRow<MaxTokens>(acc[r], kBlock, part[r]);
  if (!held.any)
    return;
#pragma unroll
  for (int r = 0; r < Group; ++r)
#pragma unroll
    for (int j = 0; j < MaxTokens; ++j) {
      const int m = held.first + j;
      const int64_t c = c0 + r;
      if (j >= held.rows || m >= T || c >= N)
        continue;
      const float v = acc[r][j] * scale;
      if (c < lowRank)
        lo[m * lowRank + c] = siluf(v);
      else
        injw[m * hc + (c - lowRank)] = 2.0f * sigmoidf(v);
    }
}

// Block: 8 consecutive columns e of every stream, 8 threads a weight row (a
// row of lowRank values is lowRank / 32 blocks; each thread takes every 8th).
constexpr int kHcUpColumns = 8;
constexpr int kHcUpThreadsPerRow = 8;

template <int MaxTokens>
__global__ void hcUpMixQ8_0Kernel(const float *lo, const uint8_t *w,
                                  const float *xn, float *out, int64_t T,
                                  int64_t hc, int64_t E, int64_t lowRank) {
  // gates [token][stream][column]
  __shared__ float gates[MaxTokens][8][kHcUpColumns];
  const int64_t e0 = static_cast<int64_t>(blockIdx.x) * kHcUpColumns;
  const int64_t blocks = lowRank / 32;
  const int rowsPerPass = blockDim.x / kHcUpThreadsPerRow;
  const int part = threadIdx.x % kHcUpThreadsPerRow;
  for (int r = threadIdx.x / kHcUpThreadsPerRow; r < hc * kHcUpColumns;
       r += rowsPerPass) {
    const int stream = r / kHcUpColumns;
    const int col = r % kHcUpColumns;
    const int64_t e = e0 + col;
    float acc[MaxTokens] = {};
    if (e < E) {
      const uint8_t *row = w + (stream * E + e) * blocks * kQ8_0Bytes;
      for (int64_t b = part; b < blocks; b += kHcUpThreadsPerRow) {
        const Q8_0Values::Raw raw = Q8_0Values::fetch(row + b * kQ8_0Bytes);
        const step::Row first = step::fetchRow(lo + b * 32);
        float values[step::kValues];
        const float d = Q8_0Values::decode(raw, values);
        acc[0] += step::dotValues(values, first) * d;
#pragma unroll
        for (int m = 1; m < MaxTokens; ++m)
          if (m < T)
            acc[m] += step::dotValues(
                          values, step::fetchRow(lo + m * lowRank + b * 32)) *
                      d;
      }
    }
    for (int m = 0; m < MaxTokens; ++m) {
      float v = acc[m];
      for (int offset = kHcUpThreadsPerRow / 2; offset > 0; offset /= 2)
        v += __shfl_xor(v, offset);
      if (part == 0 && m < T)
        gates[m][stream][col] = v;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < T * kHcUpColumns; i += blockDim.x) {
    const int m = i / kHcUpColumns;
    const int col = i % kHcUpColumns;
    const int64_t e = e0 + col;
    if (e >= E)
      continue;
    float acc = 0.0f;
    for (int64_t s = 0; s < hc; ++s)
      acc += xn[(m * hc + s) * E + e] * sigmoidf(gates[m][s][col]);
    out[m * E + e] = acc * (1.0f / static_cast<float>(hc));
  }
}

__global__ void hcPreMixKernel(const float *xn, const float *gate, float *out,
                               int64_t T, int64_t hc, int64_t E) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * E)
    return;
  const int64_t t = i / E;
  const int64_t e = i % E;
  float acc = 0.0f;
  for (int64_t s = 0; s < hc; ++s) {
    const int64_t j = (t * hc + s) * E + e;
    acc += xn[j] * sigmoidf(gate[j]);
  }
  out[i] = acc * (1.0f / static_cast<float>(hc));
}

__global__ void hcPostMixKernel(float *res, const float *block,
                                const float *injw, int64_t T, int64_t hc,
                                int64_t E) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * hc * E)
    return;
  const int64_t e = i % E;
  const int64_t ts = i / E; // t * hc + s
  const int64_t t = ts / hc;
  res[i] += block[t * E + e] * injw[ts];
}

// Block (t, s): one stream's row, kept in registers between the add and the
// norm (E <= kBlock * kPostNormPerThread).
constexpr int kPostNormPerThread = 16;

__global__ void hcPostMixNormKernel(float *res, const float *block,
                                    const float *injw, const float *gamma,
                                    float *xn, int64_t hc, int64_t E,
                                    float eps) {
  __shared__ float scratch[32];
  const int64_t ts = blockIdx.x; // t * hc + s
  const int64_t t = ts / hc, s = ts % hc;
  const float w = injw[ts];
  float v[kPostNormPerThread];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kPostNormPerThread; ++i) {
    const int64_t e = threadIdx.x + static_cast<int64_t>(i) * blockDim.x;
    v[i] = 0.0f;
    if (e < E) {
      v[i] = res[ts * E + e] + block[t * E + e] * w;
      res[ts * E + e] = v[i];
      sum += v[i] * v[i];
    }
  }
  sum = blockSum(sum, scratch);
  const float scale = rsqrtf(sum / static_cast<float>(E) + eps);
  const float *g = gamma + s * E;
#pragma unroll
  for (int i = 0; i < kPostNormPerThread; ++i) {
    const int64_t e = threadIdx.x + static_cast<int64_t>(i) * blockDim.x;
    if (e < E)
      xn[ts * E + e] = v[i] * scale * g[e];
  }
}

// hcPostMixNormKernel where a stream's row is 32 values a thread, a block
// (t, s): the sums a thread of hcStepKernel makes of the same values, so a
// row's norm is the same from either.
__global__ void hcPostMixNormRowsKernel(float *res, const float *block,
                                        const float *injw, const float *gamma,
                                        float *xn, int64_t hc, int64_t E,
                                        float eps) {
  __shared__ float scratch[32];
  const int64_t ts = blockIdx.x; // t * hc + s
  const int64_t t = ts / hc, s = ts % hc;
  const int64_t e0 = static_cast<int64_t>(threadIdx.x) * step::kValues;
  const step::Row streamRow = step::fetchRow(res + ts * E + e0);
  step::Row blockRow = {};
  if (block)
    blockRow = step::fetchRow(block + t * E + e0);
  const step::Row g = step::fetchRow(gamma + s * E + e0);
  const float weight = block ? injw[ts] : 0.0f;
  float v[step::kValues];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < step::kValues; ++i) {
    v[i] = __uint_as_float(streamRow.x[i / 4][i % 4]);
    if (block)
      v[i] += __uint_as_float(blockRow.x[i / 4][i % 4]) * weight;
    sum += v[i] * v[i];
  }
  sum = blockSum(sum, scratch);
  const float norm = rsqrtf(sum / static_cast<float>(E) + eps);
#pragma unroll
  for (int i = 0; i < step::kValues; ++i) {
    if (block)
      res[ts * E + e0 + i] = v[i];
    xn[ts * E + e0 + i] =
        v[i] * norm * __uint_as_float(g.x[i / 4][i % 4]);
  }
}

// One row's mixer in one launch (hcStep): the first downBlocks blocks are the
// post-mix, the norm and the low-rank product, the rest the gates and the
// mix. Nothing but the streams goes through memory between them.
constexpr int kHcStepDownRows = 2;
constexpr int kHcStepUpRows = 4;
constexpr int kHcStepMaxColumns = kBlock / 8 * kHcStepUpRows;
constexpr int kHcStepWaves = kBlock / 32;
// A wait this long has met blocks that ran out of order, not slow ones.
constexpr int kHcStepSpins = 1 << 22;

// Block `block`: kHcStepDownRows columns of the product, a thread its 32
// values of each of them and of the streams. Thread 0 writes what the
// block's columns are, and then counts the block done.
__device__ __forceinline__ void
hcStepDown(const float *res, const float *blk, const float *injwOld,
           const float *gamma, const uint8_t *w, float *lo, float *injwNew,
           float *scales, int32_t *done, int N, int lowRank, int hc, int E,
           float eps, float scale, int block) {
  __shared__ float squares[kHcStepWaves];
  __shared__ float part[kHcStepWaves][kHcStepDownRows];
  const int tid = threadIdx.x;
  const int perStream = E / step::kValues;
  const int s = tid / perStream;
  const int64_t e0 = static_cast<int64_t>(tid % perStream) * step::kValues;
  const int c0 = block * kHcStepDownRows;
  const int64_t K = static_cast<int64_t>(hc) * E;
  Q8_0Values::Raw raw[kHcStepDownRows];
#pragma unroll
  for (int r = 0; r < kHcStepDownRows; ++r) {
    const int c = c0 + r < N ? c0 + r : N - 1;
    raw[r] = Q8_0Values::fetch(
        w + (static_cast<int64_t>(c) * (K / step::kValues) + tid) * kQ8_0Bytes);
  }
  const step::Row g = step::fetchRow(gamma + s * E + e0);
  const step::Row streamRow = step::fetchRow(res + s * E + e0);
  step::Row blockRow = {};
  if (blk)
    blockRow = step::fetchRow(blk + e0);
  const float weight = blk ? injwOld[s] : 0.0f;
  float values[kHcStepDownRows][step::kValues], d[kHcStepDownRows];
#pragma unroll
  for (int r = 0; r < kHcStepDownRows; ++r)
    d[r] = Q8_0Values::decode(raw[r], values[r]);
  const int wave = tid / warpSize, lane = tid % warpSize;
  const int streamWaves = perStream / warpSize;
  float v[step::kValues];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < step::kValues; ++i) {
    v[i] = __uint_as_float(streamRow.x[i / 4][i % 4]);
    if (blk)
      v[i] += __uint_as_float(blockRow.x[i / 4][i % 4]) * weight;
    sum += v[i] * v[i];
  }
  sum = warpSum(sum);
  if (lane == 0)
    squares[wave] = sum;
  __syncthreads();
  float total = 0.0f;
  const int firstWave = wave / streamWaves * streamWaves;
  for (int j = 0; j < streamWaves; ++j)
    total += squares[firstWave + j];
  const float norm = rsqrtf(total / static_cast<float>(E) + eps);
  // The blocks after the product's take each stream's norm from here.
  if (block == 0 && tid == 0)
    for (int st = 0; st < hc; ++st) {
      float of = 0.0f;
      for (int j = 0; j < streamWaves; ++j)
        of += squares[st * streamWaves + j];
      scales[st] = rsqrtf(of / static_cast<float>(E) + eps);
    }
  step::Row xn;
#pragma unroll
  for (int i = 0; i < step::kValues; ++i)
    xn.x[i / 4][i % 4] =
        __float_as_uint(v[i] * norm * __uint_as_float(g.x[i / 4][i % 4]));
#pragma unroll
  for (int r = 0; r < kHcStepDownRows; ++r) {
    float acc = 0.0f;
    acc += step::dotValues(values[r], xn) * d[r];
    acc = warpSum(acc);
    if (lane == 0)
      part[wave][r] = acc;
  }
  __syncthreads();
  if (tid != 0)
    return;
#pragma unroll
  for (int r = 0; r < kHcStepDownRows; ++r) {
    const int c = c0 + r;
    if (c >= N)
      break;
    float sumOf = 0.0f;
    for (int j = 0; j < kHcStepWaves; ++j)
      sumOf += part[j][r];
    const float x = sumOf * scale;
    if (c < lowRank)
      lo[c] = siluf(x);
    else if (injwNew)
      injwNew[c - lowRank] = 2.0f * sigmoidf(x);
  }
  __hip_atomic_fetch_add(done, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// Block `block`: kBlock / parts groups of kHcStepUpRows consecutive columns
// of a stream, a thread 32 values of each of a group's rows. Its weights
// fetched, and the streams at its columns, it waits for the product's
// blocks; then the gates, the streams' post-mix and norm at those columns,
// and their mix.
__device__ __forceinline__ void
hcStepUp(const float *lo, const uint8_t *w, float *res, const float *blk,
         const float *injwOld, const float *gamma, const float *scales,
         float *out, const int32_t *done, int target, int32_t *late, int hc,
         int E, int lowRank, int block) {
  __shared__ float gates[8][kHcStepMaxColumns];
  const int tid = threadIdx.x;
  const int parts = lowRank / step::kValues;
  const int groups = kBlock / parts / hc; // of a stream
  const int columns = groups * kHcStepUpRows;
  const int part = tid % parts;
  const int group = tid / parts;
  const int s = group / groups, q = group % groups;
  const int64_t e0 = static_cast<int64_t>(block) * columns;
  const int col = q * kHcStepUpRows;
  Q8_0Values::Raw raw[kHcStepUpRows];
#pragma unroll
  for (int r = 0; r < kHcStepUpRows; ++r) {
    const int64_t e = e0 + col + r < E ? e0 + col + r : E - 1;
    raw[r] = Q8_0Values::fetch(
        w + ((static_cast<int64_t>(s) * E + e) * parts + part) * kQ8_0Bytes);
  }
  // This thread's column: the streams there as they were.
  const int64_t e = e0 + tid;
  const bool mixes = tid < columns && e < E;
  float was[8] = {}, gain[8] = {}, weight[8] = {};
  float blockValue = 0.0f;
  if (mixes) {
#pragma unroll
    for (int st = 0; st < 8; ++st)
      if (st < hc) {
        was[st] = res[static_cast<int64_t>(st) * E + e];
        gain[st] = gamma[static_cast<int64_t>(st) * E + e];
        if (blk)
          weight[st] = injwOld[st];
      }
    if (blk)
      blockValue = blk[e];
  }
  float values[kHcStepUpRows][step::kValues], d[kHcStepUpRows];
#pragma unroll
  for (int r = 0; r < kHcStepUpRows; ++r)
    d[r] = Q8_0Values::decode(raw[r], values[r]);
  int spins = 0;
  while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) <
         target)
    if (++spins > kHcStepSpins) {
      if (tid == 0)
        *late = 1;
      break;
    }
  const step::Row row = step::fetchRow(lo + part * step::kValues);
#pragma unroll
  for (int r = 0; r < kHcStepUpRows; ++r) {
    float v = 0.0f;
    v += step::dotValues(values[r], row) * d[r];
    for (int offset = parts / 2; offset > 0; offset /= 2)
      v += __shfl_xor(v, offset);
    if (part == 0)
      gates[s][col + r] = v;
  }
  __syncthreads();
  if (!mixes)
    return;
  float acc = 0.0f;
#pragma unroll
  for (int st = 0; st < 8; ++st)
    if (st < hc) {
      float v = was[st];
      if (blk) {
        v += blockValue * weight[st];
        res[static_cast<int64_t>(st) * E + e] = v;
      }
      const float xn = v * scales[st] * gain[st];
      acc += xn * sigmoidf(gates[st][tid]);
    }
  out[e] = acc * (1.0f / static_cast<float>(hc));
}

__global__ void __launch_bounds__(kBlock)
    hcStepKernel(float *res, const float *blk, const float *injwOld,
                 const float *gamma, const uint8_t *down, const uint8_t *up,
                 float *lo, float *injwNew, float *scales, float *out,
                 int32_t *done, int base, int32_t *late, int N, int lowRank,
                 int hc, int E, float eps, float scale, int downBlocks) {
  const int block = static_cast<int>(blockIdx.x);
  if (block < downBlocks)
    hcStepDown(res, blk, injwOld, gamma, down, lo, injwNew, scales, done, N,
               lowRank, hc, E, eps, scale, block);
  else
    hcStepUp(lo, up, res, blk, injwOld, gamma, scales, out, done,
             base + downBlocks, late, hc, E, lowRank, block - downBlocks);
}

template <typename W> __device__ inline float loadWeight(const W *w, int64_t i);
template <> __device__ inline float loadWeight<float>(const float *w, int64_t i) {
  return w[i];
}
template <> __device__ inline float loadWeight<__half>(const __half *w, int64_t i) {
  return __half2float(w[i]);
}
template <>
__device__ inline float loadWeight<__hip_bfloat16>(const __hip_bfloat16 *w,
                                                   int64_t i) {
  return __bfloat162float(w[i]);
}

// A 64 x 64 output tile per block of 16 x 16 threads, each 4 x 4 outputs.
constexpr int kTile = 64;
constexpr int kTileK = 16;

template <typename W>
__global__ void denseMatmulKernel(const float *act, const W *w, float *out,
                                  int64_t M, int64_t N, int64_t K) {
  __shared__ float As[kTileK][kTile + 1];
  __shared__ float Ws[kTileK][kTile + 1];
  const int tx = threadIdx.x % 16;
  const int ty = threadIdx.x / 16;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTile;
  float acc[4][4] = {};
  for (int64_t k0 = 0; k0 < K; k0 += kTileK) {
    for (int i = threadIdx.x; i < kTile * kTileK; i += 256) {
      const int r = i / kTileK;
      const int c = i % kTileK;
      const int64_t m = m0 + r, n = n0 + r, k = k0 + c;
      As[c][r] = (m < M && k < K) ? act[m * K + k] : 0.0f;
      Ws[c][r] = (n < N && k < K) ? loadWeight<W>(w, n * K + k) : 0.0f;
    }
    __syncthreads();
    for (int c = 0; c < kTileK; ++c) {
      float a[4], b[4];
      for (int i = 0; i < 4; ++i) {
        a[i] = As[c][ty * 4 + i];
        b[i] = Ws[c][tx * 4 + i];
      }
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; ++i) {
    const int64_t m = m0 + ty * 4 + i;
    if (m >= M)
      continue;
    for (int j = 0; j < 4; ++j) {
      const int64_t n = n0 + tx * 4 + j;
      if (n < N)
        out[m * N + n] = acc[i][j];
    }
  }
}

// A few rows: the rows' dot products side by side, the weight read in vectors
// of VecOf<W>::kCount values. Many columns: a warp a column, a block
// kGemvColumns of them whatever the wave size. Few columns: a block a column.
constexpr int kGemvMaxRows = 8;
constexpr int kGemvColumns = 8;
constexpr int64_t kGemvBlockPerColumnBelow = 1024;

template <typename W> struct VecOf;
template <> struct VecOf<float> {
  static constexpr int kCount = 4;
  __device__ static void load(const float *p, float *v) {
    const float4 x = *reinterpret_cast<const float4 *>(p);
    v[0] = x.x;
    v[1] = x.y;
    v[2] = x.z;
    v[3] = x.w;
  }
};
template <> struct VecOf<__half> {
  static constexpr int kCount = 8;
  __device__ static void load(const __half *p, float *v) {
    const uint4 x = *reinterpret_cast<const uint4 *>(p);
    const uint32_t words[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __half2float(__ushort_as_half(static_cast<uint16_t>(words[i] & 0xffff)));
      v[2 * i + 1] = __half2float(__ushort_as_half(static_cast<uint16_t>(words[i] >> 16)));
    }
  }
};
template <> struct VecOf<__hip_bfloat16> {
  static constexpr int kCount = 8;
  __device__ static void load(const __hip_bfloat16 *p, float *v) {
    const uint4 x = *reinterpret_cast<const uint4 *>(p);
    const uint32_t words[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __uint_as_float(words[i] << 16);
      v[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
    }
  }
};

// The partial dot products of this thread's vectors of row `wr`, threads
// `first`, `first + stride`, ... of K / kCount vectors.
template <typename W>
__device__ inline void gemvPartial(const float *act, const W *wr, int64_t M,
                                   int64_t K, int64_t first, int64_t stride,
                                   float *acc) {
  constexpr int V = VecOf<W>::kCount;
  for (int64_t k = first * V; k < K; k += stride * V) {
    float wv[V];
    VecOf<W>::load(wr + k, wv);
    for (int m = 0; m < kGemvMaxRows; ++m) {
      if (m >= M)
        break;
      const float *x = act + m * K + k;
#pragma unroll
      for (int i = 0; i < V; ++i)
        acc[m] += x[i] * wv[i];
    }
  }
}

template <typename W>
__global__ void denseGemvKernel(const float *act, const W *w, float *out,
                                int64_t M, int64_t N, int64_t K) {
  const int warpsPerBlock = blockDim.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const int64_t first = static_cast<int64_t>(blockIdx.x) * kGemvColumns;
  const int64_t last = first + kGemvColumns < N ? first + kGemvColumns : N;
  for (int64_t n = first + threadIdx.x / warpSize; n < last; n += warpsPerBlock) {
    float acc[kGemvMaxRows] = {};
    gemvPartial<W>(act, w + n * K, M, K, lane, warpSize, acc);
    for (int m = 0; m < kGemvMaxRows; ++m) {
      if (m >= M)
        break;
      const float v = warpSum(acc[m]);
      if (lane == 0)
        out[m * N + n] = v;
    }
  }
}

template <typename W>
__global__ void denseGemvColumnKernel(const float *act, const W *w, float *out,
                                      int64_t M, int64_t N, int64_t K) {
  __shared__ float scratch[32];
  const int64_t n = blockIdx.x;
  float acc[kGemvMaxRows] = {};
  gemvPartial<W>(act, w + n * K, M, K, threadIdx.x, blockDim.x, acc);
  for (int m = 0; m < kGemvMaxRows; ++m) {
    if (m >= M)
      break;
    const float v = blockSum(acc[m], scratch);
    if (threadIdx.x == 0)
      out[m * N + n] = v;
  }
}

// One warp a token: each lane keeps E / warpSize logits in registers, so the
// softmax and the k picks are shuffles, with no block barrier.
constexpr int kRouteMaxPerLane = 16;

__global__ void moeRouteWarpKernel(const float *logits, int32_t *ids,
                                   float *weights, int64_t E, int64_t k,
                                   float scale) {
  if (threadIdx.x >= warpSize)
    return;
  const int lane = threadIdx.x;
  const int64_t t = blockIdx.x;
  const float *x = logits + t * E;
  float p[kRouteMaxPerLane];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < kRouteMaxPerLane; ++i) {
    const int64_t e = static_cast<int64_t>(i) * warpSize + lane;
    p[i] = e < E ? x[e] : -INFINITY;
    m = fmaxf(m, p[i]);
  }
  m = warpMax(m);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kRouteMaxPerLane; ++i) {
    const int64_t e = static_cast<int64_t>(i) * warpSize + lane;
    p[i] = e < E ? __expf(p[i] - m) : -1.0f;
    sum += e < E ? p[i] : 0.0f;
  }
  const float inv = 1.0f / warpSum(sum);
#pragma unroll
  for (int i = 0; i < kRouteMaxPerLane; ++i)
    if (p[i] >= 0.0f)
      p[i] *= inv;

  float picked = 0.0f;
  for (int64_t j = 0; j < k; ++j) {
    float best = -1.0f;
    int bestIndex = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < kRouteMaxPerLane; ++i) {
      const int e = i * warpSize + lane;
      if (p[i] > best) {
        best = p[i];
        bestIndex = e;
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      const float ov = __shfl_xor(best, offset);
      const int oi = __shfl_xor(bestIndex, offset);
      if (ov > best || (ov == best && oi < bestIndex)) {
        best = ov;
        bestIndex = oi;
      }
    }
    if (bestIndex % warpSize == lane) {
#pragma unroll
      for (int i = 0; i < kRouteMaxPerLane; ++i)
        if (i == bestIndex / warpSize)
          p[i] = -2.0f;
    }
    if (lane == 0) {
      ids[t * k + j] = bestIndex;
      weights[t * k + j] = best;
    }
    picked += best;
  }
  if (lane == 0) {
    const float denom = fmaxf(picked, 6.103515625e-5f);
    const float mul = (scale != 0.0f && scale != 1.0f) ? scale : 1.0f;
    for (int64_t j = 0; j < k; ++j)
      weights[t * k + j] = weights[t * k + j] / denom * mul;
  }
}

__global__ void moeRouteKernel(const float *logits, int32_t *ids,
                               float *weights, int64_t E, int64_t k,
                               float scale) {
  extern __shared__ float probs[];
  __shared__ float scratch[32];
  __shared__ float pickValue[32];
  __shared__ int pickIndex[32];
  const int64_t t = blockIdx.x;
  const float *x = logits + t * E;
  float m = -INFINITY;
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    m = fmaxf(m, x[e]);
  m = blockMax(m, scratch);
  float sum = 0.0f;
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
    const float p = __expf(x[e] - m);
    probs[e] = p;
    sum += p;
  }
  sum = blockSum(sum, scratch);
  const float inv = 1.0f / sum;
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    probs[e] *= inv;
  __syncthreads();

  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  const int warps = (blockDim.x + warpSize - 1) / warpSize;
  float picked = 0.0f;
  for (int64_t j = 0; j < k; ++j) {
    float best = -1.0f;
    int bestIndex = 0x7fffffff;
    for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
      const float p = probs[e];
      if (p > best || (p == best && e < bestIndex)) {
        best = p;
        bestIndex = static_cast<int>(e);
      }
    }
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
      const float ov = __shfl_xor(best, offset);
      const int oi = __shfl_xor(bestIndex, offset);
      if (ov > best || (ov == best && oi < bestIndex)) {
        best = ov;
        bestIndex = oi;
      }
    }
    if (lane == 0) {
      pickValue[warp] = best;
      pickIndex[warp] = bestIndex;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = pickValue[0];
      int bi = pickIndex[0];
      for (int w = 1; w < warps; ++w) {
        if (pickValue[w] > bv || (pickValue[w] == bv && pickIndex[w] < bi)) {
          bv = pickValue[w];
          bi = pickIndex[w];
        }
      }
      ids[t * k + j] = bi;
      weights[t * k + j] = bv;
      probs[bi] = -2.0f;
      picked += bv;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float denom = fmaxf(picked, 6.103515625e-5f);
    const float mul = (scale != 0.0f && scale != 1.0f) ? scale : 1.0f;
    for (int64_t j = 0; j < k; ++j)
      weights[t * k + j] = weights[t * k + j] / denom * mul;
  }
}

__global__ void sharedExpertCombineKernel(const float *cur, const float *wGate,
                                          const float *moe,
                                          const float *shared, float *out,
                                          int64_t E) {
  __shared__ float scratch[32];
  const int64_t t = blockIdx.x;
  float dot = 0.0f;
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    dot += cur[t * E + e] * wGate[e];
  dot = blockSum(dot, scratch);
  const float g = sigmoidf(dot);
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    out[t * E + e] = moe[t * E + e] + shared[t * E + e] * g;
}

constexpr int kMaxConvState = 64;

__global__ void causalConvSiluKernel(const float *x, int64_t xStride,
                                     float *state, const float *w, float *out,
                                     int64_t T, int64_t C, int64_t K,
                                     int64_t dilation, float *pending) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C)
    return;
  const int64_t S = (K - 1) * dilation;
  auto xv = [&](int64_t i) {
    return i < S ? state[i * C + c] : x[(i - S) * xStride + c];
  };
  const float *wc = w + c * K;
  for (int64_t t = 0; t < T; ++t) {
    float acc = 0.0f;
    for (int64_t j = 0; j < K; ++j)
      acc += wc[j] * xv(t + j * dilation);
    out[t * C + c] = siluf(acc);
  }
  if (pending) {
    for (int64_t t = 0; t < T; ++t)
      pending[t * C + c] = x[t * xStride + c];
    return;
  }
  // Each new row reads a later position than it writes, so ascending order
  // never reads a row it already replaced.
  for (int64_t i = 0; i < S; ++i)
    state[i * C + c] = xv(T + i);
}

__global__ void causalConvSiluTokensKernel(const float *x, int64_t xStride,
                                           const float *state, const float *w,
                                           void *out, bool outF16, int64_t T,
                                           int64_t C, int64_t K,
                                           int64_t dilation) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * C)
    return;
  const int64_t t = i / C;
  const int64_t c = i % C;
  const int64_t S = (K - 1) * dilation;
  const float *wc = w + c * K;
  float acc = 0.0f;
  for (int64_t j = 0; j < K; ++j) {
    const int64_t v = t + j * dilation; // virtual position in [state | x]
    acc += wc[j] * (v < S ? state[v * C + c] : x[(v - S) * xStride + c]);
  }
  const float y = siluf(acc);
  if (outF16)
    static_cast<__half *>(out)[i] = __float2half(y);
  else
    static_cast<float *>(out)[i] = y;
}

// The same outputs from F16 rows into F16 rows, a thread eight channels of a
// token (C a multiple of 8): the rows pass through memory in half the bytes
// and sixteen at a time.
__global__ void causalConvSiluHalfKernel(const __half *x, int64_t xStride,
                                         const float *state, const float *w,
                                         __half *out, int64_t T, int64_t C,
                                         int64_t K, int64_t dilation) {
  const int64_t i =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= T * C)
    return;
  const int64_t t = i / C;
  const int64_t c = i % C;
  const int64_t S = (K - 1) * dilation;
  float acc[8] = {};
  for (int64_t j = 0; j < K; ++j) {
    const int64_t v = t + j * dilation; // virtual position in [state | x]
    float xv[8];
    if (v < S) {
      __builtin_memcpy(xv, state + v * C + c, sizeof(xv));
    } else {
      __half h[8];
      __builtin_memcpy(h, x + (v - S) * xStride + c, sizeof(h));
#pragma unroll
      for (int e = 0; e < 8; ++e)
        xv[e] = __half2float(h[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e)
      acc[e] += w[(c + e) * K + j] * xv[e];
  }
  __half y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e)
    y[e] = __float2half(siluf(acc[e]));
  __builtin_memcpy(out + i, y, sizeof(y));
}

// Tokens a thread of the kernel below convolves.
constexpr int kConvTokens = 8;

// causalConvSiluHalfKernel's outputs for a kernel of four taps, a thread
// eight channels of kConvTokens consecutive tokens. Their weights are loaded
// once - a channel's are 16 bytes, and a token at a time they are the most
// of what the kernel reads - and a row of the input once for the four tokens
// that read it. Each output is that kernel's sum in its order.
__global__ void causalConvSiluHalfRowsKernel(const __half *x, int64_t xStride,
                                             const float *state,
                                             const float *w, __half *out,
                                             int64_t T, int64_t C) {
  constexpr int K = 4, S = K - 1;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t octets = C / 8;
  const int64_t t0 = i / octets * kConvTokens;
  const int64_t c = i % octets * 8;
  if (t0 >= T)
    return;
  float wl[8 * K];
  __builtin_memcpy(wl, w + c * K, sizeof(wl));
  // Row v of [state | x], its eight channels.
  auto load = [&](int64_t v, float *row) {
    if (v < S) {
      __builtin_memcpy(row, state + v * C + c, 8 * sizeof(float));
    } else {
      __half h[8];
      __builtin_memcpy(h, x + (v - S) * xStride + c, sizeof(h));
#pragma unroll
      for (int e = 0; e < 8; ++e)
        row[e] = __half2float(h[e]);
    }
  };
  // Row t0 + r + j is kept at xv[(r + j) % K].
  float xv[K][8];
#pragma unroll
  for (int j = 0; j < S; ++j)
    load(t0 + j, xv[j]);
#pragma unroll
  for (int r = 0; r < kConvTokens; ++r) {
    const int64_t t = t0 + r;
    if (t >= T)
      break;
    load(t + S, xv[(r + S) % K]);
    float acc[8] = {};
#pragma unroll
    for (int j = 0; j < K; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[e] += wl[e * K + j] * xv[(r + j) % K][e];
    }
    __half y[8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
      y[e] = __float2half(siluf(acc[e]));
    __builtin_memcpy(out + t * C + c, y, sizeof(y));
  }
}

__global__ void convStateFromInputsKernel(const void *x, bool xF16,
                                          int64_t xStride, float *state,
                                          int64_t T, int64_t C, int64_t S) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= S * C)
    return;
  const int64_t r = i / C;
  const int64_t c = i % C;
  const int64_t at = (T - S + r) * xStride + c;
  state[i] = xF16 ? __half2float(static_cast<const __half *>(x)[at])
                  : static_cast<const float *>(x)[at];
}

__global__ void splitGatesKernel(const float *ba, float *decay, float *beta,
                                 int64_t T, int64_t Hv) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * Hv)
    return;
  const int64_t t = i / Hv;
  const int64_t h = i % Hv;
  beta[i] = ba[t * 2 * Hv + h];
  decay[i] = ba[t * 2 * Hv + Hv + h];
}

// Blocks (t, y): y < Hk normalizes q head y, y < 2*Hk k head y - Hk, and the
// last copies v and makes the gates.
__global__ void gdnPrepareKernel(const float *conv, const float *ba,
                                 const float *dtBias, const float *ssmA,
                                 float *q, float *k, float *v, float *gate,
                                 float *beta, int64_t Hk, int64_t Hv,
                                 int64_t D, float eps) {
  __shared__ float scratch[32];
  const int64_t t = blockIdx.x;
  const int64_t y = blockIdx.y;
  const int64_t width = 2 * Hk * D + Hv * D;
  const float *row = conv + t * width;
  if (y < 2 * Hk) {
    const float *src = row + y * D;
    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x)
      sum += src[d] * src[d];
    sum = blockSum(sum, scratch);
    // GGML's L2 norm: RMSNorm with eps / D, then 1 / sqrt(D).
    const float n = static_cast<float>(D);
    const float scale = rsqrtf(sum / n + eps / n) * rsqrtf(n);
    float *dst = y < Hk ? q + (t * Hk + y) * D : k + (t * Hk + (y - Hk)) * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x)
      dst[d] = src[d] * scale;
    return;
  }
  const float *src = row + 2 * Hk * D;
  for (int64_t i = threadIdx.x; i < Hv * D; i += blockDim.x)
    v[t * Hv * D + i] = src[i];
  for (int64_t h = threadIdx.x; h < Hv; h += blockDim.x) {
    const float b = ba[t * 2 * Hv + h];
    const float a = ba[t * 2 * Hv + Hv + h];
    beta[t * Hv + h] = sigmoidf(b);
    gate[t * Hv + h] = softplusf(a + dtBias[h]) * ssmA[h];
  }
}

__global__ void gatedRmsNormKernel(const void *x, bool xF16, const void *z,
                                   bool zF16, int64_t zTokenStride,
                                   const float *w, void *out, bool outF16,
                                   int64_t H, int64_t D, float eps) {
  __shared__ float scratch[32];
  const int64_t row = blockIdx.x; // t * H + h
  const int64_t t = row / H;
  const int64_t h = row % H;
  auto xv = [&](int64_t d) {
    return xF16 ? __half2float(static_cast<const __half *>(x)[row * D + d])
                : static_cast<const float *>(x)[row * D + d];
  };
  const int64_t zAt = t * zTokenStride + h * D;
  auto zv = [&](int64_t d) {
    return zF16 ? __half2float(static_cast<const __half *>(z)[zAt + d])
                : static_cast<const float *>(z)[zAt + d];
  };
  float sum = 0.0f;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x)
    sum += xv(d) * xv(d);
  sum = blockSum(sum, scratch);
  const float scale = rsqrtf(sum / static_cast<float>(D) + eps);
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float y = xv(d) * scale * w[d] * sigmoidf(zv(d));
    if (outF16)
      static_cast<__half *>(out)[row * D + d] = __float2half(y);
    else
      static_cast<float *>(out)[row * D + d] = y;
  }
}

// `v` as the F32 it is, in a register. A product that is only converted to
// F16 is otherwise compiled to one instruction that rounds it once, to F16
// (v_fma_mixlo_f16), where the product and the conversion round it twice.
__device__ __forceinline__ float inRegister(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
  float r;
  asm("v_mov_b32 %0, %1" : "=v"(r) : "v"(v));
  return r;
#else
  return v;
#endif
}

// Values a row of the kernel below holds.
constexpr int kNormHalfRow = 128;

// gatedRmsNormKernel's outputs for F16 rows of kNormHalfRow values into F16
// rows: a thread eight values of a row, a wave's 16-lane row one row. The
// rows pass through memory sixteen bytes at a time and nothing waits on a
// barrier. That kernel gives a value a lane of a block of four waves and
// adds the squares a wave at a time, lanes 16, 8, 4, 2 and 1 apart, then the
// waves' sums in turn; the same sums are made here in the same order - a
// lane there is a thread (lanes 16 and 8 apart) and one of its values here -
// and an output is rounded to F32 before it is made F16, so the outputs are
// the same bit for bit.
__global__ void gatedRmsNormHalfKernel(const __half *x, const __half *z,
                                       int64_t zTokenStride, const float *w,
                                       __half *out, int64_t rows, int64_t H,
                                       int64_t D, float eps) {
  const int tid = threadIdx.x, j = tid % 16;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / 16) + tid / 16;
  if (row >= rows)
    return;
  const int d = j * 8;
  __half xh[8], zh[8];
  __builtin_memcpy(xh, x + row * kNormHalfRow + d, sizeof(xh));
  __builtin_memcpy(
      zh, z + row / H * zTokenStride + row % H * kNormHalfRow + d, sizeof(zh));
  float wv[8];
  __builtin_memcpy(wv, w + d, sizeof(wv));
  float xv[8], sq[8];
  {
    // A square is rounded before it is added, as a lane's one there is.
#pragma clang fp contract(off)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      xv[e] = __half2float(xh[e]);
      sq[e] = xv[e] * xv[e];
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e)
    sq[e] += rowXor<2>(sq[e]);
#pragma unroll
  for (int e = 0; e < 8; ++e)
    sq[e] += rowXor<1>(sq[e]);
  const float four[4] = {sq[0] + sq[4], sq[1] + sq[5], sq[2] + sq[6],
                         sq[3] + sq[7]};
  const float wave = (four[0] + four[2]) + (four[1] + four[3]);
  // The four waves' sums, in the waves' order.
  const int q = j / 4;
  float sums[4];
  sums[q] = wave;
  sums[q ^ 1] = rowXor<4>(wave);
  sums[q ^ 2] = rowXor<8>(wave);
  sums[q ^ 3] = rowXor<12>(wave);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    sum += sums[i];
  const float scale = rsqrtf(sum / static_cast<float>(D) + eps);
  __half y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e)
    y[e] = __float2half(
        inRegister(xv[e] * scale * wv[e] * sigmoidf(__half2float(zh[e]))));
  __builtin_memcpy(out + row * kNormHalfRow + d, y, sizeof(y));
}

__global__ void headNormRopeKernel(const float *src, int64_t srcTokenStride,
                                   int64_t srcHeadStride, const float *w,
                                   void *dst, PagedRows pages, bool dstF16,
                                   bool dstAtPos, int64_t dstTokenStride,
                                   int64_t H, int64_t D, int64_t nRot,
                                   const int64_t *posPtr, float base,
                                   float eps) {
  extern __shared__ float vals[];
  __shared__ float scratch[32];
  const int64_t t = blockIdx.y;
  const int64_t h = blockIdx.x;
  const int64_t pos0 = *posPtr;
  const int64_t row = dstAtPos ? pos0 + t : t;
  const float *x = src + t * srcTokenStride + h * srcHeadStride;
  float scale = 1.0f;
  if (w) {
    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x)
      sum += x[d] * x[d];
    sum = blockSum(sum, scratch);
    scale = rsqrtf(sum / static_cast<float>(D) + eps);
  }
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x)
    vals[d] = w ? x[d] * scale * w[d] : x[d];
  __syncthreads();
  const int64_t half = nRot / 2;
  const float pos = static_cast<float>(pos0 + t);
  const float thetaScale = powf(base, -2.0f / static_cast<float>(nRot));
  // The row's place: in dst, or in the page of a paged cache that holds it.
  const int64_t rowBytes = dstTokenStride * (dstF16 ? 2 : 4);
  uint8_t *const rowAt = pages.table
                             ? pagedRow(pages, row, rowBytes)
                             : static_cast<uint8_t *>(dst) + row * rowBytes;
  for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
    float y = vals[d];
    if (d < nRot) {
      const int64_t i = d < half ? d : d - half;
      const float theta = pos * powf(thetaScale, static_cast<float>(i));
      const float c = cosf(theta), s = sinf(theta);
      const float x0 = vals[i], x1 = vals[i + half];
      y = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    const int64_t o = h * D + d;
    if (dstF16)
      reinterpret_cast<__half *>(rowAt)[o] = __float2half(y);
    else
      reinterpret_cast<float *>(rowAt)[o] = y;
  }
}

__global__ void causalMaskKernel(__half *mask, int64_t T, int64_t cap,
                                 const int64_t *pos) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * cap)
    return;
  const int64_t t = i / cap;
  const int64_t c = i % cap;
  mask[i] = c <= *pos + t ? __float2half(0.0f) : __float2half(-INFINITY);
}

__global__ void sigmoidGateMulKernel(const float *x, const float *gate,
                                     int64_t gateTokenStride,
                                     int64_t gateHeadStride, void *out,
                                     bool outF16, int64_t T, int64_t H,
                                     int64_t D) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * H * D)
    return;
  const int64_t d = i % D;
  const int64_t h = (i / D) % H;
  const int64_t t = i / (H * D);
  const float y =
      x[i] * sigmoidf(gate[t * gateTokenStride + h * gateHeadStride + d]);
  if (outF16)
    static_cast<__half *>(out)[i] = __float2half(y);
  else
    static_cast<float *>(out)[i] = y;
}

__global__ void pleGateKernel(const float *keyn, const float *queryn,
                              const float *value, float *gated, int64_t hc,
                              int64_t E) {
  __shared__ float scratch[32];
  const int64_t t = blockIdx.x;
  const int64_t s = blockIdx.y;
  const float *kr = keyn + (t * hc + s) * E;
  const float *qr = queryn + (t * hc + s) * E;
  float dot = 0.0f;
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    dot += kr[e] * qr[e];
  dot = blockSum(dot, scratch) * rsqrtf(static_cast<float>(E));
  const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float sgn = dot > 0.0f ? 1.0f : (dot < 0.0f ? -1.0f : 0.0f);
  const float g = sigmoidf(sgn * mag);
  for (int64_t e = threadIdx.x; e < E; e += blockDim.x)
    gated[(t * hc + s) * E + e] = value[t * E + e] * g;
}

__global__ void add3Kernel(float *res, const float *a, const float *b,
                           int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    res[i] += a[i] + b[i];
}

} // namespace

hipError_t repeatStreams(hipStream_t s, const float *x, float *res, int64_t T,
                         int64_t hc, int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(repeatStreamsKernel, dim3(blocksFor(T * hc * E)),
                     dim3(kBlock), 0, s, x, res, T, hc, E);
  return launched();
}

hipError_t rmsNormRows(hipStream_t s, const float *in, int64_t inStride,
                       const float *gamma, int64_t gammaRows, float *out,
                       int64_t outStride, int64_t rows, int64_t width,
                       float eps) {
  if (rows <= 0)
    return hipSuccess;
  (void)hipGetLastError();
  hipLaunchKernelGGL(rmsNormRowsKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kBlock), 0, s, in, inStride, gamma,
                     gammaRows > 0 ? gammaRows : 1, out, outStride, width, eps);
  return launched();
}

hipError_t hcLowRank(hipStream_t s, const float *x, int64_t ld, float *lo,
                     float *injw, int64_t T, int64_t lowRank, int64_t hc,
                     float scale) {
  const int64_t width = lowRank + (injw ? hc : 0);
  (void)hipGetLastError();
  hipLaunchKernelGGL(hcLowRankKernel, dim3(blocksFor(T * width)), dim3(kBlock),
                     0, s, x, ld, lo, injw, T, lowRank, hc, scale);
  return launched();
}

hipError_t hcDownQ8_0(hipStream_t s, const float *xn, const void *w, float *lo,
                      float *injw, int64_t T, int64_t N, int64_t K,
                      int64_t lowRank, int64_t hc, float scale) {
  if (T > kHcFusedRows || K % 32 != 0)
    return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(N));
  const uint8_t *weight = static_cast<const uint8_t *>(w);
  (void)hipGetLastError();
  if (K / 32 == kBlock) {
    // Two columns a block; the registers of as few tokens as hold T.
    const dim3 pairs(static_cast<unsigned>((N + 1) / 2));
    if (T == 1)
      hipLaunchKernelGGL((hcDownRowsKernel<1, 2>), pairs, dim3(kBlock), 0, s,
                         xn, weight, lo, injw, T, N, K, lowRank, hc, scale);
    else if (T == 2)
      hipLaunchKernelGGL((hcDownRowsKernel<2, 2>), pairs, dim3(kBlock), 0, s,
                         xn, weight, lo, injw, T, N, K, lowRank, hc, scale);
    else if (T <= 4)
      hipLaunchKernelGGL((hcDownRowsKernel<4, 2>), pairs, dim3(kBlock), 0, s,
                         xn, weight, lo, injw, T, N, K, lowRank, hc, scale);
    else
      hipLaunchKernelGGL((hcDownRowsKernel<kHcFusedRows, 2>), pairs,
                         dim3(kBlock), 0, s, xn, weight, lo, injw, T, N, K,
                         lowRank, hc, scale);
  } else if (T <= 4)
    hipLaunchKernelGGL(hcDownQ8_0Kernel<4>, grid, dim3(kBlock), 0, s, xn,
                       weight, lo, injw, T, K, lowRank, hc, scale);
  else
    hipLaunchKernelGGL(hcDownQ8_0Kernel<kHcFusedRows>, grid, dim3(kBlock), 0,
                       s, xn, weight, lo, injw, T, K, lowRank, hc, scale);
  return launched();
}

hipError_t hcUpMixQ8_0(hipStream_t s, const float *lo, const void *w,
                       const float *xn, float *out, int64_t T, int64_t hc,
                       int64_t E, int64_t lowRank) {
  if (T > kHcFusedRows || hc > 8 || lowRank % 32 != 0)
    return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>((E + kHcUpColumns - 1) / kHcUpColumns));
  const uint8_t *weight = static_cast<const uint8_t *>(w);
  (void)hipGetLastError();
  if (T <= 4)
    hipLaunchKernelGGL(hcUpMixQ8_0Kernel<4>, grid, dim3(kBlock), 0, s, lo,
                       weight, xn, out, T, hc, E, lowRank);
  else
    hipLaunchKernelGGL(hcUpMixQ8_0Kernel<kHcFusedRows>, grid, dim3(kBlock), 0,
                       s, lo, weight, xn, out, T, hc, E, lowRank);
  return launched();
}

hipError_t hcPreMix(hipStream_t s, const float *xn, const float *gate,
                    float *out, int64_t T, int64_t hc, int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(hcPreMixKernel, dim3(blocksFor(T * E)), dim3(kBlock), 0, s,
                     xn, gate, out, T, hc, E);
  return launched();
}

hipError_t hcPostMix(hipStream_t s, float *res, const float *block,
                     const float *injw, int64_t T, int64_t hc, int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(hcPostMixKernel, dim3(blocksFor(T * hc * E)),
                     dim3(kBlock), 0, s, res, block, injw, T, hc, E);
  return launched();
}

hipError_t hcPostMixNorm(hipStream_t s, float *res, const float *block,
                         const float *injw, const float *gamma, float *xn,
                         int64_t T, int64_t hc, int64_t E, float eps) {
  const bool rows = E % (step::kValues * 32) == 0 && E / step::kValues <= kBlock;
  if (E > kBlock * kPostNormPerThread || (!block && !rows))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  if (rows)
    hipLaunchKernelGGL(hcPostMixNormRowsKernel,
                       dim3(static_cast<unsigned>(T * hc)),
                       dim3(static_cast<unsigned>(E / step::kValues)), 0, s,
                       res, block, injw, gamma, xn, hc, E, eps);
  else
    hipLaunchKernelGGL(hcPostMixNormKernel, dim3(static_cast<unsigned>(T * hc)),
                       dim3(kBlock), 0, s, res, block, injw, gamma, xn, hc, E,
                       eps);
  return launched();
}

bool hcSteps(int64_t N, int64_t K, int64_t lowRank, int64_t hc, int64_t E) {
  const int64_t parts = lowRank / step::kValues;
  return K == hc * E && K / step::kValues == kBlock && hc >= 1 && hc <= 8 &&
         E % (step::kValues * 32) == 0 && lowRank % step::kValues == 0 &&
         parts >= 1 && (parts & (parts - 1)) == 0 &&
         kBlock % (parts * hc) == 0 &&
         kBlock / parts / hc * kHcStepUpRows <= kHcStepMaxColumns &&
         N >= lowRank && N <= lowRank + hc;
}

int64_t hcStepCount(int64_t N) {
  return (N + kHcStepDownRows - 1) / kHcStepDownRows;
}

hipError_t hcStep(hipStream_t s, float *res, const float *block,
                  const float *injwOld, const float *gamma, const void *down,
                  const void *up, float *lo, float *injwNew, float *scales,
                  float *out, int32_t *done, int64_t base, int32_t *late,
                  int64_t N, int64_t K, int64_t lowRank, int64_t hc, int64_t E,
                  float eps) {
  if (!hcSteps(N, K, lowRank, hc, E) || (N > lowRank && !injwNew))
    return hipErrorInvalidValue;
  const int64_t columns =
      kBlock / (lowRank / step::kValues) / hc * kHcStepUpRows;
  const int64_t downBlocks = hcStepCount(N);
  const int64_t upBlocks = (E + columns - 1) / columns;
  (void)hipGetLastError();
  hipLaunchKernelGGL(hcStepKernel,
                     dim3(static_cast<unsigned>(downBlocks + upBlocks)),
                     dim3(kBlock), 0, s, res, block, injwOld, gamma,
                     static_cast<const uint8_t *>(down),
                     static_cast<const uint8_t *>(up), lo, injwNew, scales, out,
                     done, static_cast<int>(base), late, static_cast<int>(N),
                     static_cast<int>(lowRank), static_cast<int>(hc),
                     static_cast<int>(E), eps, 1.0f / static_cast<float>(hc),
                     static_cast<int>(downBlocks));
  return launched();
}

hipError_t denseMatmul(hipStream_t s, const float *act, const void *w,
                       uint32_t wType, float *out, int64_t M, int64_t N,
                       int64_t K) {
  (void)hipGetLastError();
  // Vectors of 8 values (4 for F32) need K whole vectors.
  if (M <= kGemvMaxRows && K % 8 == 0) {
    const bool perColumn = N < kGemvBlockPerColumnBelow;
    const dim3 grid(static_cast<unsigned>(
        perColumn ? N : (N + kGemvColumns - 1) / kGemvColumns));
    auto launch = [&](auto *typed) {
      using W = std::remove_const_t<std::remove_pointer_t<decltype(typed)>>;
      if (perColumn)
        hipLaunchKernelGGL(denseGemvColumnKernel<W>, grid, dim3(256), 0, s,
                           act, typed, out, M, N, K);
      else
        hipLaunchKernelGGL(denseGemvKernel<W>, grid, dim3(256), 0, s, act,
                           typed, out, M, N, K);
    };
    switch (wType) {
    case kF32:
      launch(static_cast<const float *>(w));
      break;
    case kF16:
      launch(static_cast<const __half *>(w));
      break;
    case kBF16:
      launch(static_cast<const __hip_bfloat16 *>(w));
      break;
    default:
      return hipErrorInvalidValue;
    }
    return launched();
  }
  const dim3 grid(static_cast<unsigned>((N + kTile - 1) / kTile),
                  static_cast<unsigned>((M + kTile - 1) / kTile));
  switch (wType) {
  case kF32:
    hipLaunchKernelGGL(denseMatmulKernel<float>, grid, dim3(256), 0, s, act,
                       static_cast<const float *>(w), out, M, N, K);
    break;
  case kF16:
    hipLaunchKernelGGL(denseMatmulKernel<__half>, grid, dim3(256), 0, s, act,
                       static_cast<const __half *>(w), out, M, N, K);
    break;
  case kBF16:
    hipLaunchKernelGGL(denseMatmulKernel<__hip_bfloat16>, grid, dim3(256), 0, s,
                       act, static_cast<const __hip_bfloat16 *>(w), out, M, N,
                       K);
    break;
  default:
    return hipErrorInvalidValue;
  }
  return launched();
}

hipError_t moeRoute(hipStream_t s, const float *logits, int32_t *ids,
                    float *weights, int64_t T, int64_t E, int64_t k,
                    float scale) {
  (void)hipGetLastError();
  // 32 lanes hold up to 16 logits each; a 64-lane wave holds twice that.
  if (E <= 32 * kRouteMaxPerLane) {
    hipLaunchKernelGGL(moeRouteWarpKernel, dim3(static_cast<unsigned>(T)),
                       dim3(64), 0, s, logits, ids, weights, E, k, scale);
    return launched();
  }
  hipLaunchKernelGGL(moeRouteKernel, dim3(static_cast<unsigned>(T)),
                     dim3(kBlock), E * sizeof(float), s, logits, ids, weights,
                     E, k, scale);
  return launched();
}

hipError_t sharedExpertCombine(hipStream_t s, const float *cur,
                               const float *wGate, const float *moe,
                               const float *shared, float *out, int64_t T,
                               int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(sharedExpertCombineKernel, dim3(static_cast<unsigned>(T)),
                     dim3(kBlock), 0, s, cur, wGate, moe, shared, out, E);
  return launched();
}

hipError_t causalConvSilu(hipStream_t s, const float *x, int64_t xStride,
                          float *state, const float *w, float *out, int64_t T,
                          int64_t C, int64_t K, int64_t dilation,
                          float *pending) {
  if ((K - 1) * dilation > kMaxConvState)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(causalConvSiluKernel, dim3(blocksFor(C)), dim3(kBlock), 0,
                     s, x, xStride, state, w, out, T, C, K, dilation, pending);
  return launched();
}

hipError_t gdnPrepare(hipStream_t s, const float *conv, const float *ba,
                      const float *dtBias, const float *ssmA, float *q,
                      float *k, float *v, float *gate, float *beta, int64_t T,
                      int64_t Hk, int64_t Hv, int64_t D, float eps) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(gdnPrepareKernel,
                     dim3(static_cast<unsigned>(T),
                          static_cast<unsigned>(2 * Hk + 1)),
                     dim3(128), 0, s, conv, ba, dtBias, ssmA, q, k, v, gate,
                     beta, Hk, Hv, D, eps);
  return launched();
}

hipError_t gatedRmsNorm(hipStream_t s, const void *x, bool xF16, const void *z,
                        bool zF16, int64_t zTokenStride, const float *w,
                        void *out, bool outF16, int64_t T, int64_t H, int64_t D,
                        float eps) {
  (void)hipGetLastError();
  if (xF16 && zF16 && outF16 && D == kNormHalfRow)
    hipLaunchKernelGGL(gatedRmsNormHalfKernel, dim3(blocksFor(T * H * 16)),
                       dim3(kBlock), 0, s, static_cast<const __half *>(x),
                       static_cast<const __half *>(z), zTokenStride, w,
                       static_cast<__half *>(out), T * H, H, D, eps);
  else
    hipLaunchKernelGGL(gatedRmsNormKernel, dim3(static_cast<unsigned>(T * H)),
                       dim3(128), 0, s, x, xF16, z, zF16, zTokenStride, w, out,
                       outF16, H, D, eps);
  return launched();
}

hipError_t causalConvSiluTokens(hipStream_t s, const void *x, bool xF16,
                                int64_t xStride, float *state, const float *w,
                                void *out, bool outF16, int64_t T, int64_t C,
                                int64_t K, int64_t dilation) {
  const int64_t S = (K - 1) * dilation;
  if (T < S || (xF16 && (!outF16 || C % 8 != 0)))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  if (xF16 && K == 4 && dilation == 1 && C / 8 % 32 == 0)
    // Whole waves of one group of tokens.
    hipLaunchKernelGGL(
        causalConvSiluHalfRowsKernel,
        dim3(blocksFor((T + kConvTokens - 1) / kConvTokens * (C / 8))),
        dim3(kBlock), 0, s, static_cast<const __half *>(x), xStride, state, w,
        static_cast<__half *>(out), T, C);
  else if (xF16)
    hipLaunchKernelGGL(causalConvSiluHalfKernel, dim3(blocksFor(T * C / 8)),
                       dim3(kBlock), 0, s, static_cast<const __half *>(x),
                       xStride, state, w, static_cast<__half *>(out), T, C, K,
                       dilation);
  else
    hipLaunchKernelGGL(causalConvSiluTokensKernel, dim3(blocksFor(T * C)),
                       dim3(kBlock), 0, s, static_cast<const float *>(x),
                       xStride, state, w, out, outF16, T, C, K, dilation);
  // Stream order: the outputs have read the old state before it is replaced.
  hipLaunchKernelGGL(convStateFromInputsKernel, dim3(blocksFor(S * C)),
                     dim3(kBlock), 0, s, x, xF16, xStride, state, T, C, S);
  return launched();
}

hipError_t splitGates(hipStream_t s, const float *ba, float *decay, float *beta,
                      int64_t T, int64_t Hv) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(splitGatesKernel, dim3(blocksFor(T * Hv)), dim3(kBlock), 0,
                     s, ba, decay, beta, T, Hv);
  return launched();
}

hipError_t headNormRope(hipStream_t s, const float *src, int64_t srcTokenStride,
                        int64_t srcHeadStride, const float *w, void *dst,
                        bool dstF16, bool dstAtPos, int64_t dstTokenStride,
                        int64_t T, int64_t H, int64_t D, int64_t nRot,
                        const int64_t *pos, float base, float eps,
                        const PagedRows *pages) {
  if (pages && (!dstAtPos || dst))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  // Blocks start in the grid's x order: a token's heads, one run of memory,
  // are that x. With the tokens there each block in flight is at another
  // token's row, and many tokens take a quarter longer.
  hipLaunchKernelGGL(headNormRopeKernel,
                     dim3(static_cast<unsigned>(H), static_cast<unsigned>(T)),
                     dim3(kBlock), D * sizeof(float), s, src, srcTokenStride,
                     srcHeadStride, w, dst, pages ? *pages : PagedRows{}, dstF16,
                     dstAtPos, dstTokenStride, H, D, nRot, pos, base, eps);
  return launched();
}

hipError_t causalMask(hipStream_t s, void *mask, int64_t T, int64_t cap,
                      const int64_t *pos) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(causalMaskKernel, dim3(blocksFor(T * cap)), dim3(kBlock),
                     0, s, static_cast<__half *>(mask), T, cap, pos);
  return launched();
}

hipError_t sigmoidGateMul(hipStream_t s, const float *x, const float *gate,
                          int64_t gateTokenStride, int64_t gateHeadStride,
                          void *out, bool outF16, int64_t T, int64_t H,
                          int64_t D) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(sigmoidGateMulKernel, dim3(blocksFor(T * H * D)),
                     dim3(kBlock), 0, s, x, gate, gateTokenStride,
                     gateHeadStride, out, outF16, T, H, D);
  return launched();
}

hipError_t pleGate(hipStream_t s, const float *keyn, const float *queryn,
                   const float *value, float *gated, int64_t T, int64_t hc,
                   int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(pleGateKernel,
                     dim3(static_cast<unsigned>(T), static_cast<unsigned>(hc)),
                     dim3(kBlock), 0, s, keyn, queryn, value, gated, hc, E);
  return launched();
}

hipError_t add3(hipStream_t s, float *res, const float *a, const float *b,
                int64_t n) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(add3Kernel, dim3(blocksFor(n)), dim3(kBlock), 0, s, res, a,
                     b, n);
  return launched();
}

} // namespace hipep::gguf::kernels
