/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Dflash2.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

namespace hipep::gguf::dflash2 {

namespace {

constexpr int kBlock = 256;
// A Q8_0 block: an F16 scale, then 32 int8 values, 34 bytes 2-aligned.
constexpr int kQ8_0Bytes = 34;

unsigned blocksFor(int64_t n) {
  return static_cast<unsigned>((n + kBlock - 1) / kBlock);
}

__global__ void tapRowsKernel(const void *mix, bool mixHalf, float *features,
                              int64_t T, int64_t E, int64_t taps, int64_t tap) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * E)
    return;
  features[(i / E * taps + tap) * E + i % E] =
      mixHalf ? __half2float(static_cast<const __half *>(mix)[i])
              : static_cast<const float *>(mix)[i];
}

__global__ void dynamicConvKernel(const float *x, const float *dyn,
                                  int64_t dynStride, const float *base,
                                  const float *add, float *out, int64_t B,
                                  int64_t H, int64_t group, int64_t K) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= B * H)
    return;
  const int64_t b = i / H, c = i % H, groups = H / group;
  float sum = add ? add[i] : 0.0f;
  for (int64_t o = 0; o < K && o <= b; ++o)
    sum += (base[o * H + c] + dyn[b * dynStride + o * groups + c / group]) *
           x[(b - o) * H + c];
  out[i] = sum;
}

__global__ void blockMaskKernel(__half *mask, int64_t B, int64_t rows,
                                int64_t first, const int64_t *pos,
                                int64_t window, bool causal) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= B * rows)
    return;
  const int64_t key = first + i % rows, query = *pos + i / rows;
  const int64_t last = causal ? query : *pos + B - 1;
  mask[i] = key <= last && query - key < window ? __float2half(0.0f)
                                                : __float2half(-INFINITY);
}

// A thread a run of kTopRun consecutive logits: its largest.
__global__ void runMaximaKernel(const float *logits, float *maxima,
                                int64_t rows, int64_t V) {
  const int64_t runs = topKRuns(V);
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * runs)
    return;
  const int64_t first = i % runs * kTopRun;
  const float *x = logits + i / runs * V + first;
  float best = -INFINITY;
  for (int64_t e = 0; e < kTopRun && first + e < V; ++e)
    best = fmaxf(best, x[e]);
  maxima[i] = best;
}

// The best of the block's (value, index) pairs, a thread's each, into
// value[0] and index[0]: the largest value, of equals the lowest index.
__device__ inline void blockBest(float *value, int32_t *index, float v,
                                 int32_t i) {
  const int tid = threadIdx.x;
  value[tid] = v;
  index[tid] = i;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step) {
      const float ov = value[tid + step];
      const int32_t oi = index[tid + step];
      if (ov > value[tid] || (ov == value[tid] && oi < index[tid])) {
        value[tid] = ov;
        index[tid] = oi;
      }
    }
    __syncthreads();
  }
}

// A block a row. The k largest logits are in the k runs of the largest
// maxima (of equal maxima the earlier run): a run outside them has k runs
// ahead of it, each with a logit that goes before any of its own. First
// those runs, each thread holding the best run of its stride that is not
// taken yet; then their logits, a thread each.
__global__ void topKKernel(const float *logits, const float *maxima, int64_t V,
                           int k, int32_t *ids, float *values) {
  __shared__ float value[kBlock];
  __shared__ int32_t index[kBlock];
  __shared__ int32_t taken[kBlock / kTopRun];
  const int64_t runs = topKRuns(V);
  const float *x = logits + static_cast<int64_t>(blockIdx.x) * V;
  const float *m = maxima + static_cast<int64_t>(blockIdx.x) * runs;
  const int tid = threadIdx.x;
  float best = -INFINITY;
  int32_t at = INT_MAX;
  for (int64_t i = tid; i < runs; i += kBlock)
    if (m[i] > best) {
      best = m[i];
      at = static_cast<int32_t>(i);
    }
  for (int j = 0; j < k; ++j) {
    blockBest(value, index, best, at);
    const float top = value[0];
    const int32_t winner = index[0];
    __syncthreads();
    if (tid == 0)
      taken[j] = winner;
    if (winner == INT_MAX || winner % kBlock != tid)
      continue;
    best = -INFINITY;
    at = INT_MAX;
    for (int64_t i = tid; i < runs; i += kBlock) {
      const float v = m[i];
      if ((v < top || (v == top && i > winner)) && v > best) {
        best = v;
        at = static_cast<int32_t>(i);
      }
    }
  }
  __syncthreads();
  best = -INFINITY;
  at = INT_MAX;
  if (tid / kTopRun < k && taken[tid / kTopRun] != INT_MAX) {
    const int64_t i =
        static_cast<int64_t>(taken[tid / kTopRun]) * kTopRun + tid % kTopRun;
    if (i < V && x[i] > -INFINITY) {
      best = x[i];
      at = static_cast<int32_t>(i);
    }
  }
  for (int j = 0; j < k; ++j) {
    blockBest(value, index, best, at);
    const float top = value[0];
    const int32_t winner = index[0];
    __syncthreads();
    if (tid == 0) {
      // No logit left that compares greater than -inf: index 0 is in range.
      ids[blockIdx.x * k + j] = winner == INT_MAX ? 0 : winner;
      values[blockIdx.x * k + j] = top;
    }
    if (at == winner) {
      best = -INFINITY;
      at = INT_MAX;
    }
  }
}

// One block. A row's step: the predecessor's weights times the row's
// projection, a thread a value; each candidate's successor row against them,
// a thread a Q8_0 block; then the scores and the pick, which the next row
// reads as its predecessor.
__global__ void selectorWalkKernel(const int32_t *anchor, const int32_t *ids,
                                   const float *unary, const float *hidden,
                                   const uint8_t *predecessor,
                                   const uint8_t *successor, int S, int k,
                                   int rank, int32_t *picks,
                                   float *confidence) {
  __shared__ float weight[kBlock];
  __shared__ float part[kBlock];
  __shared__ float score[kBlock];
  __shared__ int32_t previous;
  const int tid = threadIdx.x;
  const int blocks = rank / 32;
  const int64_t rowBytes = static_cast<int64_t>(blocks) * kQ8_0Bytes;
  if (tid == 0)
    previous = *anchor;
  __syncthreads();
  for (int j = 0; j < S; ++j) {
    if (tid < rank) {
      const uint8_t *block =
          predecessor + previous * rowBytes + tid / 32 * kQ8_0Bytes;
      const float scale = __half2float(
          __ushort_as_half(*reinterpret_cast<const uint16_t *>(block)));
      weight[tid] = scale *
                    static_cast<float>(static_cast<int8_t>(block[2 + tid % 32])) *
                    hidden[j * rank + tid];
    }
    __syncthreads();
    if (tid < k * blocks) {
      const int c = tid / blocks, b = tid % blocks;
      const uint8_t *block =
          successor + ids[j * k + c] * rowBytes + b * kQ8_0Bytes;
      float sum = 0.0f;
      for (int i = 0; i < 32; ++i)
        sum += static_cast<float>(static_cast<int8_t>(block[2 + i])) *
               weight[b * 32 + i];
      part[tid] = sum * __half2float(__ushort_as_half(
                            *reinterpret_cast<const uint16_t *>(block)));
    }
    __syncthreads();
    if (tid < k) {
      float sum = unary[j * k + tid];
      for (int b = 0; b < blocks; ++b)
        sum += part[tid * blocks + b];
      score[tid] = sum;
    }
    __syncthreads();
    if (tid == 0) {
      int best = 0;
      for (int c = 1; c < k; ++c)
        if (score[c] > score[best])
          best = c;
      float total = 0.0f;
      for (int c = 0; c < k; ++c)
        total += __expf(score[c] - score[best]);
      previous = ids[j * k + best];
      picks[j] = previous;
      confidence[j] = 1.0f / total;
    }
    __syncthreads();
  }
}

} // namespace

hipError_t tapRows(hipStream_t s, const void *mix, bool mixHalf,
                   float *features, int64_t T, int64_t E, int64_t taps,
                   int64_t tap) {
  if (T <= 0 || tap < 0 || tap >= taps)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(tapRowsKernel, dim3(blocksFor(T * E)), dim3(kBlock), 0, s,
                     mix, mixHalf, features, T, E, taps, tap);
  return hipGetLastError();
}

hipError_t dynamicConv(hipStream_t s, const float *x, const float *dyn,
                       int64_t dynStride, const float *base, const float *add,
                       float *out, int64_t B, int64_t H, int64_t group,
                       int64_t K) {
  if (B <= 0 || group <= 0 || H % group != 0 || K <= 0 || x == out)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(dynamicConvKernel, dim3(blocksFor(B * H)), dim3(kBlock), 0,
                     s, x, dyn, dynStride, base, add, out, B, H, group, K);
  return hipGetLastError();
}

hipError_t blockMask(hipStream_t s, void *mask, int64_t B, int64_t rows,
                     int64_t first, const int64_t *pos, int64_t window,
                     bool causal) {
  if (B <= 0 || rows <= 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(blockMaskKernel, dim3(blocksFor(B * rows)), dim3(kBlock),
                     0, s, static_cast<__half *>(mask), B, rows, first, pos,
                     window, causal);
  return hipGetLastError();
}

hipError_t topK(hipStream_t s, const float *logits, float *maxima,
                int64_t rows, int64_t V, int64_t k, int32_t *ids,
                float *values) {
  if (rows <= 0 || V <= 0 || V > INT_MAX || k <= 0 || k > V ||
      k > kBlock / kTopRun)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(runMaximaKernel, dim3(blocksFor(rows * topKRuns(V))),
                     dim3(kBlock), 0, s, logits, maxima, rows, V);
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  hipLaunchKernelGGL(topKKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kBlock), 0, s, logits, maxima, V, static_cast<int>(k),
                     ids, values);
  return hipGetLastError();
}

hipError_t selectorWalk(hipStream_t s, const int32_t *anchor,
                        const int32_t *ids, const float *unary,
                        const float *hidden, const void *predecessor,
                        const void *successor, int64_t S, int64_t k,
                        int64_t rank, int32_t *picks, float *confidence) {
  if (S <= 0 || k <= 0 || rank <= 0 || rank % 32 != 0 || rank > kBlock ||
      k * (rank / 32) > kBlock)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(selectorWalkKernel, dim3(1), dim3(kBlock), 0, s, anchor,
                     ids, unary, hidden,
                     static_cast<const uint8_t *>(predecessor),
                     static_cast<const uint8_t *>(successor),
                     static_cast<int>(S), static_cast<int>(k),
                     static_cast<int>(rank), picks, confidence);
  return hipGetLastError();
}

} // namespace hipep::gguf::dflash2
