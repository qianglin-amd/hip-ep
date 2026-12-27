/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Draft.h"

#include "StepWeights.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

namespace hipep::gguf::draft {

namespace {

constexpr int kBlock = 256;

unsigned blocksFor(int64_t n) {
  return static_cast<unsigned>((n + kBlock - 1) / kBlock);
}

// A block a row. Every thread's best of its stride, then the block's: of
// equal logits the lowest index, as a host scan from the front finds.
__global__ void pickKernel(const float *logits, int64_t V, const int32_t *ids,
                           int32_t *token, float *prob) {
  __shared__ float value[kBlock];
  __shared__ int32_t index[kBlock];
  const float *x = logits + static_cast<int64_t>(blockIdx.x) * V;
  const int tid = threadIdx.x;
  float best = -INFINITY;
  int32_t at = INT_MAX;
  for (int64_t i = tid; i < V; i += kBlock)
    if (x[i] > best) {
      best = x[i];
      at = static_cast<int32_t>(i);
    }
  value[tid] = best;
  index[tid] = at;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step) {
      const float v = value[tid + step];
      const int32_t i = index[tid + step];
      if (v > value[tid] || (v == value[tid] && i < index[tid])) {
        value[tid] = v;
        index[tid] = i;
      }
    }
    __syncthreads();
  }
  const float top = value[0];
  // No logit compared greater than -inf: a row of NaNs. Index 0 is in range.
  const int32_t winner = index[0] == INT_MAX ? 0 : index[0];
  __syncthreads();
  if (tid == 0)
    token[blockIdx.x] = ids ? ids[winner] : winner;
  if (!prob)
    return;
  float sum = 0.0f;
  for (int64_t i = tid; i < V; i += kBlock)
    sum += __expf(x[i] - top);
  value[tid] = sum;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step)
      value[tid] += value[tid + step];
    __syncthreads();
  }
  if (tid == 0)
    prob[blockIdx.x] = 1.0f / value[0];
}

// A Q8_0 block: an F16 scale, then 32 int8 values, 34 bytes 2-aligned.
constexpr int kQ8_0Bytes = 34;
// Threads of a block that reads one row of the head, a Q8_0 block each.
constexpr int kRowThreads = 64;

__device__ inline float rowSum(float v, float *shared) {
  const int tid = threadIdx.x;
  shared[tid] = v;
  __syncthreads();
  for (int step = kRowThreads / 2; step > 0; step /= 2) {
    if (tid < step)
      shared[tid] += shared[tid + step];
    __syncthreads();
  }
  return shared[0];
}

// A block a token: each of its row's Q8_0 blocks is a word of signs.
__global__ void sketchQ8_0Kernel(const uint8_t *head, uint32_t *bits,
                                 float *scale, int64_t E) {
  __shared__ float shared[kRowThreads];
  const int64_t row = blockIdx.x, blocks = E / 32;
  float sum = 0.0f;
  for (int64_t b = threadIdx.x; b < blocks; b += kRowThreads) {
    const uint16_t *h = reinterpret_cast<const uint16_t *>(
        head + (row * blocks + b) * kQ8_0Bytes);
    uint32_t word = 0;
    int magnitude = 0;
    for (int i = 0; i < 32; ++i) {
      const int q = static_cast<int8_t>((h[1 + i / 2] >> (8 * (i & 1))) & 0xff);
      word |= static_cast<uint32_t>(q >= 0) << i;
      magnitude += q < 0 ? -q : q;
    }
    bits[row * blocks + b] = word;
    sum += __half2float(__ushort_as_half(h[0])) * static_cast<float>(magnitude);
  }
  sum = rowSum(sum, shared);
  if (threadIdx.x == 0)
    scale[row] = sum / static_cast<float>(E);
}

// One block, a thread a word: x's mean magnitude, then each value's in
// kScreenPlanes bits, in steps of which the mean is a quarter of the bits'
// range (the few values past the range count as its end).
__global__ void signPlanesKernel(const float *x, uint32_t *planes, int64_t E) {
  __shared__ float total[kBlock];
  __shared__ uint32_t sums[kBlock];
  const int tid = threadIdx.x;
  const int64_t words = E / 32;
  float mine = 0.0f;
  for (int64_t i = tid; i < E; i += kBlock)
    mine += fabsf(x[i]);
  total[tid] = mine;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step)
      total[tid] += total[tid + step];
    __syncthreads();
  }
  const float levels = static_cast<float>((1 << kScreenPlanes) - 1);
  const float mean = total[0] / static_cast<float>(E);
  const float unit =
      mean > 0.0f ? static_cast<float>(1 << kScreenPlanes) / (4.0f * mean)
                  : 0.0f;
  uint32_t sum = 0;
  for (int64_t w = tid; w < words; w += kBlock) {
    uint32_t sign = 0, plane[kScreenPlanes + 1] = {};
    for (int i = 0; i < 32; ++i) {
      const float v = x[w * 32 + i];
      const uint32_t m =
          kScreenPlanes > 0
              ? static_cast<uint32_t>(fminf(fabsf(v) * unit + 0.5f, levels))
              : 1u;
      sign |= static_cast<uint32_t>(v >= 0.0f) << i;
      for (int b = 0; b < kScreenPlanes; ++b)
        plane[b] |= (m >> b & 1u) << i;
      sum += m;
    }
    planes[w] = sign;
    for (int b = 0; b < kScreenPlanes; ++b)
      planes[(b + 1) * words + w] = plane[b];
  }
  sums[tid] = sum;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step)
      sums[tid] += sums[tid + step];
    __syncthreads();
  }
  if (tid == 0)
    planes[(kScreenPlanes + 1) * words] = sums[0];
}

// Loads of four words that a thread issues at once.
constexpr int kScreenLoads = 16;

// What four words of a token's sketch, from word w on, add to count: per
// bit of the magnitudes, the values whose sign is the weight's.
__device__ __forceinline__ void countWords(const step::Word4 &held,
                                           const uint32_t *planes,
                                           int64_t words, int64_t w,
                                           int *count) {
  const step::Word4 agree = ~(held ^ step::loadWord4(planes + w));
  if (kScreenPlanes == 0) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      count[0] += __popc(agree[j]);
  }
#pragma unroll
  for (int b = 0; b < kScreenPlanes; ++b) {
    const step::Word4 plane = step::loadWord4(planes + (b + 1) * words + w);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      count[b] += __popc(agree[j] & plane[j]);
  }
}

// A block a tile, a thread a token of it: its score, then the best of each
// kScreenRows tokens (the first of equals). A weight's sign times a value is
// the value's magnitude where the two signs agree and its negative where
// they differ: twice the magnitudes at the agreeing bits, less all of them.
__global__ void screenKernel(const uint32_t *bits, const float *scale,
                             const uint32_t *planes, int32_t *candidates,
                             int64_t V, int64_t E) {
  __shared__ float scores[kScreenTile];
  const int lane = threadIdx.x;
  const int64_t words = E / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kScreenTile + lane;
  // The last tile's threads past the vocabulary read its last token's words.
  const uint32_t *own = bits + (row < V ? row : V - 1) * words;
  int count[kScreenPlanes + 1] = {};
  int64_t w = 0;
  for (; w + 4 * kScreenLoads <= words; w += 4 * kScreenLoads) {
    step::Word4 held[kScreenLoads];
#pragma unroll
    for (int i = 0; i < kScreenLoads; ++i)
      held[i] = step::loadWord4(own + w + 4 * i);
#pragma unroll
    for (int i = 0; i < kScreenLoads; ++i)
      countWords(held[i], planes, words, w + 4 * i, count);
  }
  for (; w < words; ++w) {
    const uint32_t agree = ~(own[w] ^ planes[w]);
    if (kScreenPlanes == 0)
      count[0] += __popc(agree);
#pragma unroll
    for (int b = 0; b < kScreenPlanes; ++b)
      count[b] += __popc(agree & planes[(b + 1) * words + w]);
  }
  int agreeing = count[0];
  for (int b = 1; b < kScreenPlanes; ++b)
    agreeing += count[b] << b;
  const int all = static_cast<int>(planes[(kScreenPlanes + 1) * words]);
  scores[lane] = row < V ? static_cast<float>(2 * agreeing - all) * scale[row]
                         : -INFINITY;
  __syncthreads();
  if (lane % kScreenRows != 0 || row >= V)
    return;
  int at = lane;
  for (int i = lane + 1; i < lane + kScreenRows; ++i)
    if (scores[i] > scores[at])
      at = i;
  candidates[row / kScreenRows] = static_cast<int32_t>(row - lane + at);
}

// The dot product of a Q8_0 block's values with 32 floats (16-aligned).
__device__ inline float q8_0Dot(const uint8_t *block, const float *x) {
  const uint16_t *h = reinterpret_cast<const uint16_t *>(block);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 xv = reinterpret_cast<const float4 *>(x)[i];
    const uint16_t u0 = h[1 + 2 * i], u1 = h[2 + 2 * i];
    sum += static_cast<float>(static_cast<int8_t>(u0 & 0xff)) * xv.x +
           static_cast<float>(static_cast<int8_t>(u0 >> 8)) * xv.y +
           static_cast<float>(static_cast<int8_t>(u1 & 0xff)) * xv.z +
           static_cast<float>(static_cast<int8_t>(u1 >> 8)) * xv.w;
  }
  return sum * __half2float(__ushort_as_half(h[0]));
}

// A block a candidate, a thread a Q8_0 block of its row.
__global__ void scoreQ8_0Kernel(const uint8_t *head, const float *x,
                                const int32_t *candidates, float *logits,
                                int64_t E) {
  __shared__ float shared[kRowThreads];
  const int64_t id = candidates[blockIdx.x], blocks = E / 32;
  float sum = 0.0f;
  if (id >= 0)
    for (int64_t b = threadIdx.x; b < blocks; b += kRowThreads)
      sum += q8_0Dot(head + (id * blocks + b) * kQ8_0Bytes, x + b * 32);
  sum = rowSum(sum, shared);
  if (threadIdx.x == 0)
    logits[blockIdx.x] = id >= 0 ? sum : -INFINITY;
}

__global__ void addStreamsKernel(const float *a, const float *b, float *out,
                                 int64_t T, int64_t hc, int64_t E) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= T * hc * E)
    return;
  out[i] = a[i] + b[i / (hc * E) * E + i % E];
}

// A thread a channel of a layer. Row r of the new window is row n + r of
// [window | pending]: a later row than it writes, so ascending order never
// reads a row it already replaced.
__global__ void advanceWindowsKernel(float *state, const float *pending,
                                     int64_t layers, int64_t S, int64_t C,
                                     int64_t pendingRows, int64_t n) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= layers * C)
    return;
  const int64_t c = i % C;
  float *window = state + i / C * S * C;
  const float *rows = pending + i / C * pendingRows * C;
  for (int64_t r = 0; r < S; ++r) {
    const int64_t v = n + r;
    window[r * C + c] = v < S ? window[v * C + c] : rows[(v - S) * C + c];
  }
}

} // namespace

hipError_t pick(hipStream_t s, const float *logits, int64_t rows, int64_t V,
                const int32_t *ids, int32_t *token, float *prob) {
  if (rows <= 0 || V <= 0 || V > INT_MAX)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(pickKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kBlock), 0, s, logits, V, ids, token, prob);
  return hipGetLastError();
}

hipError_t sketchQ8_0(hipStream_t s, const void *head, uint32_t *bits,
                      float *scale, int64_t V, int64_t E) {
  if (V <= 0 || V > INT_MAX || E <= 0 || E % 32 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(sketchQ8_0Kernel, dim3(static_cast<unsigned>(V)),
                     dim3(kRowThreads), 0, s,
                     static_cast<const uint8_t *>(head), bits, scale, E);
  return hipGetLastError();
}

hipError_t signPlanes(hipStream_t s, const float *x, uint32_t *planes,
                      int64_t E) {
  // The magnitudes' sum, and a token's count of them, stay within an int.
  if (E <= 0 || E % 32 != 0 || E > 8192)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(signPlanesKernel, dim3(1), dim3(kBlock), 0, s, x, planes,
                     E);
  return hipGetLastError();
}

hipError_t screen(hipStream_t s, const uint32_t *bits, const float *scale,
                  const uint32_t *planes, int32_t *candidates, int64_t V,
                  int64_t E) {
  if (V <= 0 || V > INT_MAX || E % 32 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      screenKernel,
      dim3(static_cast<unsigned>((V + kScreenTile - 1) / kScreenTile)),
      dim3(static_cast<unsigned>(kScreenTile)), 0, s, bits, scale, planes,
      candidates, V, E);
  return hipGetLastError();
}

hipError_t scoreQ8_0(hipStream_t s, const void *head, const float *x,
                     const int32_t *candidates, float *logits, int64_t n,
                     int64_t E) {
  if (n <= 0 || E % 32 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(scoreQ8_0Kernel, dim3(static_cast<unsigned>(n)),
                     dim3(kRowThreads), 0, s,
                     static_cast<const uint8_t *>(head), x, candidates, logits,
                     E);
  return hipGetLastError();
}

hipError_t addStreams(hipStream_t s, const float *a, const float *b, float *out,
                      int64_t T, int64_t hc, int64_t E) {
  (void)hipGetLastError();
  hipLaunchKernelGGL(addStreamsKernel, dim3(blocksFor(T * hc * E)),
                     dim3(kBlock), 0, s, a, b, out, T, hc, E);
  return hipGetLastError();
}

hipError_t advanceWindows(hipStream_t s, float *state, const float *pending,
                          int64_t layers, int64_t S, int64_t C,
                          int64_t pendingRows, int64_t n) {
  if (n < 0 || n > pendingRows)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(advanceWindowsKernel, dim3(blocksFor(layers * C)),
                     dim3(kBlock), 0, s, state, pending, layers, S, C,
                     pendingRows, n);
  return hipGetLastError();
}

} // namespace hipep::gguf::draft
