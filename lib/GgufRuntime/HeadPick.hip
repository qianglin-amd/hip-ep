/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HeadPick.h"

#include "GgufFile.h"
#include "StepWeights.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>

namespace hipep::gguf::head {

namespace {

using step::loadWord4;
using step::Word4;

constexpr int kBlock = 256;
// A row in a block's shared memory.
constexpr int kMaxE = 4096;
// A Q8_0 block: an F16 scale, then 32 int8 values, 34 bytes 2-aligned.
constexpr int kQ8_0Bytes = 34;
// Values a thread of the bounds' pass takes of a token's row: a load of
// each plane.
constexpr int kThreadValues = 128;
// Bounds a thread of the passes over them takes.
constexpr int kThreadBounds = 16;
// Rows of a pass the bounds' pass holds registers for.
constexpr int kMaxRows = static_cast<int>(kRows);

// Two bits of a normal variable (Lloyd-Max): its sign, and whether its
// magnitude passes kSplit deviations, which stand for kInner or kOuter of
// them. As two signs, the second the first's where the magnitude is the
// outer one: kSigns times the first plus kHalves times the second.
constexpr float kInner = 0.4528f, kOuter = 1.510f, kSplit = 0.9816f;
constexpr float kSigns = (kOuter + kInner) / 2.0f;
constexpr float kHalves = (kOuter - kInner) / 2.0f;
// The input's magnitudes end at this many times its root mean square.
constexpr float kClip = 4.0f;

// The rotation's fixed signs.
__device__ inline bool flipped(uint32_t i) {
  uint32_t h = (i + 1u) * 0x9E3779B9u;
  h ^= h >> 15;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) != 0;
}

// The sum of every thread's v, to each of them.
__device__ inline float blockSum(float v, float *scratch) {
  const int tid = threadIdx.x;
  scratch[tid] = v;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step)
      scratch[tid] += scratch[tid + step];
    __syncthreads();
  }
  const float sum = scratch[0];
  __syncthreads();
  return sum;
}

// buf [E] of shared memory in place: its Walsh-Hadamard transform times inv
// (one over sqrt(E): the transform then keeps norms and products). E is a
// power of two, at least 2 * kBlock.
__device__ inline void rotate(float *buf, int E, float inv) {
  const int tid = threadIdx.x;
  const int pairs = E / 2 / kBlock;
  int shift = 0;
  for (int h = 1; h < E; h *= 2, ++shift) {
    for (int j = tid * pairs; j < (tid + 1) * pairs; ++j) {
      const int i = ((j >> shift) << (shift + 1)) | (j & (h - 1));
      const float a = buf[i], b = buf[i + h];
      buf[i] = a + b;
      buf[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = tid * 2 * pairs; i < (tid + 1) * 2 * pairs; ++i)
    buf[i] *= inv;
  __syncthreads();
}

// A block a token.
__global__ void sketchQ8_0Kernel(const uint8_t *head, uint32_t *signs,
                                 uint32_t *halves, float *rows, int E,
                                 float inv) {
  __shared__ float buf[kMaxE];
  __shared__ float scratch[kBlock];
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int words = E / 32, mine = E / kBlock;
  const uint8_t *w = head + row * words * kQ8_0Bytes;
  for (int i = tid * mine; i < (tid + 1) * mine; ++i) {
    const uint8_t *block = w + (i / 32) * kQ8_0Bytes;
    const float d = __half2float(
        __ushort_as_half(*reinterpret_cast<const uint16_t *>(block)));
    const float v = d * static_cast<float>(static_cast<int8_t>(block[2 + i % 32]));
    buf[i] = flipped(static_cast<uint32_t>(i)) ? -v : v;
  }
  __syncthreads();
  rotate(buf, E, inv);
  float square = 0.0f;
  for (int i = tid * mine; i < (tid + 1) * mine; ++i)
    square += buf[i] * buf[i];
  square = blockSum(square, scratch);
  const float rms = sqrtf(square / static_cast<float>(E));
  // With the copy: its product with the row, and with itself.
  float dot = 0.0f, norm = 0.0f;
  if (tid < words) {
    uint32_t first = 0, second = 0;
    for (int i = 0; i < 32; ++i) {
      const float v = buf[tid * 32 + i];
      const bool positive = v >= 0.0f, outer = fabsf(v) >= kSplit * rms;
      const float level = outer ? kOuter : kInner;
      first |= static_cast<uint32_t>(positive) << i;
      second |= static_cast<uint32_t>(positive == outer) << i;
      dot += fabsf(v) * level;
      norm += level * level;
    }
    signs[row * words + tid] = first;
    halves[row * words + tid] = second;
  }
  dot = blockSum(dot, scratch);
  norm = blockSum(norm, scratch);
  if (tid != 0)
    return;
  // The scale makes the copy's product with the row the row's with itself:
  // the estimate of a logit is then exact for an input along the row, and
  // what it misses is the copy's part across the row times the input's.
  float scale = 0.0f, rowError = 0.0f, inputError = 0.0f;
  if (dot > 0.0f) {
    scale = square / dot;
    const float cos2 = fminf(dot * dot / (square * norm), 1.0f);
    rowError = rms * sqrtf((1.0f - cos2) / cos2);
    inputError = rms / sqrtf(cos2);
  }
  float *out = rows + row * kRowFloats;
  out[0] = scale;
  out[1] = rowError;
  out[2] = inputError;
  out[3] = 0.0f;
}

// A block a row of the pass: its input rotated, then as bits.
__global__ void inputKernel(const float *x, uint32_t *input, float *floats,
                            int32_t *count, int E, float inv) {
  __shared__ float buf[kMaxE];
  __shared__ float scratch[kBlock];
  const int tid = threadIdx.x;
  const int words = E / 32, mine = E / kBlock;
  x += static_cast<int64_t>(blockIdx.x) * E;
  input += static_cast<int64_t>(blockIdx.x) * (kPlanes + 1) * words;
  floats += blockIdx.x * kInputFloats;
  count += blockIdx.x;
  for (int i = tid * mine; i < (tid + 1) * mine; ++i)
    buf[i] = flipped(static_cast<uint32_t>(i)) ? -x[i] : x[i];
  __syncthreads();
  rotate(buf, E, inv);
  float square = 0.0f;
  for (int i = tid * mine; i < (tid + 1) * mine; ++i)
    square += buf[i] * buf[i];
  square = blockSum(square, scratch);
  const float levels = static_cast<float>((1 << kPlanes) - 1);
  const float unit =
      kClip * sqrtf(square / static_cast<float>(E)) / levels;
  const float toLevel = unit > 0.0f ? 1.0f / unit : 0.0f;
  // Of the levels: their sum, their product with the magnitudes, and with
  // themselves.
  float mass = 0.0f, cross = 0.0f, own = 0.0f;
  if (tid < words) {
    uint32_t sign = 0, plane[kPlanes] = {};
    for (int i = 0; i < 32; ++i) {
      const float v = buf[tid * 32 + i];
      const float level = floorf(fminf(fabsf(v) * toLevel + 0.5f, levels));
      const uint32_t m = static_cast<uint32_t>(level);
      sign |= static_cast<uint32_t>(v >= 0.0f) << i;
#pragma unroll
      for (int p = 0; p < kPlanes; ++p)
        plane[p] |= (m >> p & 1u) << i;
      mass += level;
      cross += level * fabsf(v);
      own += level * level;
    }
    input[tid] = sign;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p)
      input[(p + 1) * words + tid] = plane[p];
  }
  mass = blockSum(mass, scratch);
  cross = blockSum(cross, scratch);
  own = blockSum(own, scratch);
  if (tid != 0)
    return;
  // A level's value makes the bits' product with the input the input's with
  // itself: what the bits leave out is then across the input.
  const float value = cross > 0.0f ? square / cross : 0.0f;
  floats[0] = value;
  floats[1] = sqrtf(square);
  floats[2] = sqrtf(fmaxf(value * value * own - square, 0.0f));
  floats[3] = mass;
  *count = 0;
}

// A block kBlock / per tokens, a thread kThreadValues values of one: a load
// of each of the sketch's planes, issued before either is used, then the
// bits of each of the pass's T inputs (MaxRows at most) - the sketch is read
// once for them all. A token's threads are `per` lanes of one wave.
template <int MaxRows>
__global__ void boundsKernel(const uint32_t *signs, const uint32_t *halves,
                             const float *rows, const uint32_t *input,
                             const float *floats, float *lower, float *upper,
                             int64_t V, int words, int per, int T,
                             float sigma) {
  const int tid = threadIdx.x;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * (kBlock / per) + tid / per;
  const int part = tid % per;
  uint32_t counts[MaxRows] = {};
  Word4 held = {0, 0, 0, 0};
  if (row < V) {
    const Word4 first = loadWord4(signs + row * words + part * 4);
    const Word4 second = loadWord4(halves + row * words + part * 4);
    if (part == 0)
      held = loadWord4(rows + row * kRowFloats);
#pragma unroll
    for (int m = 0; m < MaxRows; ++m) {
      if (m >= T)
        continue;
      const uint32_t *bits = input + m * (kPlanes + 1) * words + part * 4;
      const Word4 sign = loadWord4(bits);
      // Where a plane's sign and the input's agree, the product is the
      // magnitude; elsewhere its negative. Both planes' sums of the agreeing
      // magnitudes fit 16 bits a token.
      const Word4 agreeFirst = ~(first ^ sign), agreeSecond = ~(second ^ sign);
      uint32_t a = 0, b = 0;
#pragma unroll
      for (int p = 0; p < kPlanes; ++p) {
        const Word4 bit = loadWord4(bits + (p + 1) * words);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          a += static_cast<uint32_t>(__popc(agreeFirst[k] & bit[k])) << p;
          b += static_cast<uint32_t>(__popc(agreeSecond[k] & bit[k])) << p;
        }
      }
      counts[m] = a | b << 16;
    }
  }
#pragma unroll
  for (int m = 0; m < MaxRows; ++m)
    if (m < T)
      for (int offset = per / 2; offset > 0; offset /= 2)
        counts[m] += static_cast<uint32_t>(
            __shfl_xor(static_cast<int>(counts[m]), offset));
  if (part != 0 || row >= V)
    return;
  const float scale = __uint_as_float(held[0]);
  const float rowError = __uint_as_float(held[1]);
  const float inputError = __uint_as_float(held[2]);
#pragma unroll
  for (int m = 0; m < MaxRows; ++m) {
    if (m >= T)
      continue;
    const float *of = floats + m * kInputFloats;
    const float value = of[0], inputNorm = of[1], left = of[2], mass = of[3];
    const float a = static_cast<float>(counts[m] & 0xffffu);
    const float b = static_cast<float>(counts[m] >> 16);
    const float estimate =
        scale * value *
        (kSigns * (2.0f * a - mass) + kHalves * (2.0f * b - mass));
    const float deviation =
        sqrtf(rowError * rowError * inputNorm * inputNorm +
              inputError * inputError * left * left);
    lower[m * V + row] = estimate - sigma * deviation;
    upper[m * V + row] = estimate + sigma * deviation;
  }
}

// The largest of kThreadBounds bounds at `at`.
__device__ __forceinline__ float largest(const float *bounds, int64_t at,
                                         int64_t V) {
  float top = -INFINITY;
  if (at + kThreadBounds <= V) {
    Word4 v[kThreadBounds / 4];
#pragma unroll
    for (int i = 0; i < kThreadBounds / 4; ++i)
      v[i] = loadWord4(bounds + at + 4 * i);
#pragma unroll
    for (int i = 0; i < kThreadBounds / 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        top = fmaxf(top, __uint_as_float(v[i][j]));
  } else {
    for (int64_t i = at; i < V; ++i)
      top = fmaxf(top, bounds[i]);
  }
  return top;
}

// The largest of every thread's v, to each of them.
__device__ __forceinline__ float blockMax(float v, float *part) {
  const int tid = threadIdx.x;
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v = fmaxf(v, __shfl_xor(v, offset));
  if (tid % warpSize == 0)
    part[tid / warpSize] = v;
  __syncthreads();
  float top = -INFINITY;
  for (int j = 0; j < kBlock / warpSize; ++j)
    top = fmaxf(top, part[j]);
  return top;
}

// A block kBlock * kThreadBounds tokens of row blockIdx.y of the pass: their
// largest lower bound.
__global__ void bestKernel(const float *lower, float *best, int64_t V) {
  __shared__ float part[kBlock / 32];
  const int64_t at =
      (static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x) *
      kThreadBounds;
  const float top =
      blockMax(largest(lower + blockIdx.y * V, at, V), part);
  if (threadIdx.x == 0)
    best[blockIdx.y * gridDim.x + blockIdx.x] = top;
}

// The same tokens a block: those whose upper bound reaches the bar, which is
// the largest lower bound of all (`blocks` of best, at most kBlock), or, for
// the `wanted` largest logits, the wanted-th largest of the blocks' own:
// that many tokens have a logit as large, so none of the wanted is below it.
__global__ void selectKernel(const float *upper, const float *best,
                             int32_t *candidates, int32_t *count, int64_t V,
                             int blocks, int cap, int wanted) {
  __shared__ float part[kBlock / 32];
  const int tid = threadIdx.x;
  const int64_t at =
      (static_cast<int64_t>(blockIdx.x) * kBlock + tid) * kThreadBounds;
  upper += blockIdx.y * V;
  best += blockIdx.y * blocks;
  candidates += static_cast<int64_t>(blockIdx.y) * cap;
  count += blockIdx.y;
  const bool whole = at + kThreadBounds <= V;
  Word4 v[kThreadBounds / 4] = {};
  if (whole) {
#pragma unroll
    for (int i = 0; i < kThreadBounds / 4; ++i)
      v[i] = loadWord4(upper + at + 4 * i);
  }
  float mine = tid < blocks ? best[tid] : -INFINITY;
  if (wanted > 1 && tid < blocks) {
    // The thread's is the bar if wanted - 1 of the others go before it.
    int ahead = 0;
    for (int j = 0; j < blocks; ++j) {
      const float other = best[j];
      ahead += other > mine || (other == mine && j < tid);
    }
    if (ahead != wanted - 1)
      mine = -INFINITY;
  }
  const float bar = blockMax(mine, part);
  for (int k = 0; k < kThreadBounds; ++k) {
    const int64_t token = at + k;
    if (token >= V)
      break;
    const float u = whole ? __uint_as_float(v[k / 4][k % 4]) : upper[token];
    if (u >= bar) {
      const int slot = atomicAdd(count, 1);
      if (slot < cap)
        candidates[slot] = static_cast<int32_t>(token);
    }
  }
}

// The better of two logits with their tokens into the first: the larger, of
// equals the lowest token's.
__device__ __forceinline__ void keepBetter(float &value, int32_t &token,
                                           float v, int32_t t) {
  if (v > value || (v == value && t < token)) {
    value = v;
    token = t;
  }
}

// A block a row of the pass. Its candidates' `wanted` largest logits in
// order, of equals the lowest token first: what dflash2::topK leaves of the
// head's logits for the row, since the candidates hold those tokens.
__global__ void topKernel(const float *logits, const int32_t *candidates,
                          const int32_t *count, int32_t *ids, float *values,
                          int cap, int wanted) {
  __shared__ float value[kBlock];
  __shared__ int32_t token[kBlock];
  const int tid = threadIdx.x;
  logits += static_cast<int64_t>(blockIdx.x) * cap;
  candidates += static_cast<int64_t>(blockIdx.x) * cap;
  const int held = count[blockIdx.x];
  const int n = held < cap ? held : cap;
  // The one taken last: those after it in the order are left.
  float last = INFINITY;
  int32_t lastToken = -1;
  for (int j = 0; j < wanted; ++j) {
    float best = -INFINITY;
    int32_t at = INT_MAX;
    for (int i = tid; i < n; i += kBlock) {
      const float v = logits[i];
      const int32_t t = candidates[i];
      if (v < last || (v == last && t > lastToken))
        keepBetter(best, at, v, t);
    }
    value[tid] = best;
    token[tid] = at;
    __syncthreads();
    for (int step = kBlock / 2; step > 0; step /= 2) {
      if (tid < step)
        keepBetter(value[tid], token[tid], value[tid + step],
                   token[tid + step]);
      __syncthreads();
    }
    last = value[0];
    lastToken = token[0];
    __syncthreads();
    if (tid == 0) {
      // No logit left that compares greater than -inf: token 0 is in range.
      ids[blockIdx.x * wanted + j] = lastToken == INT_MAX ? 0 : lastToken;
      values[blockIdx.x * wanted + j] = last;
    }
  }
}

// A block a row of the pass: the candidates' largest logit, of equals the
// lowest token's, as a scan of the head's logits from the front finds it.
__global__ void pickKernel(const float *logits, const int32_t *candidates,
                           const int32_t *count, Pick *out, int cap) {
  __shared__ float value[kBlock];
  __shared__ int32_t token[kBlock];
  const int tid = threadIdx.x;
  logits += static_cast<int64_t>(blockIdx.x) * cap;
  candidates += static_cast<int64_t>(blockIdx.x) * cap;
  out += blockIdx.x;
  const int held = count[blockIdx.x];
  const int n = held < cap ? held : cap;
  float best = -INFINITY;
  int32_t at = INT_MAX;
  for (int i = tid; i < n; i += kBlock) {
    const float v = logits[i];
    const int32_t t = candidates[i];
    if (v > best || (v == best && t < at)) {
      best = v;
      at = t;
    }
  }
  value[tid] = best;
  token[tid] = at;
  __syncthreads();
  for (int step = kBlock / 2; step > 0; step /= 2) {
    if (tid < step) {
      const float v = value[tid + step];
      const int32_t t = token[tid + step];
      if (v > value[tid] || (v == value[tid] && t < token[tid])) {
        value[tid] = v;
        token[tid] = t;
      }
    }
    __syncthreads();
  }
  if (tid != 0)
    return;
  out->token = token[0] == INT_MAX ? -1 : token[0];
  out->count = held;
}

} // namespace

bool sketched(uint32_t type, int64_t V, int64_t E) {
  if (type != kQ8_0 || V <= 0)
    return false;
  // The passes over the bounds hold a block's best in one block.
  if (boundBlocks(V) > kBlock)
    return false;
  // A row is rotated in a block's shared memory, two values a thread at
  // least, and a token's threads of the bounds' pass are lanes of one wave.
  return E >= 2 * kBlock && E <= kMaxE && (E & (E - 1)) == 0 &&
         E / kThreadValues <= 32;
}

hipError_t sketchQ8_0(hipStream_t s, const void *head, uint32_t *signs,
                      uint32_t *halves, float *rows, int64_t V, int64_t E) {
  if (!sketched(kQ8_0, V, E))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(sketchQ8_0Kernel, dim3(static_cast<unsigned>(V)),
                     dim3(kBlock), 0, s, static_cast<const uint8_t *>(head),
                     signs, halves, rows, static_cast<int>(E),
                     1.0f / std::sqrt(static_cast<float>(E)));
  return hipGetLastError();
}

hipError_t screen(hipStream_t s, const float *x, const uint32_t *signs,
                  const uint32_t *halves, const float *rows, uint32_t *input,
                  float *inputFloats, float *lower, float *upper, float *best,
                  int32_t *candidates, int32_t *count, int64_t V, int64_t E,
                  int64_t T, int64_t wanted, float sigma) {
  if (!sketched(kQ8_0, V, E) || T <= 0 || T > kRows || wanted <= 0 ||
      wanted > boundBlocks(V) || !(sigma > 0.0f))
    return hipErrorInvalidValue;
  const int words = static_cast<int>(E / 32);
  const int per = static_cast<int>(E / kThreadValues);
  const unsigned blocks = static_cast<unsigned>(boundBlocks(V));
  const unsigned passRows = static_cast<unsigned>(T);
  const dim3 tokens(static_cast<unsigned>((V * per + kBlock - 1) / kBlock));
  (void)hipGetLastError();
  hipLaunchKernelGGL(inputKernel, dim3(passRows), dim3(kBlock), 0, s, x, input,
                     inputFloats, count, static_cast<int>(E),
                     1.0f / std::sqrt(static_cast<float>(E)));
  // A step of one token does not carry the registers of eight.
  if (T == 1)
    hipLaunchKernelGGL((boundsKernel<1>), tokens, dim3(kBlock), 0, s, signs,
                       halves, rows, input, inputFloats, lower, upper, V,
                       words, per, 1, sigma);
  else
    hipLaunchKernelGGL((boundsKernel<kMaxRows>), tokens,
                       dim3(kBlock), 0, s, signs, halves, rows, input,
                       inputFloats, lower, upper, V, words, per,
                       static_cast<int>(T), sigma);
  hipLaunchKernelGGL(bestKernel, dim3(blocks, passRows), dim3(kBlock), 0, s,
                     lower, best, V);
  hipLaunchKernelGGL(selectKernel, dim3(blocks, passRows), dim3(kBlock), 0, s,
                     upper, best, candidates, count, V,
                     static_cast<int>(blocks), static_cast<int>(kCandidates),
                     static_cast<int>(wanted));
  return hipGetLastError();
}

hipError_t pick(hipStream_t s, const float *logits, const int32_t *candidates,
                const int32_t *count, Pick *out, int64_t T) {
  if (T <= 0 || T > kRows)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(pickKernel, dim3(static_cast<unsigned>(T)), dim3(kBlock),
                     0, s, logits, candidates, count, out,
                     static_cast<int>(kCandidates));
  return hipGetLastError();
}

hipError_t top(hipStream_t s, const float *logits, const int32_t *candidates,
               const int32_t *count, int64_t T, int64_t wanted, int32_t *ids,
               float *values) {
  if (T <= 0 || T > kRows || wanted <= 0 || wanted > kCandidates)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(topKernel, dim3(static_cast<unsigned>(T)), dim3(kBlock),
                     0, s, logits, candidates, count, ids, values,
                     static_cast<int>(kCandidates), static_cast<int>(wanted));
  return hipGetLastError();
}

} // namespace hipep::gguf::head
