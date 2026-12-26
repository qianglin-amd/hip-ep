/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Device code of the products of a few rows (Step.h): how a thread reads its
// 32 consecutive values of a weight row.
//
// A pass of a few rows is all memory: every weight it reads comes from DRAM
// once. The device delivers it fastest to threads that each issue their few
// loads together, before any is used, and then end - a thread that loads,
// computes and loads again holds its place for the length of every load in
// turn. So a thread here fetches its values in one to eight loads (Raw), then
// decodes them into floats, then reads the rows they multiply.

#ifndef HIPEP_GGUF_STEPWEIGHTS_H
#define HIPEP_GGUF_STEPWEIGHTS_H

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::step {

// The values a thread takes of a weight row.
constexpr int kValues = 32;

using Word4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ Word4 loadWord4(const void *p) {
  Word4 v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

// Q8_0: blocks of an F16 scale, then 32 int8 values, 34 bytes 2-aligned.
struct Q8_0Values {
  static constexpr int kBytes = 34;
  struct Raw {
    Word4 lo, hi;
    uint16_t d;
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *p) {
    Raw r;
    __builtin_memcpy(&r.d, p, sizeof(r.d));
    r.lo = loadWord4(p + 2);
    r.hi = loadWord4(p + 18);
    return r;
  }
  // v [kValues]; returns what their sum of products is then scaled by.
  __device__ static __forceinline__ float decode(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t a = r.lo[i], b = r.hi[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[4 * i + j] = static_cast<float>(static_cast<int8_t>(a >> (8 * j)));
        v[16 + 4 * i + j] =
            static_cast<float>(static_cast<int8_t>(b >> (8 * j)));
      }
    }
    return __half2float(__ushort_as_half(r.d));
  }
};

// F16 and BF16: 32 values in 64 bytes.
struct F16Values {
  static constexpr int kBytes = 64;
  struct Raw {
    Word4 w[4];
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *p) {
    Raw r;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      r.w[i] = loadWord4(p + 16 * i);
    return r;
  }
  __device__ static __forceinline__ float decode(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t word = r.w[i][j];
        v[8 * i + 2 * j] =
            __half2float(__ushort_as_half(static_cast<uint16_t>(word)));
        v[8 * i + 2 * j + 1] =
            __half2float(__ushort_as_half(static_cast<uint16_t>(word >> 16)));
      }
    return 1.0f;
  }
};

struct BF16Values {
  static constexpr int kBytes = 64;
  using Raw = F16Values::Raw;
  __device__ static __forceinline__ Raw fetch(const uint8_t *p) {
    return F16Values::fetch(p);
  }
  __device__ static __forceinline__ float decode(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t word = r.w[i][j];
        v[8 * i + 2 * j] = __uint_as_float(word << 16);
        v[8 * i + 2 * j + 1] = __uint_as_float(word & 0xffff0000u);
      }
    return 1.0f;
  }
};

// F32: 32 values in 128 bytes.
struct F32Values {
  static constexpr int kBytes = 128;
  struct Raw {
    Word4 w[8];
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *p) {
    Raw r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.w[i] = loadWord4(p + 16 * i);
    return r;
  }
  __device__ static __forceinline__ float decode(const Raw &r, float *v) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[4 * i + j] = __uint_as_float(r.w[i][j]);
    return 1.0f;
  }
};

// The kValues floats of a row that a thread's values multiply.
struct Row {
  Word4 x[kValues / 4];
};

__device__ __forceinline__ Row fetchRow(const float *x) {
  Row r;
#pragma unroll
  for (int i = 0; i < kValues / 4; ++i)
    r.x[i] = loadWord4(x + 4 * i);
  return r;
}

// The sum of v [kValues] times a row's values: one chain of sums, the same
// whatever else the thread computes - a row of a pass of several has the sum
// it has alone.
__device__ __forceinline__ float dotValues(const float *v, const Row &row) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kValues / 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += v[4 * i + j] * __uint_as_float(row.x[i][j]);
  return sum;
}

// A thread's kValues of weight row n of w [N, K], at place b of the row's
// threads, times each row of x [T, K]: acc [MaxRows]. The first row is
// loaded with the weight.
template <typename Values, int MaxRows>
__device__ __forceinline__ void productPart(const float *x, const uint8_t *w,
                                            int64_t T, int64_t n, int64_t K,
                                            int perRow, int b, float *acc) {
  const typename Values::Raw raw =
      Values::fetch(w + (n * perRow + b) * Values::kBytes);
  const Row first = fetchRow(x + b * kValues);
  float v[kValues];
  const float scale = Values::decode(raw, v);
  acc[0] = dotValues(v, first) * scale;
#pragma unroll
  for (int m = 1; m < MaxRows; ++m)
    if (m < T)
      acc[m] = dotValues(v, fetchRow(x + m * K + b * kValues)) * scale;
}

// The same of two weights at once: g and u [MaxRows].
template <typename Values, int MaxRows>
__device__ __forceinline__ void
swigluPart(const float *x, const uint8_t *gate, const uint8_t *up, int64_t T,
           int64_t n, int64_t K, int perRow, int b, float *g, float *u) {
  const int64_t at = (n * perRow + b) * Values::kBytes;
  const typename Values::Raw rawGate = Values::fetch(gate + at);
  const typename Values::Raw rawUp = Values::fetch(up + at);
  const Row first = fetchRow(x + b * kValues);
  float vg[kValues], vu[kValues];
  const float scaleGate = Values::decode(rawGate, vg);
  const float scaleUp = Values::decode(rawUp, vu);
  g[0] = dotValues(vg, first) * scaleGate;
  u[0] = dotValues(vu, first) * scaleUp;
#pragma unroll
  for (int m = 1; m < MaxRows; ++m)
    if (m < T) {
      const Row row = fetchRow(x + m * K + b * kValues);
      g[m] = dotValues(vg, row) * scaleGate;
      u[m] = dotValues(vu, row) * scaleUp;
    }
}

// Threads of a block, and its waves at most (the narrowest wave is 32 lanes).
constexpr int kBlock = 256;
constexpr int kMaxWaves = kBlock / 32;

__device__ inline float siluf(float x) { return x / (1.0f + __expf(-x)); }

// acc [MaxRows] holds a thread's part of each row's sum for its weight row,
// whose threads are `perRow` consecutive ones of the block (a power of two):
// the first of them is left holding the sums. `part` is shared memory. The
// order of the additions depends on perRow alone.
template <int MaxRows>
__device__ __forceinline__ void sumWeightRow(float *acc, int64_t T, int perRow,
                                             float (*part)[MaxRows]) {
  const int tid = threadIdx.x;
  if (perRow <= warpSize) {
#pragma unroll
    for (int m = 0; m < MaxRows; ++m)
      if (m < T)
        for (int offset = perRow / 2; offset > 0; offset /= 2)
          acc[m] += __shfl_xor(acc[m], offset);
    return;
  }
  const int lane = tid % warpSize, wave = tid / warpSize;
#pragma unroll
  for (int m = 0; m < MaxRows; ++m)
    if (m < T) {
      float v = acc[m];
      for (int offset = warpSize / 2; offset > 0; offset /= 2)
        v += __shfl_xor(v, offset);
      if (lane == 0)
        part[wave][m] = v;
    }
  __syncthreads();
  if (tid % perRow != 0)
    return;
  const int waves = perRow / warpSize;
#pragma unroll
  for (int m = 0; m < MaxRows; ++m)
    if (m < T) {
      float sum = 0.0f;
      for (int j = 0; j < waves; ++j)
        sum += part[wave + j][m];
      acc[m] = sum;
    }
}

} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEPWEIGHTS_H
