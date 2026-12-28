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

// Each format: the bytes a thread's kValues take (kBytes), at(): what the
// thread at place b of the perRow threads of row n of w loads, and decode().

// Q8_0: blocks of an F16 scale, then 32 int8 values, 34 bytes 2-aligned.
struct Q8_0Values {
  static constexpr int kBytes = 34;
  // Whether a pass of three or four rows takes two weight rows a thread
  // (Step.hip's launchProduct): measured.
  static constexpr bool kPairsOfFour = false;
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
  __device__ static __forceinline__ Raw at(const uint8_t *w, int64_t n,
                                           int perRow, int b) {
    return fetch(w + (n * perRow + b) * kBytes);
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

// Q8_0 whose row is its K values and then its K / 32 scales (kQ8_0Rows): a
// row's bytes are those of its blocks, and a thread's 32 values lie at a
// 32-byte place of the row, within one line of the cache, where a block's
// straddle two as often as not. The values and the sums are Q8_0's.
struct Q8_0RowValues {
  static constexpr int kBytes = Q8_0Values::kBytes;
  static constexpr bool kPairsOfFour = true;
  using Raw = Q8_0Values::Raw;
  __device__ static __forceinline__ Raw at(const uint8_t *w, int64_t n,
                                           int perRow, int b) {
    const uint8_t *row = w + n * perRow * kBytes;
    Raw r;
    __builtin_memcpy(&r.d, row + kValues * perRow + 2 * b, sizeof(r.d));
    r.lo = loadWord4(row + kValues * b);
    r.hi = loadWord4(row + kValues * b + 16);
    return r;
  }
  __device__ static __forceinline__ float decode(const Raw &r, float *v) {
    return Q8_0Values::decode(r, v);
  }
};

// F16 and BF16: 32 values in 64 bytes.
struct F16Values {
  static constexpr int kBytes = 64;
  static constexpr bool kPairsOfFour = false;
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
  __device__ static __forceinline__ Raw at(const uint8_t *w, int64_t n,
                                           int perRow, int b) {
    return fetch(w + (n * perRow + b) * kBytes);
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
  static constexpr bool kPairsOfFour = false;
  using Raw = F16Values::Raw;
  __device__ static __forceinline__ Raw fetch(const uint8_t *p) {
    return F16Values::fetch(p);
  }
  __device__ static __forceinline__ Raw at(const uint8_t *w, int64_t n,
                                           int perRow, int b) {
    return F16Values::at(w, n, perRow, b);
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
  static constexpr bool kPairsOfFour = false;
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
  __device__ static __forceinline__ Raw at(const uint8_t *w, int64_t n,
                                           int perRow, int b) {
    return fetch(w + (n * perRow + b) * kBytes);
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
  const typename Values::Raw raw = Values::at(w, n, perRow, b);
  const Row first = fetchRow(x + b * kValues);
  float v[kValues];
  const float scale = Values::decode(raw, v);
  acc[0] = dotValues(v, first) * scale;
#pragma unroll
  for (int m = 1; m < MaxRows; ++m)
    if (m < T)
      acc[m] = dotValues(v, fetchRow(x + m * K + b * kValues)) * scale;
}

// productPart() of Group consecutive weight rows from n on at once, each row
// of x loaded once for all of them: acc [Group][MaxRows]. A row past the
// weight's N reads the values of its last.
template <typename Values, int MaxRows, int Group>
__device__ __forceinline__ void
productParts(const float *x, const uint8_t *w, int64_t T, int64_t n, int64_t N,
             int64_t K, int perRow, int b, float (*acc)[MaxRows]) {
  typename Values::Raw raw[Group];
#pragma unroll
  for (int r = 0; r < Group; ++r) {
    const int64_t row = n + r < N ? n + r : N - 1;
    raw[r] = Values::at(w, row, perRow, b);
  }
  const Row first = fetchRow(x + b * kValues);
  float v[Group][kValues], scale[Group];
#pragma unroll
  for (int r = 0; r < Group; ++r) {
    scale[r] = Values::decode(raw[r], v[r]);
    acc[r][0] = dotValues(v[r], first) * scale[r];
  }
#pragma unroll
  for (int m = 1; m < MaxRows; ++m)
    if (m < T) {
      const Row row = fetchRow(x + m * K + b * kValues);
#pragma unroll
      for (int r = 0; r < Group; ++r)
        acc[r][m] = dotValues(v[r], row) * scale[r];
    }
}

// The same of two weights at once: g and u [MaxRows].
template <typename Values, int MaxRows>
__device__ __forceinline__ void
swigluPart(const float *x, const uint8_t *gate, const uint8_t *up, int64_t T,
           int64_t n, int64_t K, int perRow, int b, float *g, float *u) {
  const typename Values::Raw rawGate = Values::at(gate, n, perRow, b);
  const typename Values::Raw rawUp = Values::at(up, n, perRow, b);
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

// What a thread holds of its weight row's sums once sumWeightRow has made
// them: those of rows first .. first + rows, in acc [0 .. rows), if any.
struct Held {
  bool any;
  int first, rows;
};

// acc [MaxRows] holds a thread's part of each row's sum for its weight row,
// whose threads are `perRow` consecutive ones of the block (a power of two,
// as MaxRows is). A row's sum is that of a tree over a wave's threads - a
// thread and the one `offset` away adding each other's, the offset halving -
// and then, of a weight row of several waves, of the waves' sums from the
// first on: the order of the additions depends on perRow alone.
//
// Both threads of a pair would make the same sum of every row. So while
// they hold several rows the lower goes on with the lower half of them and
// the upper with the upper half, each sent only the half it keeps: eight
// rows are four, two and one exchanges and then one a level, not eight a
// level. The threads are left holding different rows (Held); `part` is
// shared memory, read where perRow is over a wave.
template <int MaxRows>
__device__ __forceinline__ Held sumWeightRow(float *acc, int perRow,
                                             float (*part)[MaxRows]) {
  static_assert(MaxRows <= 32 && (MaxRows & (MaxRows - 1)) == 0,
                "a wave's threads share the rows by halves");
  const int tid = threadIdx.x;
  const int lane = tid % warpSize;
  const int width = perRow < warpSize ? perRow : warpSize;
  int offset = width / 2, first = 0, rows = MaxRows;
#pragma unroll
  for (int half = MaxRows / 2; half > 0; half /= 2)
    if (offset > 0) {
      const bool upper = (lane & offset) != 0;
      const int from = (lane ^ offset) << 2;
#pragma unroll
      for (int j = 0; j < half; ++j) {
        const float keep = upper ? acc[j + half] : acc[j];
        const float send = upper ? acc[j] : acc[j + half];
        acc[j] = keep + __hip_ds_bpermutef(from, send);
      }
      first += upper ? half : 0;
      rows = half;
      offset /= 2;
    }
  for (; offset > 0; offset /= 2)
    acc[0] += __hip_ds_bpermutef((lane ^ offset) << 2, acc[0]);
  // Threads left with the same row's sum: the first of them holds it.
  const int alike = width > MaxRows ? width / MaxRows : 1;
  const bool holds = (lane & (alike - 1)) == 0;
  if (perRow <= warpSize)
    return {holds, first, rows};
  const int wave = tid / warpSize;
  if (holds)
    part[wave][first] = acc[0];
  __syncthreads();
  if (!holds || tid % perRow >= warpSize)
    return {false, 0, 0};
  const int waves = perRow / warpSize;
  float sum = 0.0f;
  for (int j = 0; j < waves; ++j)
    sum += part[wave + j][first];
  acc[0] = sum;
  return {true, first, 1};
}
} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEPWEIGHTS_H
