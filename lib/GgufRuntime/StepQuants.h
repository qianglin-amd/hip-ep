/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Device code of the routed experts' products of a few rows (StepMoe.h): how
// a thread reads its values of a weight row held in super-blocks of 256
// (Q4_K, Q5_K, Q6_K, IQ4_XS). A thread takes a quarter of a super-block, two
// runs of 32 values: what shares bytes in every one of the formats. As in
// StepWeights.h it issues its loads together (Raw).
//
// What a value costs is what is computed with it, so a thread does not
// make the values themselves: it multiplies the floats by the formats'
// integers as they are held, several to a word, and puts each scale and
// offset to the sum of the values that share it (Sums holds the floats' own
// sums, which the offsets multiply).

#ifndef HIPEP_GGUF_STEPQUANTS_H
#define HIPEP_GGUF_STEPQUANTS_H

#include "StepWeights.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::step {

// The values of a super-block, and of a thread's part of it.
constexpr int kSuperValues = 256;
constexpr int kPartValues = 64;
constexpr int kSuperParts = kSuperValues / kPartValues;

// The floats a part's values multiply: its two runs.
struct Part {
  Word4 x[kPartValues / 4];
};

__device__ __forceinline__ Part fetchPart(const float *first,
                                          const float *second) {
  Part p;
#pragma unroll
  for (int i = 0; i < kPartValues / 8; ++i)
    p.x[i] = loadWord4(first + 4 * i);
#pragma unroll
  for (int i = 0; i < kPartValues / 8; ++i)
    p.x[kPartValues / 8 + i] = loadWord4(second + 4 * i);
  return p;
}

// A part's floats summed over each of its four runs of 16: every weight row
// multiplies the same floats, so a block sums them once.
constexpr int kPartSums = 4;
struct Sums {
  float x[kPartSums];
};

__device__ __forceinline__ Sums sumPart(const Part &p) {
  Sums s;
#pragma unroll
  for (int c = 0; c < kPartSums; ++c) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sum += __uint_as_float(p.x[4 * c + i][j]);
    s.x[c] = sum;
  }
  return s;
}

// The sum of 16 floats (x [4]) each times a byte of w [4], in the bytes'
// order: one chain of sums.
__device__ __forceinline__ float dotBytes(const uint32_t *w, const Word4 *x) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += static_cast<float>((w[i] >> (8 * j)) & 0xffu) *
             __uint_as_float(x[i][j]);
  return sum;
}

// The same where a byte is four times the place of its value in a table of
// floats (shared memory).
__device__ __forceinline__ float dotLevels(const uint32_t *w, const Word4 *x,
                                           const float *table) {
  const char *levels = reinterpret_cast<const char *>(table);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum += *reinterpret_cast<const float *>(levels +
                                              ((w[i] >> (8 * j)) & 0xffu)) *
             __uint_as_float(x[i][j]);
  return sum;
}

// Byte i of 16 loaded ones; i need not be a constant.
__device__ __forceinline__ uint32_t byteOf(const Word4 &w, int i) {
  return (w[i >> 2] >> (8 * (i & 3))) & 0xffu;
}

__device__ __forceinline__ float halfOf(uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

// Q4_K's and Q5_K's head: d, dmin, then twelve bytes of the eight
// sub-blocks' 6-bit scales and mins. Sub-block j's values are
// scale * q + bias.
__device__ __forceinline__ void scaleMinOf(const Word4 &head, int j,
                                           float &scale, float &bias) {
  uint32_t sc, m;
  if (j < 4) {
    sc = byteOf(head, 4 + j) & 63u;
    m = byteOf(head, 8 + j) & 63u;
  } else {
    sc = (byteOf(head, 8 + j) & 0xfu) | ((byteOf(head, j) >> 6) << 4);
    m = (byteOf(head, 8 + j) >> 4) | ((byteOf(head, 4 + j) >> 6) << 4);
  }
  scale = halfOf(head[0]) * static_cast<float>(sc);
  bias = -halfOf(head[0] >> 16) * static_cast<float>(m);
}

// Each format: the bytes of a super-block, a part's loads, where in the
// super-block's values its two runs start, and dot(): the sum of the part's
// values times the floats x, whose sums are s. kSums tells whether it reads
// s, kTable the floats of shared memory that prepare() fills for it (each
// thread calls it; a barrier comes before the first dot()).

// Q4_K: the head, then 4 bits a value: 32 bytes hold two sub-blocks, the
// first in the low halves.
struct Q4KValues {
  static constexpr int kSuperBytes = 144;
  struct Raw {
    Word4 head, q[2];
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *super, int part) {
    Raw r;
    r.head = loadWord4(super);
    r.q[0] = loadWord4(super + 16 + 32 * part);
    r.q[1] = loadWord4(super + 32 + 32 * part);
    return r;
  }
  __device__ static __forceinline__ int first(int part) { return 64 * part; }
  __device__ static __forceinline__ int second(int part) {
    return 64 * part + 32;
  }
  static constexpr bool kSums = true;
  static constexpr int kTable = 0;
  __device__ static __forceinline__ void prepare(float *) {}
  __device__ static __forceinline__ float
  dot(const Raw &r, int part, const Part &x, const Sums &s, const float *) {
    float scale[2], bias[2];
    scaleMinOf(r.head, 2 * part, scale[0], bias[0]);
    scaleMinOf(r.head, 2 * part + 1, scale[1], bias[1]);
    uint32_t low[8], high[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = r.q[i / 4][i % 4];
      low[i] = word & 0x0f0f0f0fu;
      high[i] = (word >> 4) & 0x0f0f0f0fu;
    }
    const float first = dotBytes(low, x.x) + dotBytes(low + 4, x.x + 4);
    const float second = dotBytes(high, x.x + 8) + dotBytes(high + 4, x.x + 12);
    return (scale[0] * first + bias[0] * (s.x[0] + s.x[1])) +
           (scale[1] * second + bias[1] * (s.x[2] + s.x[3]));
  }
};

// Q5_K: Q4_K's head, then a fifth bit of every value (32 bytes, a pair of
// bits a part), then Q4_K's low bits.
struct Q5KValues {
  static constexpr int kSuperBytes = 176;
  struct Raw {
    Word4 head, high[2], q[2];
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *super, int part) {
    Raw r;
    r.head = loadWord4(super);
    r.high[0] = loadWord4(super + 16);
    r.high[1] = loadWord4(super + 32);
    r.q[0] = loadWord4(super + 48 + 32 * part);
    r.q[1] = loadWord4(super + 64 + 32 * part);
    return r;
  }
  __device__ static __forceinline__ int first(int part) { return 64 * part; }
  __device__ static __forceinline__ int second(int part) {
    return 64 * part + 32;
  }
  static constexpr bool kSums = true;
  static constexpr int kTable = 0;
  __device__ static __forceinline__ void prepare(float *) {}
  __device__ static __forceinline__ float
  dot(const Raw &r, int part, const Part &x, const Sums &s, const float *) {
    float scale[2], bias[2];
    scaleMinOf(r.head, 2 * part, scale[0], bias[0]);
    scaleMinOf(r.head, 2 * part + 1, scale[1], bias[1]);
    // A byte's fifth bits: the first run's value's, then the second's.
    uint32_t low[8], high[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = r.q[i / 4][i % 4];
      const uint32_t fifth = r.high[i / 4][i % 4] >> (2 * part);
      low[i] = (word & 0x0f0f0f0fu) | ((fifth << 4) & 0x10101010u);
      high[i] = ((word >> 4) & 0x0f0f0f0fu) | ((fifth << 3) & 0x10101010u);
    }
    const float first = dotBytes(low, x.x) + dotBytes(low + 4, x.x + 4);
    const float second = dotBytes(high, x.x + 8) + dotBytes(high + 4, x.x + 12);
    return (scale[0] * first + bias[0] * (s.x[0] + s.x[1])) +
           (scale[1] * second + bias[1] * (s.x[2] + s.x[3]));
  }
};

// Q6_K: two halves of 128 values, each 64 bytes of low bits and 32 of pairs
// of high bits, then sixteen int8 scales and d. Values 0.. and 64.. of a
// half share its first 32 bytes of low bits, 32.. and 96.. the second.
struct Q6KValues {
  static constexpr int kSuperBytes = 210;
  struct Raw {
    Word4 low[2], high[2], scales;
    uint16_t d;
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *super, int part) {
    const int half = part >> 1, side = part & 1;
    Raw r;
    r.low[0] = loadWord4(super + 64 * half + 32 * side);
    r.low[1] = loadWord4(super + 64 * half + 32 * side + 16);
    r.high[0] = loadWord4(super + 128 + 32 * half);
    r.high[1] = loadWord4(super + 128 + 32 * half + 16);
    r.scales = loadWord4(super + 192);
    __builtin_memcpy(&r.d, super + 208, sizeof(r.d));
    return r;
  }
  __device__ static __forceinline__ int first(int part) {
    return 128 * (part >> 1) + 32 * (part & 1);
  }
  __device__ static __forceinline__ int second(int part) {
    return 128 * (part >> 1) + 64 + 32 * (part & 1);
  }
  static constexpr bool kSums = true;
  static constexpr int kTable = 0;
  __device__ static __forceinline__ void prepare(float *) {}
  __device__ static __forceinline__ float
  dot(const Raw &r, int part, const Part &x, const Sums &s, const float *) {
    const int half = part >> 1, side = part & 1;
    const float d = halfOf(r.d);
    // A scale per 16 values: two a run.
    float scale[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = 8 * half + 2 * side + (i & 1) + 4 * (i >> 1);
      scale[i] =
          d * static_cast<float>(static_cast<int8_t>(byteOf(r.scales, at)));
    }
    // A value is its six bits less 32: the bits as they are, and the 32 to
    // the floats' sum.
    uint32_t a[8], b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = r.low[i / 4][i % 4];
      const uint32_t high = r.high[i / 4][i % 4] >> (2 * side);
      a[i] = (word & 0x0f0f0f0fu) | ((high << 4) & 0x30303030u);
      b[i] = ((word >> 4) & 0x0f0f0f0fu) | (high & 0x30303030u);
    }
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      sum += scale[c] * (dotBytes(a + 4 * c, x.x + 4 * c) - 32.0f * s.x[c]);
      sum += scale[2 + c] *
             (dotBytes(b + 4 * c, x.x + 8 + 4 * c) - 32.0f * s.x[2 + c]);
    }
    return sum;
  }
};

// IQ4_XS: d, two high bits of each sub-block's scale, their low four, then
// 4 bits a value naming one of sixteen levels; a sub-block's first 16 values
// are its 16 bytes' low halves.
struct IQ4XSValues {
  static constexpr int kSuperBytes = 136;
  struct Raw {
    Word4 head, q[2];
  };
  __device__ static __forceinline__ Raw fetch(const uint8_t *super, int part) {
    Raw r;
    r.head = loadWord4(super);
    r.q[0] = loadWord4(super + 8 + 32 * part);
    r.q[1] = loadWord4(super + 24 + 32 * part);
    return r;
  }
  __device__ static __forceinline__ int first(int part) { return 64 * part; }
  __device__ static __forceinline__ int second(int part) {
    return 64 * part + 32;
  }
  // The levels, a byte each.
  __device__ static __forceinline__ float level(uint32_t index) {
    constexpr uint64_t kLow = 0xF6EADDCFBFAD9881ull;
    constexpr uint64_t kHigh = 0x7159453526190D01ull;
    const uint64_t levels = (index & 8u) ? kHigh : kLow;
    return static_cast<float>(
        static_cast<int8_t>(levels >> (8 * (index & 7u))));
  }
  // The levels are read from shared memory by their number.
  static constexpr bool kSums = false;
  static constexpr int kTable = 16;
  __device__ static __forceinline__ void prepare(float *table) {
    if (threadIdx.x < kTable)
      table[threadIdx.x] = level(threadIdx.x);
  }
  __device__ static __forceinline__ float
  dot(const Raw &r, int part, const Part &x, const Sums &, const float *table) {
    const float d = halfOf(r.head[0]);
    const uint32_t highs = r.head[0] >> 16;
    const uint32_t lows = (r.head[1] >> (8 * part)) & 0xffu;
    float scale[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t ls = ((lows >> (4 * i)) & 0xfu) |
                          (((highs >> (4 * part + 2 * i)) & 3u) << 4);
      scale[i] = d * static_cast<float>(static_cast<int>(ls) - 32);
    }
    // Byte 4 * i + j of the part is of sub-block i / 4: its low half the
    // level of value (4 * i + j) % 16 there, its high half of the one 16
    // after it. Each as four times its number, a float's place.
    uint32_t low[8], high[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t word = r.q[i / 4][i % 4];
      low[i] = (word << 2) & 0x3c3c3c3cu;
      high[i] = (word >> 2) & 0x3c3c3c3cu;
    }
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < 2; ++c)
      sum += scale[c] * (dotLevels(low + 4 * c, x.x + 8 * c, table) +
                         dotLevels(high + 4 * c, x.x + 8 * c + 4, table));
    return sum;
  }
};

} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEPQUANTS_H
