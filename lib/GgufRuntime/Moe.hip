/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The K-quant layouts and decode formulas follow ggml-common.h and
// ggml-quants.c of llama.cpp (dequantize_row_q4_K, _q5_K, _q6_K, _iq4_xs).
// llama.cpp is Copyright (c) 2023-2026 The ggml authors and is distributed
// under the MIT License; see lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

#include "Moe.h"

#include "GgufFile.h"

#include "hip/kquant_iquant_grids.h"
#include "hip_arch_compat.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace hipep::gguf::moe {

namespace {

constexpr int kThreads = 256;
// Routes a record holds: eight 16-row tiles, one accumulator each.
constexpr int kRows = 128;
// K values of the activation rows a stage holds in shared memory.
constexpr int kStage = 64;
constexpr int kMaxExperts = 1024;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
// Sixteen bytes moved as one value.
using Word4 = uint32_t __attribute__((ext_vector_type(4)));

// Shared memory is 32 banks of four bytes, and lanes that read one bank in
// one instruction take turns. A stage's rows are 128 bytes, so stored plainly
// the sixteen rows a wave reads one K chunk of would share four banks.
// 16-byte chunk `chunk` of row `row` is kept at this chunk instead: eight
// consecutive rows spread a chunk over all the banks.
__device__ __forceinline__ int swizzled(int chunk, int row) {
  return chunk ^ (row & 7);
}

__device__ __forceinline__ uint32_t loadWord(const uint8_t *address) {
  uint32_t value;
  __builtin_memcpy(&value, address, sizeof(value));
  return value;
}

__device__ __forceinline__ float halfValue(uint32_t bits) {
  const uint16_t raw = static_cast<uint16_t>(bits);
  _Float16 h;
  __builtin_memcpy(&h, &raw, sizeof(h));
  return static_cast<float>(h);
}

__device__ __forceinline__ _Float16 saturate(float v) {
  return static_cast<_Float16>(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// Sixteen codes, a byte each in four words, less `zero`, as binary16. A code
// byte under the byte 0x64 is the binary16 value 1024 + code exactly, so two
// byte permutations a word widen the codes without an integer conversion.
__device__ __forceinline__ Half16 codeValues(const uint32_t codes[4],
                                             float zero) {
  uint32_t words[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    words[2 * i] = __builtin_amdgcn_perm(0x64646464u, codes[i], 0x04010400u);
    words[2 * i + 1] =
        __builtin_amdgcn_perm(0x64646464u, codes[i], 0x04030402u);
  }
  Half16 v;
  __builtin_memcpy(&v, words, sizeof(v));
  return v - static_cast<_Float16>(1024.0f + zero);
}

__device__ __forceinline__ uint32_t byteOf(const uint32_t *words, int j) {
  return (words[j / 4] >> (8 * (j % 4))) & 0xffu;
}

// GGML's get_scale_min_k4 over the twelve scale bytes as three words: group
// g's six-bit scale and minimum.
__device__ __forceinline__ void scaleMinK4(const uint32_t *scales, int g,
                                           int &scale, int &minimum) {
  if (g < 4) {
    scale = byteOf(scales, g) & 63;
    minimum = byteOf(scales, g + 4) & 63;
  } else {
    scale =
        (byteOf(scales, g + 4) & 0x0f) | ((byteOf(scales, g - 4) >> 6) << 4);
    minimum = (byteOf(scales, g + 4) >> 4) | ((byteOf(scales, g) >> 6) << 4);
  }
}

// A decoder reads one weight row a lane at a time. `Head` is what a 256-value
// block's values share, `Raw` the packed bytes of stage `stage` of the row
// (64 values; stage & 3 within its block), and decode() the sixteen values
// 16 kk.. of stage p of a block, p and kk compile-time constants where it is
// called.

// Q4_K: d, dmin, scales[12], then 32 bytes a stage: values 0-31 in the low
// nibbles, 32-63 in the high ones.
struct Q4K {
  static constexpr int kBlockBytes = 144;
  struct Head {
    uint32_t w[4];
  };
  struct Raw {
    uint32_t q[8];
  };
  static __device__ __forceinline__ Head head(const uint8_t *block) {
    Head h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      h.w[i] = loadWord(block + 4 * i);
    return h;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage) {
    const uint8_t *q = row + (stage >> 2) * kBlockBytes + 16 + 32 * (stage & 3);
    Raw r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.q[i] = loadWord(q + 4 * i);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &h, const Raw &r,
                                                  int p, int kk) {
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c[i] = (r.q[4 * (kk % 2) + i] >> (4 * (kk / 2))) & 0x0f0f0f0fu;
    int scale, minimum;
    scaleMinK4(h.w + 1, 2 * p + kk / 2, scale, minimum);
    const float d = halfValue(h.w[0]), dmin = halfValue(h.w[0] >> 16);
    return codeValues(c, 0.0f) * static_cast<_Float16>(d * scale) +
           static_cast<_Float16>(-dmin * minimum);
  }
};

// Q5_K: Q4_K with a fifth bit a value: bit g of byte l of qh[32] for value l
// of group g.
struct Q5K {
  static constexpr int kBlockBytes = 176;
  struct Head {
    uint32_t w[4];
    uint32_t qh[8];
  };
  struct Raw {
    uint32_t q[8];
  };
  static __device__ __forceinline__ Head head(const uint8_t *block) {
    Head h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      h.w[i] = loadWord(block + 4 * i);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      h.qh[i] = loadWord(block + 16 + 4 * i);
    return h;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage) {
    const uint8_t *q = row + (stage >> 2) * kBlockBytes + 48 + 32 * (stage & 3);
    Raw r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.q[i] = loadWord(q + 4 * i);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &h, const Raw &r,
                                                  int p, int kk) {
    const int g = 2 * p + kk / 2;
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int word = 4 * (kk % 2) + i;
      c[i] = ((r.q[word] >> (4 * (kk / 2))) & 0x0f0f0f0fu) |
             (((h.qh[word] >> g) & 0x01010101u) << 4);
    }
    int scale, minimum;
    scaleMinK4(h.w + 1, g, scale, minimum);
    const float d = halfValue(h.w[0]), dmin = halfValue(h.w[0] >> 16);
    return codeValues(c, 0.0f) * static_cast<_Float16>(d * scale) +
           static_cast<_Float16>(-dmin * minimum);
  }
};

// Q6_K: a half block (two stages) is ql[64] and qh[32]; its four 32-value
// groups j read ql[32 (j % 2) + l]'s nibble j / 2 and bits 2j, 2j + 1 of
// qh[l], less 32, with a signed scale per 16 values.
struct Q6K {
  static constexpr int kBlockBytes = 210;
  struct Head {
    uint32_t scales[4];
    uint32_t d;
  };
  struct Raw {
    uint32_t ql[16];
    uint32_t qh[8];
  };
  static __device__ __forceinline__ Head head(const uint8_t *block) {
    Head h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      h.scales[i] = loadWord(block + 192 + 4 * i);
    uint16_t d;
    __builtin_memcpy(&d, block + 208, sizeof(d));
    h.d = d;
    return h;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage) {
    const uint8_t *block = row + (stage >> 2) * kBlockBytes;
    const int half = (stage & 3) >> 1;
    Raw r;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      r.ql[i] = loadWord(block + 64 * half + 4 * i);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.qh[i] = loadWord(block + 128 + 32 * half + 4 * i);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &h, const Raw &r,
                                                  int p, int kk) {
    const int nibble = p % 2, j = 2 * nibble + kk / 2;
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int word = 4 * (kk % 2) + i;
      c[i] = ((r.ql[8 * (kk / 2) + word] >> (4 * nibble)) & 0x0f0f0f0fu) |
             (((r.qh[word] >> (2 * j)) & 0x03030303u) << 4);
    }
    const int scale = static_cast<int8_t>(byteOf(h.scales, 4 * p + kk));
    return codeValues(c, 32.0f) * static_cast<_Float16>(halfValue(h.d) * scale);
  }
};

constexpr int8_t kIq4Levels[16] = {HIP_KQUANT_IQ4_NL_VALUES};
// Levels 4i..4i+3 plus 128, a byte each.
constexpr uint32_t iq4LevelWord(int i) {
  uint32_t word = 0;
  for (int b = 0; b < 4; ++b)
    word |= static_cast<uint32_t>(kIq4Levels[4 * i + b] + 128) << (8 * b);
  return word;
}

// Four four-bit codes, a byte each, to their levels plus 128: a byte
// permutation over each half of the table, and a third choosing between them
// by each code's top bit.
__device__ __forceinline__ uint32_t iq4Levels(uint32_t codes) {
  const uint32_t low = __builtin_amdgcn_perm(iq4LevelWord(1), iq4LevelWord(0),
                                             codes & 0x07070707u);
  const uint32_t high = __builtin_amdgcn_perm(iq4LevelWord(3), iq4LevelWord(2),
                                              codes & 0x07070707u);
  return __builtin_amdgcn_perm(high, low,
                               0x03020100u | ((codes & 0x08080808u) >> 1));
}

// IQ4_XS: d, scales_h, scales_l[4], then 16 bytes a 32-value group: values
// 0-15 in the low nibbles, 16-31 in the high ones, as indices of sixteen
// levels, with a six-bit scale a group, less 32.
struct Iq4Xs {
  static constexpr int kBlockBytes = 136;
  struct Head {
    uint32_t w[2];
  };
  struct Raw {
    uint32_t q[8];
  };
  static __device__ __forceinline__ Head head(const uint8_t *block) {
    Head h;
    h.w[0] = loadWord(block);
    h.w[1] = loadWord(block + 4);
    return h;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage) {
    const uint8_t *q = row + (stage >> 2) * kBlockBytes + 8 + 32 * (stage & 3);
    Raw r;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      r.q[i] = loadWord(q + 4 * i);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &h, const Raw &r,
                                                  int p, int kk) {
    const int g = 2 * p + kk / 2;
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c[i] = iq4Levels((r.q[4 * (kk / 2) + i] >> (4 * (kk % 2))) & 0x0f0f0f0fu);
    const int scale = static_cast<int>(((h.w[1] >> (4 * g)) & 0x0fu) |
                                       (((h.w[0] >> (16 + 2 * g)) & 3u) << 4)) -
                      32;
    return codeValues(c, 128.0f) *
           static_cast<_Float16>(halfValue(h.w[0]) * scale);
  }
};

// Block (tile, record): the record's routes against 128 columns of its
// expert, a wave sixteen of them. GateUp: a wave's lanes are eight gate
// channels and the same eight of up, and the block writes their SwiGLU;
// otherwise sixteen channels of one matrix. Activation rows come 64 K values
// a stage through shared memory, loaded a stage ahead and published to the
// panel the previous stage did not read, so a stage costs one barrier; each
// lane dequantizes its channel's packed weights, also loaded a stage ahead.
template <typename Dec, bool GateUp>
__device__ __forceinline__ void
expertProduct(_Float16 (*panel)[kRows][kStage], const _Float16 *act,
              const uint8_t *w0, const uint8_t *w1, const int32_t *rows,
              const int32_t *records, _Float16 *out, int64_t rowStride, int K,
              int N, int kUsed) {
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
  const int rec = blockIdx.y;
  if (rec >= records[0])
    return;
  const int32_t *record = records + 4 * (1 + rec);
  const int expert = record[0], live = record[1];
  const int32_t *route = rows + expert * rowStride + record[2];
  const int tid = threadIdx.x, wave = tid / 32, col = tid % 16;
  const int half = (tid / 16) % 2;
  const int stages = K / kStage, blocks = K / 256;

  constexpr int kWaveCols = GateUp ? 8 : 16;
  const int tile = blockIdx.x * 8 * kWaveCols;
  const int n = tile + wave * kWaveCols + col % kWaveCols;
  const uint8_t *wrow =
      ((GateUp && col >= 8) ? w1 : w0) +
      (static_cast<int64_t>(expert) * N + n) * (blocks * Dec::kBlockBytes);

  // This thread stages 16-byte chunk `chunk` of rows rb + 32 rd. Rows past
  // the last route of a live tile repeat it, so they stay finite.
  const int rb = tid / 8, chunk = tid % 8;
  const int staged = (live + 15) & ~15;
  const Word4 *arow[4];
#pragma unroll
  for (int rd = 0; rd < 4; ++rd) {
    const int row = rb + 32 * rd;
    arow[rd] = nullptr;
    if (row < staged) {
      const int index = route[row < live ? row : live - 1];
      arow[rd] =
          reinterpret_cast<const Word4 *>(
              act + static_cast<int64_t>(GateUp ? index / kUsed : index) * K) +
          chunk;
    }
  }
  Word4 aNext[4];
  auto fetch = [&](int stage) {
#pragma unroll
    for (int rd = 0; rd < 4; ++rd)
      if (rb + 32 * rd < staged)
        aNext[rd] = arow[rd][stage * (kStage / 8)];
  };
  auto publish = [&](int buffer) {
#pragma unroll
    for (int rd = 0; rd < 4; ++rd)
      if (rb + 32 * rd < staged)
        *reinterpret_cast<Word4 *>(
            &panel[buffer][rb + 32 * rd][swizzled(chunk, rb) * 8]) = aNext[rd];
  };
  // Row 16 f + col's sixteen values of K tile kk.
  auto fragment = [&](int buffer, int f, int kk) {
    Word4 parts[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      parts[i] = *reinterpret_cast<const Word4 *>(
          &panel[buffer][f * 16 + col][swizzled(2 * kk + i, col) * 8]);
    Half16 a;
    __builtin_memcpy(&a, parts, sizeof(a));
    return a;
  };

  Float8 acc[8] = {};
  fetch(0);
  typename Dec::Raw wNext = Dec::load(wrow, 0);
  typename Dec::Head hNext = Dec::head(wrow);
  for (int b = 0; b < blocks; ++b) {
    const typename Dec::Head hd = hNext;
    if (b + 1 < blocks)
      hNext = Dec::head(wrow + (b + 1) * Dec::kBlockBytes);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int stage = 4 * b + p;
      publish(p % 2);
      const typename Dec::Raw wCur = wNext;
      if (stage + 1 < stages) {
        fetch(stage + 1);
        wNext = Dec::load(wrow, stage + 1);
      }
      HIPDNN_LDS_BARRIER();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const Half16 wv = Dec::decode(hd, wCur, p, kk);
#pragma unroll
        for (int f = 0; f < 8; ++f) {
          if (f * 16 < live)
            acc[f] = HIPDNN_WMMA_F32_16X16X16_F16(fragment(p % 2, f, kk), wv,
                                                  acc[f]);
        }
      }
    }
  }

  // Accumulator element i of tile f is row 16 f + 2 i + half, column col.
  // The results go through shared memory so the stores are 16-byte chunks of
  // a route's row.
  if constexpr (GateUp) {
    // Free once every wave passed the last stage's barrier: that stage reads
    // the other panel.
    _Float16 (*staging)[kStage] = panel[0];
#pragma unroll
    for (int f = 0; f < 8; ++f) {
      if (f * 16 < live) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float g = acc[f][i];
          const float u = __shfl_xor(g, 8);
          if (col < 8)
            staging[f * 16 + 2 * i + half][wave * 8 + col] =
                saturate(g / (1.0f + __expf(-g)) * u);
        }
      }
    }
    HIPDNN_LDS_BARRIER();
#pragma unroll
    for (int rd = 0; rd < 4; ++rd) {
      const int row = rb + 32 * rd;
      if (row < live) {
        const int64_t index = route[row];
        *reinterpret_cast<Word4 *>(out + index * N + tile + chunk * 8) =
            *reinterpret_cast<const Word4 *>(&staging[row][chunk * 8]);
      }
    }
  } else {
    HIPDNN_LDS_BARRIER(); // the last stage's readers
    _Float16 (*staging)[2 * kStage] =
        reinterpret_cast<_Float16 (*)[2 * kStage]>(panel);
#pragma unroll
    for (int f = 0; f < 8; ++f) {
      if (f * 16 < live) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          staging[f * 16 + 2 * i + half][wave * 16 + col] = saturate(acc[f][i]);
      }
    }
    HIPDNN_LDS_BARRIER();
    const int rb16 = tid / 16, chunk16 = tid % 16;
#pragma unroll
    for (int rd = 0; rd < 8; ++rd) {
      const int row = rb16 + 16 * rd;
      if (row < live) {
        const int64_t index = route[row];
        *reinterpret_cast<Word4 *>(out + index * N + tile + chunk16 * 8) =
            *reinterpret_cast<const Word4 *>(&staging[row][chunk16 * 8]);
      }
    }
  }
#else
  __builtin_trap(); // launched only where supported() holds
#endif
}

template <typename Dec>
__global__ void __launch_bounds__(kThreads)
    gateUpKernel(const _Float16 *x, const uint8_t *gate, const uint8_t *up,
                 const int32_t *rows, const int32_t *records, _Float16 *hidden,
                 int64_t rowStride, int E, int F, int kUsed) {
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  expertProduct<Dec, true>(panel, x, gate, up, rows, records, hidden, rowStride,
                           E, F, kUsed);
}

template <typename Dec>
__global__ void __launch_bounds__(kThreads)
    downKernel(const _Float16 *hidden, const uint8_t *w, const int32_t *rows,
               const int32_t *records, _Float16 *projected, int64_t rowStride,
               int F, int E) {
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  expertProduct<Dec, false>(panel, hidden, w, w, rows, records, projected,
                            rowStride, F, E, 1);
}

// Block e: the routes of expert e, ascending. A thread scans its share of the
// ids twice: to count its routes, then to write them behind the lower
// threads'.
__global__ void __launch_bounds__(kThreads)
    bucketKernel(const int32_t *ids, int32_t *rows, int32_t *counts, int64_t n,
                 int64_t rowStride) {
  __shared__ int32_t found[kThreads];
  const int e = blockIdx.x, tid = threadIdx.x;
  const int64_t share = (n + kThreads - 1) / kThreads;
  const int64_t lo = min(tid * share, n), hi = min(lo + share, n);
  int mine = 0;
  for (int64_t i = lo; i < hi; ++i)
    mine += ids[i] == e;
  found[tid] = mine;
  __syncthreads();
  int before = 0;
  for (int j = 0; j < tid; ++j)
    before += found[j];
  if (tid == kThreads - 1)
    counts[e] = before + mine;
  int32_t *dst = rows + e * rowStride + before;
  for (int64_t i = lo; i < hi; ++i)
    if (ids[i] == e)
      *dst++ = static_cast<int32_t>(i);
}

// One block, a thread an expert: the expert's routes cut into records
// {expert, routes, first route} of at most kRows, in expert order behind the
// record count.
__global__ void recordsKernel(const int32_t *counts, int32_t *records,
                              int nExpert) {
  __shared__ int32_t needed[kMaxExperts];
  const int e = threadIdx.x;
  const int count = e < nExpert ? counts[e] : 0;
  const int mine = (count + kRows - 1) / kRows;
  needed[e] = mine;
  __syncthreads();
  int before = 0;
  for (int j = 0; j < e; ++j)
    before += needed[j];
  if (e == static_cast<int>(blockDim.x) - 1)
    records[0] = before + mine;
  for (int r = 0; r < mine; ++r) {
    int32_t *record = records + 4 * (1 + before + r);
    record[0] = e;
    record[1] = min(kRows, count - r * kRows);
    record[2] = r * kRows;
    record[3] = 0;
  }
}

__global__ void toHalfKernel(const float *x, _Float16 *y, int64_t n) {
  const int64_t i =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= n)
    return;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    y[i + j] = saturate(x[i + j]);
}

__device__ inline float warpSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_xor(v, offset);
  return v;
}

// Block t: a thread eight columns at a time.
__global__ void __launch_bounds__(kThreads)
    combineKernel(const float *x, const float *wGate, const _Float16 *projected,
                  const float *weights, const float *shared, float *out,
                  int64_t E, int kUsed) {
  __shared__ float sums[kThreads / 32];
  const int64_t t = blockIdx.x;
  const int tid = threadIdx.x;
  float dot = 0.0f;
  for (int64_t e = tid; e < E; e += kThreads)
    dot += x[t * E + e] * wGate[e];
  dot = warpSum(dot);
  if (tid % 32 == 0)
    sums[tid / 32] = dot;
  __syncthreads();
  dot = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w)
    dot += sums[w];
  const float g = 1.0f / (1.0f + __expf(-dot));

  const _Float16 *rows = projected + t * kUsed * E;
  for (int64_t c = tid * 8; c < E; c += kThreads * 8) {
    float acc[8] = {};
    for (int s = 0; s < kUsed; ++s) {
      const float w = weights[t * kUsed + s];
      const _Float16 *v = rows + s * E + c;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[j] += w * static_cast<float>(v[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      out[t * E + c + j] = acc[j] + shared[t * E + c + j] * g;
  }
}

// gfx11's wave32 WMMA layouts, which expertProduct assumes.
bool wmmaDevice() {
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

bool decodes(uint32_t type) {
  return type == kQ4_K || type == kQ5_K || type == kQ6_K || type == kIQ4_XS;
}

template <typename Dec>
void launchGateUp(hipStream_t s, dim3 grid, const void *x, const void *gate,
                  const void *up, const int32_t *rows, const int32_t *records,
                  void *hidden, int64_t rowStride, int64_t E, int64_t F,
                  int64_t kUsed) {
  hipLaunchKernelGGL(
      gateUpKernel<Dec>, grid, dim3(kThreads), 0, s,
      static_cast<const _Float16 *>(x), static_cast<const uint8_t *>(gate),
      static_cast<const uint8_t *>(up), rows, records,
      static_cast<_Float16 *>(hidden), rowStride, static_cast<int>(E),
      static_cast<int>(F), static_cast<int>(kUsed));
}

template <typename Dec>
void launchDown(hipStream_t s, dim3 grid, const void *hidden, const void *w,
                const int32_t *rows, const int32_t *records, void *projected,
                int64_t rowStride, int64_t F, int64_t E) {
  hipLaunchKernelGGL(downKernel<Dec>, grid, dim3(kThreads), 0, s,
                     static_cast<const _Float16 *>(hidden),
                     static_cast<const uint8_t *>(w), rows, records,
                     static_cast<_Float16 *>(projected), rowStride,
                     static_cast<int>(F), static_cast<int>(E));
}

} // namespace

bool supported(uint32_t gateType, uint32_t upType, uint32_t downType, int64_t E,
               int64_t F, int64_t nExpert) {
  return wmmaDevice() && gateType == upType && decodes(gateType) &&
         decodes(downType) && E > 0 && F > 0 && E % 256 == 0 && F % 256 == 0 &&
         nExpert <= kMaxExperts;
}

int64_t maxRecords(int64_t T, int64_t kUsed, int64_t nExpert) {
  return nExpert + T * kUsed / kRows;
}

int64_t recordValues(int64_t T, int64_t kUsed, int64_t nExpert) {
  return 4 * (1 + maxRecords(T, kUsed, nExpert));
}

hipError_t toHalf(hipStream_t s, const float *x, void *y, int64_t n) {
  if (n % 8 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      toHalfKernel,
      dim3(static_cast<unsigned>((n / 8 + kThreads - 1) / kThreads)),
      dim3(kThreads), 0, s, x, static_cast<_Float16 *>(y), n);
  return hipGetLastError();
}

hipError_t group(hipStream_t s, const int32_t *ids, int32_t *rows,
                 int32_t *counts, int32_t *records, int64_t T, int64_t kUsed,
                 int64_t nExpert, int64_t rowStride) {
  if (nExpert > kMaxExperts || T > rowStride)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(bucketKernel, dim3(static_cast<unsigned>(nExpert)),
                     dim3(kThreads), 0, s, ids, rows, counts, T * kUsed,
                     rowStride);
  hipLaunchKernelGGL(recordsKernel, dim3(1),
                     dim3(nExpert <= kThreads ? kThreads : kMaxExperts), 0, s,
                     counts, records, static_cast<int>(nExpert));
  return hipGetLastError();
}

hipError_t gateUp(hipStream_t s, const void *x, const void *gate,
                  const void *up, uint32_t type, const int32_t *rows,
                  const int32_t *records, void *hidden, int64_t T,
                  int64_t kUsed, int64_t nExpert, int64_t F, int64_t E,
                  int64_t rowStride) {
  if (!decodes(type) || E % 256 != 0 || F % 64 != 0)
    return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(F / 64),
                  static_cast<unsigned>(maxRecords(T, kUsed, nExpert)));
  (void)hipGetLastError();
  switch (type) {
  case kQ4_K:
    launchGateUp<Q4K>(s, grid, x, gate, up, rows, records, hidden, rowStride, E,
                      F, kUsed);
    break;
  case kQ5_K:
    launchGateUp<Q5K>(s, grid, x, gate, up, rows, records, hidden, rowStride, E,
                      F, kUsed);
    break;
  case kQ6_K:
    launchGateUp<Q6K>(s, grid, x, gate, up, rows, records, hidden, rowStride, E,
                      F, kUsed);
    break;
  default:
    launchGateUp<Iq4Xs>(s, grid, x, gate, up, rows, records, hidden, rowStride,
                        E, F, kUsed);
    break;
  }
  return hipGetLastError();
}

hipError_t down(hipStream_t s, const void *hidden, const void *w, uint32_t type,
                const int32_t *rows, const int32_t *records, void *projected,
                int64_t T, int64_t kUsed, int64_t nExpert, int64_t E, int64_t F,
                int64_t rowStride) {
  if (!decodes(type) || F % 256 != 0 || E % 128 != 0)
    return hipErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(E / 128),
                  static_cast<unsigned>(maxRecords(T, kUsed, nExpert)));
  (void)hipGetLastError();
  switch (type) {
  case kQ4_K:
    launchDown<Q4K>(s, grid, hidden, w, rows, records, projected, rowStride, F,
                    E);
    break;
  case kQ5_K:
    launchDown<Q5K>(s, grid, hidden, w, rows, records, projected, rowStride, F,
                    E);
    break;
  case kQ6_K:
    launchDown<Q6K>(s, grid, hidden, w, rows, records, projected, rowStride, F,
                    E);
    break;
  default:
    launchDown<Iq4Xs>(s, grid, hidden, w, rows, records, projected, rowStride,
                      F, E);
    break;
  }
  return hipGetLastError();
}

hipError_t combine(hipStream_t s, const float *x, const float *wGate,
                   const void *projected, const float *weights,
                   const float *shared, float *out, int64_t T, int64_t kUsed,
                   int64_t E) {
  if (E % 8 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(combineKernel, dim3(static_cast<unsigned>(T)),
                     dim3(kThreads), 0, s, x, wGate,
                     static_cast<const _Float16 *>(projected), weights, shared,
                     out, E, static_cast<int>(kUsed));
  return hipGetLastError();
}

} // namespace hipep::gguf::moe
