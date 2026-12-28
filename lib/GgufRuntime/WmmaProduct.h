/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Device code the matrix-multiply-accumulate products share: a block of 256
// threads multiplies up to 128 rows of binary16 activations by 128 rows of a
// packed weight, each lane dequantizing one weight row. For gfx11's wave32
// layouts: operand A's lane `col` is a row's sixteen K values, operand B's a
// weight row's, and element i of an accumulator at lane (col, half) is row
// 2 i + half of the tile, weight row col.

#ifndef HIPEP_GGUF_WMMA_PRODUCT_H
#define HIPEP_GGUF_WMMA_PRODUCT_H

#include "hip_arch_compat.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

// True where the kernels' bodies compile: the host pass and the device passes
// of the architectures whose layouts they assume.
#if !defined(__HIP_DEVICE_COMPILE__) || (HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12)
#define HIPEP_GGUF_WMMA_LAYOUT 1
#else
#define HIPEP_GGUF_WMMA_LAYOUT 0
#endif

namespace hipep::gguf::wmma {

constexpr int kThreads = 256;
// Rows a block multiplies: eight 16-row tiles, one accumulator each.
constexpr int kRows = 128;
// K values of the activation rows a stage holds in shared memory.
constexpr int kStage = 64;

using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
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

__device__ __forceinline__ _Float16 halfOf(uint32_t bits) {
  const uint16_t raw = static_cast<uint16_t>(bits);
  _Float16 h;
  __builtin_memcpy(&h, &raw, sizeof(h));
  return h;
}

__device__ __forceinline__ float halfValue(uint32_t bits) {
  return static_cast<float>(halfOf(bits));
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

// A decoder reads one weight row a lane at a time. `Head` is what the values
// of 256-value block `b` of the row share, `Raw` the packed bytes of stage
// `stage` of the row (64 values; stage & 3 within its block), and decode()
// the sixteen values 16 kk.. of stage p of a block, p and kk compile-time
// constants where it is called. head() and load() are also given the row's
// K.

// The block's rows against one weight row a lane: acc[f]'s element i becomes
// row 16 f + 2 i + half times the weight row at `wrow`. rowAt(r) is row r's K
// binary16 values, r < live. The rows come 64 K values a stage through shared
// memory, loaded a stage ahead and published to the panel the previous stage
// did not read, so a stage costs one barrier; the weights are loaded a stage
// ahead too. A wave whose lanes all have nothing to multiply passes
// `multiply` false: it still stages rows and meets the barriers.
template <typename Dec, typename RowAt>
__device__ __forceinline__ void
panelProduct(_Float16 (*panel)[kRows][kStage], const RowAt &rowAt, int live,
             const uint8_t *wrow, bool multiply, int K, Float8 *acc) {
#if HIPEP_GGUF_WMMA_LAYOUT
  const int tid = threadIdx.x, col = tid % 16;
  const int stages = K / kStage, blocks = K / 256;

  // This thread stages 16-byte chunk `chunk` of rows rb + 32 rd. Rows past
  // the last one of a live tile repeat it, so they stay finite.
  const int rb = tid / 8, chunk = tid % 8;
  const int staged = (live + 15) & ~15;
  const Word4 *arow[4];
#pragma unroll
  for (int rd = 0; rd < 4; ++rd) {
    const int row = rb + 32 * rd;
    arow[rd] = nullptr;
    if (row < staged)
      arow[rd] = rowAt(row < live ? row : live - 1) + chunk;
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

#pragma unroll
  for (int f = 0; f < 8; ++f)
    acc[f] = Float8{};
  fetch(0);
  typename Dec::Raw wNext = Dec::load(wrow, 0, K);
  typename Dec::Head hNext = Dec::head(wrow, 0, K);
  for (int b = 0; b < blocks; ++b) {
    const typename Dec::Head hd = hNext;
    if (b + 1 < blocks)
      hNext = Dec::head(wrow, b + 1, K);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int stage = 4 * b + p;
      publish(p % 2);
      const typename Dec::Raw wCur = wNext;
      if (stage + 1 < stages) {
        fetch(stage + 1);
        wNext = Dec::load(wrow, stage + 1, K);
      }
      HIPDNN_LDS_BARRIER();
      if (multiply) {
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
  }
#endif
}

// Whether the device is one the kernels' layouts hold on (gfx11).
inline bool device() {
  static const bool gfx11 = [] {
    int id = 0;
    hipDeviceProp_t props;
    if (hipGetDevice(&id) != hipSuccess ||
        hipGetDeviceProperties(&props, id) != hipSuccess)
      return false;
    return std::strncmp(props.gcnArchName, "gfx11", 5) == 0;
  }();
  return gfx11;
}

} // namespace hipep::gguf::wmma

#endif // HIPEP_GGUF_WMMA_PRODUCT_H
