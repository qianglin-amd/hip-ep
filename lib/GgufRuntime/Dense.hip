/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The Q8_0 layout follows ggml-common.h of llama.cpp (block_q8_0). llama.cpp
// is Copyright (c) 2023-2026 The ggml authors and is distributed under the
// MIT License; see lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

#include "Dense.h"

#include "GgufFile.h"
#include "WmmaProduct.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace hipep::gguf::dense {

namespace {

using namespace wmma;

// Q8_0: 34-byte blocks of a binary16 scale and 32 signed bytes, two a stage.
struct Q80 {
  static constexpr int kBlockBytes = 8 * 34;
  struct Head {};
  struct Raw {
    uint32_t q[16];
    uint32_t d; // the first block's scale, then the second's
  };
  static __device__ __forceinline__ Head head(const uint8_t *, int, int) {
    return {};
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage,
                                             int) {
    const uint8_t *block = row + stage * 68;
    Raw r;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      r.q[i] = loadWord(block + 2 + 4 * i);
      r.q[8 + i] = loadWord(block + 36 + 4 * i);
    }
    r.d = (loadWord(block) & 0xffffu) | (loadWord(block + 32) & 0xffff0000u);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &, const Raw &r,
                                                  int, int kk) {
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c[i] = r.q[4 * kk + i] ^ 0x80808080u; // the byte plus 128
    return codeValues(c, 128.0f) * halfOf(r.d >> (16 * (kk / 2)));
  }
};

// Q8_0 whose row is its K values and then its K / 32 scales (kQ8_0Rows): a
// stage's 64 values are 64 bytes at a 64-byte place of the row. The scales
// are loaded a block at a time, as a K-quant's head is: loaded with each
// stage they are a second place of the row that every stage returns to,
// which a product whose weight streams from memory pays a fifth more for.
struct Q80Rows {
  static constexpr int kBlockBytes = Q80::kBlockBytes;
  struct Head {
    uint32_t d[4]; // a stage's two scales a word
  };
  struct Raw {
    uint32_t q[16];
  };
  static __device__ __forceinline__ Head head(const uint8_t *row, int b,
                                              int K) {
    Head h;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      h.d[i] = loadWord(row + K + 16 * b + 4 * i);
    return h;
  }
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage,
                                             int) {
    Raw r;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      r.q[i] = loadWord(row + stage * 64 + 4 * i);
    return r;
  }
  static __device__ __forceinline__ Half16 decode(const Head &h, const Raw &r,
                                                  int p, int kk) {
    uint32_t c[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      c[i] = r.q[4 * kk + i] ^ 0x80808080u; // the byte plus 128
    return codeValues(c, 128.0f) * halfOf(h.d[p] >> (16 * (kk / 2)));
  }
};

// Unquantized weights become binary16 as they are loaded: a stage's 64 values.
struct Unpacked {
  struct Head {};
  struct Raw {
    Half16 v[4];
  };
  static __device__ __forceinline__ Head head(const uint8_t *, int, int) {
    return {};
  }
  static __device__ __forceinline__ Half16 decode(const Head &, const Raw &r,
                                                  int, int kk) {
    return r.v[kk];
  }
};

struct F32 : Unpacked {
  static constexpr int kBlockBytes = 256 * 4;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage,
                                             int) {
    Raw r;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      float f[16];
      __builtin_memcpy(f, row + (stage * 4 + kk) * 64, sizeof(f));
#pragma unroll
      for (int i = 0; i < 16; ++i)
        r.v[kk][i] = saturate(f[i]);
    }
    return r;
  }
};

// BF16: the high half of a binary32 value.
struct Bf16 : Unpacked {
  static constexpr int kBlockBytes = 256 * 2;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage,
                                             int) {
    Raw r;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint16_t b[16];
      __builtin_memcpy(b, row + (stage * 4 + kk) * 32, sizeof(b));
#pragma unroll
      for (int i = 0; i < 16; ++i)
        r.v[kk][i] =
            saturate(__uint_as_float(static_cast<uint32_t>(b[i]) << 16));
    }
    return r;
  }
};

// Binary16 as it lies: a halfCopy() of a weight of the two types above.
struct Half : Unpacked {
  static constexpr int kBlockBytes = 256 * 2;
  static __device__ __forceinline__ Raw load(const uint8_t *row, int stage,
                                             int) {
    Raw r;
    __builtin_memcpy(&r, row + stage * 128, sizeof(r));
    return r;
  }
};

// A block's rows and this lane's place: the block takes rows 128 rowTile.. of
// the activations and tile `weightTile` of the weight's rows - the grid's y
// and x, or, `rowsFast`, its x and y.
struct Place {
  int row0, live, tile, wave, col, half;
  __device__ Place(int T, int rowTile, int weightTile) {
    const int tid = threadIdx.x;
    row0 = rowTile * kRows;
    tile = weightTile;
    live = min(kRows, T - row0);
    wave = tid / 32;
    col = tid % 16;
    half = (tid / 16) % 2;
  }
  __device__ explicit Place(int T, bool rowsFast = false)
      : Place(T, rowsFast ? blockIdx.x : blockIdx.y,
              rowsFast ? blockIdx.y : blockIdx.x) {}
};

struct Rows {
  const _Float16 *act;
  int64_t stride;
  int row0;
  __device__ const Word4 *operator()(int row) const {
    return reinterpret_cast<const Word4 *>(act + (row0 + row) * stride);
  }
};

template <typename Dec>
__device__ __forceinline__ const uint8_t *weightRow(const uint8_t *w, int n,
                                                    int K) {
  return w + static_cast<int64_t>(n) * ((K / 256) * Dec::kBlockBytes);
}

__device__ __forceinline__ float sigmoid(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

#if HIPEP_GGUF_WMMA_LAYOUT
// A block's product: its 128 rows against weight rows 128 at.tile.., a wave
// sixteen of them.
template <typename Dec>
__device__ __forceinline__ void
productBlock(_Float16 (*panel)[kRows][kStage], const Place &at,
             const _Float16 *act, const uint8_t *w, float *out,
             _Float16 *out16, int K, int N) {
  const int first = at.tile * kRows + at.wave * 16;
  const int n = first + at.col;
  Float8 acc[8];
  panelProduct<Dec>(panel, Rows{act, K, at.row0}, at.live,
                    weightRow<Dec>(w, n < N ? n : 0, K), first < N, K, acc);
  if (n >= N)
    return;
#pragma unroll
  for (int f = 0; f < 8; ++f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 16 * f + 2 * i + at.half;
      if (row >= at.live)
        continue;
      const int64_t to = static_cast<int64_t>(at.row0 + row) * N + n;
      if (out16)
        out16[to] = saturate(acc[f][i]);
      else
        out[to] = acc[f][i];
    }
  }
}

// A block's SwiGLU: its 128 rows against channels 64 at.tile.., a wave's
// lanes eight of gate and the same eight of up.
template <typename Dec>
__device__ __forceinline__ void
swigluBlock(_Float16 (*panel)[kRows][kStage], const Place &at,
            const _Float16 *act, const uint8_t *gate, const uint8_t *up,
            _Float16 *hidden, int K, int F) {
  const int first = at.tile * 64 + at.wave * 8;
  const int n = first + at.col % 8;
  Float8 acc[8];
  panelProduct<Dec>(panel, Rows{act, K, at.row0}, at.live,
                    weightRow<Dec>(at.col < 8 ? gate : up, n < F ? n : 0, K),
                    first < F, K, acc);
#pragma unroll
  for (int f = 0; f < 8; ++f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 16 * f + 2 * i + at.half;
      const float g = acc[f][i];
      const float u = __shfl_xor(g, 8);
      if (at.col < 8 && n < F && row < at.live)
        hidden[static_cast<int64_t>(at.row0 + row) * F + n] =
            saturate(g * sigmoid(g) * u);
    }
  }
}
#endif

template <typename Dec>
__global__ void __launch_bounds__(kThreads)
    productKernel(const _Float16 *act, const uint8_t *w, float *out,
                  _Float16 *out16, int T, int K, int N, bool rowsFast) {
#if HIPEP_GGUF_WMMA_LAYOUT
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  productBlock<Dec>(panel, Place(T, rowsFast), act, w, out, out16, K, N);
#else
  __builtin_trap(); // launched only where reads() holds
#endif
}

// Block (tile, rows): 128 rows against 64 channels; the block writes their
// SwiGLU.
template <typename Dec>
__global__ void __launch_bounds__(kThreads)
    swigluKernel(const _Float16 *act, const uint8_t *gate, const uint8_t *up,
                 _Float16 *hidden, int T, int K, int F) {
#if HIPEP_GGUF_WMMA_LAYOUT
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  swigluBlock<Dec>(panel, Place(T), act, gate, up, hidden, K, F);
#else
  __builtin_trap(); // launched only where reads() holds
#endif
}

// The weights of products(): the tiles of the first, then those of the
// next, each weight in the format its blocks decode. A SwiGLU's are `w`,
// its gate, and `up`.
struct Parts {
  const uint8_t *w[kMaxProducts];
  const uint8_t *up[kMaxProducts];
  void *out[kMaxProducts];
  int N[kMaxProducts];
  int end[kMaxProducts]; // the tiles through this weight
  uint8_t format[kMaxProducts];
  bool half[kMaxProducts];
};
enum : uint8_t { kHalfFormat, kQ80Format, kQ80RowsFormat };

// Block (tile, rows), or, `rowsFast`, (rows, tile): the block of
// productKernel, or of swigluKernel, for the weight that tile is of.
__global__ void __launch_bounds__(kThreads)
    productsKernel(const _Float16 *act, Parts p, int T, int K, bool rowsFast) {
#if HIPEP_GGUF_WMMA_LAYOUT
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  const int tile = rowsFast ? blockIdx.y : blockIdx.x;
  int i = 0;
  while (tile >= p.end[i])
    ++i;
  const Place at(T, rowsFast ? blockIdx.x : blockIdx.y,
                 tile - (i > 0 ? p.end[i - 1] : 0));
  const uint8_t *w = p.w[i], *up = p.up[i];
  const int N = p.N[i];
  float *out = p.half[i] ? nullptr : static_cast<float *>(p.out[i]);
  _Float16 *out16 = p.half[i] ? static_cast<_Float16 *>(p.out[i]) : nullptr;
  if (up && p.format[i] == kQ80RowsFormat)
    swigluBlock<Q80Rows>(panel, at, act, w, up, out16, K, N);
  else if (up)
    swigluBlock<Q80>(panel, at, act, w, up, out16, K, N);
  else if (p.format[i] == kQ80RowsFormat)
    productBlock<Q80Rows>(panel, at, act, w, out, out16, K, N);
  else if (p.format[i] == kQ80Format)
    productBlock<Q80>(panel, at, act, w, out, out16, K, N);
  else
    productBlock<Half>(panel, at, act, w, out, out16, K, N);
#else
  __builtin_trap(); // launched only where fuses() holds
#endif
}

// K values a block of the mixer's low-rank product takes. The product has
// few weight rows and many K values, so whole-K blocks would be few and long;
// it is cut along K, and the segments' partial sums meet in memory.
constexpr int kSegment = 1024;
// Columns past the low rank (the streams' injection weights).
constexpr int kMaxInject = 8;

#if HIPEP_GGUF_WMMA_LAYOUT
// Block x = tile + tiles * segment of a row tile's low-rank blocks: 128 rows
// against 128 of the low-rank weight rows over one K segment, into
// part [segments, T, lowRank].
__device__ __forceinline__ void
hcDownPart(_Float16 (*panel)[kRows][kStage], const Place &at, int x,
           const _Float16 *xn, const uint8_t *w, float *part, int T, int K,
           int lowRank) {
  const int perSegment = lowRank / kRows;
  const int tile = x % perSegment, segment = x / perSegment;
  const int n = tile * kRows + at.wave * 16 + at.col;
  Float8 acc[8];
  panelProduct<Q80>(panel, Rows{xn + segment * kSegment, K, at.row0}, at.live,
                    weightRow<Q80>(w, n, K) +
                        segment * (kSegment / 256) * Q80::kBlockBytes,
                    true, kSegment, acc);
  float *dst =
      part + (static_cast<int64_t>(segment) * T + at.row0) * lowRank + n;
#pragma unroll
  for (int f = 0; f < 8; ++f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 16 * f + 2 * i + at.half;
      if (row < at.live)
        dst[static_cast<int64_t>(row) * lowRank] = acc[f][i];
    }
  }
}
#endif

// A thread: eight values of lo, the segments' partial sums scaled and SiLU'd.
__device__ __forceinline__ void hcLowRankPart(const float *part, _Float16 *lo,
                                              int64_t count, int segments,
                                              float scale) {
  const int64_t i =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (i >= count)
    return;
  Float8 sum = {};
  for (int s = 0; s < segments; ++s) {
    Float8 v;
    __builtin_memcpy(&v, part + s * count + i, sizeof(v));
    sum += v;
  }
  sum *= scale;
  Half8 h;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    h[j] = saturate(sum[j] * sigmoid(sum[j]));
  __builtin_memcpy(lo + i, &h, sizeof(h));
}

// A block: the `rows` weight rows at w against token t's row, a thread one
// Q8_0 block (32 values) of each; 2 * sigmoid of the scaled products.
__device__ __forceinline__ void hcInjectPart(float (*sums)[32], int64_t t,
                                             const _Float16 *xn,
                                             const uint8_t *w, float *injw,
                                             int K, int rows, float scale) {
  const int tid = threadIdx.x;
  _Float16 x[32];
  __builtin_memcpy(x, xn + t * K + tid * 32, sizeof(x));
  const int64_t rowBytes = static_cast<int64_t>(K / 32) * 34;
  for (int r = 0; r < rows; ++r) {
    const uint8_t *block = w + r * rowBytes + tid * 34;
    int8_t q[32];
    __builtin_memcpy(q, block + 2, sizeof(q));
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      dot += static_cast<float>(x[i]) * static_cast<float>(q[i]);
    dot *= halfValue(loadWord(block));
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2)
      dot += __shfl_xor(dot, offset);
    if (tid % 32 == 0)
      sums[r][tid / 32] = dot;
  }
  __syncthreads();
  if (tid >= rows)
    return;
  float total = 0.0f;
  for (int wave = 0; wave < static_cast<int>(blockDim.x) / 32; ++wave)
    total += sums[tid][wave];
  injw[t * rows + tid] = 2.0f * sigmoid(total * scale);
}

// What follows a step's low-rank blocks, as one grid: blocks [0, lowBlocks)
// sum their partial sums into lo, and block lowBlocks + t makes token t's
// injection weights.
__global__ void hcLowInjectKernel(const float *part, _Float16 *lo,
                                  int64_t count, int segments, float scale,
                                  int lowBlocks, const _Float16 *xn,
                                  const uint8_t *w, float *injw, int K,
                                  int rows) {
  __shared__ float sums[kMaxInject][32];
  if (static_cast<int>(blockIdx.x) < lowBlocks)
    hcLowRankPart(part, lo, count, segments, scale);
  else
    hcInjectPart(sums, blockIdx.x - lowBlocks, xn, w, injw, K, rows, scale);
}

#if HIPEP_GGUF_WMMA_LAYOUT
// Block x of a row tile's gate blocks: 128 tokens against channels 32 x.. of
// each of the four streams' gates, stream wave / 2. The gates' sigmoids then
// go through shared memory, so a thread mixes eight channels of a token at a
// time and the streams are read and the mix written 16 bytes at a time.
__device__ __forceinline__ void
hcUpMixPart(_Float16 (*panel)[kRows][kStage], const Place &at, int x,
            const _Float16 *lo, const uint8_t *w, const _Float16 *xn,
            float *out, _Float16 *out16, int K, int E) {
  constexpr int kStreams = 4, kChannels = 32;
  const int e0 = x * kChannels;
  const int n = (at.wave / 2) * E + e0 + (at.wave % 2) * 16 + at.col;
  Float8 acc[8];
  panelProduct<Q80>(panel, Rows{lo, K, at.row0}, at.live,
                    weightRow<Q80>(w, n, K), true, K, acc);

  HIPDNN_LDS_BARRIER(); // the last stage's readers
  // [row][stream][channel], a row's 16-byte chunks swizzled as the panel's.
  _Float16 (*gates)[2 * kStage] =
      reinterpret_cast<_Float16 (*)[2 * kStage]>(panel);
  const int chunk = at.wave * 2 + at.col / 8;
#pragma unroll
  for (int f = 0; f < 8; ++f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = 16 * f + 2 * i + at.half;
      gates[row][swizzled(chunk, row) * 8 + at.col % 8] =
          static_cast<_Float16>(sigmoid(acc[f][i]));
    }
  }
  HIPDNN_LDS_BARRIER();
  const int tid = threadIdx.x, part = tid % 4;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = tid / 4 + 64 * j;
    if (row >= at.live)
      continue;
    const int64_t token = at.row0 + row;
    const int64_t e = e0 + part * 8;
    Float8 sum = {};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      Half8 g, x;
      __builtin_memcpy(&g, &gates[row][swizzled(s * 4 + part, row) * 8],
                       sizeof(g));
      __builtin_memcpy(&x, xn + (token * kStreams + s) * E + e, sizeof(x));
      sum += __builtin_convertvector(x, Float8) *
             __builtin_convertvector(g, Float8);
    }
    sum *= 1.0f / kStreams;
    Half8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      h[i] = saturate(sum[i]);
    if (out)
      __builtin_memcpy(out + token * E + e, &sum, sizeof(sum));
    __builtin_memcpy(out16 + token * E + e, &h, sizeof(h));
  }
}
#endif

// The rows of a mixer's post-mix, as a kernel takes them.
struct PostMix {
  const float *res;
  _Float16 *unit;
  float *scale;
  const void *block;
  const float *injw;
  const float *gamma;
  _Float16 *xn;
  int T;
  bool blockHalf;
  float eps;
};

// A block: row ts = t * hc + s, one stream's, a thread eight values of it,
// kept in registers between the add and the norm. The row is read from
// `res`, or, when that is null, from its unit row and scale, which the block
// then replaces: every thread has read the scale when the barrier passes.
__device__ __forceinline__ void postMixNormPart(float *sums, int64_t ts,
                                                const PostMix &p, int hc,
                                                int E) {
  const float *res = p.res;
  _Float16 *unit = p.unit, *xn = p.xn;
  float *scale = p.scale;
  const void *block = p.block;
  const bool blockHalf = p.blockHalf;
  const float *injw = p.injw, *gamma = p.gamma;
  const float eps = p.eps;
  const int64_t t = ts / hc, s = ts % hc;
  const int tid = threadIdx.x, e = tid * 8;
  Float8 v, b, g;
  if (res) {
    __builtin_memcpy(&v, res + ts * E + e, sizeof(v));
  } else {
    Half8 u;
    __builtin_memcpy(&u, unit + ts * E + e, sizeof(u));
    v = __builtin_convertvector(u, Float8) * scale[ts];
  }
  if (blockHalf) {
    Half8 h;
    __builtin_memcpy(&h, static_cast<const _Float16 *>(block) + t * E + e,
                     sizeof(h));
    b = __builtin_convertvector(h, Float8);
  } else {
    __builtin_memcpy(&b, static_cast<const float *>(block) + t * E + e,
                     sizeof(b));
  }
  __builtin_memcpy(&g, gamma + s * E + e, sizeof(g));
  v += b * injw[ts];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sum += v[i] * v[i];
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    sum += __shfl_xor(sum, offset);
  if (tid % 32 == 0)
    sums[tid / 32] = sum;
  __syncthreads();
  sum = 0.0f;
  for (int wave = 0; wave < static_cast<int>(blockDim.x) / 32; ++wave)
    sum += sums[wave];
  // A unit row's values are at most sqrt(E): binary16 holds them whatever
  // the stream's magnitude.
  const float rms = sqrtf(sum / static_cast<float>(E) + eps);
  v *= 1.0f / rms;
  const Half8 u = __builtin_convertvector(v, Half8);
  __builtin_memcpy(unit + ts * E + e, &u, sizeof(u));
  if (tid == 0)
    scale[ts] = rms;
  v *= g;
  Half8 h;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    h[i] = saturate(v[i]);
  __builtin_memcpy(xn + ts * E + e, &h, sizeof(h));
}

// Block ts of E / 8 threads.
__global__ void postMixNormKernel(PostMix p, int hc, int E) {
  __shared__ float sums[32];
  postMixNormPart(sums, blockIdx.x, p, hc, E);
}

// The rows of its low-rank blocks and of its gate blocks.
struct Down {
  const _Float16 *xn;
  const uint8_t *w;
  float *part;
  int T, K;
};
struct UpMix {
  const _Float16 *lo;
  const uint8_t *w;
  const _Float16 *xn;
  float *out;
  _Float16 *out16;
  int T;
};

// A mixer's blocks of three kinds as one grid, each kind over rows of its
// own. A stream's launches run one after another, and each kind alone
// leaves part of the device idle: the low-rank product of a few hundred rows
// is few blocks, and the post-mix waits for memory.
//
// Of the grid's rows, `productRows` hold a row tile's products, every
// `period`th row from the first: the low-rank blocks of down.T rows (those of
// x past them have nothing to do), then the gate blocks of up.T rows. The
// other rows of the grid are post-mix blocks of post.T rows, a block a
// stream's row; they lie between the product rows so that both kinds are in
// flight together.
__global__ void __launch_bounds__(kThreads)
    hcMixKernel(PostMix post, Down down, UpMix up, int lowRank, int hc, int E,
                int productRows, int period) {
#if HIPEP_GGUF_WMMA_LAYOUT
  __shared__ __align__(32) _Float16 panel[2][kRows][kStage];
  const int x = blockIdx.x, y = blockIdx.y;
  if (y % period != 0 || y / period >= productRows) {
    const int64_t ts =
        static_cast<int64_t>(y - min(y / period + 1, productRows)) *
            gridDim.x +
        x;
    if (ts < static_cast<int64_t>(post.T) * hc)
      postMixNormPart(reinterpret_cast<float *>(panel), ts, post, hc, E);
    return;
  }
  const int tile = y / period, downTiles = (down.T + kRows - 1) / kRows;
  if (tile < downTiles) {
    if (x < lowRank / kRows * (down.K / kSegment))
      hcDownPart(panel, Place(down.T, tile, 0), x, down.xn, down.w, down.part,
                 down.T, down.K, lowRank);
    return;
  }
  if (x < E / 32)
    hcUpMixPart(panel, Place(up.T, tile - downTiles, 0), x, up.lo, up.w, up.xn,
                up.out, up.out16, lowRank, E);
#else
  __builtin_trap(); // launched only where mixes() holds
#endif
}

// A thread: sixteen values of an F32 (`wide`) or BF16 weight as binary16,
// each as its decoder above makes it.
__global__ void halfCopyKernel(const uint8_t *w, bool wide, _Float16 *out,
                               int64_t count) {
  const int64_t i =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 16;
  if (i >= count)
    return;
  Half16 h;
  if (wide) {
    float f[16];
    __builtin_memcpy(f, w + i * 4, sizeof(f));
#pragma unroll
    for (int j = 0; j < 16; ++j)
      h[j] = saturate(f[j]);
  } else {
    uint16_t b[16];
    __builtin_memcpy(b, w + i * 2, sizeof(b));
#pragma unroll
    for (int j = 0; j < 16; ++j)
      h[j] = saturate(__uint_as_float(static_cast<uint32_t>(b[j]) << 16));
  }
  __builtin_memcpy(out + i, &h, sizeof(h));
}

// Block (t, s): a stream's row from its unit row and scale, a thread eight
// values of it.
__global__ void streamRowsKernel(const _Float16 *unit, const float *scale,
                                 float *res, int E) {
  const int64_t ts = blockIdx.x;
  const int e = threadIdx.x * 8;
  Half8 u;
  __builtin_memcpy(&u, unit + ts * E + e, sizeof(u));
  const Float8 v = __builtin_convertvector(u, Float8) * scale[ts];
  __builtin_memcpy(res + ts * E + e, &v, sizeof(v));
}

unsigned tiles(int64_t n, int64_t per) {
  return static_cast<unsigned>((n + per - 1) / per);
}

// Bytes a kernel reads again at cache speed; past them a pass streams from
// memory, several times slower (measured).
constexpr int64_t kNearBytes = int64_t{32} << 20;

template <typename Dec>
void launchProduct(hipStream_t s, const void *act, const void *w, void *out,
                   bool outHalf, int64_t T, int64_t N, int64_t K) {
  // Blocks run in the grid's x order, so each pass along x reads the whole
  // of one operand. The rows and their results take that pass while they
  // stay near, and the weight is then read once; otherwise the weight does.
  const bool rowsFast = T * (2 * K + (outHalf ? 2 : 4) * N) <= kNearBytes;
  const unsigned nt = tiles(N, kRows), rt = tiles(T, kRows);
  hipLaunchKernelGGL(productKernel<Dec>,
                     rowsFast ? dim3(rt, nt) : dim3(nt, rt), dim3(kThreads), 0,
                     s, static_cast<const _Float16 *>(act),
                     static_cast<const uint8_t *>(w),
                     outHalf ? nullptr : static_cast<float *>(out),
                     outHalf ? static_cast<_Float16 *>(out) : nullptr,
                     static_cast<int>(T), static_cast<int>(K),
                     static_cast<int>(N), rowsFast);
}

template <typename Dec>
void launchSwiglu(hipStream_t s, const void *act, const void *gate,
                  const void *up, void *hidden, int64_t T, int64_t F,
                  int64_t K) {
  hipLaunchKernelGGL(swigluKernel<Dec>, dim3(tiles(F, 64), tiles(T, kRows)),
                     dim3(kThreads), 0, s, static_cast<const _Float16 *>(act),
                     static_cast<const uint8_t *>(gate),
                     static_cast<const uint8_t *>(up),
                     static_cast<_Float16 *>(hidden), static_cast<int>(T),
                     static_cast<int>(K), static_cast<int>(F));
}

} // namespace

bool reads(uint32_t wType, int64_t K) {
  return wmma::device() &&
         (wType == kQ8_0 || wType == kQ8_0Rows || wType == kF32 ||
          wType == kBF16) &&
         K > 0 && K % 256 == 0;
}

bool mixes(int64_t hc, int64_t E, int64_t lowRank) {
  // postMixNormKernel: a block of E / 8 threads, whole waves.
  return wmma::device() && hc == 4 && E > 0 && E % 256 == 0 && E <= 8192 &&
         lowRank > 0 && lowRank % 256 == 0;
}

bool halves(uint32_t wType) { return wType == kF32 || wType == kBF16; }

hipError_t halfCopy(hipStream_t s, const void *w, uint32_t wType, void *out,
                    int64_t count) {
  if (!halves(wType) || count <= 0 || count % 16 != 0)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(halfCopyKernel, dim3(tiles(count, 16 * 256)), dim3(256), 0,
                     s, static_cast<const uint8_t *>(w), wType == kF32,
                     static_cast<_Float16 *>(out), count);
  return hipGetLastError();
}

hipError_t product(hipStream_t s, const void *act, const void *w,
                   uint32_t wType, void *out, bool outHalf, int64_t T,
                   int64_t N, int64_t K) {
  // A copy is of a type reads() holds for.
  if (!reads(wType == kF16 ? kBF16 : wType, K))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  if (wType == kF16)
    launchProduct<Half>(s, act, w, out, outHalf, T, N, K);
  else if (wType == kQ8_0)
    launchProduct<Q80>(s, act, w, out, outHalf, T, N, K);
  else if (wType == kQ8_0Rows)
    launchProduct<Q80Rows>(s, act, w, out, outHalf, T, N, K);
  else if (wType == kF32)
    launchProduct<F32>(s, act, w, out, outHalf, T, N, K);
  else
    launchProduct<Bf16>(s, act, w, out, outHalf, T, N, K);
  return hipGetLastError();
}

bool fuses(const Product *parts, int count, int64_t K) {
  if (count < 1 || count > kMaxProducts)
    return false;
  int64_t bytes = 0;
  for (int i = 0; i < count; ++i) {
    const uint32_t type = parts[i].wType;
    if (type != kF16 && type != kQ8_0 && type != kQ8_0Rows)
      return false;
    if (!reads(type == kF16 ? kBF16 : type, K) || parts[i].N <= 0)
      return false;
    // A SwiGLU's weights are Q8_0 in either layout, its output binary16.
    if (parts[i].up && (type == kF16 || !parts[i].outHalf))
      return false;
    bytes += parts[i].N * (K / 256) * (parts[i].up ? 2 : 1) *
             (type == kF16 ? Half::kBlockBytes : Q80::kBlockBytes);
  }
  // Every 128 rows read all of the weights.
  return bytes <= kNearBytes;
}

hipError_t products(hipStream_t s, const void *act, const Product *parts,
                    int count, int64_t T, int64_t K) {
  if (!fuses(parts, count, K))
    return hipErrorInvalidValue;
  Parts p{};
  int64_t weightTiles = 0, outBytes = 0;
  for (int i = 0; i < count; ++i) {
    const Product &part = parts[i];
    weightTiles += tiles(part.N, part.up ? 64 : kRows);
    outBytes += (part.outHalf ? 2 : 4) * part.N;
    p.w[i] = static_cast<const uint8_t *>(part.w);
    p.up[i] = static_cast<const uint8_t *>(part.up);
    p.out[i] = part.out;
    p.N[i] = static_cast<int>(part.N);
    p.end[i] = static_cast<int>(weightTiles);
    p.format[i] = part.wType == kF16    ? kHalfFormat
                  : part.wType == kQ8_0 ? kQ80Format
                                        : kQ80RowsFormat;
    p.half[i] = part.outHalf;
  }
  (void)hipGetLastError();
  // As launchProduct: the rows along x while they and their results stay
  // near, else the weights.
  const bool rowsFast = T * (2 * K + outBytes) <= kNearBytes;
  const unsigned nt = static_cast<unsigned>(weightTiles), rt = tiles(T, kRows);
  hipLaunchKernelGGL(productsKernel, rowsFast ? dim3(rt, nt) : dim3(nt, rt),
                     dim3(kThreads), 0, s, static_cast<const _Float16 *>(act),
                     p, static_cast<int>(T), static_cast<int>(K), rowsFast);
  return hipGetLastError();
}

hipError_t swiglu(hipStream_t s, const void *act, const void *gate,
                  const void *up, uint32_t wType, void *hidden, int64_t T,
                  int64_t F, int64_t K) {
  if (!reads(wType, K))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  if (wType == kQ8_0)
    launchSwiglu<Q80>(s, act, gate, up, hidden, T, F, K);
  else if (wType == kQ8_0Rows)
    launchSwiglu<Q80Rows>(s, act, gate, up, hidden, T, F, K);
  else if (wType == kF32)
    launchSwiglu<F32>(s, act, gate, up, hidden, T, F, K);
  else
    launchSwiglu<Bf16>(s, act, gate, up, hidden, T, F, K);
  return hipGetLastError();
}

hipError_t streamRows(hipStream_t s, const void *unit, const float *scale,
                      float *res, int64_t T, int64_t hc, int64_t E) {
  if (E % 256 != 0 || E > 8192)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(streamRowsKernel, dim3(static_cast<unsigned>(T * hc)),
                     dim3(static_cast<unsigned>(E / 8)), 0, s,
                     static_cast<const _Float16 *>(unit), scale, res,
                     static_cast<int>(E));
  return hipGetLastError();
}

int64_t hcDownScratch(int64_t T, int64_t K, int64_t lowRank) {
  return K / kSegment * T * lowRank;
}

hipError_t mixerStep(hipStream_t s, const Mixer &m, const PostMixRows &post,
                     const DownRows &down, const UpMixRows &up) {
  const int64_t K = m.hc * m.E, inject = m.N - m.lowRank;
  if (!mixes(m.hc, m.E, m.lowRank) || post.T < 0 || down.T < 0 || up.T < 0)
    return hipErrorInvalidValue;
  if (down.T > 0 &&
      (!reads(kQ8_0, K) || K % kSegment != 0 || K / 32 > 1024 || inject < 0 ||
       inject > kMaxInject || (inject > 0 && !down.injw) || !m.scratch))
    return hipErrorInvalidValue;
  const int hc = static_cast<int>(m.hc), E = static_cast<int>(m.E);
  const int lowRank = static_cast<int>(m.lowRank);
  (void)hipGetLastError();

  PostMix p{post.res,
            static_cast<_Float16 *>(post.unit),
            post.scale,
            post.block,
            post.injw,
            m.gamma,
            static_cast<_Float16 *>(post.xn),
            static_cast<int>(post.T),
            post.blockHalf,
            m.eps};
  // A post-mix block is E / 8 threads. Where that is not the products'
  // block, the post-mix is a launch of its own.
  if (p.T > 0 && E / 8 != kThreads) {
    hipLaunchKernelGGL(postMixNormKernel, dim3(static_cast<unsigned>(p.T * hc)),
                       dim3(static_cast<unsigned>(E / 8)), 0, s, p, hc, E);
    p.T = 0;
  }
  const uint8_t *wDown = static_cast<const uint8_t *>(m.down);
  const unsigned downBlocks =
      down.T > 0 ? tiles(lowRank, kRows) * static_cast<unsigned>(K / kSegment)
                 : 0;
  const unsigned width = std::max(downBlocks, tiles(E, 32));
  const unsigned productRows = tiles(down.T, kRows) + tiles(up.T, kRows);
  const unsigned postRows = tiles(static_cast<int64_t>(p.T) * hc, width);
  if (productRows + postRows > 0) {
    // The product rows spread evenly among the post-mix rows.
    const unsigned period =
        productRows > 0 ? (productRows + postRows) / productRows : 1;
    hipLaunchKernelGGL(
        hcMixKernel, dim3(width, productRows + postRows), dim3(kThreads), 0, s,
        p,
        Down{static_cast<const _Float16 *>(down.xn), wDown, m.scratch,
             static_cast<int>(down.T), static_cast<int>(K)},
        UpMix{static_cast<const _Float16 *>(up.lo),
              static_cast<const uint8_t *>(m.up),
              static_cast<const _Float16 *>(up.xn), up.out,
              static_cast<_Float16 *>(up.out16), static_cast<int>(up.T)},
        lowRank, hc, E, static_cast<int>(productRows),
        static_cast<int>(period));
  }
  if (down.T > 0) {
    const unsigned threads = static_cast<unsigned>(K / 32);
    const unsigned lowBlocks = tiles(down.T * lowRank, 8 * threads);
    hipLaunchKernelGGL(
        hcLowInjectKernel,
        dim3(lowBlocks + (inject > 0 ? static_cast<unsigned>(down.T) : 0)),
        dim3(threads), 0, s, m.scratch, static_cast<_Float16 *>(down.lo),
        down.T * lowRank, static_cast<int>(K / kSegment), m.downScale,
        static_cast<int>(lowBlocks), static_cast<const _Float16 *>(down.xn),
        wDown + lowRank * (K / 32) * 34, down.injw, static_cast<int>(K),
        static_cast<int>(inject));
  }
  return hipGetLastError();
}

} // namespace hipep::gguf::dense
