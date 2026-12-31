/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The chunked (WY) gated delta rule of the kernel library
// (gatedDeltaNetChunkedKernel, lib/Runtime/Kernels/hip/
// gated_delta_net_kernel.hip), cut in two. Per chunk of kChunk tokens, with G
// the in-chunk cumulative log decay and S0 the chunk-start state [dv, dk]:
//   A = strictLower(beta_i e^{G_i-G_j} k_i.k_j),  T = (I + A)^-1
//   P = lower(e^{G_i-G_j} q_i.k_j)
//   U = T (beta v - beta e^G (S0 k))               (the per-token deltas)
//   O = scale (e^G (S0 q) + P U)
//   S = e^{G_last} S0 + sum_j e^{G_last-G_j} u_j k_j^T
// T and P read no state. The library's kernel, a block a slice of a value
// head's state, makes them in every slice; here a launch makes them once for
// every chunk and value head, and the kernel that walks the chunks loads
// them. Every product and sum is the library's, in its order.

#include "Gdn.h"

#include "WmmaProduct.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

namespace hipep::gguf::gdn {

namespace {

using wmma::Float8;
using wmma::Half16;
using Half4 = _Float16 __attribute__((ext_vector_type(4)));

constexpr int kLanes = 32;
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / kLanes;
// Tokens of a chunk, rows of the state a block holds, values of a q/k head,
// a tile's side.
constexpr int kChunk = 32;
constexpr int kSliceV = 32;
constexpr int kDk = 128;
constexpr int kWt = 16;
constexpr int kTokensPerWave = kChunk / kWaves;
// Rows in shared memory are padded, so that the sixteen a wave reads in one
// instruction are not all in the same banks.
constexpr int kRawStride = kDk + 8;
constexpr int kTileStride = kChunk + 4;
constexpr int kHalfTileStride = kWt + 4;
// A chunk's T or P as the products take it, [kChunk][kChunk] binary16 twice:
// each value's nearest binary16, then what that leaves of it.
constexpr int kSplitValues = 2 * kChunk * kChunk;
// T then P of a chunk and value head.
constexpr int kPrepValues = 2 * kSplitValues;

__device__ __forceinline__ float groupSum(float x) {
  for (int off = kLanes / 2; off > 0; off >>= 1)
    x += __shfl_xor(x, off, kLanes);
  return x;
}

__device__ __forceinline__ float softplus(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

// Element e of an accumulator at a lane of half pr is this row of its tile.
__device__ __forceinline__ int accRow(int pr, int e) { return e * 2 + pr; }

#if HIPEP_GGUF_WMMA_LAYOUT
// acc += A B on one 16x16x16 tile; a(m, kk) and b(kk, n) are in tile
// coordinates. A split operand enters as binary16 hi + lo (the lo * lo term
// is dropped), which keeps about 22 bits of its F32 mantissa.
template <bool kSplitA, bool kSplitB, typename FA, typename FB>
__device__ __forceinline__ void mma(Float8 &acc, int lane, FA a, FB b) {
  const int ln = lane % kWt;
  Half16 aHi, aLo, bHi, bLo;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const float av = a(ln, e);
    const float bv = b(e, ln);
    aHi[e] = static_cast<_Float16>(av);
    bHi[e] = static_cast<_Float16>(bv);
    if constexpr (kSplitA)
      aLo[e] = static_cast<_Float16>(av - static_cast<float>(aHi[e]));
    if constexpr (kSplitB)
      bLo[e] = static_cast<_Float16>(bv - static_cast<float>(bHi[e]));
  }
  acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bHi, acc);
  if constexpr (kSplitB)
    acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bLo, acc);
  if constexpr (kSplitA)
    acc = HIPDNN_WMMA_F32_16X16X16_F16(aLo, bHi, acc);
}

// The same with both operands split and A's halves given.
template <typename FB>
__device__ __forceinline__ void mmaSplit(Float8 &acc, int lane, Half16 aHi,
                                         Half16 aLo, FB b) {
  const int ln = lane % kWt;
  Half16 bHi, bLo;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const float bv = b(e, ln);
    bHi[e] = static_cast<_Float16>(bv);
    bLo[e] = static_cast<_Float16>(bv - static_cast<float>(bHi[e]));
  }
  acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bHi, acc);
  acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bLo, acc);
  acc = HIPDNN_WMMA_F32_16X16X16_F16(aLo, bHi, acc);
}
#endif

// Block (q/k head, chunk): T and P of the chunk for each of the head's R
// value heads. Waves are (side, ti, tc): side 0 makes the tile (ti, tc) of
// k.k, side 1 of q.k; one wave a value head then inverts. Blocks start in
// the grid's x order and a chunk's heads read the same rows, so the heads
// are its x: with the chunks there, a head's blocks would each be at other
// rows, and the rule takes a tenth longer.
template <int R>
__global__ void __launch_bounds__(kThreads)
    prepKernel(const _Float16 *__restrict__ qkv,
               const float *__restrict__ decay, const float *__restrict__ beta,
               const float *__restrict__ aLog, const float *__restrict__ dtBias,
               _Float16 *__restrict__ prep, int seqLen, int numHeadsQk,
               int headSizeV) {
#if HIPEP_GGUF_WMMA_LAYOUT
  constexpr int DK = kDk;
  const int chunk = static_cast<int>(blockIdx.y);
  const int hq = static_cast<int>(blockIdx.x);
  const int numHeadsV = numHeadsQk * R;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kLanes;
  const int wave = tid / kLanes;
  const int ln = lane % kWt;
  const int pr = lane / kWt;
  const int side = wave / 4;
  const int ti = (wave % 4) / 2;
  const int tc = (wave % 4) % 2;

  __shared__ __align__(16) _Float16 kRaw[kChunk][kRawStride];
  __shared__ __align__(16) _Float16 qRaw[kChunk][kRawStride];
  __shared__ __align__(16) float aTri[R][kChunk][kTileStride];
  __shared__ __align__(16) float pTri[R][kChunk][kTileStride];
  __shared__ float kNorm[kChunk];
  __shared__ float qNorm[kChunk];

  const int64_t packed = static_cast<int64_t>(2) * numHeadsQk * DK +
                         static_cast<int64_t>(numHeadsV) * headSizeV;
  const int t0 = chunk * kChunk;
  const int n = min(kChunk, seqLen - t0);

#pragma unroll
  for (int j = 0; j < kTokensPerWave; ++j) {
    const int c = wave + j * kWaves;
    Half4 qh = Half4{};
    Half4 kh = Half4{};
    if (c < n) {
      const _Float16 *rowPtr = qkv + static_cast<int64_t>(t0 + c) * packed;
      qh = *reinterpret_cast<const Half4 *>(
          rowPtr + static_cast<int64_t>(hq) * DK + lane * 4);
      kh = *reinterpret_cast<const Half4 *>(
          rowPtr + static_cast<int64_t>(numHeadsQk + hq) * DK + lane * 4);
    }
    float qq = 0.0f;
    float kk = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      qq += static_cast<float>(qh[e]) * static_cast<float>(qh[e]);
      kk += static_cast<float>(kh[e]) * static_cast<float>(kh[e]);
    }
    qq = groupSum(qq);
    kk = groupSum(kk);
    *reinterpret_cast<Half4 *>(&qRaw[c][lane * 4]) = qh;
    *reinterpret_cast<Half4 *>(&kRaw[c][lane * 4]) = kh;
    if (lane == 0) {
      qNorm[c] = c < n ? rsqrtf(qq + 1e-12f) : 0.0f;
      kNorm[c] = c < n ? rsqrtf(kk + 1e-12f) : 0.0f;
    }
  }
  // Lane t holds token t's gates, read from a clamped row and masked.
  float gCum[R];
  float betaTok[R];
  {
    const int64_t gateTok = t0 + min(lane, n - 1);
    const bool laneValid = lane < n;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int hv = hq * R + r;
      const float headDecay = -expf(aLog[hv]);
      const float headBias = dtBias[hv];
      const float pDecay = decay[gateTok * numHeadsV + hv];
      const float pBeta = beta[gateTok * numHeadsV + hv];
      gCum[r] = laneValid ? headDecay * softplus(pDecay + headBias) : 0.0f;
      betaTok[r] = laneValid ? 1.0f / (1.0f + expf(-pBeta)) : 0.0f;
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) {
      const float y = __shfl_up(gCum[r], off, kLanes);
      if (lane >= off)
        gCum[r] += y;
    }
  }
  {
    _Float16(*lhs)[kRawStride] = side == 0 ? kRaw : qRaw;
    Float8 acc = {};
    if (ti >= tc) {
      for (int k0 = 0; k0 < DK; k0 += kWt) {
        mma<false, false>(
            acc, lane,
            [&](int m, int kk) {
              return static_cast<float>(lhs[ti * kWt + m][k0 + kk]);
            },
            [&](int kk, int nn) {
              return static_cast<float>(kRaw[tc * kWt + nn][k0 + kk]);
            });
      }
    }
    const int j = tc * kWt + ln;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float gj = __shfl(gCum[r], j, kLanes);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + accRow(pr, e);
        const float gi = __shfl(gCum[r], i, kLanes);
        const float bi = __shfl(betaTok[r], i, kLanes);
        if (side == 0) {
          aTri[r][i][j] = j < i ? bi * __expf(gi - gj) * kNorm[i] * kNorm[j] *
                                      acc[e]
                                : 0.0f;
        } else {
          pTri[r][i][j] =
              j <= i ? __expf(gi - gj) * qNorm[i] * kNorm[j] * acc[e] : 0.0f;
        }
      }
    }
  }
  __syncthreads();

  // Wave r: (I + A)^-1 of value head r, lane c its column c.
  if (wave < R) {
    float tcol[kChunk];
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      float acc = i == lane ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 0; j < i; ++j)
        acc -= aTri[wave][i][j] * tcol[j];
      tcol[i] = acc;
    }
#pragma unroll
    for (int i = 0; i < kChunk; ++i)
      aTri[wave][i][lane] = tcol[i];
  }
  __syncthreads();

  // 64 threads a matrix, each sixteen values of a row.
  const int matrix = tid / 64;
  if (matrix < 2 * R) {
    const int r = matrix / 2;
    const int row = (tid % 64) / 2, col = (tid % 2) * kWt;
    const float *src = matrix % 2 == 0 ? &aTri[r][row][col] : &pTri[r][row][col];
    Half16 hi, lo;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
      const float v = src[e];
      hi[e] = static_cast<_Float16>(v);
      lo[e] = static_cast<_Float16>(v - static_cast<float>(hi[e]));
    }
    _Float16 *to =
        prep +
        (static_cast<int64_t>(chunk) * numHeadsV + hq * R + r) * kPrepValues +
        (matrix % 2) * kSplitValues + row * kChunk + col;
    __builtin_memcpy(to, &hi, sizeof(hi));
    __builtin_memcpy(to + kChunk * kChunk, &lo, sizeof(lo));
  }
#else
  __builtin_trap(); // launched only where chunks() holds
#endif
}

// Block (value head, slice): kSliceV rows of the head's state through the
// chunks in turn, the state in F32 accumulators throughout. Waves are (side,
// ti, tc): side 0 makes the deltas U of token tile ti and row tile tc, side 1
// the output's; all of them then update two tiles of the state each. A lane
// holds its row of the chunk's T (side 0) or P (side 1), loaded while the
// chunk before is worked on, as it does its tokens' q, k, v and gates.
__global__ void __launch_bounds__(kThreads)
    ruleKernel(const _Float16 *__restrict__ qkv, const float *__restrict__ decay,
               const float *__restrict__ beta, const float *initialState,
               const float *__restrict__ aLog, const float *__restrict__ dtBias,
               const _Float16 *__restrict__ prep, _Float16 *__restrict__ output,
               float *finalState, int seqLen, int numHeadsQk, int numHeadsV,
               int headSizeV, float scale) {
#if HIPEP_GGUF_WMMA_LAYOUT
  constexpr int DK = kDk;
  constexpr int kStateTiles = (kSliceV / kWt) * (DK / kWt) / kWaves;
  const int slices = headSizeV / kSliceV;
  const int slice = static_cast<int>(blockIdx.x) % slices;
  const int hv = static_cast<int>(blockIdx.x) / slices;
  const int hq = hv * numHeadsQk / numHeadsV;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kLanes;
  const int wave = tid / kLanes;
  const int ln = lane % kWt;
  const int pr = lane / kWt;
  const int side = wave / 4;
  const int ti = (wave % 4) / 2;
  const int tc = (wave % 4) % 2;

  __shared__ __align__(16) _Float16 kRaw[kChunk][kRawStride];
  __shared__ __align__(16) _Float16 qRaw[kChunk][kRawStride];
  __shared__ __align__(16) _Float16 sHi[kSliceV][kRawStride];
  __shared__ __align__(16) _Float16 sLo[kSliceV][kRawStride];
  // beta (v - e^G S0 k) of the chunk's first sixteen tokens: the tile a wave
  // does not make itself.
  __shared__ __align__(16) float rT[kSliceV][kHalfTileStride];
  __shared__ __align__(16) float uT[kSliceV][kTileStride];
  __shared__ float kNorm[kChunk];
  __shared__ float qNorm[kChunk];
  __shared__ float wLast[kChunk];

  const int64_t packed = static_cast<int64_t>(2) * numHeadsQk * DK +
                         static_cast<int64_t>(numHeadsV) * headSizeV;
  const int64_t vOffset = static_cast<int64_t>(2) * numHeadsQk * DK +
                          static_cast<int64_t>(hv) * headSizeV +
                          slice * kSliceV;
  const float headDecay = -expf(aLog[hv]);
  const float headBias = dtBias[hv];
  const int64_t stateBase =
      (static_cast<int64_t>(hv) * headSizeV + slice * kSliceV) * DK;

  Float8 sAcc[kStateTiles];
  auto storeStateCopy = [&](int q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + accRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      const _Float16 hi = static_cast<_Float16>(sAcc[q][e]);
      sHi[v][k] = hi;
      sLo[v][k] = static_cast<_Float16>(sAcc[q][e] - static_cast<float>(hi));
    }
  };
#pragma unroll
  for (int q = 0; q < kStateTiles; ++q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + accRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      sAcc[q][e] = initialState[stateBase + static_cast<int64_t>(v) * DK + k];
    }
    storeStateCopy(q);
  }

  Half4 pq[kTokensPerWave];
  Half4 pk[kTokensPerWave];
  float pDecay;
  float pBeta;
  float pv[8];
  auto prefetch = [&](int t0) {
    const int n = min(kChunk, seqLen - t0);
#pragma unroll
    for (int j = 0; j < kTokensPerWave; ++j) {
      const int c = wave + j * kWaves;
      pq[j] = Half4{};
      pk[j] = Half4{};
      if (c < n) {
        const _Float16 *rowPtr = qkv + static_cast<int64_t>(t0 + c) * packed;
        pq[j] = *reinterpret_cast<const Half4 *>(
            rowPtr + static_cast<int64_t>(hq) * DK + lane * 4);
        pk[j] = *reinterpret_cast<const Half4 *>(
            rowPtr + static_cast<int64_t>(numHeadsQk + hq) * DK + lane * 4);
      }
    }
    // Unconditional loads from a clamped row, masked only when consumed: a
    // per-lane guard here would make each load wait for the previous one.
    const int64_t gateTok = t0 + min(lane, n - 1);
    pDecay = decay[gateTok * numHeadsV + hv];
    pBeta = beta[gateTok * numHeadsV + hv];
    if (side == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + accRow(pr, e);
        const int64_t tok = t0 + min(i, n - 1);
        pv[e] = static_cast<float>(qkv[tok * packed + vOffset + tc * kWt + ln]);
      }
    }
  };
  // Row ti kWt + ln of the chunk's T or P: its token tiles tj <= ti.
  Half16 tpHi[2], tpLo[2];
  auto loadPrepared = [&](int t0) {
    const _Float16 *row =
        prep +
        (static_cast<int64_t>(t0 / kChunk) * numHeadsV + hv) * kPrepValues +
        side * kSplitValues + (ti * kWt + ln) * kChunk;
#pragma unroll
    for (int tj = 0; tj < 2; ++tj) {
      __builtin_memcpy(&tpHi[tj], row + tj * kWt, sizeof(Half16));
      __builtin_memcpy(&tpLo[tj], row + kChunk * kChunk + tj * kWt,
                       sizeof(Half16));
    }
  };
  // prefetch clamps rows to [0, n - 1]; an empty request has no row to read.
  if (seqLen > 0) {
    prefetch(0);
    loadPrepared(0);
  }

  for (int t0 = 0; t0 < seqLen; t0 += kChunk) {
    const int n = min(kChunk, seqLen - t0);

#pragma unroll
    for (int j = 0; j < kTokensPerWave; ++j) {
      const int c = wave + j * kWaves;
      const Half4 qh = pq[j];
      const Half4 kh = pk[j];
      float qq = 0.0f;
      float kk = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qq += static_cast<float>(qh[e]) * static_cast<float>(qh[e]);
        kk += static_cast<float>(kh[e]) * static_cast<float>(kh[e]);
      }
      qq = groupSum(qq);
      kk = groupSum(kk);
      *reinterpret_cast<Half4 *>(&qRaw[c][lane * 4]) = qh;
      *reinterpret_cast<Half4 *>(&kRaw[c][lane * 4]) = kh;
      if (lane == 0) {
        qNorm[c] = c < n ? rsqrtf(qq + 1e-12f) : 0.0f;
        kNorm[c] = c < n ? rsqrtf(kk + 1e-12f) : 0.0f;
      }
    }
    const bool laneValid = lane < n;
    const float gTok =
        laneValid ? headDecay * softplus(pDecay + headBias) : 0.0f;
    const float betaTok = laneValid ? 1.0f / (1.0f + expf(-pBeta)) : 0.0f;
    float vReg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = ti * kWt + accRow(pr, e);
      vReg[e] = side == 0 && i < n ? pv[e] : 0.0f;
    }
    __syncthreads();
    if (t0 + kChunk < seqLen)
      prefetch(t0 + kChunk);

    float gCum = gTok;
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) {
      const float y = __shfl_up(gCum, off, kLanes);
      if (lane >= off)
        gCum += y;
    }
    const float gLast = __shfl(gCum, kChunk - 1, kLanes);
    if (wave == 0)
      wLast[lane] = __expf(gLast - gCum) * kNorm[lane];

    // S0 k (side 0) and S0 q (side 1) of the wave's tiles.
    _Float16(*lhs)[kRawStride] = side == 0 ? kRaw : qRaw;
    Float8 oAcc = {};
    float rOwn[8] = {};
    {
      Float8 acc = {};
      for (int k0 = 0; k0 < DK; k0 += kWt) {
        auto aOp = [&](int m, int kk) {
          return static_cast<float>(lhs[ti * kWt + m][k0 + kk]);
        };
        mma<false, false>(acc, lane, aOp, [&](int kk, int nn) {
          return static_cast<float>(sHi[tc * kWt + nn][k0 + kk]);
        });
        mma<false, false>(acc, lane, aOp, [&](int kk, int nn) {
          return static_cast<float>(sLo[tc * kWt + nn][k0 + kk]);
        });
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + accRow(pr, e);
        const float eg = __expf(__shfl(gCum, i, kLanes));
        const float bi = __shfl(betaTok, i, kLanes);
        if (side == 0) {
          rOwn[e] = bi * (vReg[e] - eg * kNorm[i] * acc[e]);
          if (ti == 0)
            rT[tc * kWt + ln][i] = rOwn[e];
        } else {
          oAcc[e] = eg * qNorm[i] * acc[e];
        }
      }
    }
    __syncthreads();

    // U = T R. A wave's own tile of R is in its lanes, a row's even tokens
    // in one half of the wave and its odd ones in the other.
    if (side == 0) {
      Float8 acc = {};
      if (ti == 0) {
        mmaSplit(acc, lane, tpHi[0], tpLo[0],
                 [&](int kk, int nn) { return rT[tc * kWt + nn][kk]; });
      } else {
        float rOther[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          rOther[e] = __shfl_xor(rOwn[e], kWt, kLanes);
        mmaSplit(acc, lane, tpHi[0], tpLo[0],
                 [&](int kk, int nn) { return rT[tc * kWt + nn][kk]; });
        mmaSplit(acc, lane, tpHi[1], tpLo[1], [&](int kk, int) {
          return kk % 2 == pr ? rOwn[kk / 2] : rOther[kk / 2];
        });
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        uT[tc * kWt + ln][ti * kWt + accRow(pr, e)] = acc[e];
    }
    __syncthreads();

    if (side == 1) {
      mmaSplit(oAcc, lane, tpHi[0], tpLo[0],
               [&](int kk, int nn) { return uT[tc * kWt + nn][kk]; });
      if (ti == 1)
        mmaSplit(oAcc, lane, tpHi[1], tpLo[1],
                 [&](int kk, int nn) { return uT[tc * kWt + nn][kWt + kk]; });
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + accRow(pr, e);
        if (i < n) {
          const int64_t tok = t0 + i;
          output[(tok * numHeadsV + hv) * headSizeV + slice * kSliceV +
                 tc * kWt + ln] = static_cast<_Float16>(scale * oAcc[e]);
        }
      }
    }
    if (t0 + kChunk < seqLen)
      loadPrepared(t0 + kChunk);

    const float eLast = __expf(gLast);
#pragma unroll
    for (int q = 0; q < kStateTiles; ++q) {
      sAcc[q] *= eLast;
      const int kBase = ((wave % 4) * kStateTiles + q) * kWt;
      for (int jt = 0; jt < kChunk / kWt; ++jt) {
        mma<true, false>(
            sAcc[q], lane,
            [&](int m, int kk) {
              const int j = jt * kWt + kk;
              return uT[(wave / 4) * kWt + m][j] * wLast[j];
            },
            [&](int kk, int nn) {
              return static_cast<float>(kRaw[jt * kWt + kk][kBase + nn]);
            });
      }
      storeStateCopy(q);
    }
    __syncthreads();
  }

#pragma unroll
  for (int q = 0; q < kStateTiles; ++q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + accRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      finalState[stateBase + static_cast<int64_t>(v) * DK + k] = sAcc[q][e];
    }
  }
#else
  __builtin_trap(); // launched only where chunks() holds
#endif
}

// The devices the library's chunked kernel and these share a layout on:
// gfx11 but gfx117x, whose matrix operands are gfx12's.
bool device() {
  static const bool gfx11 = [] {
    int id = 0;
    hipDeviceProp_t props;
    if (hipGetDevice(&id) != hipSuccess ||
        hipGetDeviceProperties(&props, id) != hipSuccess)
      return false;
    return std::strncmp(props.gcnArchName, "gfx11", 5) == 0 &&
           std::strncmp(props.gcnArchName, "gfx117", 6) != 0;
  }();
  return gfx11;
}

// The library's threshold: fewer rows it gives to its recurrent kernel.
constexpr int64_t kChunkedRows = 16;

int64_t chunksOf(int64_t n) { return (n + kChunk - 1) / kChunk; }

} // namespace

bool chunks(int64_t n, int64_t headsQk, int64_t headsV, int64_t headDim) {
  return device() && n >= kChunkedRows && n <= INT32_MAX && headDim == kDk &&
         headsQk > 0 && (headsV == headsQk || headsV == 2 * headsQk);
}

int64_t prepValues(int64_t n, int64_t headsV) {
  return chunksOf(n) * headsV * kPrepValues;
}

hipError_t rule(hipStream_t s, const void *qkv, const float *decay,
                const float *beta, const float *state, const float *aLog,
                const float *dtBias, void *prep, void *out, float *stateOut,
                int64_t n, int64_t headsQk, int64_t headsV, int64_t headDim,
                float scale) {
  if (!chunks(n, headsQk, headsV, headDim))
    return hipErrorInvalidValue;
  const auto *rows = static_cast<const _Float16 *>(qkv);
  auto *prepared = static_cast<_Float16 *>(prep);
  const int T = static_cast<int>(n), Hk = static_cast<int>(headsQk);
  const int Hv = static_cast<int>(headsV), D = static_cast<int>(headDim);
  const dim3 chunkGrid(static_cast<unsigned>(Hk),
                       static_cast<unsigned>(chunksOf(n)));
  (void)hipGetLastError();
  if (Hv == Hk)
    hipLaunchKernelGGL(prepKernel<1>, chunkGrid, dim3(kThreads), 0, s, rows,
                       decay, beta, aLog, dtBias, prepared, T, Hk, D);
  else
    hipLaunchKernelGGL(prepKernel<2>, chunkGrid, dim3(kThreads), 0, s, rows,
                       decay, beta, aLog, dtBias, prepared, T, Hk, D);
  hipLaunchKernelGGL(ruleKernel,
                     dim3(static_cast<unsigned>(Hv * (D / kSliceV))),
                     dim3(kThreads), 0, s, rows, decay, beta, state, aLog,
                     dtBias, prepared, static_cast<_Float16 *>(out), stateOut,
                     T, Hk, Hv, D, scale);
  return hipGetLastError();
}

} // namespace hipep::gguf::gdn
