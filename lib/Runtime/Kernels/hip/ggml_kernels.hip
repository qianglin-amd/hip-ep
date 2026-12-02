/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// In-place writes for the GGML frontend (frontends/ggml). Shapes and strides
// follow ggml: ne[0] is the innermost dimension and nb[] are byte strides.

#include "debug_log.h"
#include "hip_custom_kernels.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

struct Dims4 {
  int64_t ne[4];
  int64_t nb[4];
};

__device__ __forceinline__ float loadAsFloat(const char *p, int dtype) {
  switch (dtype) {
  case HIP_DTYPE_FLOAT16:
    return __half2float(*reinterpret_cast<const __half *>(p));
  case HIP_DTYPE_BFLOAT16:
    return __bfloat162float(*reinterpret_cast<const __hip_bfloat16 *>(p));
  default:
    return *reinterpret_cast<const float *>(p);
  }
}

__device__ __forceinline__ void storeFromFloat(char *p, int dtype, float v) {
  switch (dtype) {
  case HIP_DTYPE_FLOAT16:
    *reinterpret_cast<__half *>(p) = __float2half(v);
    break;
  case HIP_DTYPE_BFLOAT16:
    *reinterpret_cast<__hip_bfloat16 *>(p) = __float2bfloat16(v);
    break;
  default:
    *reinterpret_cast<float *>(p) = v;
    break;
  }
}

__device__ __forceinline__ void copyElement(char *dst, int dstType,
                                            const char *src, int srcType) {
  if (dstType == srcType) {
    if (dstType == HIP_DTYPE_FLOAT32)
      *reinterpret_cast<float *>(dst) = *reinterpret_cast<const float *>(src);
    else
      *reinterpret_cast<uint16_t *>(dst) =
          *reinterpret_cast<const uint16_t *>(src);
    return;
  }
  storeFromFloat(dst, dstType, loadAsFloat(src, srcType));
}

// Element i of src (row-major over src.ne) goes to element i of dst
// (row-major over dst.ne). ggml_cpy requires equal element counts only.
__global__ void ggmlCpyKernel(char *dst, Dims4 d, int dstType,
                              const char *src, Dims4 s, int srcType,
                              int64_t total) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  int64_t r = i;
  int64_t s0 = r % s.ne[0]; r /= s.ne[0];
  int64_t s1 = r % s.ne[1]; r /= s.ne[1];
  int64_t s2 = r % s.ne[2]; int64_t s3 = r / s.ne[2];
  r = i;
  int64_t d0 = r % d.ne[0]; r /= d.ne[0];
  int64_t d1 = r % d.ne[1]; r /= d.ne[1];
  int64_t d2 = r % d.ne[2]; int64_t d3 = r / d.ne[2];
  const char *sp =
      src + s0 * s.nb[0] + s1 * s.nb[1] + s2 * s.nb[2] + s3 * s.nb[3];
  char *dp = dst + d0 * d.nb[0] + d1 * d.nb[1] + d2 * d.nb[2] + d3 * d.nb[3];
  copyElement(dp, dstType, sp, srcType);
}

// ggml_set_rows: dst[:, idx[i1, i2 % ne11, i3 % ne12], i2, i3] =
//                src[:, i1, i2, i3]
__global__ void ggmlSetRowsKernel(char *dst, Dims4 d, int dstType,
                                  const char *src, Dims4 s, int srcType,
                                  const char *idx, Dims4 x, int idxIs64,
                                  int64_t total) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  int64_t r = i;
  int64_t i0 = r % s.ne[0]; r /= s.ne[0];
  int64_t i1 = r % s.ne[1]; r /= s.ne[1];
  int64_t i2 = r % s.ne[2]; int64_t i3 = r / s.ne[2];
  const char *ip = idx + i1 * x.nb[0] + (i2 % x.ne[1]) * x.nb[1] +
                   (i3 % x.ne[2]) * x.nb[2];
  int64_t row = idxIs64 ? *reinterpret_cast<const int64_t *>(ip)
                        : *reinterpret_cast<const int32_t *>(ip);
  if (row < 0 || row >= d.ne[1])
    return;
  const char *sp =
      src + i0 * s.nb[0] + i1 * s.nb[1] + i2 * s.nb[2] + i3 * s.nb[3];
  char *dp = dst + i0 * d.nb[0] + row * d.nb[1] + i2 * d.nb[2] + i3 * d.nb[3];
  copyElement(dp, dstType, sp, srcType);
}

bool isSupportedFloat(int dtype) {
  return dtype == HIP_DTYPE_FLOAT32 || dtype == HIP_DTYPE_FLOAT16 ||
         dtype == HIP_DTYPE_BFLOAT16;
}

Dims4 makeDims(const int64_t *ne, const int64_t *nb) {
  Dims4 d;
  for (int k = 0; k < 4; ++k) {
    d.ne[k] = ne[k];
    d.nb[k] = nb[k];
  }
  return d;
}

constexpr int kBlockSize = 256;

//===----------------------------------------------------------------------===//
// ggml_flash_attn_ext
//
// A block computes R query rows of one KV head and sequence against a range of
// keys, Bc keys at a time: the rows are the (token, query head) pairs of the
// heads that share the KV head, so every K/V tile staged in LDS serves all of
// them. Scores stay in LDS for one tile and the softmax is online, so nothing
// of size tokens x keys reaches memory. When there are few rows (decode) the
// key range is split across blocks, which write unnormalized partial results
// that faMergeKernel combines.
//
// Thread mapping (128 threads): for the scores, thread (rg, kg) = (tid / 8,
// tid % 8) computes rows rg * R/16 .. +R/16 against keys kg, kg + 8, ...; for
// the output, thread (rg, dg) accumulates the same rows over dims
// dg * D/8 .. +D/8.
//===----------------------------------------------------------------------===//

constexpr int kFaThreads = 128;

struct FaParams {
  const char *q;
  int64_t qnb1, qnb2, qnb3;
  int qHalf;
  const char *k, *v;
  int64_t knb1, knb2, knb3, vnb1, vnb2, vnb3;
  const char *mask;
  int64_t mnb1, mnb2, mnb3, mne2, mne3;
  const float *sinks;
  char *dst;
  int64_t dnb1, dnb2, dnb3;
  int nKv, nKvHeads, rowsPerGroup, rows, seqsPerKvSeq;
  float scale, softcap, maxBias, m0, m1;
  int nHeadLog2;
  int splits, tilesPerSplit;
  float *partO, *partM, *partL;
};

// Copies rows [j0, j0 + Tile) of an f16 [rows, D] matrix with row stride nb1
// into LDS rows of KS halves, zero-filling rows from nKv on. The rows are
// 16-byte aligned; every load of a thread is issued before its stores, so a
// tile's reads are in flight together instead of one DRAM latency each.
template <int Tile, int D, int KS>
__device__ __forceinline__ void faLoadTile(__half *dst, const char *base,
                                           int64_t nb1, int j0, int nKv,
                                           int tid) {
  constexpr int V8 = D / 8;
  constexpr int N = (Tile * V8 + kFaThreads - 1) / kFaThreads;
  uint4 buf[N];
  for (int n = 0; n < N; ++n) {
    const int i = tid + n * kFaThreads, j = i / V8, c = i % V8;
    buf[n] = make_uint4(0, 0, 0, 0);
    if (i < Tile * V8 && j0 + j < nKv)
      buf[n] = reinterpret_cast<const uint4 *>(base + (j0 + j) * nb1)[c];
  }
  for (int n = 0; n < N; ++n) {
    const int i = tid + n * kFaThreads, j = i / V8, c = i % V8;
    if (i >= Tile * V8)
      break;
    // KS keeps rows 4-byte aligned only, so store in 4-byte pieces.
    uint32_t *d = reinterpret_cast<uint32_t *>(&dst[j * KS + c * 8]);
    d[0] = buf[n].x;
    d[1] = buf[n].y;
    d[2] = buf[n].z;
    d[3] = buf[n].w;
  }
}

template <int D> struct FaTile {
  static constexpr int keys = D <= 128 ? 64 : 32;
};

__device__ __forceinline__ float faSlope(const FaParams &p, int head) {
  if (p.maxBias <= 0.0f)
    return 1.0f;
  return head < p.nHeadLog2 ? powf(p.m0, static_cast<float>(head + 1))
                            : powf(p.m1, static_cast<float>(
                                             2 * (head - p.nHeadLog2) + 1));
}

template <int D, int R>
__global__ __launch_bounds__(kFaThreads) void faKernel(FaParams p) {
  constexpr int Bc = FaTile<D>::keys;
  constexpr int RPT = R / 16;
  constexpr int KPT = Bc / 8;
  constexpr int DPT = D / 8;
  constexpr int TPR = kFaThreads / R;
  // Row strides padded against LDS bank conflicts; KS stays even so that
  // half2 accesses are aligned.
  constexpr int QS = D + 1;
  constexpr int KS = D + 2;
  constexpr int SS = Bc + 1;

  __shared__ float sQ[R * QS];
  __shared__ __half sK[Bc * KS];
  __shared__ __half sV[Bc * KS];
  __shared__ float sS[R * SS];
  __shared__ float sM[R], sL[R], sA[R];

  const int tid = threadIdx.x;
  const int g = blockIdx.y % p.nKvHeads;
  const int s = blockIdx.y / p.nKvHeads;
  const int split = blockIdx.z;
  const int r0 = blockIdx.x * R;

  for (int i = tid; i < R * D; i += kFaThreads) {
    const int r = i / D, d = i % D, row = r0 + r;
    float val = 0.0f;
    if (row < p.rows) {
      const int t = row / p.rowsPerGroup;
      const int h = g * p.rowsPerGroup + row % p.rowsPerGroup;
      const char *qp = p.q + t * p.qnb1 + h * p.qnb2 + s * p.qnb3;
      val = p.qHalf ? __half2float(reinterpret_cast<const __half *>(qp)[d])
                    : reinterpret_cast<const float *>(qp)[d];
    }
    sQ[r * QS + d] = val * p.scale;
  }
  if (tid < R) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.0f;
  }

  const int rg = tid >> 3, lane8 = tid & 7;
  bool valid[RPT];
  float slope[RPT];
  const __half *maskRow[RPT];
  for (int i = 0; i < RPT; ++i) {
    const int row = r0 + rg * RPT + i;
    valid[i] = row < p.rows;
    const int t = valid[i] ? row / p.rowsPerGroup : 0;
    const int h = g * p.rowsPerGroup + (valid[i] ? row % p.rowsPerGroup : 0);
    slope[i] = faSlope(p, h);
    maskRow[i] =
        p.mask ? reinterpret_cast<const __half *>(
                     p.mask + t * p.mnb1 + (h % p.mne2) * p.mnb2 +
                     (s % p.mne3) * p.mnb3)
               : nullptr;
  }

  const int ks = s / p.seqsPerKvSeq;
  const char *kBase = p.k + g * p.knb2 + ks * p.knb3;
  const char *vBase = p.v + g * p.vnb2 + ks * p.vnb3;
  const int nTiles = (p.nKv + Bc - 1) / Bc;
  const int tBegin = split * p.tilesPerSplit;
  const int tEnd = min(nTiles, tBegin + p.tilesPerSplit);

  float o[RPT][DPT];
  for (int i = 0; i < RPT; ++i)
    for (int c = 0; c < DPT; ++c)
      o[i][c] = 0.0f;

  for (int tile = tBegin; tile < tEnd; ++tile) {
    const int j0 = tile * Bc;
    __syncthreads();
    faLoadTile<Bc, D, KS>(sK, kBase, p.knb1, j0, p.nKv, tid);
    faLoadTile<Bc, D, KS>(sV, vBase, p.vnb1, j0, p.nKv, tid);
    __syncthreads();

    float acc[RPT][KPT];
    for (int i = 0; i < RPT; ++i)
      for (int j = 0; j < KPT; ++j)
        acc[i][j] = 0.0f;
    for (int d = 0; d < D; d += 2) {
      float2 kf[KPT];
      for (int j = 0; j < KPT; ++j)
        kf[j] = __half22float2(
            *reinterpret_cast<const __half2 *>(&sK[(j * 8 + lane8) * KS + d]));
      for (int i = 0; i < RPT; ++i) {
        const float q0 = sQ[(rg * RPT + i) * QS + d];
        const float q1 = sQ[(rg * RPT + i) * QS + d + 1];
        for (int j = 0; j < KPT; ++j)
          acc[i][j] = fmaf(q0, kf[j].x, fmaf(q1, kf[j].y, acc[i][j]));
      }
    }
    for (int i = 0; i < RPT; ++i)
      for (int j = 0; j < KPT; ++j) {
        const int key = j0 + j * 8 + lane8;
        float sc = -INFINITY;
        if (valid[i] && key < p.nKv) {
          sc = acc[i][j];
          if (p.softcap != 0.0f)
            sc = p.softcap * tanhf(sc);
          if (maskRow[i]) {
            const float mv = __half2float(maskRow[i][key]);
            sc = mv == -INFINITY ? -INFINITY : sc + slope[i] * mv;
          }
        }
        sS[(rg * RPT + i) * SS + j * 8 + lane8] = sc;
      }
    __syncthreads();

    {
      constexpr int KPP = Bc / TPR;
      const int r = tid / TPR, part = tid % TPR;
      float mx = -INFINITY;
      for (int j = part * KPP; j < (part + 1) * KPP; ++j)
        mx = fmaxf(mx, sS[r * SS + j]);
      for (int off = TPR / 2; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor(mx, off, TPR));
      const float mOld = sM[r];
      const float mNew = fmaxf(mOld, mx);
      float sum = 0.0f;
      for (int j = part * KPP; j < (part + 1) * KPP; ++j) {
        const float e =
            mNew == -INFINITY ? 0.0f : __expf(sS[r * SS + j] - mNew);
        sS[r * SS + j] = e;
        sum += e;
      }
      for (int off = TPR / 2; off > 0; off >>= 1)
        sum += __shfl_xor(sum, off, TPR);
      if (part == 0) {
        const float alpha = mOld == -INFINITY ? 0.0f : __expf(mOld - mNew);
        sA[r] = alpha;
        sL[r] = sL[r] * alpha + sum;
        sM[r] = mNew;
      }
    }
    __syncthreads();

    for (int i = 0; i < RPT; ++i) {
      const float alpha = sA[rg * RPT + i];
      for (int c = 0; c < DPT; ++c)
        o[i][c] *= alpha;
    }
    for (int j = 0; j < Bc; ++j) {
      float pv[RPT];
      for (int i = 0; i < RPT; ++i)
        pv[i] = sS[(rg * RPT + i) * SS + j];
      for (int c = 0; c < DPT; c += 2) {
        const float2 vf = __half22float2(*reinterpret_cast<const __half2 *>(
            &sV[j * KS + lane8 * DPT + c]));
        for (int i = 0; i < RPT; ++i) {
          o[i][c] = fmaf(pv[i], vf.x, o[i][c]);
          o[i][c + 1] = fmaf(pv[i], vf.y, o[i][c + 1]);
        }
      }
    }
  }
  __syncthreads();

  for (int i = 0; i < RPT; ++i) {
    const int r = rg * RPT + i, row = r0 + r;
    if (row >= p.rows)
      continue;
    const int t = row / p.rowsPerGroup;
    const int h = g * p.rowsPerGroup + row % p.rowsPerGroup;
    const float m = sM[r];
    float l = sL[r];
    if (p.splits == 1) {
      float scaleO = 1.0f;
      if (p.sinks) {
        const float sink = p.sinks[h];
        const float mNew = fmaxf(m, sink);
        scaleO = m == -INFINITY ? 0.0f : __expf(m - mNew);
        l = l * scaleO + __expf(sink - mNew);
      }
      const float inv = l > 0.0f ? scaleO / l : 0.0f;
      float *out = reinterpret_cast<float *>(p.dst + h * p.dnb1 + t * p.dnb2 +
                                             s * p.dnb3);
      for (int c = 0; c < DPT; ++c)
        out[lane8 * DPT + c] = o[i][c] * inv;
    } else {
      const size_t at =
          ((static_cast<size_t>(s) * p.nKvHeads + g) * p.splits + split) *
              p.rows +
          row;
      float *po = p.partO + at * D;
      for (int c = 0; c < DPT; ++c)
        po[lane8 * DPT + c] = o[i][c];
      if (lane8 == 0) {
        p.partM[at] = m;
        p.partL[at] = l;
      }
    }
  }
}

template <int D> struct FaDecodeTile {
  static constexpr int keys = D <= 64 ? 128 : D <= 128 ? 64 : 32;
};

// The few-row form of faKernel for decode: RQ rows (at most 8) against a
// range of keys, a tile at a time. The block stages each K tile in LDS with
// coalesced loads, and TPK threads score one key against every row, each over
// D / TPK dims. For the output, the lanes of a wave cover consecutive dim
// pairs of one key, so V rows are read coalesced, and the KG key subgroups
// are summed at the end. The key range is split across blocks.
template <int D, int RQ>
__global__ __launch_bounds__(kFaThreads) void faDecodeKernel(FaParams p) {
  constexpr int Tile = FaDecodeTile<D>::keys;
  constexpr int TPK = kFaThreads / Tile;
  constexpr int DPK = D / TPK;
  constexpr int DP = D / 2;
  constexpr int KG = kFaThreads / DP > 0 ? kFaThreads / DP : 1;
  constexpr int Waves = kFaThreads / 32;
  constexpr int KS = D + 2;

  __shared__ float sQ[RQ * D];
  __shared__ __half sK[Tile * KS];
  __shared__ __half sV[Tile * KS];
  __shared__ float sP[RQ * Tile];
  __shared__ float sRed[RQ * Waves];
  __shared__ float sM[RQ], sL[RQ], sA[RQ];
  __shared__ float sO[KG * RQ * D];

  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int g = blockIdx.y % p.nKvHeads;
  const int s = blockIdx.y / p.nKvHeads;
  const int split = blockIdx.z;
  const int r0 = blockIdx.x * RQ;

  for (int i = tid; i < RQ * D; i += kFaThreads) {
    const int r = i / D, d = i % D, row = r0 + r;
    float val = 0.0f;
    if (row < p.rows) {
      const int t = row / p.rowsPerGroup;
      const int h = g * p.rowsPerGroup + row % p.rowsPerGroup;
      const char *qp = p.q + t * p.qnb1 + h * p.qnb2 + s * p.qnb3;
      val = p.qHalf ? __half2float(reinterpret_cast<const __half *>(qp)[d])
                    : reinterpret_cast<const float *>(qp)[d];
    }
    sQ[i] = val * p.scale;
  }
  if (tid < RQ) {
    sM[tid] = -INFINITY;
    sL[tid] = 0.0f;
  }

  bool valid[RQ];
  float slope[RQ];
  const __half *maskRow[RQ];
  for (int r = 0; r < RQ; ++r) {
    const int row = r0 + r;
    valid[r] = row < p.rows;
    const int t = valid[r] ? row / p.rowsPerGroup : 0;
    const int h = g * p.rowsPerGroup + (valid[r] ? row % p.rowsPerGroup : 0);
    slope[r] = faSlope(p, h);
    maskRow[r] =
        p.mask ? reinterpret_cast<const __half *>(
                     p.mask + t * p.mnb1 + (h % p.mne2) * p.mnb2 +
                     (s % p.mne3) * p.mnb3)
               : nullptr;
  }

  const int ks = s / p.seqsPerKvSeq;
  const char *kBase = p.k + g * p.knb2 + ks * p.knb3;
  const char *vBase = p.v + g * p.vnb2 + ks * p.vnb3;
  const int nTiles = (p.nKv + Tile - 1) / Tile;
  const int tBegin = split * p.tilesPerSplit;
  const int tEnd = min(nTiles, tBegin + p.tilesPerSplit);
  const int kl = tid / TPK, part = tid % TPK;
  const int kq = tid / DP, dp = tid % DP;

  float o[RQ][2];
  for (int r = 0; r < RQ; ++r)
    o[r][0] = o[r][1] = 0.0f;

  for (int tile = tBegin; tile < tEnd; ++tile) {
    const int j0 = tile * Tile;
    __syncthreads();
    faLoadTile<Tile, D, KS>(sK, kBase, p.knb1, j0, p.nKv, tid);
    faLoadTile<Tile, D, KS>(sV, vBase, p.vnb1, j0, p.nKv, tid);
    __syncthreads();

    const int key = j0 + kl;
    float sc[RQ];
    for (int r = 0; r < RQ; ++r)
      sc[r] = 0.0f;
    for (int d = part * DPK; d < (part + 1) * DPK; d += 2) {
      const float2 kf =
          __half22float2(*reinterpret_cast<const __half2 *>(&sK[kl * KS + d]));
      for (int r = 0; r < RQ; ++r)
        sc[r] = fmaf(sQ[r * D + d], kf.x, fmaf(sQ[r * D + d + 1], kf.y, sc[r]));
    }
    for (int r = 0; r < RQ; ++r)
      for (int off = TPK / 2; off > 0; off >>= 1)
        sc[r] += __shfl_xor(sc[r], off, TPK);
    if (key < p.nKv) {
      for (int r = 0; r < RQ; ++r) {
        if (!valid[r]) {
          sc[r] = -INFINITY;
          continue;
        }
        if (p.softcap != 0.0f)
          sc[r] = p.softcap * tanhf(sc[r]);
        if (maskRow[r]) {
          const float mv = __half2float(maskRow[r][key]);
          sc[r] = mv == -INFINITY ? -INFINITY : sc[r] + slope[r] * mv;
        }
      }
    } else {
      for (int r = 0; r < RQ; ++r)
        sc[r] = -INFINITY;
    }

    // Online softmax: the tile maximum joins the running maximum, the tile's
    // probabilities are taken against it, and the running sum and the output
    // accumulated so far are rescaled to it.
    for (int r = 0; r < RQ; ++r) {
      float mx = sc[r];
      for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor(mx, off, 32));
      if (lane == 0)
        sRed[r * Waves + wave] = mx;
    }
    __syncthreads();
    float mNew[RQ];
    for (int r = 0; r < RQ; ++r) {
      mNew[r] = sM[r];
      for (int w = 0; w < Waves; ++w)
        mNew[r] = fmaxf(mNew[r], sRed[r * Waves + w]);
      sc[r] = mNew[r] == -INFINITY ? 0.0f : __expf(sc[r] - mNew[r]);
      if (part == 0)
        sP[r * Tile + kl] = sc[r];
    }
    __syncthreads();
    for (int r = 0; r < RQ; ++r) {
      // The TPK lanes of a key hold the same probability; count it once.
      float sum = part == 0 ? sc[r] : 0.0f;
      for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor(sum, off, 32);
      if (lane == 0)
        sRed[r * Waves + wave] = sum;
    }
    __syncthreads();
    if (tid < RQ) {
      const int r = tid;
      float sum = 0.0f;
      for (int w = 0; w < Waves; ++w)
        sum += sRed[r * Waves + w];
      const float alpha =
          sM[r] == -INFINITY ? 0.0f : __expf(sM[r] - mNew[r]);
      sA[r] = alpha;
      sL[r] = sL[r] * alpha + sum;
      sM[r] = mNew[r];
    }
    __syncthreads();

    for (int r = 0; r < RQ; ++r) {
      o[r][0] *= sA[r];
      o[r][1] *= sA[r];
    }
    if (kq < KG) {
      for (int j = kq; j < Tile && j0 + j < p.nKv; j += KG) {
        const float2 vf = __half22float2(
            *reinterpret_cast<const __half2 *>(&sV[j * KS + 2 * dp]));
        for (int r = 0; r < RQ; ++r) {
          const float pr = sP[r * Tile + j];
          o[r][0] = fmaf(pr, vf.x, o[r][0]);
          o[r][1] = fmaf(pr, vf.y, o[r][1]);
        }
      }
    }
  }

  // Sum the key subgroups' partial outputs.
  if (kq < KG)
    for (int r = 0; r < RQ; ++r) {
      sO[(kq * RQ + r) * D + 2 * dp] = o[r][0];
      sO[(kq * RQ + r) * D + 2 * dp + 1] = o[r][1];
    }
  __syncthreads();
  for (int i = tid; i < RQ * D; i += kFaThreads) {
    const int r = i / D, d = i % D, row = r0 + r;
    if (row >= p.rows)
      continue;
    float acc = 0.0f;
    for (int k = 0; k < KG; ++k)
      acc += sO[(k * RQ + r) * D + d];
    const int t = row / p.rowsPerGroup;
    const int h = g * p.rowsPerGroup + row % p.rowsPerGroup;
    const float m = sM[r];
    float l = sL[r];
    if (p.splits == 1) {
      float scaleO = 1.0f;
      if (p.sinks) {
        const float sink = p.sinks[h];
        const float mSink = fmaxf(m, sink);
        scaleO = m == -INFINITY ? 0.0f : __expf(m - mSink);
        l = l * scaleO + __expf(sink - mSink);
      }
      const float inv = l > 0.0f ? scaleO / l : 0.0f;
      reinterpret_cast<float *>(p.dst + h * p.dnb1 + t * p.dnb2 +
                                s * p.dnb3)[d] = acc * inv;
    } else {
      const size_t at =
          ((static_cast<size_t>(s) * p.nKvHeads + g) * p.splits + split) *
              p.rows +
          row;
      p.partO[at * D + d] = acc;
      if (d == 0) {
        p.partM[at] = m;
        p.partL[at] = l;
      }
    }
  }
}

// Combines the per-split partial results of one row; one thread per dim.
template <int D> __global__ void faMergeKernel(FaParams p) {
  const int row = blockIdx.x, c = threadIdx.x;
  const int g = blockIdx.y % p.nKvHeads, s = blockIdx.y / p.nKvHeads;
  const size_t first =
      (static_cast<size_t>(s) * p.nKvHeads + g) * p.splits * p.rows + row;
  float m = -INFINITY;
  for (int k = 0; k < p.splits; ++k)
    m = fmaxf(m, p.partM[first + static_cast<size_t>(k) * p.rows]);
  float l = 0.0f, acc = 0.0f;
  if (m != -INFINITY) {
    for (int k = 0; k < p.splits; ++k) {
      const size_t at = first + static_cast<size_t>(k) * p.rows;
      const float mk = p.partM[at];
      if (mk == -INFINITY)
        continue;
      const float w = __expf(mk - m);
      l += p.partL[at] * w;
      acc += p.partO[at * D + c] * w;
    }
  }
  const int t = row / p.rowsPerGroup;
  const int h = g * p.rowsPerGroup + row % p.rowsPerGroup;
  if (p.sinks) {
    const float sink = p.sinks[h];
    const float mNew = fmaxf(m, sink);
    const float scaleO = m == -INFINITY ? 0.0f : __expf(m - mNew);
    l = l * scaleO + __expf(sink - mNew);
    acc *= scaleO;
  }
  float *out =
      reinterpret_cast<float *>(p.dst + h * p.dnb1 + t * p.dnb2 + s * p.dnb3);
  out[c] = l > 0.0f ? acc / l : 0.0f;
}

struct FaLaunch {
  bool decode = false;
  int rowsPerBlock = 0, rowBlocks = 0, splits = 1, tilesPerSplit = 0;
  int rowsPerGroup = 0, rows = 0;
  size_t workspace = 0;
};

int computeUnits() {
  static const int cus = [] {
    int device = 0, n = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount,
                              device) != hipSuccess || n <= 0) {
      (void)hipGetLastError();
      return 32;
    }
    return n;
  }();
  return cus;
}

// K and V rows are read as 16-byte vectors.
bool faAligned(const int64_t *nb) {
  return nb[0] == 2 && nb[1] % 16 == 0 && nb[2] % 16 == 0 && nb[3] % 16 == 0;
}

// The launch geometry for `a`, or false when the kernel does not cover it.
bool faPlan(const hip_ggml_flash_attn_args &a, FaLaunch &l) {
  const int64_t D = a.head_dim;
  if (D != 64 && D != 96 && D != 128 && D != 256)
    return false;
  if (a.q_dtype != HIP_DTYPE_FLOAT32 && a.q_dtype != HIP_DTYPE_FLOAT16)
    return false;
  if (a.q_nb[0] != (a.q_dtype == HIP_DTYPE_FLOAT32 ? 4 : 2) ||
      a.dst_nb[0] != 4 || !faAligned(a.k_nb) || !faAligned(a.v_nb) ||
      (reinterpret_cast<uintptr_t>(a.k) | reinterpret_cast<uintptr_t>(a.v)) %
              16 != 0)
    return false;
  if (a.mask && (a.mask_nb[0] != 2 || a.mask_ne[2] <= 0 || a.mask_ne[3] <= 0))
    return false;
  if (a.n_kv_heads <= 0 || a.n_heads % a.n_kv_heads != 0 ||
      a.n_kv_seqs <= 0 || a.n_seqs % a.n_kv_seqs != 0 || a.n_tokens <= 0)
    return false;
  l.rowsPerGroup = static_cast<int>(a.n_heads / a.n_kv_heads);
  l.rows = static_cast<int>(a.n_tokens) * l.rowsPerGroup;
  l.decode = l.rows <= 8;
  if (l.decode)
    l.rowsPerBlock = l.rows <= 4 ? 4 : 8;
  else
    l.rowsPerBlock = l.rows <= 16 ? 16 : D <= 64 ? 64 : D <= 128 ? 32 : 16;
  l.rowBlocks = (l.rows + l.rowsPerBlock - 1) / l.rowsPerBlock;
  const int tileKeys = l.decode ? (D <= 64 ? 128 : D <= 128 ? 64 : 32)
                                : (D <= 128 ? 64 : 32);
  const int tiles = static_cast<int>((a.n_kv + tileKeys - 1) / tileKeys);
  const int64_t blocks = static_cast<int64_t>(l.rowBlocks) * a.n_kv_heads *
                         a.n_seqs;
  const int64_t wanted = 4ll * computeUnits();
  int splits = 1;
  if (blocks < wanted && tiles > 1)
    splits = static_cast<int>(
        std::min<int64_t>({(wanted + blocks - 1) / blocks, tiles, 64}));
  l.tilesPerSplit = tiles > 0 ? (tiles + splits - 1) / splits : 0;
  l.splits = l.tilesPerSplit > 0 ? (tiles + l.tilesPerSplit - 1) / l.tilesPerSplit
                                 : 1;
  l.workspace = l.splits > 1 ? static_cast<size_t>(a.n_seqs) * a.n_kv_heads *
                                   l.splits * l.rows * (D + 2) * sizeof(float)
                             : 0;
  return true;
}

template <int D, int R, bool Decode>
void faLaunch(hipStream_t stream, const FaParams &p, const FaLaunch &l,
              int nSeqs) {
  const dim3 grid(l.rowBlocks, p.nKvHeads * nSeqs, l.splits);
  if constexpr (Decode)
    hipLaunchKernelGGL((faDecodeKernel<D, R>), grid, dim3(kFaThreads), 0,
                       stream, p);
  else
    hipLaunchKernelGGL((faKernel<D, R>), grid, dim3(kFaThreads), 0, stream,
                       p);
  if (l.splits > 1)
    hipLaunchKernelGGL((faMergeKernel<D>), dim3(l.rows, p.nKvHeads * nSeqs),
                       dim3(D), 0, stream, p);
}

} // namespace

extern "C" int hip_ggml_cpy(void *stream, void *dst, int dst_dtype,
                            const int64_t *dst_ne, const int64_t *dst_nb,
                            const void *src, int src_dtype,
                            const int64_t *src_ne, const int64_t *src_nb) {
  if (!isSupportedFloat(dst_dtype) || !isSupportedFloat(src_dtype)) {
    fprintf(stderr, "[custom_kernels] hip_ggml_cpy: unsupported dtype %d->%d\n",
            src_dtype, dst_dtype);
    return -1;
  }
  int64_t total = src_ne[0] * src_ne[1] * src_ne[2] * src_ne[3];
  if (total != dst_ne[0] * dst_ne[1] * dst_ne[2] * dst_ne[3]) {
    fprintf(stderr, "[custom_kernels] hip_ggml_cpy: element count mismatch\n");
    return -1;
  }
  if (total == 0)
    return 0;
  int64_t grid = (total + kBlockSize - 1) / kBlockSize;
  (void)hipGetLastError();
  hipLaunchKernelGGL(ggmlCpyKernel, dim3(static_cast<unsigned>(grid)),
                     dim3(kBlockSize), 0, static_cast<hipStream_t>(stream),
                     static_cast<char *>(dst), makeDims(dst_ne, dst_nb),
                     dst_dtype, static_cast<const char *>(src),
                     makeDims(src_ne, src_nb), src_dtype, total);
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_ggml_cpy: %d->%d n=%lld\n",
                           src_dtype, dst_dtype, (long long)total);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_ggml_set_rows(void *stream, void *dst, int dst_dtype,
                                 const int64_t *dst_ne, const int64_t *dst_nb,
                                 const void *src, int src_dtype,
                                 const int64_t *src_ne, const int64_t *src_nb,
                                 const void *idx, int idx_dtype,
                                 const int64_t *idx_ne,
                                 const int64_t *idx_nb) {
  if (!isSupportedFloat(dst_dtype) || !isSupportedFloat(src_dtype) ||
      (idx_dtype != HIP_DTYPE_INT64 && idx_dtype != HIP_DTYPE_INT32)) {
    fprintf(stderr,
            "[custom_kernels] hip_ggml_set_rows: unsupported dtypes "
            "src=%d dst=%d idx=%d\n",
            src_dtype, dst_dtype, idx_dtype);
    return -1;
  }
  int64_t total = src_ne[0] * src_ne[1] * src_ne[2] * src_ne[3];
  if (total == 0)
    return 0;
  int64_t grid = (total + kBlockSize - 1) / kBlockSize;
  (void)hipGetLastError();
  hipLaunchKernelGGL(ggmlSetRowsKernel, dim3(static_cast<unsigned>(grid)),
                     dim3(kBlockSize), 0, static_cast<hipStream_t>(stream),
                     static_cast<char *>(dst), makeDims(dst_ne, dst_nb),
                     dst_dtype, static_cast<const char *>(src),
                     makeDims(src_ne, src_nb), src_dtype,
                     static_cast<const char *>(idx), makeDims(idx_ne, idx_nb),
                     idx_dtype == HIP_DTYPE_INT64 ? 1 : 0, total);
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_ggml_set_rows: n=%lld\n",
                           (long long)total);
  return static_cast<int>(hipGetLastError());
}

extern "C" size_t
hip_ggml_flash_attn_workspace(const hip_ggml_flash_attn_args *args) {
  FaLaunch l;
  if (!args || !faPlan(*args, l))
    return SIZE_MAX;
  return l.workspace;
}

extern "C" int hip_ggml_flash_attn_ext(void *stream,
                                       const hip_ggml_flash_attn_args *args,
                                       void *workspace) {
  FaLaunch l;
  if (!args || !faPlan(*args, l)) {
    fprintf(stderr, "[custom_kernels] hip_ggml_flash_attn_ext: unsupported "
                    "arguments\n");
    return -1;
  }
  const hip_ggml_flash_attn_args &a = *args;
  if (l.workspace > 0 && !workspace)
    return -1;
  FaParams p{};
  p.q = static_cast<const char *>(a.q);
  p.qnb1 = a.q_nb[1];
  p.qnb2 = a.q_nb[2];
  p.qnb3 = a.q_nb[3];
  p.qHalf = a.q_dtype == HIP_DTYPE_FLOAT16;
  p.k = static_cast<const char *>(a.k);
  p.v = static_cast<const char *>(a.v);
  p.knb1 = a.k_nb[1];
  p.knb2 = a.k_nb[2];
  p.knb3 = a.k_nb[3];
  p.vnb1 = a.v_nb[1];
  p.vnb2 = a.v_nb[2];
  p.vnb3 = a.v_nb[3];
  p.mask = static_cast<const char *>(a.mask);
  p.mnb1 = a.mask_nb[1];
  p.mnb2 = a.mask_nb[2];
  p.mnb3 = a.mask_nb[3];
  p.mne2 = a.mask ? a.mask_ne[2] : 1;
  p.mne3 = a.mask ? a.mask_ne[3] : 1;
  p.sinks = a.sinks;
  p.dst = static_cast<char *>(a.dst);
  p.dnb1 = a.dst_nb[1];
  p.dnb2 = a.dst_nb[2];
  p.dnb3 = a.dst_nb[3];
  p.nKv = static_cast<int>(a.n_kv);
  p.nKvHeads = static_cast<int>(a.n_kv_heads);
  p.rowsPerGroup = l.rowsPerGroup;
  p.rows = l.rows;
  p.seqsPerKvSeq = static_cast<int>(a.n_seqs / a.n_kv_seqs);
  // As in ggml: the scale is applied inside the softcap's tanh.
  p.softcap = a.softcap;
  p.scale = a.softcap != 0.0f ? a.scale / a.softcap : a.scale;
  p.maxBias = a.max_bias;
  p.nHeadLog2 =
      1 << static_cast<int>(floorf(log2f(static_cast<float>(a.n_heads))));
  p.m0 = powf(2.0f, -a.max_bias / p.nHeadLog2);
  p.m1 = powf(2.0f, -(a.max_bias / 2.0f) / p.nHeadLog2);
  p.splits = l.splits;
  p.tilesPerSplit = l.tilesPerSplit;
  if (l.splits > 1) {
    const size_t partRows =
        static_cast<size_t>(a.n_seqs) * a.n_kv_heads * l.splits * l.rows;
    p.partO = static_cast<float *>(workspace);
    p.partM = p.partO + partRows * a.head_dim;
    p.partL = p.partM + partRows;
  }

  auto *s = static_cast<hipStream_t>(stream);
  const int seqs = static_cast<int>(a.n_seqs);
  (void)hipGetLastError();
  switch ((a.head_dim * 100 + l.rowsPerBlock) * 2 + (l.decode ? 1 : 0)) {
#define FA_CASE(D, R, DECODE)                                                  \
  case ((D) * 100 + (R)) * 2 + (DECODE):                                       \
    faLaunch<D, R, DECODE>(s, p, l, seqs);                                     \
    break;
    FA_CASE(64, 4, true)
    FA_CASE(64, 8, true)
    FA_CASE(64, 16, false)
    FA_CASE(64, 64, false)
    FA_CASE(96, 4, true)
    FA_CASE(96, 8, true)
    FA_CASE(96, 16, false)
    FA_CASE(96, 32, false)
    FA_CASE(128, 4, true)
    FA_CASE(128, 8, true)
    FA_CASE(128, 16, false)
    FA_CASE(128, 32, false)
    FA_CASE(256, 4, true)
    FA_CASE(256, 8, true)
    FA_CASE(256, 16, false)
#undef FA_CASE
  default:
    return -1;
  }
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_ggml_flash_attn_ext: D=%lld T=%lld H=%lld "
      "Hkv=%lld n_kv=%lld rows/block=%d splits=%d\n",
      (long long)a.head_dim, (long long)a.n_tokens, (long long)a.n_heads,
      (long long)a.n_kv_heads, (long long)a.n_kv, l.rowsPerBlock, l.splits);
  return static_cast<int>(hipGetLastError());
}
