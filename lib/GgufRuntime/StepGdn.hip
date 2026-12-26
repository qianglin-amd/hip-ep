/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "StepGdn.h"

#include "Step.h"
#include "StepWeights.h"

#include <hip/hip_runtime.h>

#include <cmath>

namespace hipep::gguf::step {

namespace {

// A head's rows and columns: two threads of a block a row.
constexpr int kDim = 128;
constexpr int kHalf = kDim / 2;
constexpr int kTerms = static_cast<int>(kLogTerms);
// Terms of a row's that each of its two threads takes.
constexpr int kTermsPart = kTerms / 2;
// Threads a term's key is spread over, and values of it a thread.
constexpr int kKeyThreads = kBlock / kTerms;
constexpr int kKeyValues = kDim / kKeyThreads;
constexpr int kMaxTaps = 4;

__device__ inline float sigmoidOf(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ inline float softplusOf(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ inline float waveSum(float v) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_xor(v, offset);
  return v;
}

// A thread's column of the convolution: its taps and its window, held at the
// end of kMaxTaps places whatever the taps' number (the places before hold
// zeros, and add nothing).
struct Column {
  float tap[kMaxTaps];
  float past[kMaxTaps - 1];
};

// The window is the inputs before the pass's first row, and `before` rows of
// the pass (passRows) come after it and before this launch's.
__device__ __forceinline__ Column fetchColumn(const float *conv,
                                              const float *window,
                                              const float *passRows, int before,
                                              int64_t c, int64_t C, int taps) {
  const int lead = kMaxTaps - taps;
  Column column = {};
#pragma unroll
  for (int j = 0; j < kMaxTaps; ++j)
    if (j >= lead)
      column.tap[j] = conv[c * taps + (j - lead)];
#pragma unroll
  for (int i = 0; i < kMaxTaps - 1; ++i)
    if (i >= lead) {
      // The input's row of the pass, or how far before the pass it is.
      const int at = before + (i - lead) - (taps - 1);
      column.past[i] =
          at >= 0 ? passRows[at * C + c] : window[(at + taps - 1) * C + c];
    }
  return column;
}

// The column's output for the row x, the taps in order; the window moves on.
__device__ __forceinline__ float convolve(Column &column, float x) {
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kMaxTaps - 1; ++j)
    sum += column.tap[j] * column.past[j];
  sum += column.tap[kMaxTaps - 1] * x;
#pragma unroll
  for (int i = 0; i + 1 < kMaxTaps - 1; ++i)
    column.past[i] = column.past[i + 1];
  column.past[kMaxTaps - 2] = x;
  return siluf(sum);
}

__device__ __forceinline__ void storeColumn(const Column &column, float *window,
                                            int64_t c, int64_t C, int taps) {
  const int lead = kMaxTaps - taps;
#pragma unroll
  for (int i = 0; i < kMaxTaps - 1; ++i)
    if (i >= lead)
      window[(i - lead) * C + c] = column.past[i];
}

// A block a value head. Threads 2 v and 2 v + 1 hold row v of its state, a
// half each. Thread i is also column i of the head's q (i < kDim) or k, and
// threads of kKeyThreads a term of the log: its key and its part of the rows.
//
// Everything a thread reads from memory it fetches before its first use of
// any of it. The rows then go one after another through the same
// instructions, with what a row leaves for the next held as the next pass
// would load it: a row of a pass has the output it has alone.
__global__ void __launch_bounds__(kBlock)
    ruleKernel(const float *proj, const float *gates, float *window,
               const float *conv, float *pendingRows, const float *state,
               float *logDelta, float *logKeys, float *logDecay,
               const int32_t *count, int base, const float *aLog,
               const float *dtBias, const float *weight, float *y, int T,
               int before, int Hk, int Hv, int taps, float eps, float scale) {
  // This row's q and k before their norms.
  __shared__ float qRow[kDim], kRow[kDim];
  __shared__ float keys[kTerms][kDim];
  __shared__ float deltas[kTerms][kDim];
  __shared__ float decays[kTerms];
  __shared__ float kappa[kTerms], theta[kTerms];
  __shared__ float lengths[kMaxWaves], squares[kMaxWaves];
  __shared__ float gateDecay, gateBeta;

  const int tid = threadIdx.x;
  const int lane = tid % warpSize, wave = tid / warpSize;
  const int hv = blockIdx.x;
  const int share = Hv / Hk;
  const int hq = hv / share;
  // Of the value heads of a key head, the first stores what they share.
  const bool owner = hv % share == 0;
  const int v = tid / 2, half = tid % 2;
  const bool isKey = tid >= kDim;
  const int e = isKey ? tid - kDim : tid;
  const int term = tid / kKeyThreads, sub = tid % kKeyThreads;
  const int held = (count ? *count : 0) + base;
  const int64_t C = static_cast<int64_t>(2 * Hk + Hv) * kDim;
  const int64_t width = C + static_cast<int64_t>(Hv) * kDim;
  const int64_t column = static_cast<int64_t>((isKey ? Hk : 0) + hq) * kDim + e;
  const int64_t valueColumn = static_cast<int64_t>(2 * Hk + hv) * kDim + v;
  const int64_t gateColumn = C + static_cast<int64_t>(hv) * kDim + v;
  const int64_t rowAt = static_cast<int64_t>(hv) * kDim + v;
  float *headDeltas = logDelta + static_cast<int64_t>(hv) * kTerms * kDim;
  float *headKeys = logKeys + static_cast<int64_t>(hq) * kTerms * kDim;

  Word4 words[kHalf / 4];
  const float *row = state + rowAt * kDim + half * kHalf;
#pragma unroll
  for (int i = 0; i < kHalf / 4; ++i)
    words[i] = loadWord4(row + 4 * i);
  float key[kKeyValues] = {}, past[kKeyValues] = {};
  if (term < held) {
    const int at = term * kDim + sub * kKeyValues;
#pragma unroll
    for (int i = 0; i < kKeyValues / 4; ++i) {
      const Word4 k = loadWord4(headKeys + at + 4 * i);
      const Word4 d = loadWord4(headDeltas + at + 4 * i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        key[4 * i + j] = __uint_as_float(k[j]);
        past[4 * i + j] = __uint_as_float(d[j]);
      }
    }
  }
  float decayHeld = 1.0f;
  if (tid < kTerms && tid < held)
    decayHeld = logDecay[hv * kTerms + tid];
  const float *passRows = pendingRows - before * C;
  Column own = fetchColumn(conv, window, passRows, before, column, C, taps);
  Column value = {};
  float rawValue = 0.0f, rawGate = 0.0f, rowWeight = 0.0f;
  if (half == 0) {
    value = fetchColumn(conv, window, passRows, before, valueColumn, C, taps);
    rawValue = proj[valueColumn];
  } else {
    rawGate = proj[gateColumn];
    rowWeight = weight[v];
  }
  float raw = proj[column];
  float headDecay = 0.0f, headBias = 0.0f, rawBeta = 0.0f, rawDecay = 0.0f;
  if (tid == 0) {
    headDecay = -expf(aLog[hv]);
    headBias = dtBias[hv];
    rawBeta = gates[hv];
    rawDecay = gates[Hv + hv];
  }

#pragma unroll
  for (int i = 0; i < kKeyValues; ++i) {
    keys[term][sub * kKeyValues + i] = key[i];
    deltas[term][sub * kKeyValues + i] = past[i];
  }
  if (tid < kTerms)
    decays[tid] = decayHeld;
  float s[kHalf];
#pragma unroll
  for (int i = 0; i < kHalf; ++i)
    s[i] = __uint_as_float(words[i / 4][i % 4]);

  for (int m = 0; m < T; ++m) {
    // This row's term.
    const int n = held + m;
    if (m > 0) {
      const float *in = proj + m * width;
      raw = in[column];
      if (half == 0)
        rawValue = in[valueColumn];
      else
        rawGate = in[gateColumn];
      if (tid == 0) {
        rawBeta = gates[m * 2 * Hv + hv];
        rawDecay = gates[m * 2 * Hv + Hv + hv];
      }
    }
    if (pendingRows) {
      float *kept = pendingRows + m * C;
      if (owner)
        kept[column] = raw;
      if (half == 0)
        kept[valueColumn] = rawValue;
    }
    const float mine = convolve(own, raw);
    float vRow = half == 0 ? convolve(value, rawValue) : 0.0f;
    (isKey ? kRow : qRow)[e] = mine;
    const float length = waveSum(mine * mine);
    if (lane == 0)
      lengths[wave] = length;
    if (tid == 0) {
      const float a = expf(headDecay * softplusOf(rawDecay + headBias));
      gateDecay = a;
      gateBeta = 1.0f / (1.0f + expf(-rawBeta));
      decays[n] = a;
    }
    __syncthreads();

    // q and k go to unit length in what they are multiplied into: the
    // products below take them as they are, and the norms after.
    float lengthQ = 0.0f, lengthK = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxWaves / 2; ++j) {
      lengthQ += lengths[j];
      lengthK += lengths[kMaxWaves / 2 + j];
    }
    const float unitQ = rsqrtf(lengthQ + 1e-12f);
    const float unitK = rsqrtf(lengthK + 1e-12f);

    // Each term's key times this row's k and q; the row's own term, whose key
    // is this k, gives k . q.
    const float *termKey = (term == n ? kRow : keys[term]) + sub * kKeyValues;
    float keyK = 0.0f, keyQ = 0.0f;
#pragma unroll
    for (int i = 0; i < kKeyValues; ++i) {
      keyK += termKey[i] * kRow[sub * kKeyValues + i];
      keyQ += termKey[i] * qRow[sub * kKeyValues + i];
    }
    for (int offset = kKeyThreads / 2; offset > 0; offset /= 2) {
      keyK += __shfl_xor(keyK, offset);
      keyQ += __shfl_xor(keyQ, offset);
    }
    if (sub == 0) {
      kappa[term] = keyK * unitK;
      theta[term] = keyQ * unitQ * (term == n ? unitK : 1.0f);
    }
    // The base's row times them.
    float baseK = 0.0f, baseQ = 0.0f;
#pragma unroll
    for (int i = 0; i < kHalf; ++i) {
      baseK += s[i] * kRow[half * kHalf + i];
      baseQ += s[i] * qRow[half * kHalf + i];
    }
    baseK += __shfl_xor(baseK, 1);
    baseQ += __shfl_xor(baseQ, 1);
    baseK *= unitK;
    baseQ *= unitQ;
    vRow += __shfl_xor(vRow, 1);
    __syncthreads();

    // The decays after each term, through this row's.
    float all = gateDecay;
    float coefK[kTermsPart] = {}, coefQ[kTermsPart] = {};
#pragma unroll
    for (int j = kTerms - 1; j >= 0; --j)
      if (j < n) {
        if (j / kTermsPart == half) {
          coefK[j % kTermsPart] = all * kappa[j];
          coefQ[j % kTermsPart] = all * theta[j];
        }
        all *= decays[j];
      }
    float logK = 0.0f, logQ = 0.0f;
#pragma unroll
    for (int j = 0; j < kTermsPart; ++j) {
      const float d = deltas[half * kTermsPart + j][v];
      logK += coefK[j] * d;
      logQ += coefQ[j] * d;
    }
    logK += __shfl_xor(logK, 1);
    logQ += __shfl_xor(logQ, 1);
    const float delta = gateBeta * (vRow - (all * baseK + logK));
    const float out = (all * baseQ + logQ + theta[n] * delta) * scale;

    if (half == 0) {
      deltas[n][v] = delta;
      headDeltas[n * kDim + v] = delta;
    }
    if (isKey) {
      const float unit = mine * unitK;
      keys[n][e] = unit;
      if (owner)
        headKeys[n * kDim + e] = unit;
    }
    if (tid == 0)
      logDecay[hv * kTerms + n] = gateDecay;

    // The gated norm over the head's rows.
    const float square = waveSum(half == 0 ? out * out : 0.0f);
    if (lane == 0)
      squares[wave] = square;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxWaves; ++j)
      sum += squares[j];
    if (half == 1)
      y[static_cast<int64_t>(m) * Hv * kDim + rowAt] =
          out * rsqrtf(sum / static_cast<float>(kDim) + eps) * rowWeight *
          sigmoidOf(rawGate);
  }
  if (pendingRows)
    return;
  if (owner)
    storeColumn(own, window, column, C, taps);
  if (half == 0)
    storeColumn(value, window, valueColumn, C, taps);
}

// The same threads.
__global__ void __launch_bounds__(kBlock)
    foldKernel(const float *state, float *folded, const float *logDelta,
               const float *logKeys, const float *logDecay, int count, int Hk,
               int Hv) {
  __shared__ float keys[kTerms][kDim];
  __shared__ float deltas[kTerms][kDim];
  __shared__ float decays[kTerms];
  const int tid = threadIdx.x;
  const int hv = blockIdx.x;
  const int hq = hv / (Hv / Hk);
  const int v = tid / 2, half = tid % 2;
  const int term = tid / kKeyThreads, sub = tid % kKeyThreads;
  const int64_t rowAt = static_cast<int64_t>(hv) * kDim + v;

  Word4 words[kHalf / 4];
  const float *row = state + rowAt * kDim + half * kHalf;
#pragma unroll
  for (int i = 0; i < kHalf / 4; ++i)
    words[i] = loadWord4(row + 4 * i);
  float key[kKeyValues] = {}, past[kKeyValues] = {};
  if (term < count) {
    const int64_t at = static_cast<int64_t>(term) * kDim + sub * kKeyValues;
    const float *keyAt = logKeys + static_cast<int64_t>(hq) * kTerms * kDim + at;
    const float *deltaAt =
        logDelta + static_cast<int64_t>(hv) * kTerms * kDim + at;
#pragma unroll
    for (int i = 0; i < kKeyValues / 4; ++i) {
      const Word4 k = loadWord4(keyAt + 4 * i);
      const Word4 d = loadWord4(deltaAt + 4 * i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        key[4 * i + j] = __uint_as_float(k[j]);
        past[4 * i + j] = __uint_as_float(d[j]);
      }
    }
  }
  float decayHeld = 1.0f;
  if (tid < kTerms && tid < count)
    decayHeld = logDecay[hv * kTerms + tid];
#pragma unroll
  for (int i = 0; i < kKeyValues; ++i) {
    keys[term][sub * kKeyValues + i] = key[i];
    deltas[term][sub * kKeyValues + i] = past[i];
  }
  if (tid < kTerms)
    decays[tid] = decayHeld;
  __syncthreads();

  // Each term by the decays after it; the base by all of them.
  float all = 1.0f;
  float coef[kTerms] = {};
#pragma unroll
  for (int j = kTerms - 1; j >= 0; --j)
    if (j < count) {
      coef[j] = all * deltas[j][v];
      all *= decays[j];
    }
  float *out = folded + rowAt * kDim + half * kHalf;
#pragma unroll
  for (int i = 0; i < kHalf / 4; ++i) {
    Word4 w;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float value = __uint_as_float(words[i][j]) * all;
#pragma unroll
      for (int t = 0; t < kTerms; ++t)
        if (t < count)
          value += coef[t] * keys[t][half * kHalf + 4 * i + j];
      w[j] = __float_as_uint(value);
    }
    __builtin_memcpy(out + 4 * i, &w, sizeof(w));
  }
}
} // namespace

bool rules(int64_t Hk, int64_t Hv, int64_t D, int64_t taps) {
  return D == kDim && Hk > 0 && Hv >= Hk && Hv % Hk == 0 && taps >= 1 &&
         taps <= kMaxTaps;
}

hipError_t gdnRule(hipStream_t s, const float *proj, const float *gates,
                   float *window, const float *conv, float *pendingRows,
                   const float *state, GdnLog log, const int32_t *count,
                   int64_t base, const float *aLog, const float *dtBias,
                   const float *weight, float *y, int64_t T, int64_t before,
                   int64_t Hk, int64_t Hv, int64_t D, int64_t taps, float eps) {
  if (T <= 0 || T > kRows || base < 0 || base + T > kLogTerms || before < 0 ||
      (before > 0 && !pendingRows) || !rules(Hk, Hv, D, taps))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(ruleKernel, dim3(static_cast<unsigned>(Hv)), dim3(kBlock),
                     0, s, proj, gates, window, conv, pendingRows, state,
                     log.delta, log.keys, log.decay, count,
                     static_cast<int>(base), aLog, dtBias, weight, y,
                     static_cast<int>(T), static_cast<int>(before),
                     static_cast<int>(Hk),
                     static_cast<int>(Hv), static_cast<int>(taps), eps,
                     1.0f / std::sqrt(static_cast<float>(D)));
  return hipGetLastError();
}

hipError_t gdnFold(hipStream_t s, const float *state, float *folded,
                   GdnLog log, int64_t count, int64_t Hk, int64_t Hv,
                   int64_t D) {
  if (count < 0 || count > kLogTerms || !rules(Hk, Hv, D, 1))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(foldKernel, dim3(static_cast<unsigned>(Hv)), dim3(kBlock),
                     0, s, state, folded, log.delta, log.keys, log.decay,
                     static_cast<int>(count), static_cast<int>(Hk),
                     static_cast<int>(Hv));
  return hipGetLastError();
}

} // namespace hipep::gguf::step
