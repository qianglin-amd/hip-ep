/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Step.h"

#include "GgufFile.h"
#include "StepWeights.h"

#include <hip/hip_runtime.h>

namespace hipep::gguf::step {

namespace {

constexpr int kMaxRows = static_cast<int>(kRows);

// A block kBlock / perRow groups of Group consecutive weight rows, a thread
// kValues values of each row of one group: a row of the pass, which costs a
// thread as many loads as a weight row's values and more, is loaded once for
// the group. The first row of the pass is loaded with the weights; MaxRows
// bounds T, and a step of one token does not carry the registers of eight.
// With `bases` terms [T, bases, N], a row's output is their sum, first to
// last, plus gain [T] times its product: Terms, since a kernel that could
// add terms is slower at five rows and more even when it has none to add.
template <typename Values, int MaxRows, int Group, bool Terms>
__global__ void productKernel(const float *x, const uint8_t *w, float *out,
                              int64_t T, int64_t N, int64_t K, int perRow,
                              const float *base, int bases,
                              const float *gain) {
  __shared__ float part[Group][kMaxWaves][MaxRows];
  const int tid = threadIdx.x;
  const int64_t n =
      (static_cast<int64_t>(blockIdx.x) * (kBlock / perRow) + tid / perRow) *
      Group;
  const int b = tid % perRow;
  // Rows past the weight's, in its last block, read its last row's values
  // and write nothing.
  float acc[Group][MaxRows] = {};
  productParts<Values, MaxRows, Group>(x, w, T, n, N, K, perRow, b, acc);
  Held held = {};
#pragma unroll
  for (int r = 0; r < Group; ++r)
    held = sumWeightRow<MaxRows>(acc[r], perRow, part[r]);
  if (!held.any)
    return;
#pragma unroll
  for (int r = 0; r < Group; ++r)
#pragma unroll
    for (int j = 0; j < MaxRows; ++j) {
      const int m = held.first + j;
      if (j >= held.rows || m >= T || n + r >= N)
        continue;
      float v = acc[r][j];
      if (Terms) {
        const float *terms =
            base + (static_cast<int64_t>(m) * bases) * N + n + r;
        float sum = terms[0];
        for (int i = 1; i < bases; ++i)
          sum += terms[i * N];
        v = sum + gain[m] * v;
      }
      out[m * N + n + r] = v;
    }
}

// Blocks of rowsKernel a row of x: few, since the ids are mostly few, and
// each goes on to further ids while there are any.
constexpr int kRowsBlocks = 32;

// Row blockIdx.y of x times the weight rows its ids [0 .. min(count, cap))
// name, a block kBlock / perRow of them at a time: each thread is
// productKernel's of that weight row, and the sum the one a product with the
// whole weight leaves for it.
template <typename Values>
__global__ void rowsKernel(const float *x, const uint8_t *w, const int32_t *ids,
                           const int32_t *count, float *out, int cap,
                           int perRow, int64_t K) {
  __shared__ float part[kMaxWaves][1];
  const int tid = threadIdx.x;
  const int64_t pass = blockIdx.y;
  x += pass * K;
  ids += pass * cap;
  out += pass * cap;
  const int held = count[pass];
  const int n = held < cap ? held : cap;
  const int each = kBlock / perRow;
  const int b = tid % perRow;
  const Row values = fetchRow(x + b * kValues);
  for (int first = static_cast<int>(blockIdx.x) * each; first < n;
       first += kRowsBlocks * each) {
    const int at = first + tid / perRow;
    float acc[1] = {};
    if (at < n) {
      const int64_t row = ids[at];
      const typename Values::Raw raw = Values::at(w, row, perRow, b);
      float v[kValues];
      const float scale = Values::decode(raw, v);
      acc[0] = dotValues(v, values) * scale;
    }
    sumWeightRow<1>(acc, perRow, part);
    if (b == 0 && at < n)
      out[at] = acc[0];
    // The sums' shared memory is the next ids' to write.
    __syncthreads();
  }
}

// The same over two weights at once, a row's two sums gated into one value.
template <typename Values, int MaxRows>
__global__ void swigluKernel(const float *x, const uint8_t *gate,
                             const uint8_t *up, float *hidden, int64_t T,
                             int64_t F, int64_t K, int perRow) {
  __shared__ float partGate[kMaxWaves][MaxRows];
  __shared__ float partUp[kMaxWaves][MaxRows];
  const int tid = threadIdx.x;
  const int64_t n =
      static_cast<int64_t>(blockIdx.x) * (kBlock / perRow) + tid / perRow;
  const int b = tid % perRow;
  float g[MaxRows] = {}, u[MaxRows] = {};
  if (n < F)
    swigluPart<Values, MaxRows>(x, gate, up, T, n, K, perRow, b, g, u);
  // A row's two sums are left with the same thread.
  const Held held = sumWeightRow<MaxRows>(g, perRow, partGate);
  sumWeightRow<MaxRows>(u, perRow, partUp);
  if (!held.any || n >= F)
    return;
#pragma unroll
  for (int j = 0; j < MaxRows; ++j) {
    const int m = held.first + j;
    if (j < held.rows && m < T)
      hidden[m * F + n] = siluf(g[j]) * u[j];
  }
}

dim3 gridFor(int64_t N, int perRow, int group = 1) {
  const int64_t rows = static_cast<int64_t>(kBlock / perRow) * group;
  return dim3(static_cast<unsigned>((N + rows - 1) / rows));
}

template <typename Values, bool Terms>
void launchProduct(hipStream_t s, const float *x, const void *w, float *out,
                   int64_t T, int64_t N, int64_t K, const float *base,
                   int bases, const float *gain) {
  const int perRow = static_cast<int>(K / kValues);
  const uint8_t *weight = static_cast<const uint8_t *>(w);
  // The registers of as few rows as hold the pass's - the fewer a wave
  // holds, the more of them are under way - and the weight rows two a
  // thread where the rows' loads outweigh those registers: measured, with
  // two rows of the pass, and with five and more - and with three and four
  // where a thread's values lie within a line of the cache (kPairsOfFour).
  if (T == 1)
    hipLaunchKernelGGL((productKernel<Values, 1, 1, Terms>),
                       gridFor(N, perRow), dim3(kBlock), 0, s, x, weight, out,
                       T, N, K, perRow, base, bases, gain);
  else if (T == 2)
    hipLaunchKernelGGL((productKernel<Values, 2, 2, Terms>),
                       gridFor(N, perRow, 2), dim3(kBlock), 0, s, x, weight,
                       out, T, N, K, perRow, base, bases, gain);
  else if (T <= 4 && Values::kPairsOfFour)
    hipLaunchKernelGGL((productKernel<Values, 4, 2, Terms>),
                       gridFor(N, perRow, 2), dim3(kBlock), 0, s, x, weight,
                       out, T, N, K, perRow, base, bases, gain);
  else if (T <= 4)
    hipLaunchKernelGGL((productKernel<Values, 4, 1, Terms>),
                       gridFor(N, perRow), dim3(kBlock), 0, s, x, weight, out,
                       T, N, K, perRow, base, bases, gain);
  else
    hipLaunchKernelGGL((productKernel<Values, kMaxRows, 2, Terms>),
                       gridFor(N, perRow, 2), dim3(kBlock), 0, s, x, weight,
                       out, T, N, K, perRow, base, bases, gain);
}

template <typename Values>
void launchProduct(hipStream_t s, const float *x, const void *w, float *out,
                   int64_t T, int64_t N, int64_t K, const float *base,
                   int bases, const float *gain) {
  if (bases > 0)
    launchProduct<Values, true>(s, x, w, out, T, N, K, base, bases, gain);
  else
    launchProduct<Values, false>(s, x, w, out, T, N, K, base, bases, gain);
}

template <typename Values>
void launchRows(hipStream_t s, const float *x, const void *w,
                const int32_t *ids, const int32_t *count, float *out,
                int64_t cap, int64_t K, int64_t T) {
  const int perRow = static_cast<int>(K / kValues);
  hipLaunchKernelGGL((rowsKernel<Values>),
                     dim3(kRowsBlocks, static_cast<unsigned>(T)), dim3(kBlock),
                     0, s, x, static_cast<const uint8_t *>(w), ids, count, out,
                     static_cast<int>(cap), perRow, K);
}

template <typename Values>
void launchSwiglu(hipStream_t s, const float *x, const void *gate,
                  const void *up, float *hidden, int64_t T, int64_t F,
                  int64_t K) {
  const int perRow = static_cast<int>(K / kValues);
  const uint8_t *g = static_cast<const uint8_t *>(gate);
  const uint8_t *u = static_cast<const uint8_t *>(up);
  if (T == 1)
    hipLaunchKernelGGL((swigluKernel<Values, 1>), gridFor(F, perRow),
                       dim3(kBlock), 0, s, x, g, u, hidden, T, F, K, perRow);
  else if (T == 2)
    hipLaunchKernelGGL((swigluKernel<Values, 2>), gridFor(F, perRow),
                       dim3(kBlock), 0, s, x, g, u, hidden, T, F, K, perRow);
  else if (T <= 4)
    hipLaunchKernelGGL((swigluKernel<Values, 4>), gridFor(F, perRow),
                       dim3(kBlock), 0, s, x, g, u, hidden, T, F, K, perRow);
  else
    hipLaunchKernelGGL((swigluKernel<Values, kMaxRows>), gridFor(F, perRow),
                       dim3(kBlock), 0, s, x, g, u, hidden, T, F, K, perRow);
}

} // namespace

bool reads(uint32_t wType, int64_t K) {
  if (wType != kQ8_0 && wType != kQ8_0Rows && wType != kF16 &&
      wType != kBF16 && wType != kF32)
    return false;
  if (K < kValues || K % kValues != 0)
    return false;
  // A weight row's threads are a power of two of them within one block.
  const int64_t perRow = K / kValues;
  return perRow <= kBlock && (perRow & (perRow - 1)) == 0;
}

hipError_t product(hipStream_t s, const float *x, const void *w, uint32_t wType,
                   float *out, int64_t T, int64_t N, int64_t K,
                   const float *base, int64_t bases, const float *gain) {
  if (T <= 0 || T > kRows || N <= 0 || !reads(wType, K) || bases < 0 ||
      bases > INT32_MAX || (bases > 0 && (!base || !gain)))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  const int terms = static_cast<int>(bases);
  switch (wType) {
  case kQ8_0:
    launchProduct<Q8_0Values>(s, x, w, out, T, N, K, base, terms, gain);
    break;
  case kQ8_0Rows:
    launchProduct<Q8_0RowValues>(s, x, w, out, T, N, K, base, terms, gain);
    break;
  case kF16:
    launchProduct<F16Values>(s, x, w, out, T, N, K, base, terms, gain);
    break;
  case kBF16:
    launchProduct<BF16Values>(s, x, w, out, T, N, K, base, terms, gain);
    break;
  default:
    launchProduct<F32Values>(s, x, w, out, T, N, K, base, terms, gain);
    break;
  }
  return hipGetLastError();
}

hipError_t rows(hipStream_t s, const float *x, const void *w, uint32_t wType,
                const int32_t *ids, const int32_t *count, float *out,
                int64_t cap, int64_t K, int64_t T) {
  if (cap <= 0 || cap > INT32_MAX || T <= 0 || !reads(wType, K))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  switch (wType) {
  case kQ8_0:
    launchRows<Q8_0Values>(s, x, w, ids, count, out, cap, K, T);
    break;
  case kQ8_0Rows:
    launchRows<Q8_0RowValues>(s, x, w, ids, count, out, cap, K, T);
    break;
  case kF16:
    launchRows<F16Values>(s, x, w, ids, count, out, cap, K, T);
    break;
  case kBF16:
    launchRows<BF16Values>(s, x, w, ids, count, out, cap, K, T);
    break;
  default:
    launchRows<F32Values>(s, x, w, ids, count, out, cap, K, T);
    break;
  }
  return hipGetLastError();
}

hipError_t swiglu(hipStream_t s, const float *x, const void *gate,
                  const void *up, uint32_t wType, float *hidden, int64_t T,
                  int64_t F, int64_t K) {
  if (T <= 0 || T > kRows || F <= 0 || !reads(wType, K))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  switch (wType) {
  case kQ8_0:
    launchSwiglu<Q8_0Values>(s, x, gate, up, hidden, T, F, K);
    break;
  case kQ8_0Rows:
    launchSwiglu<Q8_0RowValues>(s, x, gate, up, hidden, T, F, K);
    break;
  case kF16:
    launchSwiglu<F16Values>(s, x, gate, up, hidden, T, F, K);
    break;
  case kBF16:
    launchSwiglu<BF16Values>(s, x, gate, up, hidden, T, F, K);
    break;
  default:
    launchSwiglu<F32Values>(s, x, gate, up, hidden, T, F, K);
    break;
  }
  return hipGetLastError();
}

} // namespace hipep::gguf::step
