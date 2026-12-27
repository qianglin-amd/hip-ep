/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "StepMoe.h"

#include "GgufFile.h"
#include "Step.h"
#include "StepQuants.h"

#include <hip/hip_runtime.h>

namespace hipep::gguf::step {

namespace {


// A value of every thread of a block of kBlock reduced to one, which every
// thread is left holding. `part` is shared memory of kMaxWaves floats.
__device__ __forceinline__ float blockSum(float v, float *part) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v += __shfl_xor(v, offset);
  if (threadIdx.x % warpSize == 0)
    part[threadIdx.x / warpSize] = v;
  __syncthreads();
  float sum = 0.0f;
  for (int w = 0; w < kBlock / warpSize; ++w)
    sum += part[w];
  __syncthreads();
  return sum;
}

__device__ __forceinline__ float blockMax(float v, float *part) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    v = fmaxf(v, __shfl_xor(v, offset));
  if (threadIdx.x % warpSize == 0)
    part[threadIdx.x / warpSize] = v;
  __syncthreads();
  float m = part[0];
  for (int w = 1; w < kBlock / warpSize; ++w)
    m = fmaxf(m, part[w]);
  __syncthreads();
  return m;
}

// The stages of a layer in one launch (block()): a block that reads what
// other blocks of the launch write waits until all of them are counted. A
// block is counted by the one wave that wrote all it leaves, after its
// writes: what a wave counts done is in memory only for its own writes. So
// a block's results go through shared memory to its first wave (kHanded of
// them at most). Blocks start in the order of their numbers, a few dozen
// under way at a time, and each stage's come after those it waits for: a
// block that waits keeps others from starting, so none waits for what is
// not about to be there.
constexpr int kHanded = 32;
// A wait this long has met blocks that ran out of order, not slow ones.
constexpr int kSpins = 1 << 22;

// A count that blocks wait for: a field of what *at holds over `base`, to
// reach `ready`.
struct Wait {
  const int32_t *at;
  int base, shift, mask, ready;
};

__device__ __forceinline__ void spinUntil(const Wait &w, int32_t *late) {
  int spins = 0;
  while ((((__hip_atomic_load(w.at, __ATOMIC_RELAXED,
                              __HIP_MEMORY_SCOPE_AGENT) -
            w.base) >>
           w.shift) &
          w.mask) < w.ready)
    if (++spins > kSpins) {
      *late = 1;
      break;
    }
}

// The block's first thread waits for the counts; its other waves sleep at
// the barrier, and then each takes up what the counted blocks wrote.
__device__ __forceinline__ void await(const Wait *waits, int n,
                                      int32_t *late) {
  if (threadIdx.x == 0)
    for (int i = 0; i < n; ++i)
      spinUntil(waits[i], late);
  __syncthreads();
  (void)__hip_atomic_load(waits[0].at, __ATOMIC_ACQUIRE,
                          __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void countDone(int32_t *count, int by = 1) {
  __hip_atomic_fetch_add(count, by, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// The shared expert's gate of token t: the sigmoid of x [T, E] times
// sharedGate [E], which every thread of the block is left holding.
__device__ __forceinline__ float sharedGain(const float *x,
                                            const float *sharedGate, int64_t t,
                                            int64_t E, float *part) {
  float dot = 0.0f;
  for (int64_t e = threadIdx.x; e < E; e += kBlock)
    dot += x[t * E + e] * sharedGate[e];
  dot = blockSum(dot, part);
  return 1.0f / (1.0f + __expf(-dot));
}

// A block a token, a thread an expert: an expert's place among the k is the
// number of experts ahead of it. A block's work is one compute unit's, so
// each thread counts those of its own wave only: the first k of a wave are
// all of it that can be among the k of the token, and as many threads as
// there are such count again among them. The first k threads write the
// token's route. probs, first, firstIds and top are shared memory of kBlock
// each, places of k.
__device__ __forceinline__ void
routeToken(const float *logits, int32_t *ids, float *weights, int64_t t,
           int experts, int k, float scale, float *part, float *probs,
           float *first, float *firstIds, float *top, int32_t *places) {
  const int tid = threadIdx.x;
  const int lane = tid % warpSize, wave = tid / warpSize;
  const bool held = tid < experts;
  const float logit = held ? logits[t * experts + tid] : -INFINITY;

  const float m = blockMax(logit, part);
  float p = held ? __expf(logit - m) : 0.0f;
  p *= 1.0f / blockSum(p, part);
  // Every expert has a place: one whose share is no number is behind all.
  p = p >= 0.0f ? p : 0.0f;
  probs[tid] = p;
  __syncthreads();

  int ahead = 0;
#pragma unroll
  for (int j = 0; j < warpSize; ++j) {
    const float other = probs[wave * warpSize + j];
    ahead += (other > p || (other == p && j < lane)) ? 1 : 0;
  }
  // A wave's first are held in the order of their places, the waves one
  // after another: of two equal shares the one held first is the expert of
  // the lower number. A wave of fewer experts leaves shares below any.
  const int perWave = k < warpSize ? k : warpSize;
  if (lane < perWave)
    first[wave * perWave + lane] = -1.0f;
  if (held && ahead < perWave) {
    first[wave * perWave + ahead] = p;
    firstIds[wave * perWave + ahead] = static_cast<float>(tid);
  }
  __syncthreads();
  const int firsts = kBlock / warpSize * perWave;
  if (tid < firsts) {
    const float mine = first[tid];
    int before = 0;
    for (int j = 0; j < firsts; ++j) {
      const float other = first[j];
      before += (other > mine || (other == mine && j < tid)) ? 1 : 0;
    }
    if (mine >= 0.0f && before < k) {
      places[before] = static_cast<int32_t>(firstIds[tid]);
      top[before] = mine;
    }
  }
  __syncthreads();
  if (tid < k) {
    float picked = 0.0f;
    for (int j = 0; j < k; ++j)
      picked += top[j];
    const float denom = fmaxf(picked, 6.103515625e-5f);
    const float mul = (scale != 0.0f && scale != 1.0f) ? scale : 1.0f;
    weights[t * k + tid] = top[tid] / denom * mul;
    ids[t * k + tid] = places[tid];
  }
}

__global__ void routeKernel(const float *logits, const float *x,
                            const float *sharedGate, int32_t *ids,
                            float *weights, float *gate, int experts, int k,
                            int64_t E, float scale) {
  __shared__ float part[kMaxWaves];
  __shared__ float probs[kBlock];
  __shared__ float first[kBlock];
  __shared__ float firstIds[kBlock];
  __shared__ float top[kBlock];
  __shared__ int32_t places[kBlock];
  const int64_t t = blockIdx.x;
  const float gain = sharedGain(x, sharedGate, t, E, part);
  routeToken(logits, ids, weights, t, experts, k, scale, part, probs, first,
             firstIds, top, places);
  if (threadIdx.x == 0)
    gate[t] = gain;
}

// What a format's dot() reads beside the weights, once a block: the sums of
// the floats that the block's rows all multiply, made by the threads of its
// first row (thread b of a row holds part b), and the format's table.
template <typename Values>
__device__ __forceinline__ Sums shareSums(const Part &held, int b, int perRow,
                                          float (*sums)[kPartSums],
                                          float *table) {
  Sums s = {};
  if (!Values::kSums && Values::kTable == 0)
    return s;
  if (Values::kSums && static_cast<int>(threadIdx.x) < perRow) {
    const Sums mine = sumPart(held);
#pragma unroll
    for (int c = 0; c < kPartSums; ++c)
      sums[b][c] = mine.x[c];
  }
  Values::prepare(table);
  __syncthreads();
  if (Values::kSums) {
#pragma unroll
    for (int c = 0; c < kPartSums; ++c)
      s.x[c] = sums[b][c];
  }
  return s;
}

// The routed experts' rows are read one expert of one token a block, the
// blocks of a launch reading the experts one after another, each from its
// first row to its last. The device delivers one such run of memory faster
// than several read side by side.
//
// Each of the two below is a block of a launch of its own (routed null), or
// of a layer's one launch: then it waits, hands its results to its first
// wave and is counted in *count.

// Block `block` of the expert at `place` among the token's k: kBlock >>
// rowShift rows of its gate and up weights, a thread a part of each. It
// reads the route after `routed`.
template <typename Values>
__device__ __forceinline__ void
expertSwigluRows(const float *x, const uint8_t *gate, const uint8_t *up,
                 const int32_t *ids, float *hidden, int64_t token, int place,
                 int block, int k, int F, int E, int rowShift,
                 float (*partGate)[1], float (*partUp)[1],
                 float (*sums)[kPartSums], float *table, float *handed,
                 const Wait *routed, int32_t *count, int32_t *late) {
  const int tid = threadIdx.x;
  const int perRow = 1 << rowShift, rows = kBlock >> rowShift;
  const int n = block * rows + (tid >> rowShift);
  const int64_t slot = token * k + place;
  const int b = tid & (perRow - 1);
  const int super = b / kSuperParts, part = b % kSuperParts;
  // The floats first: the block's first row sums them while the weights
  // are on their way.
  const float *values = x + token * E + super * kSuperValues;
  const Part held =
      fetchPart(values + Values::first(part), values + Values::second(part));
  if (routed)
    await(routed, 1, late);
  // The grid's last block may hold rows past the weights': they read the
  // last row's, and write nothing.
  const int64_t row = n < F ? n : F - 1;
  const int64_t at =
      ((static_cast<int64_t>(ids[slot]) * F + row) * (E / kSuperValues) +
       super) *
      Values::kSuperBytes;
  const typename Values::Raw rawGate = Values::fetch(gate + at, part);
  const typename Values::Raw rawUp = Values::fetch(up + at, part);
  const Sums s = shareSums<Values>(held, b, perRow, sums, table);
  float g[1], u[1];
  g[0] = Values::dot(rawGate, part, held, s, table);
  u[0] = Values::dot(rawUp, part, held, s, table);
  sumWeightRow<1>(g, perRow, partGate);
  sumWeightRow<1>(u, perRow, partUp);
  const float value = siluf(g[0]) * u[0];
  if (!routed) {
    if (b == 0 && n < F)
      hidden[slot * F + n] = value;
    return;
  }
  if (b == 0)
    handed[tid >> rowShift] = value;
  __syncthreads();
  const int mine = block * rows + tid;
  if (tid < rows && mine < F)
    hidden[slot * F + mine] = handed[tid];
  if (tid == 0)
    countDone(count);
}

// Block `block` of the expert's down weights: kBlock >> rowShift rows, a
// thread a part of one. Each row's product is written times the expert's
// weight. It reads the route after `routed`, and the expert's hidden values
// after `hiddenDone` - its weights are on their way by then.
template <typename Values>
__device__ __forceinline__ void
expertDownRows(const float *hidden, const uint8_t *down, const int32_t *ids,
               const float *weights, float *parts, int64_t token, int place,
               int block, int k, int E, int F, int rowShift,
               float (*partSum)[1], float (*sums)[kPartSums], float *table,
               float *handed, const Wait *routed, const Wait *hiddenDone,
               int32_t *count, int32_t *late) {
  const int tid = threadIdx.x;
  const int perRow = 1 << rowShift, rows = kBlock >> rowShift;
  const int n = block * rows + (tid >> rowShift);
  const int64_t slot = token * k + place;
  const int b = tid & (perRow - 1);
  const int super = b / kSuperParts, part = b % kSuperParts;
  if (routed)
    await(routed, 1, late);
  const int64_t row = n < E ? n : E - 1;
  const int64_t at =
      ((static_cast<int64_t>(ids[slot]) * E + row) * (F / kSuperValues) +
       super) *
      Values::kSuperBytes;
  const typename Values::Raw raw = Values::fetch(down + at, part);
  if (routed)
    await(hiddenDone, 1, late);
  const float *values = hidden + slot * F + super * kSuperValues;
  const Part held =
      fetchPart(values + Values::first(part), values + Values::second(part));
  const float weight = weights[slot];
  const Sums s = shareSums<Values>(held, b, perRow, sums, table);
  float sum[1] = {Values::dot(raw, part, held, s, table)};
  sumWeightRow<1>(sum, perRow, partSum);
  const float value = weight * sum[0];
  if (!routed) {
    if (b == 0 && n < E)
      parts[slot * E + n] = value;
    return;
  }
  if (b == 0)
    handed[tid >> rowShift] = value;
  __syncthreads();
  const int mine = block * rows + tid;
  if (tid < rows && mine < E)
    parts[slot * E + mine] = handed[tid];
  if (tid == 0)
    countDone(count);
}

template <typename Values>
__global__ void expertSwigluKernel(const float *x, const uint8_t *gate,
                                   const uint8_t *up, const int32_t *ids,
                                   float *hidden, int k, int F, int E,
                                   int rowShift) {
  __shared__ float partGate[kMaxWaves][1];
  __shared__ float partUp[kMaxWaves][1];
  __shared__ float sums[kBlock][kPartSums];
  __shared__ float table[Values::kTable + 1];
  expertSwigluRows<Values>(x, gate, up, ids, hidden, blockIdx.z,
                           static_cast<int>(blockIdx.y),
                           static_cast<int>(blockIdx.x), k, F, E, rowShift,
                           partGate, partUp, sums, table, nullptr, nullptr,
                           nullptr, nullptr);
}

template <typename Values>
__global__ void expertDownKernel(const float *hidden, const uint8_t *down,
                                 const int32_t *ids, const float *weights,
                                 float *parts, int k, int E, int F,
                                 int rowShift) {
  __shared__ float partSum[kMaxWaves][1];
  __shared__ float sums[kBlock][kPartSums];
  __shared__ float table[Values::kTable + 1];
  expertDownRows<Values>(hidden, down, ids, weights, parts, blockIdx.z,
                         static_cast<int>(blockIdx.y),
                         static_cast<int>(blockIdx.x), k, E, F, rowShift,
                         partSum, sums, table, nullptr, nullptr, nullptr,
                         nullptr, nullptr);
}

// The stages of one token's layer that are dense products, each as Step.h's
// kernels compute it for one row (productPart, swigluPart).

// Block `block` of x [K] times w [N, K], counted in *count. It reads x
// after the `n` of `waits`.
template <typename Values>
__device__ __forceinline__ void productRows(const float *x, const uint8_t *w,
                                            float *out, int N, int K, int block,
                                            float (*part)[1], float *handed,
                                            const Wait *waits, int waited,
                                            int32_t *late, int32_t *count) {
  const int tid = threadIdx.x;
  const int perRow = K / kValues, rows = kBlock / perRow;
  const int n = block * rows + tid / perRow;
  const int b = tid % perRow;
  if (waited > 0)
    await(waits, waited, late);
  float acc[1] = {};
  if (n < N)
    productPart<Values, 1>(x, w, 1, n, K, perRow, b, acc);
  sumWeightRow<1>(acc, perRow, part);
  if (b == 0)
    handed[tid / perRow] = acc[0];
  __syncthreads();
  const int mine = block * rows + tid;
  if (tid < rows && mine < N)
    out[mine] = handed[tid];
  if (tid == 0)
    countDone(count);
}

// Block `block` of hidden [F] = SiLU(x gate^T) * (x up^T), counted in
// *count as `unit`.
template <typename Values>
__device__ __forceinline__ void
swigluRows(const float *x, const uint8_t *gate, const uint8_t *up,
           float *hidden, int F, int K, int block, float (*partGate)[1],
           float (*partUp)[1], float *handed, int32_t *count, int unit) {
  const int tid = threadIdx.x;
  const int perRow = K / kValues, rows = kBlock / perRow;
  const int n = block * rows + tid / perRow;
  const int b = tid % perRow;
  float g[1] = {}, u[1] = {};
  if (n < F)
    swigluPart<Values, 1>(x, gate, up, 1, n, K, perRow, b, g, u);
  sumWeightRow<1>(g, perRow, partGate);
  sumWeightRow<1>(u, perRow, partUp);
  if (b == 0)
    handed[tid / perRow] = siluf(g[0]) * u[0];
  __syncthreads();
  const int mine = block * rows + tid;
  if (tid < rows && mine < F)
    hidden[mine] = handed[tid];
  if (tid == 0)
    countDone(count, unit);
}

// Block `block` of out [N] = the sum of a row's k terms of parts [k, N],
// first to last, plus gain times what out holds: what Step.h's product()
// leaves with terms, of a product that is there. A thread a row, after the
// `n` of `waits`.
__device__ __forceinline__ void sumRows(const float *parts, const float *gain,
                                        float *out, int N, int k, int block,
                                        const Wait *waits, int n,
                                        int32_t *late) {
  await(waits, n, late);
  const int row = block * kBlock + static_cast<int>(threadIdx.x);
  if (row >= N)
    return;
  const float *terms = parts + row;
  float sum = terms[0];
  for (int j = 1; j < k; ++j)
    sum += terms[static_cast<int64_t>(j) * N];
  out[row] = sum + gain[0] * out[row];
}

// A layer of one token in one launch. Its blocks, in this order: the
// router's rows; the route; the shared expert's hidden rows and its gate,
// which are read while the route is made; the experts' hidden rows, an
// expert after another; the shared expert's down rows; the experts' down
// rows, each expert's waiting for its own hidden rows alone; the layer's
// sum.
//
// *done counts, over its base, the router's blocks and the route by one and
// the shared expert's hidden blocks and gate by kSharedUnit: two counts,
// which different blocks wait for. The other counts are the launch's own
// (Block::counts) - the hidden blocks of each expert, all their down blocks,
// the shared expert's down blocks: the route sets them to 0, and every block
// that reads or counts one waits for the route.
constexpr int kSharedShift = 8;
constexpr int kSharedUnit = 1 << kSharedShift;

struct BlockArgs {
  Block at;
  int32_t *done, *late;
  int base;
  int experts, k, E, F, Fs;
  float scale;
  bool routerHalf; // the router is BF16, not F32
  // Blocks of the router, of the shared expert's hidden rows and down rows,
  // and of one expert's hidden rows and down rows.
  int routerBlocks, sharedBlocks, sharedDownBlocks, swigluBlocks, downBlocks;
};

constexpr int maxOf(int a, int b) { return a > b ? a : b; }

template <typename GateUp, typename Down>
__global__ void __launch_bounds__(kBlock) blockKernel(BlockArgs a) {
  __shared__ float sums[kBlock][kPartSums];
  __shared__ float table[maxOf(GateUp::kTable, Down::kTable) + 1];
  __shared__ float partA[kMaxWaves][1];
  __shared__ float partB[kMaxWaves][1];
  __shared__ float handed[kHanded];
  __shared__ int32_t places[kHanded];
  const Block &at = a.at;
  const int tid = threadIdx.x;
  int block = static_cast<int>(blockIdx.x);
  int32_t *hiddenCounts = at.counts, *downCount = at.counts + a.k;
  int32_t *sharedDownCount = downCount + 1;
  const Wait routerDone = {a.done, a.base, 0, kSharedUnit - 1, a.routerBlocks};
  const Wait routed = {a.done, a.base, 0, kSharedUnit - 1, a.routerBlocks + 1};
  if (block < a.routerBlocks) {
    const uint8_t *router = static_cast<const uint8_t *>(at.router);
    if (a.routerHalf)
      productRows<BF16Values>(at.x, router, at.logits, a.experts, a.E, block,
                              partA, handed, nullptr, 0, nullptr, a.done);
    else
      productRows<F32Values>(at.x, router, at.logits, a.experts, a.E, block,
                             partA, handed, nullptr, 0, nullptr, a.done);
    return;
  }
  block -= a.routerBlocks;
  if (block == 0) {
    await(&routerDone, 1, a.late);
    float *scratch = &sums[0][0];
    routeToken(at.logits, at.ids, at.weights, 0, a.experts, a.k, a.scale,
               &partA[0][0], scratch, scratch + kBlock, scratch + 2 * kBlock,
               scratch + 3 * kBlock, places);
    if (tid < a.k)
      hiddenCounts[tid] = 0;
    if (tid == 0) {
      *downCount = 0;
      *sharedDownCount = 0;
      countDone(a.done);
    }
    return;
  }
  block -= 1;
  if (block < a.sharedBlocks) {
    swigluRows<Q8_0Values>(at.x, static_cast<const uint8_t *>(at.sharedIn),
                           static_cast<const uint8_t *>(at.sharedUp),
                           at.sharedHidden, a.Fs, a.E, block, partA, partB,
                           handed, a.done, kSharedUnit);
    return;
  }
  block -= a.sharedBlocks;
  if (block == 0) {
    // The shared expert's gate, counted with its hidden rows: what it reads
    // has not been read, and the route does not wait for it.
    const float gain =
        sharedGain(at.x, at.sharedGate, 0, a.E, &partA[0][0]);
    if (tid == 0) {
      at.gain[0] = gain;
      countDone(a.done, kSharedUnit);
    }
    return;
  }
  block -= 1;
  if (block < a.k * a.swigluBlocks) {
    const int place = block / a.swigluBlocks;
    expertSwigluRows<GateUp>(
        at.x, static_cast<const uint8_t *>(at.gate),
        static_cast<const uint8_t *>(at.up), at.ids, at.hidden, 0, place,
        block % a.swigluBlocks, a.k, a.F, a.E,
        __builtin_ctz(a.E / kPartValues), partA, partB, sums, table, handed,
        &routed, hiddenCounts + place, a.late);
    return;
  }
  block -= a.k * a.swigluBlocks;
  if (block < a.sharedDownBlocks) {
    const Wait waits[2] = {
        routed, {a.done, a.base, kSharedShift, ~0, a.sharedBlocks + 1}};
    productRows<Q8_0Values>(at.sharedHidden,
                            static_cast<const uint8_t *>(at.sharedDown),
                            at.out, a.E, a.Fs, block, partA, handed, waits, 2,
                            a.late, sharedDownCount);
    return;
  }
  block -= a.sharedDownBlocks;
  if (block < a.k * a.downBlocks) {
    const int place = block / a.downBlocks;
    const Wait hiddenDone = {hiddenCounts + place, 0, 0, ~0, a.swigluBlocks};
    expertDownRows<Down>(at.hidden, static_cast<const uint8_t *>(at.down),
                         at.ids, at.weights, at.parts, 0, place,
                         block % a.downBlocks, a.k, a.E, a.F,
                         __builtin_ctz(a.F / kPartValues), partA, sums, table,
                         handed, &routed, &hiddenDone, downCount, a.late);
    return;
  }
  block -= a.k * a.downBlocks;
  const Wait waits[3] = {routed,
                         {downCount, 0, 0, ~0, a.k * a.downBlocks},
                         {sharedDownCount, 0, 0, ~0, a.sharedDownBlocks}};
  sumRows(at.parts, at.gain, at.out, a.E, a.k, block, waits, 3, a.late);
}

bool held(uint32_t type) {
  return type == kQ4_K || type == kQ5_K || type == kQ6_K || type == kIQ4_XS;
}

bool powerOfTwo(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

int shiftOf(int64_t v) {
  int shift = 0;
  while ((int64_t{1} << shift) < v)
    ++shift;
  return shift;
}

int64_t blocksOf(int64_t rows, int64_t perRow) {
  const int64_t held = kBlock / perRow;
  return (rows + held - 1) / held;
}

template <typename Values>
void launchSwiglu(hipStream_t s, const float *x, const void *gate,
                  const void *up, const int32_t *ids, float *hidden, int64_t T,
                  int64_t k, int64_t F, int64_t E) {
  const int64_t perRow = E / kPartValues;
  hipLaunchKernelGGL((expertSwigluKernel<Values>),
                     dim3(static_cast<unsigned>(blocksOf(F, perRow)),
                          static_cast<unsigned>(k), static_cast<unsigned>(T)),
                     dim3(kBlock), 0, s, x,
                     static_cast<const uint8_t *>(gate),
                     static_cast<const uint8_t *>(up), ids, hidden,
                     static_cast<int>(k), static_cast<int>(F),
                     static_cast<int>(E), shiftOf(perRow));
}

template <typename Values>
void launchDown(hipStream_t s, const float *hidden, const void *down,
                const int32_t *ids, const float *weights, float *parts,
                int64_t T, int64_t k, int64_t E, int64_t F) {
  const int64_t perRow = F / kPartValues;
  hipLaunchKernelGGL((expertDownKernel<Values>),
                     dim3(static_cast<unsigned>(blocksOf(E, perRow)),
                          static_cast<unsigned>(k), static_cast<unsigned>(T)),
                     dim3(kBlock), 0, s, hidden,
                     static_cast<const uint8_t *>(down), ids, weights,
                     parts, static_cast<int>(k), static_cast<int>(E),
                     static_cast<int>(F), shiftOf(perRow));
}

template <typename GateUp>
void launchBlock(hipStream_t s, const BlockArgs &a, uint32_t downType,
                 unsigned grid) {
  switch (downType) {
  case kQ4_K:
    hipLaunchKernelGGL((blockKernel<GateUp, Q4KValues>), dim3(grid),
                       dim3(kBlock), 0, s, a);
    break;
  case kQ5_K:
    hipLaunchKernelGGL((blockKernel<GateUp, Q5KValues>), dim3(grid),
                       dim3(kBlock), 0, s, a);
    break;
  case kQ6_K:
    hipLaunchKernelGGL((blockKernel<GateUp, Q6KValues>), dim3(grid),
                       dim3(kBlock), 0, s, a);
    break;
  default:
    hipLaunchKernelGGL((blockKernel<GateUp, IQ4XSValues>), dim3(grid),
                       dim3(kBlock), 0, s, a);
    break;
  }
}

} // namespace

bool routes(uint32_t gateUpType, uint32_t downType, int64_t experts, int64_t k,
            int64_t E, int64_t F) {
  if (!held(gateUpType) || !held(downType))
    return false;
  if (experts <= 0 || experts > kBlock || k <= 0 || k > experts)
    return false;
  if (E <= 0 || F <= 0 || E % kSuperValues != 0 || F % kSuperValues != 0)
    return false;
  // A row's threads are a power of two of them within one block.
  const int64_t perRow = E / kPartValues, perDown = F / kPartValues;
  return powerOfTwo(perRow) && perRow <= kBlock && powerOfTwo(perDown) &&
         perDown <= kBlock;
}

hipError_t route(hipStream_t s, const float *logits, const float *x,
                 const float *sharedGate, int32_t *ids, float *weights,
                 float *gate, int64_t T, int64_t experts, int64_t k, int64_t E,
                 float scale) {
  if (T <= 0 || experts <= 0 || experts > kBlock || k <= 0 || k > experts)
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  hipLaunchKernelGGL(routeKernel, dim3(static_cast<unsigned>(T)), dim3(kBlock),
                     0, s, logits, x, sharedGate, ids, weights, gate,
                     static_cast<int>(experts), static_cast<int>(k), E, scale);
  return hipGetLastError();
}

hipError_t expertSwiglu(hipStream_t s, const float *x, const void *gate,
                        const void *up, uint32_t type, const int32_t *ids,
                        float *hidden, int64_t T, int64_t k, int64_t F,
                        int64_t E) {
  if (T <= 0 || !routes(type, type, k, k, E, F))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  switch (type) {
  case kQ4_K:
    launchSwiglu<Q4KValues>(s, x, gate, up, ids, hidden, T, k, F, E);
    break;
  case kQ5_K:
    launchSwiglu<Q5KValues>(s, x, gate, up, ids, hidden, T, k, F, E);
    break;
  case kQ6_K:
    launchSwiglu<Q6KValues>(s, x, gate, up, ids, hidden, T, k, F, E);
    break;
  default:
    launchSwiglu<IQ4XSValues>(s, x, gate, up, ids, hidden, T, k, F, E);
    break;
  }
  return hipGetLastError();
}

hipError_t expertDown(hipStream_t s, const float *hidden, const void *down,
                      uint32_t type, const int32_t *ids, const float *weights,
                      float *parts, int64_t T, int64_t k, int64_t E,
                      int64_t F) {
  if (T <= 0 || !routes(type, type, k, k, E, F))
    return hipErrorInvalidValue;
  (void)hipGetLastError();
  switch (type) {
  case kQ4_K:
    launchDown<Q4KValues>(s, hidden, down, ids, weights, parts, T, k, E, F);
    break;
  case kQ5_K:
    launchDown<Q5KValues>(s, hidden, down, ids, weights, parts, T, k, E, F);
    break;
  case kQ6_K:
    launchDown<Q6KValues>(s, hidden, down, ids, weights, parts, T, k, E, F);
    break;
  default:
    launchDown<IQ4XSValues>(s, hidden, down, ids, weights, parts, T, k, E, F);
    break;
  }
  return hipGetLastError();
}

bool blocks(uint32_t routerType, uint32_t sharedType, uint32_t sharedDownType,
            uint32_t gateUpType, uint32_t downType, int64_t experts, int64_t k,
            int64_t E, int64_t F, int64_t Fs) {
  if (!routes(gateUpType, downType, experts, k, E, F) || k > kHanded)
    return false;
  if ((routerType != kF32 && routerType != kBF16) || sharedType != kQ8_0 ||
      sharedDownType != kQ8_0 || !reads(routerType, E) || !reads(kQ8_0, Fs))
    return false;
  // Every block that is counted hands its rows to one wave, and the router's
  // count stays below the shared expert's unit.
  return kBlock / (E / kValues) <= kHanded &&
         kBlock / (Fs / kValues) <= kHanded &&
         kBlock / (E / kPartValues) <= kHanded &&
         kBlock / (F / kPartValues) <= kHanded && E <= INT32_MAX / kBlock &&
         blocksOf(experts, E / kValues) + 1 < kSharedUnit;
}

int64_t blockCount(int64_t experts, int64_t E, int64_t Fs) {
  return blocksOf(experts, E / kValues) + 1 +
         kSharedUnit * (blocksOf(Fs, E / kValues) + 1);
}

hipError_t block(hipStream_t s, const Block &at, uint32_t routerType,
                 uint32_t gateUpType, uint32_t downType, int32_t *done,
                 int64_t base, int32_t *late, int64_t experts, int64_t k,
                 int64_t E, int64_t F, int64_t Fs, float scale) {
  if (!blocks(routerType, kQ8_0, kQ8_0, gateUpType, downType, experts, k, E, F,
              Fs) ||
      base < 0 || base > INT32_MAX - blockCount(experts, E, Fs))
    return hipErrorInvalidValue;
  BlockArgs a;
  a.routerHalf = routerType == kBF16;
  a.at = at;
  a.done = done;
  a.late = late;
  a.base = static_cast<int>(base);
  a.experts = static_cast<int>(experts);
  a.k = static_cast<int>(k);
  a.E = static_cast<int>(E);
  a.F = static_cast<int>(F);
  a.Fs = static_cast<int>(Fs);
  a.scale = scale;
  a.routerBlocks = static_cast<int>(blocksOf(experts, E / kValues));
  a.sharedBlocks = static_cast<int>(blocksOf(Fs, E / kValues));
  a.sharedDownBlocks = static_cast<int>(blocksOf(E, Fs / kValues));
  a.swigluBlocks = static_cast<int>(blocksOf(F, E / kPartValues));
  a.downBlocks = static_cast<int>(blocksOf(E, F / kPartValues));
  const unsigned grid = static_cast<unsigned>(
      a.routerBlocks + 1 + a.sharedBlocks + 1 + k * a.swigluBlocks +
      a.sharedDownBlocks + k * a.downBlocks + (E + kBlock - 1) / kBlock);
  (void)hipGetLastError();
  switch (gateUpType) {
  case kQ4_K:
    launchBlock<Q4KValues>(s, a, downType, grid);
    break;
  case kQ5_K:
    launchBlock<Q5KValues>(s, a, downType, grid);
    break;
  case kQ6_K:
    launchBlock<Q6KValues>(s, a, downType, grid);
    break;
  default:
    launchBlock<IQ4XSValues>(s, a, downType, grid);
    break;
  }
  return hipGetLastError();
}

} // namespace hipep::gguf::step
