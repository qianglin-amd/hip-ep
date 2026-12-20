/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The routed experts of a micro-batch of many tokens as grouped products. A
// route is a (token, slot) pair, index token * kUsed + slot. The routes of
// each expert are cut into records of at most 128, and a record is one dense
// product: its routes' activation rows, as binary16, against the expert's
// weights, dequantized to binary16 in registers, accumulated in binary32.
//
//   gate, up:  hidden[route] = silu(gate[e] x[token]) * (up[e] x[token])
//   down:      projected[route] = down[e] hidden[route]
//   combine:   out[token] = sum_slot weight[route] * projected[route]
//                           + shared[token] * sigmoid(x[token] . wGate)
//
// Weights are the GGUF's expert tensors, [K, N, nExpert] of a K-quant type:
// row (e, n) starts at (e * N + n) * K / 256 blocks.

#ifndef HIPEP_GGUF_MOE_H
#define HIPEP_GGUF_MOE_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::moe {

// Whether the device and the layer's expert tensors (GGML types; gate and up
// [E, F, nExpert], down [F, E, nExpert]) have grouped products.
bool supported(uint32_t gateType, uint32_t upType, uint32_t downType, int64_t E,
               int64_t F, int64_t nExpert);

// The records T tokens can need, and the int32 values `records` holds for
// them.
int64_t maxRecords(int64_t T, int64_t kUsed, int64_t nExpert);
int64_t recordValues(int64_t T, int64_t kUsed, int64_t nExpert);

// y [n] binary16 = x [n], saturated; n a multiple of 8.
hipError_t toHalf(hipStream_t s, const float *x, void *y, int64_t n);
// y [n] = x [n] binary16; n a multiple of 8.
hipError_t toFloat(hipStream_t s, const void *x, float *y, int64_t n);

// From ids [T, kUsed]: rows [nExpert, rowStride], each expert's routes in
// ascending order, counts [nExpert], and the records behind their count.
hipError_t group(hipStream_t s, const int32_t *ids, int32_t *rows,
                 int32_t *counts, int32_t *records, int64_t T, int64_t kUsed,
                 int64_t nExpert, int64_t rowStride);

// hidden [T * kUsed, F] binary16 from x [T, E] binary16.
hipError_t gateUp(hipStream_t s, const void *x, const void *gate,
                  const void *up, uint32_t type, const int32_t *rows,
                  const int32_t *records, void *hidden, int64_t T,
                  int64_t kUsed, int64_t nExpert, int64_t F, int64_t E,
                  int64_t rowStride);

// projected [T * kUsed, E] binary16 from hidden [T * kUsed, F] binary16.
hipError_t down(hipStream_t s, const void *hidden, const void *w, uint32_t type,
                const int32_t *rows, const int32_t *records, void *projected,
                int64_t T, int64_t kUsed, int64_t nExpert, int64_t E, int64_t F,
                int64_t rowStride);

// out [T, E] from projected [T * kUsed, E] binary16, weights [T, kUsed], the
// shared expert's output shared [T, E] and its gate wGate [E] over x [T, E]
// binary16. shared and out are binary16 when sharedHalf and outHalf, else
// F32.
hipError_t combine(hipStream_t s, const void *x, const float *wGate,
                   const void *projected, const float *weights,
                   const void *shared, bool sharedHalf, void *out, bool outHalf,
                   int64_t T, int64_t kUsed, int64_t E);

} // namespace hipep::gguf::moe

#endif // HIPEP_GGUF_MOE_H
