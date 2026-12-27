/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Products of the few rows of a one-token step or of a drafted round's pass
// with a dense weight. Such a pass reads every weight once and computes next
// to nothing with it, so what it takes is what the weights' bytes take to
// arrive: a thread here holds 32 values of one weight row, or of two, issues
// their loads together, and multiplies every row of the pass with them
// (StepWeights.h).
// The rows are F32 as they are - nothing is quantized first.
//
// A row's sums are the same whatever the number of rows beside it: a token of
// a pass has the result it has alone. Each launcher clears HIP's last error
// before its launch and returns hipGetLastError() after it.

#ifndef HIPEP_GGUF_STEP_H
#define HIPEP_GGUF_STEP_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::step {

// The most rows of a pass.
constexpr int64_t kRows = 8;

// Whether product() and swiglu() read a weight of this GGML type with K
// values a row.
bool reads(uint32_t wType, int64_t K);

// out [T, N] = x [T, K] * w^T for a weight w [N, K] that reads() holds for,
// or, with `bases` terms base [T, bases, N] and gain [T], the sum of a row's
// terms plus gain times that. T <= kRows.
hipError_t product(hipStream_t s, const float *x, const void *w, uint32_t wType,
                   float *out, int64_t T, int64_t N, int64_t K,
                   const float *base = nullptr, int64_t bases = 0,
                   const float *gain = nullptr);

// out [t, i] = row t of x [T, K] times row ids [t, i] of a weight w that
// reads() holds for, for i < min(count [t], cap): the value product() leaves
// for that row of the weight and that row of x. ids [T, cap], count [T] and
// out [T, cap] are device memory.
hipError_t rows(hipStream_t s, const float *x, const void *w, uint32_t wType,
                const int32_t *ids, const int32_t *count, float *out,
                int64_t cap, int64_t K, int64_t T = 1);

// hidden [T, F] = SiLU(x gate^T) * (x up^T) for weights gate and up [F, K] of
// one type that reads() holds for. T <= kRows.
hipError_t swiglu(hipStream_t s, const float *x, const void *gate,
                  const void *up, uint32_t wType, float *hidden, int64_t T,
                  int64_t F, int64_t K);

} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEP_H
