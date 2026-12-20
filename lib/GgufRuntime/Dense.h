/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Products of many tokens with a dense weight, and the hyper-connection
// mixer built on them. Activations are binary16 rows, so a product reads them
// as they are and needs no quantized copy; each lane of a block dequantizes
// one weight row (WmmaProduct.h). Each launcher clears HIP's last error before
// its launches and returns hipGetLastError() after them.

#ifndef HIPEP_GGUF_DENSE_H
#define HIPEP_GGUF_DENSE_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::dense {

// Whether product() reads a weight of this GGML type with K values a row on
// this device.
bool reads(uint32_t wType, int64_t K);

// Whether the mixer below runs on this device for these shapes: hc streams of
// E values, a low-rank width of lowRank.
bool mixes(int64_t hc, int64_t E, int64_t lowRank);

// out [T, N] = act [T, K] * w^T for a weight w [N, K] that reads() holds for;
// act is binary16, out F32.
hipError_t product(hipStream_t s, const void *act, const void *w,
                   uint32_t wType, float *out, int64_t T, int64_t N, int64_t K);

// hidden [T, F] = SiLU(act gate^T) * (act up^T) for weights gate and up
// [F, K] of one type that reads() holds for; act and hidden are binary16.
hipError_t swiglu(hipStream_t s, const void *act, const void *gate,
                  const void *up, uint32_t wType, void *hidden, int64_t T,
                  int64_t F, int64_t K);

// res [T, hc, E] += block [T, E] * injw [T, hc], then the grouped RMSNorm of
// the new streams (gain row s of gamma [hc, E] for stream s) as binary16 into
// xn [T, hc, E].
hipError_t postMixNorm(hipStream_t s, float *res, const float *block,
                       const float *injw, const float *gamma, void *xn,
                       int64_t T, int64_t hc, int64_t E, float eps);

// A mixer's low-rank product: column c of xn [T, K] * w^T, w [N, K] Q8_0,
// times `scale`, is SiLU'd into lo [T, lowRank] (binary16) for c < lowRank and
// made 2 * sigmoid into injw [T, N - lowRank] (F32) past it. `scratch` holds
// hcDownScratch() floats.
int64_t hcDownScratch(int64_t T, int64_t K, int64_t lowRank);
hipError_t hcDown(hipStream_t s, const void *xn, const void *w, void *lo,
                  float *injw, float *scratch, int64_t T, int64_t K, int64_t N,
                  int64_t lowRank, float scale);

// A mixer's gate and stream mix: gate [T, hc * E] = lo [T, lowRank] * w^T for
// w [hc * E, lowRank] Q8_0, never stored; out [T, E] = mean over the streams
// of xn * sigmoid(gate), as F32 and as binary16 (out16).
hipError_t hcUpMix(hipStream_t s, const void *lo, const void *w, const void *xn,
                   float *out, void *out16, int64_t T, int64_t hc, int64_t E,
                   int64_t lowRank);

} // namespace hipep::gguf::dense

#endif // HIPEP_GGUF_DENSE_H
