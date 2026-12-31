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

// out [T, N] = act [T, K] * w^T for a weight w [N, K] that reads() holds for,
// or a halfCopy() of one (wType kF16); act is binary16, out binary16
// (saturated) when outHalf, else F32.
hipError_t product(hipStream_t s, const void *act, const void *w,
                   uint32_t wType, void *out, bool outHalf, int64_t T,
                   int64_t N, int64_t K);

// product() makes binary16 of an unquantized weight (F32, BF16) a value at a
// time, each time it reads one: several times the work of the product
// itself. halves() tells those types, and halfCopy() writes the `count`
// values of such a weight once as the binary16 the product would make of
// them, for product() to read in its place: the same values, so the same
// products.
bool halves(uint32_t wType);
hipError_t halfCopy(hipStream_t s, const void *w, uint32_t wType, void *out,
                    int64_t count);

// hidden [T, F] = SiLU(act gate^T) * (act up^T) for weights gate and up
// [F, K] of one type that reads() holds for; act and hidden are binary16.
hipError_t swiglu(hipStream_t s, const void *act, const void *gate,
                  const void *up, uint32_t wType, void *hidden, int64_t T,
                  int64_t F, int64_t K);

// The streams of many tokens pass through memory at every block, so between
// the mixers they are kept in half the bytes: `unit` [T, hc, E], each
// stream's row over its RMS in binary16, and `scale` [T, hc], the RMS.
//
// streams += block [T, E] * injw [T, hc], then the grouped RMSNorm of the new
// streams (gain row s of gamma [hc, E] for stream s) as binary16 into
// xn [T, hc, E]. The streams are read from res [T, hc, E] (F32), or from unit
// and scale when res is null, and written to unit and scale; block is
// binary16 when blockHalf, else F32.
hipError_t postMixNorm(hipStream_t s, const float *res, void *unit,
                       float *scale, const void *block, bool blockHalf,
                       const float *injw, const float *gamma, void *xn,
                       int64_t T, int64_t hc, int64_t E, float eps);

// res [T, hc, E] = unit * scale.
hipError_t streamRows(hipStream_t s, const void *unit, const float *scale,
                      float *res, int64_t T, int64_t hc, int64_t E);

// A mixer's low-rank product: column c of xn [T, K] * w^T, w [N, K] Q8_0,
// times `scale`, is SiLU'd into lo [T, lowRank] (binary16) for c < lowRank and
// made 2 * sigmoid into injw [T, N - lowRank] (F32) past it. `scratch` holds
// hcDownScratch() floats.
int64_t hcDownScratch(int64_t T, int64_t K, int64_t lowRank);
hipError_t hcDown(hipStream_t s, const void *xn, const void *w, void *lo,
                  float *injw, float *scratch, int64_t T, int64_t K, int64_t N,
                  int64_t lowRank, float scale);

// A mixer's gate and stream mix: gate [T, hc * E] = lo [T, lowRank] * w^T for
// w [hc * E, lowRank] Q8_0, never stored; the mean over the streams of
// xn * sigmoid(gate) is written as binary16 to out16 [T, E] and, unless out
// is null, as F32 to out.
hipError_t hcUpMix(hipStream_t s, const void *lo, const void *w, const void *xn,
                   float *out, void *out16, int64_t T, int64_t hc, int64_t E,
                   int64_t lowRank);

// hcDown() of a step of a chain of rows, its first launch shared with
// hcUpMix() of the step before it: lo [Tup, lowRank] and xnUp [Tup, hc, E]
// into out16 [Tup, E] for the gate weight wUp. The low-rank product of a few
// hundred rows is too few blocks to fill the device, and the gate product's
// run beside them. lo is read by that launch and written after it, so the
// two steps share one; Tup may be 0.
hipError_t hcDownWithUpMix(hipStream_t s, const void *xn, const void *w,
                           void *lo, float *injw, float *scratch, int64_t T,
                           int64_t K, int64_t N, int64_t lowRank, float scale,
                           const void *wUp, const void *xnUp, void *out16,
                           int64_t Tup, int64_t hc, int64_t E);

} // namespace hipep::gguf::dense

#endif // HIPEP_GGUF_DENSE_H
