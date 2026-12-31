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

// Several products of the same rows, each weight's as product()'s, in one
// launch. The rows of many tokens pass through memory once for all of the
// weights; in a launch of its own a weight of few rows waits for them again,
// several times as long as its arithmetic takes. fuses() tells the weights
// it takes: those product() reads as they lie (Q8_0, kQ8_0Rows, a
// halfCopy()), and that together stay near - every 128 rows read them all,
// and weights that stream from memory are faster a launch each.
//
// With `up` the weight is a SwiGLU's gate, Q8_0 in either layout, `up` its
// other weight and N their rows: out is swiglu()'s hidden, binary16.
struct Product {
  const void *w;
  uint32_t wType;
  void *out;
  bool outHalf;
  int64_t N;
  const void *up = nullptr;
};
constexpr int kMaxProducts = 5;
bool fuses(const Product *parts, int count, int64_t K);
hipError_t products(hipStream_t s, const void *act, const Product *parts,
                    int count, int64_t T, int64_t K);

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

// res [T, hc, E] = unit * scale.
hipError_t streamRows(hipStream_t s, const void *unit, const float *scale,
                      float *res, int64_t T, int64_t hc, int64_t E);

// A mixer of hc streams of E values: the gains of its norm, gamma [hc, E];
// its low-rank weight, down [N, hc * E] Q8_0, whose product is scaled by
// downScale; its gate weight, up [hc * E, lowRank] Q8_0; and scratch of
// hcDownScratch() floats for the rows of one low-rank product.
struct Mixer {
  const float *gamma;
  const void *down;
  const void *up;
  float *scratch;
  int64_t hc, E, N, lowRank;
  float eps, downScale;
};
int64_t hcDownScratch(int64_t T, int64_t K, int64_t lowRank);

// The rows of a mixer's three stages; a stage of no rows (T = 0) is left out.
//
// The post-mix: streams += block [T, E] * injw [T, hc], then the grouped
// RMSNorm of the new streams (gain row s for stream s) as binary16 into
// xn [T, hc, E]. The streams are read from res [T, hc, E] (F32), or from unit
// and scale when res is null, and written to unit and scale; block is
// binary16 when blockHalf, else F32.
struct PostMixRows {
  const float *res;
  void *unit;
  float *scale;
  const void *block;
  bool blockHalf;
  const float *injw;
  void *xn;
  int64_t T;
};
// The low-rank product: column c of xn [T, hc * E] * down^T, scaled, is
// SiLU'd into lo [T, lowRank] (binary16) for c < lowRank and made
// 2 * sigmoid into injw [T, N - lowRank] (F32) past it.
struct DownRows {
  const void *xn;
  void *lo;
  float *injw;
  int64_t T;
};
// The gate and the stream mix: gate [T, hc * E] = lo [T, lowRank] * up^T,
// never stored; the mean over the streams of xn * sigmoid(gate) is written
// as binary16 to out16 [T, E] and, unless out is null, as F32 to out.
struct UpMixRows {
  const void *lo;
  const void *xn;
  float *out;
  void *out16;
  int64_t T;
};

// The three stages, each over rows of its own, their blocks in one launch;
// what the low-rank product leaves in lo and injw is written by a second
// launch after it, so a gate product of the same call reads the lo of
// before. A stream's launches run one after another, and each stage alone
// leaves part of the device idle - the low-rank product of a few hundred
// rows is few blocks, the post-mix waits for memory - so a chain of steps
// gives a call the post-mix of one step, the low-rank product of the step
// before it and the gate product of the step before that.
hipError_t mixerStep(hipStream_t s, const Mixer &m, const PostMixRows &post,
                     const DownRows &down, const UpMixRows &up);

} // namespace hipep::gguf::dense

#endif // HIPEP_GGUF_DENSE_H
