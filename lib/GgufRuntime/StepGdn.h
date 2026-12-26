/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The gated delta rule of a pass of a few rows, with a state that is read
// and not written.
//
// The rule's state, a matrix [D, D] per value head, is megabytes a layer. A
// token's rule reads all of it and, as the recurrence
//
//   S_t = a_t S_{t-1} + d_t k_t^T,  d_t = b_t (v_t - a_t S_{t-1} k_t)
//
// is written, changes all of it: as many megabytes stored as loaded, every
// token, by a step whose time is the memory it moves. But a token changes the
// state by one product of two vectors. So the state here stays as it was at
// its base, with a log of the terms since: the decay a_j, the vector d_j and
// the key k_j of each token after the base. With C_j the product of the
// decays after term j (through a_t) and G of all of them,
//
//   a_t S_{t-1} x = G (S_0 x) + sum_j C_j d_j (k_j . x)
//
// needs the base's rows' products with k_t and q_t, as the recurrence does,
// and a few numbers per term. A token stores one float per row. gdnFold()
// makes a new base of a base and its log, once in kLogTerms tokens.
//
// A speculative pass costs nothing to undo: its terms are the log's last, and
// the caller keeps as many as it accepts.
//
// gdnRule() is also the rule's surroundings, each of them a launch otherwise:
// the causal convolution of q, k and v, the norms of q and k, the gates, and
// the gated norm of the output.
//
// Each launcher clears HIP's last error before its launch and returns
// hipGetLastError() after it.

#ifndef HIPEP_GGUF_STEPGDN_H
#define HIPEP_GGUF_STEPGDN_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::step {

// Terms a log holds at most.
constexpr int64_t kLogTerms = 16;

// A state's log: delta [Hv, kLogTerms, D], keys [Hk, kLogTerms, D] and decay
// [Hv, kLogTerms]. A token's term is whole cache lines of each.
struct GdnLog {
  float *delta = nullptr;
  float *keys = nullptr;
  float *decay = nullptr;
};
inline int64_t gdnDeltaFloats(int64_t Hv, int64_t D) {
  return Hv * kLogTerms * D;
}
inline int64_t gdnKeyFloats(int64_t Hk, int64_t D) {
  return Hk * kLogTerms * D;
}
inline int64_t gdnDecayFloats(int64_t Hv) { return Hv * kLogTerms; }

// Whether gdnRule() and gdnFold() run a rule of Hk key heads and Hv value
// heads of D values, after a convolution of `taps` taps.
bool rules(int64_t Hk, int64_t Hv, int64_t D, int64_t taps);

// T rows of the rule, one after another. proj [T, width] is a row's fused
// projection: q [Hk, D], k [Hk, D] and v [Hv, D], which go through the
// causal convolution (conv [C, taps] over window [taps - 1, C] and the rows)
// and SiLU, then z [Hv, D]. gates [T, 2 * Hv] are the rows' beta, then decay,
// as projected. state [Hv, D, D] is the base, and the log holds
// (count ? *count : 0) + base terms after it; the rows' terms are appended
// (the caller counts them), at most kLogTerms in all. y [T, Hv * D] is the
// rule's output through its RMS norm (weight [D]) times sigmoid(z).
//
// The window moves on by the rows unless pendingRows [T, C] is given: it
// then gets the rows' q, k and v as projected, and the window stays. Such a
// pass may be cut in two: its later launch says how many of its rows ran
// `before`, and finds theirs ahead of its pendingRows.
hipError_t gdnRule(hipStream_t s, const float *proj, const float *gates,
                   float *window, const float *conv, float *pendingRows,
                   const float *state, GdnLog log, const int32_t *count,
                   int64_t base, const float *aLog, const float *dtBias,
                   const float *weight, float *y, int64_t T, int64_t before,
                   int64_t Hk, int64_t Hv, int64_t D, int64_t taps, float eps);

// folded [Hv, D, D] (which may be state): the state after the log's first
// `count` terms.
hipError_t gdnFold(hipStream_t s, const float *state, float *folded, GdnLog log,
                   int64_t count, int64_t Hk, int64_t Hv, int64_t D);

} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEPGDN_H
