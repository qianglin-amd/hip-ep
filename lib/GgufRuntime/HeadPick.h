/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The token of a row's largest logit without a read of the output head.
//
// The head is a quarter of what a one-token step reads from memory, and a
// greedy step wants one number of it. A sketch of the head, two bits a
// weight, bounds every token's logit; the few tokens whose bound reaches the
// best one are then scored with their own rows of the head, as the head's
// product scores them, and the largest of those is the pick.
//
// The sketch is of the head in a rotated basis: a row's values, each with a
// fixed sign, through a Walsh-Hadamard transform. A logit is the same there,
// and neither a row nor the input keeps a value that outweighs the others,
// so what the two bits leave out of a logit is a sum of thousands of small
// terms of either sign: normal, with a deviation the sketch holds per row
// (RowError) and the input adds its own to. A token is kept when its logit
// could be the largest within kSigma deviations either way. A pick differs
// from the head's only if the two tokens' errors together pass 2 * kSigma of
// their deviations against each other, at least kSigma * sqrt(2) of the
// difference's: once in 10^17 picks at six.
//
// Each launcher clears HIP's last error before its launch and returns
// hipGetLastError() after it.

#ifndef HIPEP_GGUF_HEADPICK_H
#define HIPEP_GGUF_HEADPICK_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::head {

// Deviations of a logit's estimate that its bounds are apart from it.
constexpr float kSigma = 6.0f;
// The same for tokens that are a guess to be checked (a drafter's): a token
// among a row's best is then left out once in tens of thousands of rows,
// and far fewer tokens are scored.
constexpr float kDraftSigma = 2.0f;
// Bits of an input value's magnitude.
constexpr int kPlanes = 4;
// Tokens scored at most; a pick with more is the caller's to make by the
// head (Pick::count tells).
constexpr int64_t kCandidates = 8192;
// Rows of a pass screened at once at most.
constexpr int64_t kRows = 8;

// Whether a head [V, E] of this GGML type has a sketch.
bool sketched(uint32_t type, int64_t V, int64_t E);

// A plane of the sketch: a word per 32 values of a token's row.
inline int64_t sketchWords(int64_t V, int64_t E) { return V * (E / 32); }
// Per token: what its estimate is scaled by, then the deviation of the
// estimate per unit of the input's norm and per unit of the norm of what the
// input's bits leave out.
constexpr int kRowFloats = 4;
// The input as bits: its signs, then each bit of its magnitudes.
inline int64_t inputWords(int64_t E) { return (kPlanes + 1) * (E / 32); }
// With them: a magnitude level's value, the input's norm, the norm of what
// the bits leave out, and the magnitudes' sum.
constexpr int kInputFloats = 4;
// Blocks of the bounds' pass (each writes its largest lower bound).
inline int64_t boundBlocks(int64_t V) { return (V + 4095) / 4096; }

// The sketch of a Q8_0 head [V, E]: signs and halves [sketchWords(V, E)]
// each, rows [V * kRowFloats].
hipError_t sketchQ8_0(hipStream_t s, const void *head, uint32_t *signs,
                      uint32_t *halves, float *rows, int64_t V, int64_t E);

// The T <= kRows rows of x [T, E] against the sketch, which is read once for
// them all. Per row: input [inputWords(E)] and inputFloats [kInputFloats]
// are written; lower and upper [V] get each token's bounds, best
// [boundBlocks(V)] is scratch. candidates [kCandidates] get the tokens that
// could be among the row's `wanted` largest logits (at most boundBlocks(V)),
// in no particular order: those whose upper bound reaches the largest lower
// one, or, past one wanted, a lower bound that as many tokens reach, the
// bounds `sigma` deviations from the estimates. count gets their number
// (which may pass kCandidates: then only that many are held).
hipError_t screen(hipStream_t s, const float *x, const uint32_t *signs,
                  const uint32_t *halves, const float *rows, uint32_t *input,
                  float *inputFloats, float *lower, float *upper, float *best,
                  int32_t *candidates, int32_t *count, int64_t V, int64_t E,
                  int64_t T = 1, int64_t wanted = 1, float sigma = kSigma);

// What pick() leaves: the token of the largest logit among the candidates
// (the lowest token of equals; -1 with none), and their number.
struct Pick {
  int32_t token;
  int32_t count;
};

// Per row of T: logits [kCandidates], of which the first min(count,
// kCandidates) are the candidates' (step::rows), and its pick.
hipError_t pick(hipStream_t s, const float *logits, const int32_t *candidates,
                const int32_t *count, Pick *out, int64_t T = 1);

// Per row of T, of the same logits: ids and values [wanted], the candidates'
// largest logits in order, of equals the lowest token first.
hipError_t top(hipStream_t s, const float *logits, const int32_t *candidates,
               const int32_t *count, int64_t T, int64_t wanted, int32_t *ids,
               float *values);

} // namespace hipep::gguf::head

#endif // HIPEP_GGUF_HEADPICK_H
