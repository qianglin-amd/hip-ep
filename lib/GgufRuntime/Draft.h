/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Kernels of drafted generation (Qwen4Engine::generate): what a pass over
// tokens that may be thrown away, and the MTP block that drafts them, need
// beside a pass's own. Each launcher clears HIP's last error before its launch
// and returns hipGetLastError() after it.

#ifndef HIPEP_GGUF_DRAFT_H
#define HIPEP_GGUF_DRAFT_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::draft {

// Each row's largest logit (the lowest index among equals): token [rows] is
// its index, or ids[index] when ids is not null (a head over some of the
// vocabulary), and prob [rows], when not null, its softmax probability.
hipError_t pick(hipStream_t s, const float *logits, int64_t rows, int64_t V,
                const int32_t *ids, int32_t *token, float *prob);

// out [T, hc, E] = a [T, hc, E] + b [T, E], each stream of a token.
hipError_t addStreams(hipStream_t s, const float *a, const float *b, float *out,
                      int64_t T, int64_t hc, int64_t E);

// A draft's pick without a read of the output head. A sketch of the head, a
// bit a weight (its sign) and a scale a token (its weights' mean magnitude),
// ranks the vocabulary; the best of each kScreenRows consecutive tokens are
// then scored with their own rows of the head.
constexpr int64_t kScreenRows = 16;
inline int64_t screenCandidates(int64_t V) {
  return (V + kScreenRows - 1) / kScreenRows;
}
// The sketch's bits are held a token after another. A block scores a tile of
// kScreenTile tokens, a token a thread, which issues the loads of its
// token's words together: the sketch is all a draft's screen reads, and the
// device delivers it fastest as a run of memory a tile, asked for at once.
constexpr int64_t kScreenTile = 64;
inline int64_t screenBitWords(int64_t V, int64_t E) { return V * (E / 32); }
// The row a sketch is held against, as bits too: its signs, then each bit of
// its magnitudes in kScreenPlanes bits (none: the signs alone), so a token's
// score is a few population counts a word of its sketch.
constexpr int kScreenPlanes = 2;
inline int64_t screenPlaneWords(int64_t E) {
  return (kScreenPlanes + 1) * (E / 32) + 1;
}
// The sketch of a Q8_0 head [V, E]: bits [screenBitWords(V, E)] and scale
// [V]. E is a multiple of 32.
hipError_t sketchQ8_0(hipStream_t s, const void *head, uint32_t *bits,
                      float *scale, int64_t V, int64_t E);

// planes [screenPlaneWords(E)] of x [E]: a word of signs (a bit set: not
// negative) and of each magnitude bit per 32 values, plane after plane, then
// the magnitudes' sum (E with no magnitude planes). E is a multiple of 32, at
// most 8192.
hipError_t signPlanes(hipStream_t s, const float *x, uint32_t *planes,
                      int64_t E);

// candidates [screenCandidates(V)]: each kScreenRows tokens' best by sketch
// against the planes.
hipError_t screen(hipStream_t s, const uint32_t *bits, const float *scale,
                  const uint32_t *planes, int32_t *candidates, int64_t V,
                  int64_t E);

// logits [n]: x [E] times the Q8_0 head's rows of the candidates (-inf at a
// candidate of -1).
hipError_t scoreQ8_0(hipStream_t s, const void *head, const float *x,
                     const int32_t *candidates, float *logits, int64_t n,
                     int64_t E);

// Convolution windows advanced by the first n of the input rows a pass left
// pending (kernels::causalConvSilu): `layers` windows of [S, C], each with
// pending rows [pendingRows, C], both layer after layer.
hipError_t advanceWindows(hipStream_t s, float *state, const float *pending,
                          int64_t layers, int64_t S, int64_t C,
                          int64_t pendingRows, int64_t n);

} // namespace hipep::gguf::draft

#endif // HIPEP_GGUF_DRAFT_H
