/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Kernels of a DFlash2 drafter's block (Dflash2Model.h): what its pass needs
// beside the products, norms and attention the target's pass has. Each
// launcher clears HIP's last error before its launch and returns
// hipGetLastError() after it.

#ifndef HIPEP_GGUF_DFLASH2_H
#define HIPEP_GGUF_DFLASH2_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::dflash2 {

// Feature `tap` of T tokens: features [T, taps, E] rows of mix [T, E], which
// is F32 or binary16.
hipError_t tapRows(hipStream_t s, const void *mix, bool mixHalf,
                   float *features, int64_t T, int64_t E, int64_t taps,
                   int64_t tap);

// A dynamic convolution over a block's rows x [B, H]: row b of out is, over
// the rows o = 0..K - 1 back from it (none before the first),
//   sum (base[o, c] + dyn[b, o, c / group]) * x[b - o, c]
// plus row b of `add` when that is not null (out may be add). dyn's rows are
// dynStride floats apart, each [K, H / group]; base is [K, H].
hipError_t dynamicConv(hipStream_t s, const float *x, const float *dyn,
                       int64_t dynStride, const float *base, const float *add,
                       float *out, int64_t B, int64_t H, int64_t group,
                       int64_t K);

// An additive binary16 mask [B, rows] over cache rows of positions first..:
// the block's row i, at position *pos + i (`pos` device memory), sees the
// positions up to its own that are less than `window` back from it - and,
// when not `causal`, the block's later rows too.
hipError_t blockMask(hipStream_t s, void *mask, int64_t B, int64_t rows,
                     int64_t first, const int64_t *pos, int64_t window,
                     bool causal);

// The k largest of each row of logits [rows, V], largest first (of equal
// logits the lower index first): ids and values [rows, k]. `maxima`
// [rows, topKRuns(V)] is scratch: the largest of each kTopRun consecutive
// logits, whose best k runs hold the row's best k. k is at most 256 / kTopRun.
constexpr int64_t kTopRun = 16;
constexpr int64_t topKRuns(int64_t V) { return (V + kTopRun - 1) / kTopRun; }
hipError_t topK(hipStream_t s, const float *logits, float *maxima, int64_t rows,
                int64_t V, int64_t k, int32_t *ids, float *values);

// The selector's walk over S rows. Row j's candidates ids [S, k] score their
// logits unary [S, k] plus how well each follows the token picked before it
// (*anchor, device memory, for the first row): the successor's row of
// `successor` [V, rank] times the predecessor's row of `predecessor` times
// the row's projection hidden [S, rank], both tables Q8_0. picks [S] are the
// best of each row (the first of equals), and confidence [S] each pick's
// softmax probability among its row's candidates. k * rank / 32 and rank are
// at most 256.
hipError_t selectorWalk(hipStream_t s, const int32_t *anchor,
                        const int32_t *ids, const float *unary,
                        const float *hidden, const void *predecessor,
                        const void *successor, int64_t S, int64_t k,
                        int64_t rank, int32_t *picks, float *confidence);

} // namespace hipep::gguf::dflash2

#endif // HIPEP_GGUF_DFLASH2_H
