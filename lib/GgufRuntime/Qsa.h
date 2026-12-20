/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Qwen4's sparse attention (QSA) for one sequence. Cells are positions; pool j
// is cells 4j..4j+3 (kpool cells in general), complete once its last cell is
// written. Its pooled key is the mean of its raw indexer keys, RMS-normed and
// rotated to position 4j. A token at position r sees the complete pools
// 0..nv-1, nv = (r + 1) / kpool, and the tail of its own incomplete block,
// cells kpool * nv..r. It attends to the `budget` (top_k / kpool) visible
// pools of highest score sum_h relu(q_h . pooled) / sqrt(D) and its tail;
// with nv <= budget that is every cell up to r.
//
// The selected cells of a tile of tokens are gathered from the attention
// cache into a compact cache (the union of the tile's pools, then the pools
// its tails are in), and each token's selection becomes a mask over it, so
// the dense attention kernel runs on the compact cache; it bounds its keys by
// the union's size, which stays in device memory.

#ifndef HIPEP_GGUF_QSA_H
#define HIPEP_GGUF_QSA_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::qsa {

// Pools completed by tokens *pos .. *pos + T - 1: pooled[j] from raw rows
// [kpool * j, +kpool) of raw [cells, D], RMS-normed with w [D], first nRot
// values rotated NeoX-style to position kpool * j.
hipError_t updatePools(hipStream_t s, const float *raw, float *pooled,
                       const float *w, const int64_t *pos, int64_t T,
                       int64_t kpool, int64_t D, int64_t nRot, float base,
                       float eps);

// scores [T, ld]: column j < nv(t) of token t is sum_h relu(q[t, h] .
// pooled[j]) / sqrt(D) over H heads; q [T, H, D].
hipError_t scorePools(hipStream_t s, const float *q, const float *pooled,
                      float *scores, int64_t ld, const int64_t *pos, int64_t T,
                      int64_t H, int64_t D, int64_t kpool, int64_t maxPools);

// Token t's selected pools as bits of sel [T, words]: its `budget` highest
// scores among its nv visible pools, ties to the lower pool, or all of them.
hipError_t selectPools(hipStream_t s, const float *scores, int64_t ld,
                       uint32_t *sel, int64_t words, const int64_t *pos,
                       int64_t T, int64_t kpool, int64_t budget);

// The compact cache of tokens [first, first + count) of the micro-batch:
// pools[0..U) lists the union's pools (selected by some token, or holding a
// tail), cell positions cells[0..U*kpool), keys and values gathered from the
// token-major caches [cells, G, D] into kc and vc, and *lastRow = U * kpool - 1
// (the attention kernel's bound). Then mask [count, cap] for the tile.
hipError_t compactTile(hipStream_t s, const uint32_t *sel, int64_t words,
                       const int64_t *pos, int64_t first, int64_t count,
                       int64_t kpool, int64_t budget, int32_t *pools,
                       int32_t *cells, const void *kCache, const void *vCache,
                       void *kc, void *vc, int64_t rowHalves, int64_t *lastRow,
                       void *mask, int64_t cap);

// Attention of q [T, H, D] (F32) over each token's selection (sel) and tail,
// read in place from the token-major F16 caches [cells, G, D], into
// out [T, H, D]. A workgroup takes a few consecutive tokens' query heads of
// one KV head and walks the union of their selected pools, masking per token.
// visiblePools bounds the pools any token sees; up to wideBelowPools of them
// eight tokens share a workgroup.
hipError_t attend(hipStream_t s, const float *q, const void *kCache,
                  const void *vCache, const uint32_t *sel, int64_t words,
                  const int64_t *pos, int64_t T, int64_t H, int64_t G,
                  int64_t D, int64_t kpool, float scale, float *out,
                  int64_t visiblePools, int64_t wideBelowPools);

} // namespace hipep::gguf::qsa

#endif // HIPEP_GGUF_QSA_H
