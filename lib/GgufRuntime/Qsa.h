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
// The attention kernel reads the selected cells in place from the caches: a
// workgroup takes a few consecutive tokens, walks the union of their
// selections and masks each token's own.
//
// The caches are paged (KvPages.h): a pool's cells, and the pools a block of
// the scores reads, lie in one page.

#ifndef HIPEP_GGUF_QSA_H
#define HIPEP_GGUF_QSA_H

#include "KvPages.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::qsa {

// Pools a step of the scores takes: the pooled keys hold whole steps.
constexpr int64_t kPoolStep = 16;

// Pools completed by tokens *pos .. *pos + T - 1: pooled[j] (binary16) from
// raw rows [kpool * j, +kpool) of raw [cells, D], RMS-normed with w [D], first
// nRot values rotated NeoX-style to position kpool * j.
hipError_t updatePools(hipStream_t s, const PagedRows &raw,
                       const PagedRows &pooled, const float *w,
                       const int64_t *pos, int64_t T, int64_t kpool, int64_t D,
                       int64_t nRot, float base, float eps);

// scores [T, ld]: column j < nv(t) of token t is sum_h relu(q[t, h] .
// pooled[j]) / sqrt(D) over H heads; q [T, H, D] and pooled [pools, D] are
// binary16, and a page of pooled holds whole blocks of the kernel's pools
// (1024 of them cover either kernel's).
hipError_t scorePools(hipStream_t s, const void *q, const PagedRows &pooled,
                      float *scores, int64_t ld, const int64_t *pos, int64_t T,
                      int64_t H, int64_t D, int64_t kpool, int64_t maxPools);

// Token t's selected pools as bits of sel [T, words]: its `budget` highest
// scores among its nv visible pools, ties to the lower pool, or all of them.
hipError_t selectPools(hipStream_t s, const float *scores, int64_t ld,
                       uint32_t *sel, int64_t words, const int64_t *pos,
                       int64_t T, int64_t kpool, int64_t budget);

// Whether attend() reads the values pool-major on this device: then the
// caller keeps a second value cache with poolValues().
bool poolMajorValues();

// The values of the pools tokens *pos .. *pos + T - 1 are in, from the
// token-major vCache [cells, G, D] into vPool [ceil(cells / kpool), G,
// D * kpool], ordered as attend()'s matrix kernel reads them.
hipError_t poolValues(hipStream_t s, const PagedRows &vCache,
                      const PagedRows &vPool, const int64_t *pos, int64_t T,
                      int64_t cells, int64_t G, int64_t D, int64_t kpool);

// Attention of q [T, H, D] (F32) over each token's selection (sel, at most
// `budget` pools) and tail, read in place from the F16 caches - keys
// token-major [cells, G, D], values pool-major (vPool, when
// poolMajorValues()) or token-major (vCache) - into out [T, H, D]. A
// workgroup takes a few consecutive tokens' query heads of one KV head and
// walks the union of their selected pools, masking per token. The union
// sets the steps a token's keys fall in, and with them its rounding:
// `alone` gives each token a workgroup of its own, whose output is then the
// one a call of that token only has.
hipError_t attend(hipStream_t s, const float *q, const PagedRows &kCache,
                  const PagedRows &vCache, const PagedRows *vPool,
                  const uint32_t *sel, int64_t words, const int64_t *pos,
                  int64_t T, int64_t H, int64_t G, int64_t D, int64_t kpool,
                  int64_t budget, float scale, float *out, bool alone = false);

} // namespace hipep::gguf::qsa

#endif // HIPEP_GGUF_QSA_H
