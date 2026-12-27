/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The runtime's own kernels: what sits between the custom kernels' products
// and attention. Activations are F32 rows, token-major. Each launcher clears
// HIP's last error before its launch and returns hipGetLastError() after it.

#ifndef HIPEP_GGUF_KERNELS_H
#define HIPEP_GGUF_KERNELS_H

#include "KvPages.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::kernels {

// res [T, hc, E] = hc copies of x [T, E].
hipError_t repeatStreams(hipStream_t s, const float *x, float *res, int64_t T,
                         int64_t hc, int64_t E);

// RMSNorm of `rows` rows of `width` values (row r at in + r * inStride) times
// gain row r % gammaRows of `gamma` [gammaRows, width] (null: no gain).
hipError_t rmsNormRows(hipStream_t s, const float *in, int64_t inStride,
                       const float *gamma, int64_t gammaRows, float *out,
                       int64_t outStride, int64_t rows, int64_t width,
                       float eps);

// A hyper-connection's low-rank rows [T, ld], already the product of the
// normed streams: lo [T, lowRank] = SiLU(x * scale) of the first lowRank
// columns, injw [T, hc] = 2 * sigmoid(x * scale) of the next hc (none when
// injw is null).
hipError_t hcLowRank(hipStream_t s, const float *x, int64_t ld, float *lo,
                     float *injw, int64_t T, int64_t lowRank, int64_t hc,
                     float scale);

// The most tokens the fused hyper-connection kernels below take.
constexpr int kHcFusedRows = 8;

// A few tokens' hyper-connection low-rank product read straight from Q8_0
// blocks: column c of xn [T, K] * w^T, w [N, K] Q8_0, times `scale`, is
// SiLU'd into lo [T, lowRank] (c < lowRank) or made 2 * sigmoid into
// injw [T, hc] (the next hc columns; none when injw is null).
// T <= kHcFusedRows.
hipError_t hcDownQ8_0(hipStream_t s, const float *xn, const void *w, float *lo,
                      float *injw, int64_t T, int64_t N, int64_t K,
                      int64_t lowRank, int64_t hc, float scale);

// A few tokens' hyper-connection gate and stream mix in one pass:
// gate [T, hc*E] = lo [T, lowRank] * w^T for w [hc*E, lowRank] Q8_0, then
// out [T, E] = mean over the streams of xn * sigmoid(gate). T <= kHcFusedRows,
// hc <= 8, lowRank a multiple of 32.
hipError_t hcUpMixQ8_0(hipStream_t s, const float *lo, const void *w,
                       const float *xn, float *out, int64_t T, int64_t hc,
                       int64_t E, int64_t lowRank);

// out [T, E] = mean over the hc streams of xn * sigmoid(gate), both [T, hc, E].
hipError_t hcPreMix(hipStream_t s, const float *xn, const float *gate,
                    float *out, int64_t T, int64_t hc, int64_t E);

// res [T, hc, E] += block [T, E] * injw [T, hc].
hipError_t hcPostMix(hipStream_t s, float *res, const float *block,
                     const float *injw, int64_t T, int64_t hc, int64_t E);

// hcPostMix, then the next mixer's grouped RMSNorm of the new streams into
// xn [T, hc, E] (gain row s of gamma [hc, E] for stream s), in one pass.
// Without `block` (where hcSteps() holds) it is the norm alone, and res is
// read only.
hipError_t hcPostMixNorm(hipStream_t s, float *res, const float *block,
                         const float *injw, const float *gamma, float *xn,
                         int64_t T, int64_t hc, int64_t E, float eps);

// One row's post-mix and mixer in one launch, for Q8_0 products down
// [N, K = hc * E] and up [hc * E, lowRank]: res [hc, E] += block [E] *
// injwOld [hc] (not without `block`), its norm, hcDownQ8_0 into lo and
// injwNew (which is not injwOld), and hcUpMixQ8_0 into out [E]. The row is,
// to the bit, the row hcPostMixNorm and those two make.
//
// The up product's blocks fetch their weights while the down product's run,
// and wait for them: `done` counts the blocks that have finished, and holds
// `base` when the launch starts (it adds hcStepCount(N)). scales [hc] passes
// the streams' norms between them. A block that waits in vain sets *late,
// and the row is then not to be used.
bool hcSteps(int64_t N, int64_t K, int64_t lowRank, int64_t hc, int64_t E);
int64_t hcStepCount(int64_t N);
hipError_t hcStep(hipStream_t s, float *res, const float *block,
                  const float *injwOld, const float *gamma, const void *down,
                  const void *up, float *lo, float *injwNew, float *scales,
                  float *out, int32_t *done, int64_t base, int32_t *late,
                  int64_t N, int64_t K, int64_t lowRank, int64_t hc, int64_t E,
                  float eps);

// out [M, N] = act [M, K] * w^T for a dense weight w [N, K] of GGML type
// F32, F16 or BF16.
hipError_t denseMatmul(hipStream_t s, const float *act, const void *w,
                       uint32_t wType, float *out, int64_t M, int64_t N,
                       int64_t K);

// A router's softmax over E logits per token, its k largest (ids, in
// descending order) and their weights normalized to sum to one, then times
// `scale` unless it is 0 or 1.
hipError_t moeRoute(hipStream_t s, const float *logits, int32_t *ids,
                    float *weights, int64_t T, int64_t E, int64_t k,
                    float scale);

// out [T, E] = moe + shared * sigmoid(cur . wGate), per token.
hipError_t sharedExpertCombine(hipStream_t s, const float *cur,
                               const float *wGate, const float *moe,
                               const float *shared, float *out, int64_t T,
                               int64_t E);

// A depthwise causal convolution, then SiLU, over the virtual sequence
// [state | x]: out [T, C] at t = SiLU(sum_j w[c, j] * x_v[t + j * dilation]).
// x's rows are xStride floats apart; state [(K - 1) * dilation, C] holds the
// previous inputs, oldest first, and is advanced by the T new ones - unless
// `pending` [T, C] is not null: the state is then left as it is and the new
// inputs go there, for draft::advanceWindows to advance it by some of them.
hipError_t causalConvSilu(hipStream_t s, const float *x, int64_t xStride,
                          float *state, const float *w, float *out, int64_t T,
                          int64_t C, int64_t K, int64_t dilation,
                          float *pending = nullptr);

// The same convolution over all tokens at once, for T >= (K - 1) * dilation
// (the new state is then the last inputs alone); x and out are F32 or F16,
// x's rows xStride values apart. F16 x needs F16 out and C a multiple of 8.
hipError_t causalConvSiluTokens(hipStream_t s, const void *x, bool xF16,
                                int64_t xStride, float *state, const float *w,
                                void *out, bool outF16, int64_t T, int64_t C,
                                int64_t K, int64_t dilation);

// The beta|alpha projections [T, 2*Hv] split into decay (alpha) and beta
// [T, Hv], each contiguous, as hip_gated_delta_net reads them.
hipError_t splitGates(hipStream_t s, const float *ba, float *decay, float *beta,
                      int64_t T, int64_t Hv);

// A gated delta rule's inputs from the convolved [T, 2*Hk*D + Hv*D] rows and
// the beta|alpha projections [T, 2*Hv]: q and k [T, Hk, D] L2-normalized,
// v [T, Hv, D], gate [T, Hv] = softplus(alpha + dtBias) * ssmA and
// beta [T, Hv] = sigmoid(beta).
hipError_t gdnPrepare(hipStream_t s, const float *conv, const float *ba,
                      const float *dtBias, const float *ssmA, float *q,
                      float *k, float *v, float *gate, float *beta, int64_t T,
                      int64_t Hk, int64_t Hv, int64_t D, float eps);

// out [T, H, D] = RMSNorm(x) * w * sigmoid(z); x, z and out F32 or F16, z's
// tokens zTokenStride values apart (heads D apart).
hipError_t gatedRmsNorm(hipStream_t s, const void *x, bool xF16, const void *z,
                        bool zF16, int64_t zTokenStride, const float *w,
                        void *out, bool outF16, int64_t T, int64_t H, int64_t D,
                        float eps);

// Heads of D values (token t, head h at src + t * srcTokenStride +
// h * srcHeadStride), each RMS-normed with w [D] when w is not null, then its
// first nRot values rotated NeoX-style at position *pos + t (nRot 0: none),
// written as F32 or F16 to row t of dst - row *pos + t when dstAtPos (a
// cache) - rows dstTokenStride elements apart, heads D apart. `pos` is device
// memory, so a captured graph runs at any position. A paged cache is given
// as `pages`, with a null dst.
hipError_t headNormRope(hipStream_t s, const float *src, int64_t srcTokenStride,
                        int64_t srcHeadStride, const float *w, void *dst,
                        bool dstF16, bool dstAtPos, int64_t dstTokenStride,
                        int64_t T, int64_t H, int64_t D, int64_t nRot,
                        const int64_t *pos, float base, float eps,
                        const PagedRows *pages = nullptr);

// An additive F16 mask [T, cap]: query t sees cache rows 0..*pos + t (`pos`
// device memory).
hipError_t causalMask(hipStream_t s, void *mask, int64_t T, int64_t cap,
                      const int64_t *pos);

// out [T, H*D] (F32 or F16) = x [T, H, D] * sigmoid(gate), the gate of token
// t, head h at gate + t * gateTokenStride + h * gateHeadStride.
hipError_t sigmoidGateMul(hipStream_t s, const float *x, const float *gate,
                          int64_t gateTokenStride, int64_t gateHeadStride,
                          void *out, bool outF16, int64_t T, int64_t H,
                          int64_t D);

// PLE's gate: per token and stream, g = sigmoid(sgn(d) * sqrt(max(|d|, 1e-6)))
// of d = (keyn . queryn) / sqrt(E); gated [T, hc, E] = value [T, E] * g.
hipError_t pleGate(hipStream_t s, const float *keyn, const float *queryn,
                   const float *value, float *gated, int64_t T, int64_t hc,
                   int64_t E);

// res += a + b, n floats.
hipError_t add3(hipStream_t s, float *res, const float *a, const float *b,
                int64_t n);

} // namespace hipep::gguf::kernels

#endif // HIPEP_GGUF_KERNELS_H
