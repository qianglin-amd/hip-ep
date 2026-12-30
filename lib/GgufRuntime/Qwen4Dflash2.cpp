/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Qwen4Engine's drafts from a DFlash2 drafter (Dflash2Model.h), in place of
// the MTP block's. A round's drafts are one pass of the drafter over a block:
// the token the round runs first, then mask tokens, at the positions the
// round's pass would run them at.
//
// The block attends to the sequence through features of the model: the mix
// of the streams that some of its layers read, which every pass leaves for
// its rows (dflashTap). The rows the sequence keeps - all of decode()'s, and
// of a round's pass those commit() kept - enter the drafter's caches as keys
// and values of each of its layers (dflashInject); a block's own keys and
// values go to the rows after them, which the rows of the tokens that later
// take those positions overwrite before anything else reads them.

#include "Qwen4Engine.h"

#include "Dflash2.h"
#include "HipCheck.h"
#include "Kernels.h"
#include "Step.h"

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hipep::gguf {

#define HIPEP_PROFILE(name) ProfileScope hipep_profile_scope_(*this, name)

namespace {

int64_t roundUp(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

const float *floats(const Tensor &t) {
  return static_cast<const float *>(t.data);
}

// The rows at the front of a pass of T that no later block attends to: a
// block's first row is after the pass and sees `window` positions back.
int64_t rowsOutOfSight(int64_t T, int64_t window) {
  return std::max<int64_t>(0, T - window);
}

} // namespace

void Qwen4Engine::setUpDflash() {
  const Dflash2HParams &d = drafter_->hparams();
  const int64_t E = hp_.nEmbd, B = d.block, S = B - 1;
  const int64_t H = d.nHead, G = d.nHeadKv, D = d.headDim;
  const int64_t taps = static_cast<int64_t>(d.tapLayers.size());
  if (d.nEmbd != E || drafter_->selectorSuccessor.ne[1] != hp_.nVocab ||
      d.maskToken >= hp_.nVocab)
    throw std::runtime_error(
        "the drafter is of another width or vocabulary than the model");
  if (B > kMaxDraft + 1)
    throw std::runtime_error("a DFlash2 drafter's block is at most " +
                             std::to_string(kMaxDraft + 1) + " tokens here");
  if (options_.maxBatch < std::max<int64_t>(B, 8))
    throw std::runtime_error(
        "a DFlash2 drafter needs micro-batches of its block's tokens or more");
  if (d.selectorTopK > std::min<int64_t>(hp_.nVocab, 256 / dflash2::kTopRun))
    throw std::runtime_error("the drafter's selector reads more candidates a "
                             "row than dflash2::topK finds");
  tapOf_.assign(model_.layers().size(), -1);
  for (int64_t i = 0; i < taps; ++i) {
    const int64_t il = d.tapLayers[i];
    if (il < 0 || il >= hp_.nLayer || tapOf_[il] >= 0)
      throw std::runtime_error(
          "the drafter reads layers the model does not have");
    tapOf_[il] = i;
  }

  // A block reads whole key tiles of its caches, up to the tile its last row
  // is in.
  dfRows_ = capacity_ + roundUp(B, kKeyTile);
  for (int64_t l = 0; l < d.nLayer; ++l) {
    dfK_.push_back(alloc<uint16_t>(dfRows_ * G * D));
    dfV_.push_back(alloc<uint16_t>(dfRows_ * G * D));
  }
  // A pass leaves features for the rows a later block can attend to.
  const int64_t rows =
      std::min(options_.maxBatch, std::max<int64_t>({d.window, B, 8}));
  dfTaps_ = alloc<float>(rows * taps * E);
  // What a drafter that stands by keeps before it injects: a round's few
  // rows cost the launches of a pass's many.
  dfHeldMost_ = std::min<int64_t>(rows, 64);
  dfCtx_ = alloc<float>(rows * E);
  dfKraw_ = alloc<float>(rows * G * D);
  dfVraw_ = alloc<float>(rows * G * D);

  dfBlock_ = alloc<int32_t>(B);
  stageDfBlock_ = allocPinned<int32_t>(B);
  dfPos_ = alloc<int64_t>(2);
  stageDfPos_ = allocPinned<int64_t>(2);
  for (float **p : {&dfX_, &dfH_, &dfConv_, &dfQ_, &dfQrot_, &dfAttn_, &dfOut_})
    *p = alloc<float>(B * E);
  dfDyn_ = alloc<float>(B * 2 * d.convKernel * (E / d.convGroup));
  dfFfn_ = alloc<float>(B * d.nFf);
  dfFfnGate_ = alloc<float>(B * d.nFf);
  dfQ8_ = alloc<uint8_t>(q8Bytes(std::max<int64_t>(B, 8), E));
  // The most rows a block reads: its window, its own rows and the rest of
  // the tiles at both ends.
  const int64_t window =
      std::min(dfRows_, roundUp(d.window + B + kKeyTile, kKeyTile));
  dfMask_ = alloc<uint16_t>(B * window);
  dfScratchBytes_ = hip_token_major_gqa_scratch_size(1, B, H, G, window, D);
  if (dfScratchBytes_ == 0)
    throw std::runtime_error(
        "no attention kernel takes the drafter's heads of " +
        std::to_string(D));
  dfScratch_ = alloc<uint8_t>(dfScratchBytes_);

  const int64_t k = d.selectorTopK;
  dfRunMax_ = alloc<float>(S * dflash2::topKRuns(hp_.nVocab));
  dfCand_ = alloc<int32_t>(S * k);
  dfUnary_ = alloc<float>(S * k);
  dfSel_ = alloc<float>(S * d.selectorRank);
  dfPick_ = alloc<int32_t>(S);
  stageDfPick_ = allocPinned<int32_t>(S);
  dfConf_ = alloc<float>(S);
  stageDfConf_ = allocPinned<float>(S);
}

void Qwen4Engine::dflashTap(int64_t tap, int64_t T) {
  HIPEP_PROFILE("dflash.tap");
  const Dflash2HParams &d = drafter_->hparams();
  const int64_t taps = static_cast<int64_t>(d.tapLayers.size());
  const int64_t at = rowsOutOfSight(T, d.window) * hp_.nEmbd;
  HIPEP_HIP(dflash2::tapRows(
      stream_,
      curFloat_ ? static_cast<const void *>(cur_ + at)
                : static_cast<const void *>(
                      static_cast<const uint16_t *>(cur16_) + at),
      !curFloat_, dfTaps_ + dfHeld_ * taps * hp_.nEmbd,
      T - rowsOutOfSight(T, d.window), hp_.nEmbd, taps, tap));
}

void Qwen4Engine::dflashKeep(int64_t n, int64_t pos) {
  // The features are those of the pass's rows in sight (dflashTap); only a
  // pass of decode() is long enough to have others, and no row is held
  // when it runs.
  const int64_t skip = rowsOutOfSight(n, drafter_->hparams().window);
  dfHeldOfPass_ = dfHeld_ == 0 && skip == 0;
  if (dfHeld_ == 0)
    dfHeldPos_ = pos + skip;
  dfHeld_ += n - skip;
}

void Qwen4Engine::dflashInject() {
  const int64_t n = dfHeld_;
  if (n == 0)
    return;
  dfHeld_ = 0;
  const Dflash2HParams &d = drafter_->hparams();
  const std::vector<Dflash2Layer> &layers = drafter_->layers();
  const int64_t E = hp_.nEmbd, G = d.nHeadKv, D = d.headDim;
  profilePrefix_ = "dflash:";
  // The positions the pass ran them at, or, of rows of more passes than the
  // last, the first's: staged apart from a block's position, which may be
  // staged before the stream has read this one.
  const int64_t *pos = pos_;
  if (!dfHeldOfPass_) {
    stageDfPos_[1] = dfHeldPos_;
    HIPEP_HIP(hipMemcpyAsync(dfPos_ + 1, stageDfPos_ + 1, sizeof(int64_t),
                             hipMemcpyHostToDevice, stream_));
    pos = dfPos_ + 1;
  }

  {
    HIPEP_PROFILE("inject.features");
    ops_->matmul(dfTaps_, drafter_->fc, dfCtx_, n);
    HIPEP_HIP(kernels::rmsNormRows(stream_, dfCtx_, E,
                                   floats(drafter_->encNorm), 1, dfCtx_, E, n,
                                   E, d.rmsEps));
  }
  HIPEP_PROFILE("inject.keys");
  // A few rows' products share one Q8_1 copy of them.
  const void *q8 = nullptr;
  if (n <= 8) {
    ops_->quantize(dfCtx_, dfQ8_, n, E);
    q8 = dfQ8_;
  }
  for (size_t l = 0; l < layers.size(); ++l) {
    const Dflash2Layer &L = layers[l];
    ops_->matmul(dfCtx_, q8, L.wk, dfKraw_, n);
    ops_->matmul(dfCtx_, q8, L.wv, dfVraw_, n);
    HIPEP_HIP(kernels::headNormRope(stream_, dfKraw_, G * D, D, floats(L.kNorm),
                                    dfK_[l], true, true, G * D, n, G, D, D, pos,
                                    d.ropeBase, d.rmsEps));
    HIPEP_HIP(kernels::headNormRope(stream_, dfVraw_, G * D, D, nullptr,
                                    dfV_[l], true, true, G * D, n, G, D, 0, pos,
                                    d.ropeBase, d.rmsEps));
  }
  profilePrefix_ = nullptr;
}

void Qwen4Engine::dflashDraft(int32_t token) {
  const Dflash2HParams &d = drafter_->hparams();
  const std::vector<Dflash2Layer> &layers = drafter_->layers();
  const int64_t E = hp_.nEmbd, B = d.block, S = B - 1;
  const int64_t H = d.nHead, G = d.nHeadKv, D = d.headDim;
  const int64_t K = d.convKernel, groups = E / d.convGroup;
  // A row's dynamic weights: those of the convolution before the block's
  // part, then those of the one after it.
  const int64_t stage = K * groups, dynWidth = 2 * stage;
  drafts_.clear();
  draftToken_ = token;
  draftPos_ = position_;
  // The block reads the caches of every row before it.
  dflashInject();
  // Draft i is run at position_ + 1 + i, which the context must hold.
  const int64_t steps = std::min(draft_, capacity_ - position_ - 1);
  if (steps <= 0)
    return;
  profilePrefix_ = "dflash:";
  {
    HIPEP_PROFILE("embed");
    stageDfBlock_[0] = token;
    std::fill(stageDfBlock_ + 1, stageDfBlock_ + B,
              static_cast<int32_t>(d.maskToken));
    stageDfPos_[0] = position_;
    HIPEP_HIP(hipMemcpyAsync(dfBlock_, stageDfBlock_, B * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
    HIPEP_HIP(hipMemcpyAsync(dfPos_, stageDfPos_, sizeof(int64_t),
                             hipMemcpyHostToDevice, stream_));
    HIPEP_KERNEL(hip_kquant_get_rows(
        stream_, model_.tokEmbd.data, dfBlock_, dfX_, B, model_.tokEmbd.ne[1],
        E, formatOf(model_.tokEmbd), ops_->errorFlag()));
  }
  // The cache rows the block reads: whole key tiles, from the one that holds
  // the first position its first row sees.
  const int64_t first =
      std::max<int64_t>(0, position_ - d.window + 1) / kKeyTile * kKeyTile;
  const int64_t rows = roundUp(position_ + B - first, kKeyTile);
  HIPEP_HIP(dflash2::blockMask(stream_, dfMask_, B, rows, first, dfPos_,
                               d.window, d.causal));
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  for (size_t l = 0; l < layers.size(); ++l) {
    const Dflash2Layer &L = layers[l];
    {
      HIPEP_PROFILE("attn.conv");
      HIPEP_HIP(kernels::rmsNormRows(stream_, dfX_, E, floats(L.attnNorm), 1,
                                     dfH_, E, B, E, d.rmsEps));
      ops_->matmul(dfH_, L.attnConvProj, dfDyn_, B);
      HIPEP_HIP(dflash2::dynamicConv(stream_, dfH_, dfDyn_, dynWidth,
                                     floats(L.attnConvBase), nullptr, dfConv_,
                                     B, E, d.convGroup, K));
    }
    {
      HIPEP_PROFILE("attn.proj");
      ops_->quantize(dfConv_, dfQ8_, B, E);
      ops_->matmul(dfConv_, dfQ8_, L.wq, dfQ_, B);
      ops_->matmul(dfConv_, dfQ8_, L.wk, dfKraw_, B);
      ops_->matmul(dfConv_, dfQ8_, L.wv, dfVraw_, B);
    }
    {
      HIPEP_PROFILE("attn.normrope");
      HIPEP_HIP(kernels::headNormRope(stream_, dfQ_, H * D, D, floats(L.qNorm),
                                      dfQrot_, false, false, H * D, B, H, D, D,
                                      dfPos_, d.ropeBase, d.rmsEps));
      HIPEP_HIP(kernels::headNormRope(
          stream_, dfKraw_, G * D, D, floats(L.kNorm), dfK_[l], true, true,
          G * D, B, G, D, D, dfPos_, d.ropeBase, d.rmsEps));
      HIPEP_HIP(kernels::headNormRope(stream_, dfVraw_, G * D, D, nullptr,
                                      dfV_[l], true, true, G * D, B, G, D, 0,
                                      dfPos_, d.ropeBase, d.rmsEps));
    }
    {
      HIPEP_PROFILE("attn.dense");
      const int64_t at = first * G * D;
      HIPEP_KERNEL(hip_token_major_gqa(
          stream_, dfQrot_, static_cast<const uint16_t *>(dfK_[l]) + at,
          static_cast<const uint16_t *>(dfV_[l]) + at, dfMask_, dfAttn_, 1, B,
          H, G, rows, nullptr, 0, D, 1, scale, nullptr, dfScratch_,
          dfScratchBytes_));
    }
    {
      HIPEP_PROFILE("attn.out");
      ops_->matmul(dfAttn_, L.wo, dfOut_, B);
      HIPEP_HIP(dflash2::dynamicConv(stream_, dfOut_, dfDyn_ + stage, dynWidth,
                                     floats(L.attnConvBase) + K * E, dfX_, dfX_,
                                     B, E, d.convGroup, K));
    }
    {
      HIPEP_PROFILE("ffn.conv");
      HIPEP_HIP(kernels::rmsNormRows(stream_, dfX_, E, floats(L.ffnNorm), 1,
                                     dfH_, E, B, E, d.rmsEps));
      ops_->matmul(dfH_, L.ffnConvProj, dfDyn_, B);
      HIPEP_HIP(dflash2::dynamicConv(stream_, dfH_, dfDyn_, dynWidth,
                                     floats(L.ffnConvBase), nullptr, dfConv_, B,
                                     E, d.convGroup, K));
    }
    {
      HIPEP_PROFILE("ffn.gate_up");
      ops_->quantize(dfConv_, dfQ8_, B, E);
      HIPEP_KERNEL(hip_kquant_swiglu_q8_1(
          stream_, dfQ8_, L.ffnGate.data, L.ffnUp.data, dfFfn_, B, d.nFf, E, 1,
          formatOf(L.ffnGate), formatOf(L.ffnUp), HIP_KQUANT_GLU_SILU,
          dfFfnGate_, static_cast<size_t>(B * d.nFf) * sizeof(float)));
    }
    HIPEP_PROFILE("ffn.down");
    ops_->matmul(dfFfn_, L.ffnDown, dfOut_, B);
    HIPEP_HIP(dflash2::dynamicConv(stream_, dfOut_, dfDyn_ + stage, dynWidth,
                                   floats(L.ffnConvBase) + K * E, dfX_, dfX_, B,
                                   E, d.convGroup, K));
  }
  // The rows after the first are the drafts': each row's best logits of the
  // model's head, then the selector's walk over them. The head's sketch
  // leaves the few tokens that could be among a row's best, which their own
  // rows of the head then score as its product does; without one, or for a
  // block with a row that leaves more tokens than are scored, the head's
  // product over the rows finds them.
  const int64_t k = d.selectorTopK, V = hp_.nVocab;
  const bool sketch = pickSigns_ && S <= pickMany_ && k <= head::boundBlocks(V);
  HIPEP_HIP(kernels::rmsNormRows(stream_, dfX_ + E, E,
                                 floats(drafter_->outputNorm), 1, dfH_, E, S, E,
                                 d.rmsEps));
  auto walk = [&](bool counts) {
    HIPEP_PROFILE("selector");
    ops_->matmul(dfH_, drafter_->selectorHidden, dfSel_, S);
    HIPEP_HIP(dflash2::selectorWalk(stream_, dfBlock_, dfCand_, dfUnary_,
                                    dfSel_, drafter_->selectorPredecessor.data,
                                    drafter_->selectorSuccessor.data, S, k,
                                    d.selectorRank, dfPick_, dfConf_));
    HIPEP_HIP(hipMemcpyAsync(stageDfPick_, dfPick_, S * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIPEP_HIP(hipMemcpyAsync(stageDfConf_, dfConf_, S * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
    if (counts)
      HIPEP_HIP(hipMemcpyAsync(stagePickCount_, pickCount_, S * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream_));
    HIPEP_HIP(hipStreamSynchronize(stream_));
  };
  bool whole = !sketch;
  if (sketch) {
    {
      HIPEP_PROFILE("head.pick");
      HIPEP_HIP(head::screen(stream_, dfH_, pickSigns_, pickHalves_, pickRows_,
                             pickInput_, pickFloats_, pickLower_, pickUpper_,
                             pickBest_, pickCandidates_, pickCount_, V, E, S, k,
                             head::kDraftSigma));
      HIPEP_HIP(step::rows(stream_, dfH_, model_.output.data,
                           model_.output.type, pickCandidates_, pickCount_,
                           pickLogits_, head::kCandidates, E, S));
      HIPEP_HIP(head::top(stream_, pickLogits_, pickCandidates_, pickCount_, S,
                          k, dfCand_, dfUnary_));
    }
    walk(/*counts=*/true);
    headStats_.draftRows += S;
    for (int64_t i = 0; i < S; ++i) {
      whole = whole || stagePickCount_[i] > head::kCandidates;
      headStats_.draftCandidates +=
          std::min<int64_t>(stagePickCount_[i], head::kCandidates);
    }
    if (whole)
      headStats_.draftWhole += S;
  }
  if (whole) {
    {
      HIPEP_PROFILE("head.output");
      ops_->matmul(dfH_, model_.output, logits_, S);
    }
    {
      HIPEP_PROFILE("head.top");
      HIPEP_HIP(dflash2::topK(stream_, logits_, dfRunMax_, S, V, k, dfCand_,
                              dfUnary_));
    }
    walk(/*counts=*/false);
  }
  profilePrefix_ = nullptr;

  for (int64_t i = 0; i < steps; ++i) {
    if (!(stageDfConf_[i] >= dflashMinProb_))
      break;
    drafts_.push_back(stageDfPick_[i]);
  }
}

} // namespace hipep::gguf
