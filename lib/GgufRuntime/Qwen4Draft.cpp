/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Qwen4Engine's drafted generation. A pass reads the weights once however
// many tokens it runs, so a round runs the next token together with the
// tokens drafted after it and keeps those the model's own picks confirm.
//
// The drafts are the MTP block's. Its row for the token at position p reads
// the trunk's streams after p - 1 and predicts the token at p + 1; drafting
// further, its own streams stand in for the trunk's. Its caches hold a row for
// every token of the sequence: decode() enters each micro-batch's, and a
// round's first MTP pass those of the tokens the round before kept, with the
// streams that round's pass left. A row goes past the caches only where a
// draft is read from it.
//
// The pass over a round's tokens commits nothing (speculate): attention's
// caches are written at their positions, which a later pass overwrites before
// anything reads them, and the recurrent state - the convolution windows and
// the delta rule's states - is advanced afterwards, by the rows kept (commit).

#include "Qwen4Engine.h"

#include "Draft.h"
#include "HipCheck.h"
#include "Kernels.h"
#include "Step.h"

#include "hip_custom_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace hipep::gguf {

#define HIPEP_PROFILE(name) ProfileScope hipep_profile_scope_(*this, name)

void Qwen4Engine::setUpDrafts() {
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, Ds = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * Ds + Hv * Ds;
  const int64_t recurrent = static_cast<int64_t>(ssmState_.size());
  specConvIn_ = alloc<float>(recurrent * specRows_ * convChannels);
  specConv_ = alloc<float>(recurrent * specRows_ * convChannels);
  specDecay_ = alloc<float>(recurrent * specRows_ * Hv);
  specBeta_ = alloc<float>(recurrent * specRows_ * Hv);
  for (int64_t i = 0; i < recurrent; ++i) {
    ssmAlt_.push_back(alloc<float>(Hv * Ds * Ds));
    if (!ruleLog_.empty())
      ruleLogAlt_.push_back(allocRuleLog());
  }
  if (hp_.pleLayer >= 0)
    specPleIn_ = alloc<float>(specRows_ * hcE);
  carry_ = alloc<float>(hcE);
  // A pass's picks are made with the output head's sketch, as a step's are.
  if (!pickSetUp_)
    setUpPick();
  specTop_ = alloc<int32_t>(specRows_);
  stageTop_ = allocPinned<int32_t>(specRows_);
  if (drafter_)
    setUpDflash();
  if (!mtp_)
    return;
  if (drafter_) {
    standByCap_ = std::min(kStandByRows, options_.maxBatch);
    standBy_ = alloc<float>(standByCap_ * hcE);
    stageStandBy_ = allocPinned<int32_t>(standByCap_);
    stageStandByPos_ = allocPinned<int64_t>(1);
  }
  draftTok_ = alloc<int32_t>(draft_);
  stageDraftTok_ = allocPinned<int32_t>(draft_);
  draftProb_ = alloc<float>(draft_);
  stageDraftProb_ = allocPinned<float>(draft_);
  mtpPos_ = alloc<int64_t>(draft_ + 2);
  stageMtpPos_ = allocPinned<int64_t>(draft_ + 2);

  // The output head's sketch.
  const Tensor &head = model_.output;
  const int64_t V = hp_.nVocab, E = hp_.nEmbd;
  if (!options_.draftScreen || head.type != kQ8_0 || E % 32 != 0 || E > 8192)
    return;
  const int64_t bitWords = draft::screenBitWords(V, E);
  headBits_ = alloc<uint32_t>(bitWords); // the sketch writes every word
  headScale_ = alloc<float>(V);
  signPlanes_ = alloc<uint32_t>(draft::screenPlaneWords(E));
  const int64_t candidates = draft::screenCandidates(V);
  candidates_ = alloc<int32_t>(candidates);
  HIPEP_HIP(
      hipMemsetAsync(candidates_, 0, candidates * sizeof(int32_t), stream_));
  HIPEP_HIP(draft::sketchQ8_0(stream_, head.data, headBits_, headScale_, V, E));
  HIPEP_HIP(hipStreamSynchronize(stream_));
}

void Qwen4Engine::speculate(const int32_t *tokens, int64_t T) {
  prepareRules(T);
  specCut_ = logsRules(T) ? std::min(T, step::kLogTerms - ruleHeld_) : -1;
  stage(tokens, T);
  spec_ = true;
  passSketched_ = false;
  run(T, 0, /*oneToken=*/T == 1, nullptr, specTop_);
  spec_ = false;
  if (passSketched_)
    HIPEP_HIP(hipMemcpyAsync(stagePassPicks_, passPicks_,
                             T * sizeof(head::Pick), hipMemcpyDeviceToHost,
                             stream_));
  else
    HIPEP_HIP(hipMemcpyAsync(stageTop_, specTop_, T * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipMemcpyAsync(stagePicked_ + 1, picked_ + 1, sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
  checkWaits();
  if (passSketched_)
    settlePassPicks(T, specTop_, stageTop_);
  specPending_ = T;
}

void Qwen4Engine::commit(int64_t rows) {
  HIPEP_PROFILE("commit");
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, D = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * D + Hv * D;
  const int64_t recurrent = static_cast<int64_t>(ssmState_.size());
  if (recurrent > 0) {
    HIPEP_HIP(draft::advanceWindows(stream_, convSlab_, specConvIn_, recurrent,
                                    hp_.ssmConv - 1, convChannels, specRows_,
                                    rows));
    const std::vector<Qwen4Layer> &layers = model_.layers();
    if (specCut_ >= 0) {
      // The rows kept are terms the logs hold; past a fold, the states it
      // left and the logs after it.
      if (rows > specCut_) {
        ssmState_.swap(ssmAlt_);
        ruleLog_.swap(ruleLogAlt_);
        ruleHeld_ = rows - specCut_;
      } else {
        ruleHeld_ += rows;
      }
    } else if (rows == specPending_) {
      // Every row kept: the states the pass's rule left are the sequence's.
      ssmState_.swap(ssmAlt_);
    } else {
      // The rule again, over the rows kept: the pass left its inputs, and
      // the state it read is still the sequence's.
      for (size_t il = 0; il < layers.size(); ++il) {
        const Qwen4Layer &L = layers[il];
        if (!L.recurrent)
          continue;
        const int64_t at = slot_[il] * specRows_;
        float *state = ssmState_[slot_[il]];
        HIPEP_KERNEL(hip_gated_delta_net(
            stream_, specConv_ + at * convChannels, specDecay_ + at * Hv,
            specBeta_ + at * Hv, nullptr, state,
            static_cast<const float *>(L.ssmALog.data),
            static_cast<const float *>(L.ssmDt.data), gdnOut_, state, rows, 1,
            Hk, Hv, D, D, 1.0f / std::sqrt(static_cast<float>(D)), 4, 0, 0,
            nullptr));
      }
    }
  }
  if (specPleIn_)
    HIPEP_HIP(draft::advanceWindows(stream_, pleState_, specPleIn_, 1,
                                    (hp_.pleConv - 1) * hp_.pleNgram,
                                    hp_.hc * hp_.nEmbd, specRows_, rows));
  history_.resize(history_.size() - specPending_ + rows);
  position_ += rows;
  specPending_ = 0;
}

void Qwen4Engine::mtpRows(const int32_t *tokens, const float *first,
                          const float *rest, const float *carryFrom, int64_t R,
                          int64_t pos, int64_t *posDev, bool predict) {
  const Qwen4Mtp &m = model_.mtp();
  const Qwen4Layer &L = m.layer;
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  profilePrefix_ = "mtp:";
  {
    HIPEP_PROFILE("input");
    HIPEP_KERNEL(hip_kquant_get_rows(
        stream_, model_.tokEmbd.data, tokens, cur_, R, model_.tokEmbd.ne[1], E,
        formatOf(model_.tokEmbd), ops_->errorFlag()));
    HIPEP_HIP(kernels::rmsNormRows(stream_, cur_, E,
                                   static_cast<const float *>(m.embdNorm.data),
                                   1, cur_, E, R, E, hp_.rmsEps));
    const float *gamma = static_cast<const float *>(m.hiddenNorm.data);
    HIPEP_HIP(kernels::rmsNormRows(stream_, first, E, gamma, hc, xn_, E, hc, E,
                                   hp_.rmsEps));
    if (R > 1)
      HIPEP_HIP(kernels::rmsNormRows(stream_, rest, E, gamma, hc, xn_ + hcE, E,
                                     (R - 1) * hc, E, hp_.rmsEps));
    // In stream order: after the rows above have read the old carry and the
    // pass's streams, before the block's own replace them.
    if (carryFrom)
      HIPEP_HIP(hipMemcpyAsync(carry_, carryFrom, hcE * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_));
    // Each stream's row is the embedding's projection plus its own.
    ops_->matmul(cur_, m.projEmbd, blk_, R);
    const int64_t rows = R * hc;
    for (int64_t r0 = 0; r0 < rows; r0 += options_.maxBatch) {
      const int64_t n = std::min(options_.maxBatch, rows - r0);
      ops_->matmul(xn_ + r0 * E, m.projHidden, gate_ + r0 * E, n);
    }
    HIPEP_HIP(draft::addStreams(stream_, gate_, blk_, res_, R, hc, E));
  }

  // The block is a full-attention layer at the rows' own positions. Nothing
  // reads what it makes of a row but the draft after the row, so only a last
  // row that is drafted from goes past the caches.
  const int64_t sequencePosition = position_;
  int64_t *const sequencePos = pos_;
  const int64_t cached = predict ? R - 1 : R;
  if (cached > 0) {
    position_ = pos;
    pos_ = posDev;
    resHalf_ = false;
    curFloat_ = true;
    blkHalf_ = false;
    hcMix(res_, L.hcAttnNorm, L.hcAttnDownInject, L.hcAttnUp, cur_, injw_,
          cached);
    attention(L, mtpSlot_, cached, /*oneToken=*/false, /*keysOnly=*/true);
  }
  if (predict) {
    if (cached > 0)
      HIPEP_HIP(hipMemcpyAsync(res_, res_ + cached * hcE, hcE * sizeof(float),
                               hipMemcpyDeviceToDevice, stream_));
    position_ = pos + cached;
    pos_ = posDev + (cached > 0 ? 1 : 0);
    stepSelects_ = qsa_ && (position_ + 1) / hp_.indexerKpool > qsaBudget_;
    resHalf_ = false;
    curFloat_ = true;
    blkHalf_ = false;
    hcMix(res_, L.hcAttnNorm, L.hcAttnDownInject, L.hcAttnUp, cur_, injw_, 1);
    attention(L, mtpSlot_, 1, /*oneToken=*/true);
    mixAfterBlock(L.hcFfnNorm, L.hcFfnDownInject, L.hcFfnUp, 1);
    moe(L, 1);
    streamsToFloat(1);
    blockToFloat(1);
    HIPEP_PROFILE("hc.postmix");
    HIPEP_HIP(kernels::hcPostMix(stream_, res_, blk_, injw_, 1, hc, E));
  }
  position_ = sequencePosition;
  pos_ = sequencePos;
  profilePrefix_ = nullptr;
}

void Qwen4Engine::mtpPick(int64_t step) {
  const Qwen4Mtp &m = model_.mtp();
  profilePrefix_ = "mtp:head.";
  hcMix(res_, m.headNorm, m.headDown, m.headUp, cur_, nullptr, 1);
  profilePrefix_ = "mtp:";
  if (headBits_) {
    const int64_t V = hp_.nVocab, E = hp_.nEmbd;
    const int64_t candidates = draft::screenCandidates(V);
    {
      HIPEP_PROFILE("head.screen");
      HIPEP_HIP(draft::signPlanes(stream_, cur_, signPlanes_, E));
      HIPEP_HIP(draft::screen(stream_, headBits_, headScale_, signPlanes_,
                              candidates_, V, E));
    }
    HIPEP_PROFILE("head.score");
    HIPEP_HIP(draft::scoreQ8_0(stream_, model_.output.data, cur_, candidates_,
                               logits_, candidates, E));
    HIPEP_HIP(draft::pick(stream_, logits_, 1, candidates, candidates_,
                          draftTok_ + step, draftProb_ + step));
  } else {
    HIPEP_PROFILE("head.output");
    ops_->matmul(cur_, model_.output, logits_, 1);
    HIPEP_HIP(draft::pick(stream_, logits_, 1, hp_.nVocab, nullptr,
                          draftTok_ + step, draftProb_ + step));
  }
  {
    HIPEP_PROFILE("head.read");
    HIPEP_HIP(hipMemcpyAsync(stageDraftTok_ + step, draftTok_ + step,
                             sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
    HIPEP_HIP(hipMemcpyAsync(stageDraftProb_ + step, draftProb_ + step,
                             sizeof(float), hipMemcpyDeviceToHost, stream_));
    HIPEP_HIP(hipStreamSynchronize(stream_));
  }
  profilePrefix_ = nullptr;
}

void Qwen4Engine::mtpStandBy(const int32_t *tokens, int64_t R,
                             const float *streams, int64_t pos) {
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  const int64_t held = static_cast<int64_t>(standByTokens_.size());
  if (held == 0)
    standByPos_ = pos;
  HIPEP_HIP(hipMemcpyAsync(standBy_ + held * hcE, streams,
                           R * hcE * sizeof(float), hipMemcpyDeviceToDevice,
                           stream_));
  standByTokens_.insert(standByTokens_.end(), tokens, tokens + R);
  // Room for a round's rows is kept: they are copied from the streams a
  // flush would write over.
  if (held + R > standByCap_ - specRows_)
    flushStandBy();
}

void Qwen4Engine::flushStandBy() {
  const int64_t R = static_cast<int64_t>(standByTokens_.size());
  if (R == 0)
    return;
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  std::copy(standByTokens_.begin(), standByTokens_.end(), stageStandBy_);
  HIPEP_HIP(hipMemcpyAsync(tokens_, stageStandBy_, R * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream_));
  stageStandByPos_[0] = standByPos_;
  HIPEP_HIP(hipMemcpyAsync(mtpPos_, stageStandByPos_, sizeof(int64_t),
                           hipMemcpyHostToDevice, stream_));
  // The last row's streams are then the carry: what the row after it reads.
  mtpRows(tokens_, standBy_, standBy_ + hcE, standBy_ + (R - 1) * hcE, R,
          standByPos_, mtpPos_, /*predict=*/false);
  standByTokens_.clear();
}

void Qwen4Engine::draftAfter(const int32_t *tokens, int64_t R,
                             const float *first, const float *rest,
                             const float *carryFrom, int64_t pos) {
  drafts_.clear();
  draftToken_ = tokens[R - 1];
  draftPos_ = pos + R - 1;
  std::copy(tokens, tokens + R, stageTokens_);
  HIPEP_HIP(hipMemcpyAsync(tokens_, stageTokens_, R * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream_));
  // The rows' first position, the last row's, then each draft's.
  stageMtpPos_[0] = pos;
  for (int64_t i = 0; i <= draft_; ++i)
    stageMtpPos_[i + 1] = pos + R - 1 + i;
  HIPEP_HIP(hipMemcpyAsync(mtpPos_, stageMtpPos_,
                           (draft_ + 2) * sizeof(int64_t),
                           hipMemcpyHostToDevice, stream_));
  mtpRows(tokens_, first, rest, carryFrom, R, pos, mtpPos_, /*predict=*/true);
  // Draft i is run at position pos + R + i, which the context must hold.
  const int64_t steps = std::min(draft_, capacity_ - (pos + R));
  if (steps <= 0) {
    HIPEP_HIP(hipStreamSynchronize(stream_));
    return;
  }
  float kept = 1.0f; // the chance that the model keeps every draft so far
  for (int64_t i = 0;; ++i) {
    mtpPick(i);
    kept *= stageDraftProb_[i];
    if (!(kept >= options_.draftMinProb))
      break;
    drafts_.push_back(stageDraftTok_[i]);
    if (i + 1 == steps)
      break;
    // One more draft would make the pass one of i + 3 rows.
    const float more =
        options_.draftMoreProb +
        options_.draftMoreStep *
            static_cast<float>(std::max<int64_t>(0, i + 3 - kCheapRows));
    if (!(kept >= more))
      break;
    // A draft's row reads the streams the block left for the row before it.
    mtpRows(draftTok_ + i, res_, nullptr, nullptr, 1, pos + R + i,
            mtpPos_ + i + 2, /*predict=*/true);
  }
}

void Qwen4Engine::draftByMtp(const int32_t *tokens, int64_t R) {
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  if (standByTokens_.empty()) {
    // The tokens enter the block's caches with the streams the pass computed
    // before each, and the last of them, the model's own next token, drafts.
    draftAfter(tokens, R, res_, res_ + hcE, res_ + (R - 1) * hcE,
               position_ - (R - 1));
    return;
  }
  // They follow rows the block has yet to cache: those, then the draft.
  mtpStandBy(tokens, R, res_, position_ - (R - 1));
  flushStandBy();
  draftAfter(tokens + R - 1, 1, carry_, nullptr, nullptr, position_);
}

void Qwen4Engine::generate(int32_t token, std::vector<int32_t> &out) {
  if (draft_ <= 0)
    throw std::runtime_error("generate() needs EngineOptions::draft");
  if (position_ + 1 > capacity_)
    throw std::runtime_error("the sequence would pass the context of " +
                             std::to_string(capacity_) + " tokens");
  reservePages(position_ + 1);
  using Clock = std::chrono::steady_clock;
  const auto msSince = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };
  if (draftPos_ != position_ || draftToken_ != token) {
    const Clock::time_point t = Clock::now();
    if (drafterDrafts_) {
      if (mtp_) {
        // The row held for this position, should another token take it.
        const int64_t held = static_cast<int64_t>(standByTokens_.size());
        if (held > 0 && standByPos_ + held - 1 == position_) {
          standByTokens_.back() = token;
        } else {
          flushStandBy();
          mtpStandBy(&token, 1, carry_, position_);
        }
      }
      dflashDraft(token);
    } else {
      // Whatever rows the block holds are before this one.
      flushStandBy();
      draftAfter(&token, 1, carry_, nullptr, nullptr, position_);
    }
    draftMs_ = msSince(t);
  }
  const int64_t at = position_;
  const int64_t n = static_cast<int64_t>(drafts_.size());
  std::vector<int32_t> rows(1, token);
  rows.insert(rows.end(), drafts_.begin(), drafts_.end());
  const Clock::time_point passAt = Clock::now();
  speculate(rows.data(), n + 1);
  const double passMs = msSince(passAt);
  // Row i's pick is the token after it: a draft stands while it is that.
  int64_t kept = 0;
  while (kept < n && drafts_[kept] == stageTop_[kept])
    ++kept;
  out.assign(drafts_.begin(), drafts_.begin() + kept);
  out.push_back(stageTop_[kept]);
  ++draftStats_.rounds;
  draftStats_.drafted += n;
  draftStats_.accepted += kept;
  if (drafterDrafts_)
    ++draftStats_.drafterRounds;
  commit(kept + 1);
  if (position_ >= capacity_) {
    draftPos_ = -1;
    HIPEP_HIP(hipStreamSynchronize(stream_));
    return;
  }
  const int64_t R = kept + 1;
  if (drafter_ && mtp_)
    routeDrafts(R, draftMs_ + passMs);
  // The tokens the sequence now holds after `token` enter the caches of
  // the one that drafts, and the model's own next token, the last of them,
  // drafts the next round. The other, standing by, holds them for later.
  const Clock::time_point t = Clock::now();
  if (drafterDrafts_) {
    if (mtp_)
      mtpStandBy(out.data(), R, res_, at + 1);
    dflashKeep(R, at);
    dflashDraft(out.back());
  } else {
    if (drafter_) {
      dflashKeep(R, at);
      // A pass's features follow those held.
      if (dfHeld_ + specRows_ > dfHeldMost_)
        dflashInject();
    }
    draftByMtp(out.data(), R);
  }
  draftMs_ = msSince(t);
}

void Qwen4Engine::routeDrafts(int64_t tokens, double ms) {
  lately_.add(tokens, ms);
  if (!drafterDrafts_) {
    if (turnLeft_ > 0)
      --turnLeft_;
    // Each round's tokens are its kept drafts and the one after them.
    if (turnLeft_ > 0 || lately_.rounds < kTrialRounds ||
        lately_.sum(lately_.tokens) < kTrialKept + kTrialRounds)
      return;
    level_ = lately_.rate();
    drafterDrafts_ = true;
    lately_ = Lately();
    ++draftStats_.trials;
    return;
  }
  // A trial is judged at its end, and before it only to give up one that is
  // far behind: a few rounds say little more than that.
  const int64_t n = lately_.rounds;
  if (n < kTrialRoundsLeast)
    return;
  const double least = n < kTrialRounds    ? kTrialLeast
                       : n == kTrialRounds ? kTrialMargin
                                           : 1.0;
  if (lately_.rate() >= least * level_) {
    if (n == kTrialRounds) {
      ++draftStats_.switches;
      turn_ = kTurnRounds;
    }
    return;
  }
  drafterDrafts_ = false;
  lately_ = Lately();
  if (n <= kTrialRounds)
    turn_ = std::min(2 * turn_, kTurnRoundsMost);
  turnLeft_ = turn_;
}

} // namespace hipep::gguf
