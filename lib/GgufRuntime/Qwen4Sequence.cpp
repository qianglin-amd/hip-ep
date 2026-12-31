/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Sequences put aside and taken up again (Qwen4Engine::save, restore). What a
// sequence has for each of its positions lies in pages, which a saved one
// holds together with whoever else began the same way (KvPages.h). The rest
// is of its last position alone - the delta rules' states and windows - and
// is copied: it cannot be cut back to an earlier position, so a sequence goes
// on only from where it was saved.

#include "HipCheck.h"
#include "Qwen4Engine.h"

#include <algorithm>
#include <stdexcept>

namespace hipep::gguf {

struct Qwen4Engine::Saved {
  const Qwen4Engine *engine = nullptr;
  KvPages::Run pages;
  DevicePool::Block state; // stateParts(), one after another
  int64_t position = 0, ruleHeld = 0;
  std::vector<int32_t> history;
  // Which of two sources drafts (routeDrafts).
  bool drafterDrafts = false;
  Lately lately;
  double level = 0.0;
  int64_t turnLeft = 0, turn = 0;
};

std::vector<Qwen4Engine::StatePart> Qwen4Engine::stateParts(bool most) const {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, D = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * D + Hv * D;
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  std::vector<StatePart> parts;
  const auto add = [&](void *data, int64_t bytes) {
    if (data && bytes > 0)
      parts.push_back({static_cast<uint8_t *>(data), bytes});
  };
  constexpr int64_t kFloat = sizeof(float);
  add(convSlab_, static_cast<int64_t>(convState_.size()) * (hp_.ssmConv - 1) *
                     convChannels * kFloat);
  for (float *state : ssmState_)
    add(state, Hv * D * D * kFloat);
  // The terms the logs hold are not folded into the states for this: a
  // sequence folds where it would have, to the same bits.
  if (most || ruleHeld_ > 0)
    for (const step::GdnLog &log : ruleLog_) {
      add(log.delta, step::gdnDeltaFloats(Hv, D) * kFloat);
      add(log.keys, step::gdnKeyFloats(Hk, D) * kFloat);
      add(log.decay, step::gdnDecayFloats(Hv) * kFloat);
    }
  add(pleState_, (hp_.pleConv - 1) * hp_.pleNgram * hcE * kFloat);
  add(carry_, hcE * kFloat);
  if (drafter_) {
    // The drafter's caches are not paged: the rows its next blocks see.
    const Dflash2HParams &d = drafter_->hparams();
    const int64_t rowBytes = d.nHeadKv * d.headDim * 2;
    const int64_t rows =
        most ? std::min(d.window, dfRows_) : std::min(d.window, position_);
    const int64_t at = most ? 0 : position_ - rows;
    for (const std::vector<void *> *caches : {&dfK_, &dfV_})
      for (void *cache : *caches)
        add(static_cast<uint8_t *>(cache) + at * rowBytes, rows * rowBytes);
  }
  return parts;
}

Qwen4Engine::SavedSequence Qwen4Engine::save() {
  // The rows the drafters' caches are behind by: held apart from the caches,
  // they would be part of the sequence too.
  flushStandBy();
  if (drafter_)
    dflashInject();
  if (!states_) {
    int64_t bytes = 0;
    for (const StatePart &p : stateParts(/*most=*/true))
      bytes += p.bytes;
    states_ = std::make_unique<DevicePool>(std::max<int64_t>(bytes, 1));
  }
  auto s = std::make_shared<Saved>();
  s->engine = this;
  s->pages = pages_->hold(position_);
  s->state = states_->take();
  if (!s->state)
    throw std::runtime_error("no device memory for a saved sequence's states");
  uint8_t *to = static_cast<uint8_t *>(s->state.get());
  for (const StatePart &p : stateParts(/*most=*/false)) {
    HIPEP_HIP(
        hipMemcpyAsync(to, p.data, p.bytes, hipMemcpyDeviceToDevice, stream_));
    to += p.bytes;
  }
  s->position = position_;
  s->ruleHeld = ruleHeld_;
  s->history = history_;
  s->drafterDrafts = drafterDrafts_;
  s->lately = lately_;
  s->level = level_;
  s->turnLeft = turnLeft_;
  s->turn = turn_;
  return s;
}

void Qwen4Engine::restore(const SavedSequence &saved) {
  if (!saved || saved->engine != this)
    throw std::runtime_error("a sequence is restored by the engine that saved "
                             "it");
  const Saved &s = *saved;
  pages_->adopt(s.pages, stream_);
  pages_->reserve(1, stream_); // where dense attention reads its window
  position_ = s.position;
  ruleHeld_ = s.ruleHeld;
  history_ = s.history;
  drafterDrafts_ = s.drafterDrafts;
  lately_ = s.lately;
  level_ = s.level;
  turnLeft_ = s.turnLeft;
  turn_ = s.turn;
  // The parts are as they were saved: they follow from what is set above.
  const uint8_t *from = static_cast<const uint8_t *>(s.state.get());
  for (const StatePart &p : stateParts(/*most=*/false)) {
    HIPEP_HIP(hipMemcpyAsync(p.data, from, p.bytes, hipMemcpyDeviceToDevice,
                             stream_));
    from += p.bytes;
  }
  // Nothing drafted or held for the sequence that was here is this one's.
  // Its drafts are made again, from carry_ and the drafters' caches.
  specPending_ = 0;
  draftPos_ = -1;
  dfHeld_ = 0;
  standByTokens_.clear();
}

} // namespace hipep::gguf
