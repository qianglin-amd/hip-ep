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
#include <cstring>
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

// What is held apart from the states and the caches would be part of the
// sequence too: a pending pass, and the rows the drafters' caches are behind
// by.
void Qwen4Engine::settleAll() {
  settlePass();
  flushStandBy();
  if (drafter_)
    dflashInject();
}

Qwen4Engine::SavedSequence Qwen4Engine::save() {
  settleAll();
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

int64_t Qwen4Engine::savedPosition(const Saved &saved) {
  return saved.position;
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
  dropHeld();
}

void Qwen4Engine::dropHeld() {
  specPending_ = 0;
  kept_.clear();
  draftPos_ = -1;
  dfHeld_ = 0;
  standByTokens_.clear();
}

namespace {

// What exportState() writes, then the states' bytes and, with pages, the
// sequence's tokens and its pages.
struct StateHeader {
  static constexpr uint64_t kMagic = 0x3145544154534748; // "HGSTATE1"
  uint64_t magic = kMagic;
  int64_t position = 0, ruleHeld = 0, states = 0;
  int64_t tokens = 0, pages = 0, pageBytes = 0;
};

} // namespace

int64_t Qwen4Engine::stateBytes(bool pages) {
  settleAll();
  int64_t bytes = sizeof(StateHeader);
  for (const StatePart &p : stateParts(/*most=*/false))
    bytes += p.bytes;
  if (pages)
    bytes += position_ * static_cast<int64_t>(sizeof(int32_t)) +
             ((position_ + pages_->positions() - 1) >> pages_->shift()) *
                 static_cast<int64_t>(pages_->bytes());
  return bytes;
}

void Qwen4Engine::exportState(void *to, bool pages) {
  settleAll();
  HIPEP_HIP(hipStreamSynchronize(stream_));
  const std::vector<StatePart> parts = stateParts(/*most=*/false);
  StateHeader h;
  h.position = position_;
  h.ruleHeld = ruleHeld_;
  for (const StatePart &p : parts)
    h.states += p.bytes;
  if (pages) {
    h.tokens = position_;
    h.pages = (position_ + pages_->positions() - 1) >> pages_->shift();
    h.pageBytes = static_cast<int64_t>(pages_->bytes());
  }
  uint8_t *at = static_cast<uint8_t *>(to);
  std::memcpy(at, &h, sizeof(h));
  at += sizeof(h);
  for (const StatePart &p : parts) {
    HIPEP_HIP(hipMemcpy(at, p.data, p.bytes, hipMemcpyDeviceToHost));
    at += p.bytes;
  }
  if (h.tokens > 0)
    std::memcpy(at, history_.data(), h.tokens * sizeof(int32_t));
  at += h.tokens * sizeof(int32_t);
  for (int64_t i = 0; i < h.pages; ++i, at += h.pageBytes)
    HIPEP_HIP(
        hipMemcpy(at, pages_->page(i), h.pageBytes, hipMemcpyDeviceToHost));
}

void Qwen4Engine::importState(const void *from, int64_t bytes) {
  const uint8_t *at = static_cast<const uint8_t *>(from);
  StateHeader h;
  if (bytes < static_cast<int64_t>(sizeof(h)))
    throw std::runtime_error("not a saved sequence");
  std::memcpy(&h, at, sizeof(h));
  at += sizeof(h);
  if (h.magic != StateHeader::kMagic || h.position < 0 ||
      h.position > capacity_ || h.states < 0 || h.tokens < 0 || h.pages < 0 ||
      (h.tokens > 0 &&
       (h.tokens != h.position ||
        h.pageBytes != static_cast<int64_t>(pages_->bytes()))) ||
      bytes != static_cast<int64_t>(sizeof(h)) + h.states +
                   h.tokens * static_cast<int64_t>(sizeof(int32_t)) +
                   h.pages * h.pageBytes)
    throw std::runtime_error("not a saved sequence of this engine");
  if (h.tokens == 0) {
    settleAll();
    if (h.position > position_)
      throw std::runtime_error("the sequence does not hold the positions "
                               "before the saved states");
  }
  HIPEP_HIP(hipStreamSynchronize(stream_));
  const uint8_t *tokens = at + h.states;
  if (h.tokens > 0) {
    pages_->adopt({}, stream_);
    pages_->reserve(std::max<int64_t>(h.position, 1), stream_);
    HIPEP_HIP(hipStreamSynchronize(stream_));
    history_.resize(h.tokens);
    std::memcpy(history_.data(), tokens, h.tokens * sizeof(int32_t));
    const uint8_t *page = tokens + h.tokens * sizeof(int32_t);
    for (int64_t i = 0; i < h.pages; ++i, page += h.pageBytes)
      HIPEP_HIP(
          hipMemcpy(pages_->page(i), page, h.pageBytes, hipMemcpyHostToDevice));
  } else {
    history_.resize(h.position);
  }
  position_ = h.position;
  ruleHeld_ = h.ruleHeld;
  int64_t states = 0;
  const std::vector<StatePart> parts = stateParts(/*most=*/false);
  for (const StatePart &p : parts)
    states += p.bytes;
  if (states != h.states)
    throw std::runtime_error("a saved sequence of an engine set up otherwise");
  for (const StatePart &p : parts) {
    HIPEP_HIP(hipMemcpy(p.data, at, p.bytes, hipMemcpyHostToDevice));
    at += p.bytes;
  }
  dropHeld();
}

} // namespace hipep::gguf
