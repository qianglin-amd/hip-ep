/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The engine for a host that picks the tokens itself (Qwen4Engine::push,
// keep, draft): a server that samples, and that says of a round's drafts only
// after the pass which of them stay. generate() is the same round with the
// picks made here.

#include "HipCheck.h"
#include "Qwen4Engine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace hipep::gguf {

void Qwen4Engine::reserveHostRows(int64_t rows) {
  if (rows <= hostRowsMost_)
    return;
  const int64_t most = std::max<int64_t>(rows, 2 * hostRowsMost_);
  float *grown = nullptr;
  HIPEP_HIP(hipMalloc(&grown, most * hp_.nEmbd * sizeof(float)));
  if (hostRows_) {
    HIPEP_HIP(hipMemcpyAsync(grown, hostRows_,
                             hostRowsMost_ * hp_.nEmbd * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    HIPEP_HIP(hipStreamSynchronize(stream_));
    (void)hipFree(hostRows_);
  }
  hostRows_ = grown;
  hostRowsMost_ = most;
}

void Qwen4Engine::push(const int32_t *tokens, int64_t n, int64_t from,
                       int64_t row) {
  if (n <= 0)
    return;
  from = std::clamp<int64_t>(from, 0, n);
  settlePass();
  // Whether draft() has entered the first token into the MTP block's caches.
  const bool entered =
      mtp_ && draftPos_ == position_ && draftToken_ == tokens[0];
  admit(n);
  if (!pickSetUp_)
    setUpPick();
  const int64_t rows = n - from;
  reserveHostRows(row + rows);
  if (static_cast<int64_t>(hostPicks_.size()) < row + rows)
    hostPicks_.resize(row + rows);
  std::fill(hostPicks_.begin() + row, hostPicks_.begin() + row + rows, -1);
  hostLogitsRows_ = 0;

  if (draft_ > 0 && n <= specRows_) {
    // A pass that can be taken back, whole or in part (keep()).
    hostFrom_ = from;
    hostAt_ = row;
    speculate(tokens, n);
    hostFrom_ = -1;
    passEntered_ = entered;
    std::copy(stageTop_ + from, stageTop_ + n, hostPicks_.begin() + row);
    return;
  }
  if (n == 1 && rows == 1) {
    // The one-token step, its graph replayed: the row is copied beside it.
    forward(tokens, 1, 0, nullptr, /*pick=*/true);
    HIPEP_HIP(hipMemcpyAsync(hostRows_ + row * hp_.nEmbd, cur_,
                             hp_.nEmbd * sizeof(float), hipMemcpyDeviceToDevice,
                             stream_));
    hostPicks_[row] = stagePicked_->token;
    return;
  }
  for (int64_t a = 0; a < n; a += options_.maxBatch) {
    const int64_t T = std::min(options_.maxBatch, n - a);
    const int64_t first = std::max<int64_t>(from - a, 0);
    if (first >= T) {
      forward(tokens + a, T, T, nullptr);
      continue;
    }
    hostFrom_ = first;
    hostAt_ = row + a + first - from;
    passSketched_ = false;
    forward(tokens + a, T, first, nullptr);
    hostFrom_ = -1;
    if (!passSketched_)
      continue; // more rows than the sketch takes: the host has the logits
    HIPEP_HIP(hipMemcpyAsync(stagePassPicks_, passPicks_,
                             (T - first) * sizeof(head::Pick),
                             hipMemcpyDeviceToHost, stream_));
    HIPEP_HIP(hipStreamSynchronize(stream_));
    for (int64_t i = 0; i < T - first; ++i) {
      const head::Pick p = stagePassPicks_[i];
      if (p.token >= 0 && p.count <= head::kCandidates)
        hostPicks_[hostAt_ + i] = p.token;
    }
  }
}

void Qwen4Engine::keep(int64_t rows) {
  const int64_t n = specPending_;
  if (n == 0)
    return;
  rows = std::clamp<int64_t>(rows, 0, n);
  if (rows == 0) {
    // Nothing of the pass is the sequence's: its states were never written.
    history_.resize(history_.size() - n);
    specPending_ = 0;
    return;
  }
  const int64_t at = position_;
  kept_.assign(history_.end() - n, history_.end() - n + rows);
  commit(rows);
  if (drafter_) {
    dflashKeep(rows, at);
    if (dfHeld_ + specRows_ > dfHeldMost_)
      dflashInject();
  }
  if (!mtp_)
    kept_.clear();
}

// The MTP block's rows for the tokens a pass kept read the streams that pass
// left in res_, so they are entered before anything else runs: by draft(),
// with the token after them, or here where none is drafted from.
void Qwen4Engine::settlePass() {
  keep(specPending_);
  if (kept_.empty())
    return;
  const int64_t hcE = hp_.hc * hp_.nEmbd;
  const int64_t n = static_cast<int64_t>(kept_.size());
  const int64_t start = passEntered_ ? 1 : 0, R = n - start;
  const int64_t at = position_ - n;
  const float *last = res_ + (n - 1) * hcE;
  if (R > 0) {
    std::copy(kept_.begin() + start, kept_.end(), stageTokens_);
    HIPEP_HIP(hipMemcpyAsync(tokens_, stageTokens_, R * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
    stageMtpPos_[0] = at + start;
    HIPEP_HIP(hipMemcpyAsync(mtpPos_, stageMtpPos_, sizeof(int64_t),
                             hipMemcpyHostToDevice, stream_));
    mtpRows(tokens_, start ? res_ : carry_, start ? res_ + hcE : res_, last, R,
            at + start, mtpPos_, /*predict=*/false);
    // The next pass stages its own tokens in the same memory.
    HIPEP_HIP(hipStreamSynchronize(stream_));
  } else {
    HIPEP_HIP(hipMemcpyAsync(carry_, last, hcE * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
  }
  kept_.clear();
}

const std::vector<int32_t> &Qwen4Engine::draft(int32_t token, int64_t most) {
  keep(specPending_);
  if (draft_ <= 0 || most <= 0 || position_ + 1 >= capacity_) {
    drafts_.clear();
    return drafts_;
  }
  reservePages(position_ + 1);
  const int64_t whole = draft_;
  draft_ = std::min(draft_, most);
  if (drafter_) {
    dflashDraft(token);
  } else if (kept_.empty()) {
    draftAfter(&token, 1, carry_, nullptr, nullptr, position_);
  } else {
    const int64_t hcE = hp_.hc * hp_.nEmbd;
    const int64_t n = static_cast<int64_t>(kept_.size());
    const int64_t start = passEntered_ ? 1 : 0;
    std::vector<int32_t> ids(kept_.begin() + start, kept_.end());
    ids.push_back(token);
    draftAfter(ids.data(), static_cast<int64_t>(ids.size()),
               start ? res_ : carry_, start ? res_ + hcE : res_,
               res_ + (n - 1) * hcE, position_ - n + start);
    kept_.clear();
  }
  draft_ = whole;
  return drafts_;
}

const float *Qwen4Engine::rowLogits(int64_t rows) {
  if (rows <= hostLogitsRows_)
    return hostLogits_;
  const int64_t V = hp_.nVocab;
  if (rows > hostLogitsMost_) {
    if (hostLogits_)
      (void)hipHostFree(hostLogits_);
    hostLogits_ = nullptr;
    HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&hostLogits_),
                            rows * V * sizeof(float)));
    hostLogitsMost_ = rows;
  }
  for (int64_t r = 0; r < rows; r += logitRows_) {
    const int64_t n = std::min(logitRows_, rows - r);
    ops_->matmul(hostRows_ + r * hp_.nEmbd, model_.output, logits_, n);
    HIPEP_HIP(hipMemcpyAsync(hostLogits_ + r * V, logits_,
                             n * V * sizeof(float), hipMemcpyDeviceToHost,
                             stream_));
  }
  HIPEP_HIP(hipStreamSynchronize(stream_));
  hostLogitsRows_ = rows;
  return hostLogits_;
}

} // namespace hipep::gguf
