/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Qwen4Engine.h"

#include "Dense.h"
#include "Draft.h"
#include "Gdn.h"
#include "HipCheck.h"
#include "Kernels.h"
#include "Moe.h"
#include "Qsa.h"
#include "Step.h"
#include "StepGdn.h"
#include "StepMoe.h"

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hipep::gguf {

namespace {

// The most tokens of a pass that are computed as one-token steps compute
// them, bit for bit: drafted generation's rounds, whose picks must be those
// of decoding a token at a time. No more than the products of a few rows
// take (Ops::matmulQ8).
constexpr int64_t kStepRows = 8;
static_assert(Qwen4Engine::kMaxDraft + 1 <= kStepRows,
              "a round's pass must be one of steps");
static_assert(kStepRows <= kernels::kHcFusedRows,
              "a step's mixers are the fused ones");

// From this many tokens the gated delta rule runs chunked (the kernel's own
// threshold).
constexpr int64_t kChunkedRuleTokens = 16;

// From this many tokens the routed experts run grouped by expert (Moe.h);
// with fewer, most experts have a single route and the per-route kernels are
// as fast.
constexpr int64_t kGroupedMoeTokens = 32;
// Rows a half mixer takes at a time (Qwen4Engine::hcMix), and a step of a
// mixer after a block, which holds the normed streams of three steps
// (Qwen4Engine::mixAfterBlock).
constexpr int64_t kMixerRows = 384;
constexpr int64_t kChainRows = 256;
// Rows the PLE takes at a time after its projections (Qwen4Engine::ple).
constexpr int64_t kPleRows = 128;
// Rows the gated delta rule takes at a time between its projections
// (Qwen4Engine::gatedDeltaRule); whole chunks of the chunked rule.
constexpr int64_t kRuleRows = 1024;
// Rows from which a pass that wants at most its last row's logits stops the
// others at the last layer's caches (endsInLastRow). Below, what that saves
// is within a pass's noise, and the pass stays the one its rows have
// together.
constexpr int64_t kLastRowTokens = 1024;
// Rows of logits the head computes at a time.
constexpr int64_t kLogitRows = 512;

int64_t roundUp(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

// The types whose products read a sum of each Q8_1 activation block.
bool readsSums(uint32_t type) { return type == kQ4_K || type == kQ5_K; }

} // namespace

int Qwen4Engine::formatOf(const Tensor &t) {
  const int f = kquantFormat(t.type);
  if (f < 0)
    throw std::runtime_error("a packed weight has GGML type " +
                             std::to_string(t.type) +
                             ", which no K-quant kernel reads");
  return f;
}

#define HIPEP_PROFILE(name) ProfileScope hipep_profile_scope_(*this, name)

hipEvent_t Qwen4Engine::profileEvent() {
  if (profileEventsUsed_ == profileEvents_.size()) {
    hipEvent_t e;
    HIPEP_HIP(hipEventCreate(&e));
    profileEvents_.push_back(e);
  }
  return profileEvents_[profileEventsUsed_++];
}

Qwen4Engine::ProfileScope::ProfileScope(Qwen4Engine &e, const char *n)
    : engine(e), name(n) {
  if (!engine.profile_ || !name)
    return;
  if (engine.profileSync_) {
    HIPEP_HIP(hipStreamSynchronize(engine.stream_));
    began = std::chrono::steady_clock::now();
    return;
  }
  start = engine.profileEvent();
  HIPEP_HIP(hipEventRecord(start, engine.stream_));
}

Qwen4Engine::ProfileScope::~ProfileScope() {
  if (!engine.profile_ || !name)
    return;
  if (engine.profileSync_) {
    (void)hipStreamSynchronize(engine.stream_);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - began;
    engine.profileMarks_.push_back(
        {name, nullptr, nullptr, elapsed.count(), engine.profilePrefix_});
    return;
  }
  hipEvent_t end = engine.profileEvent();
  (void)hipEventRecord(end, engine.stream_);
  engine.profileMarks_.push_back(
      {name, start, end, 0.0, engine.profilePrefix_});
}

void Qwen4Engine::printProfile() {
  HIPEP_HIP(hipStreamSynchronize(stream_));
  std::map<std::string, ProfileEntry> totals;
  for (const ProfileMark &m : profileMarks_) {
    float ms = static_cast<float>(m.hostMs);
    if (m.start)
      HIPEP_HIP(hipEventElapsedTime(&ms, m.start, m.end));
    ProfileEntry &entry =
        totals[std::string(m.prefix ? m.prefix : "") + m.name];
    ++entry.calls;
    entry.seconds += ms * 1e-3;
  }
  profileMarks_.clear();
  profileEventsUsed_ = 0;
  if (totals.empty())
    return;
  double total = 0.0;
  for (const auto &[name, entry] : totals)
    total += entry.seconds;
  std::vector<std::pair<std::string, ProfileEntry>> sorted(totals.begin(),
                                                           totals.end());
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    return a.second.seconds > b.second.seconds;
  });
  std::fprintf(stderr, "%-24s %8s %10s %7s\n", "stage", "calls", "ms", "share");
  for (const auto &[name, entry] : sorted)
    std::fprintf(stderr, "%-24s %8lld %10.2f %6.1f%%\n", name.c_str(),
                 (long long)entry.calls, entry.seconds * 1e3,
                 100.0 * entry.seconds / total);
  std::fprintf(stderr, "%-24s %8s %10.2f\n", "total", "", total * 1e3);
}

void *Qwen4Engine::allocBytes(size_t bytes, bool pinned) {
  void *p = nullptr;
  if (pinned)
    HIPEP_HIP(hipHostMalloc(&p, bytes));
  else
    HIPEP_HIP(hipMalloc(&p, bytes));
  (pinned ? pinned_ : allocations_).push_back(p);
  return p;
}

Qwen4Engine::Qwen4Engine(const Qwen4Model &model, const EngineOptions &options)
    : model_(model), hp_(model.hparams()), options_(options) {
  const char *profile = std::getenv("HIPEP_GGUF_PROFILE");
  profile_ = profile && std::strcmp(profile, "0") != 0;
  profileSync_ = profile_ && std::strcmp(profile, "2") == 0;
  const char *graph = std::getenv("HIPEP_GGUF_GRAPH");
  useGraph_ = !profile_ && !(graph && std::strcmp(graph, "0") == 0);
  HIPEP_HIP(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  const int64_t B = std::max<int64_t>(1, options.maxBatch);
  options_.maxBatch = B;
  capacity_ = roundUp(std::max<int64_t>(options.context, 1), kKeyTile);
  if (options.draft > 0) {
    drafter_ = options.drafter;
    if (!drafter_ && !model.mtp())
      throw std::runtime_error(
          "the model holds no multi-token prediction block to draft with");
    if (B < 2)
      throw std::runtime_error(
          "drafting needs micro-batches of two tokens or more");
    draft_ = std::min({options.draft, kMaxDraft, B - 1});
    if (drafter_)
      draft_ = std::min(draft_, drafter_->hparams().block - 1);
    specRows_ = draft_ + 1;
    // A captured step holds no row of a drafter.
    useGraph_ = false;
    // A gate that is given is every draft's unless the late one is given
    // too.
    mtp_ = !drafter_ || (options.drafterAuto && model.mtp());
    drafterDrafts_ = drafter_ && !mtp_;
    const bool given = options_.draftMinProb >= 0.0f;
    dflashMinProb_ = given ? options_.draftMinProb : 0.6f;
    if (!given)
      options_.draftMinProb = 0.4f;
    if (options_.draftMoreProb < 0.0f)
      options_.draftMoreProb = given ? options_.draftMinProb : 0.5f;
    if (options_.draftMoreStep < 0.0f)
      options_.draftMoreStep = given ? 0.0f : 0.1f;
  }

  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  const int64_t D = hp_.headDim;
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, Ds = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * Ds + Hv * Ds;
  const int64_t kUsed = hp_.nExpertUsed;

  int64_t qkvzWidth = 0, loWidth = 0;
  int64_t recurrent = 0, attention = 0;
  for (const Qwen4Layer &L : model.layers()) {
    loWidth =
        std::max({loWidth, L.hcAttnDownInject.ne[1], L.hcFfnDownInject.ne[1]});
    if (L.recurrent) {
      qkvzWidth = std::max(qkvzWidth, L.qkvGate.ne[1]);
      slot_.push_back(recurrent++);
    } else {
      slot_.push_back(attention++);
    }
  }
  loWidth = std::max(loWidth, model.headDown.ne[1]);
  const bool mtp = mtp_;
  if (mtp) {
    const Qwen4Mtp &m = model.mtp();
    loWidth = std::max({loWidth, m.layer.hcAttnDownInject.ne[1],
                        m.layer.hcFfnDownInject.ne[1], m.headDown.ne[1]});
    mtpSlot_ = attention++;
  }

  int64_t widest = std::max({hcE, hp_.ssmInner, hp_.nHead * D, E});
  if (drafter_) {
    const Dflash2HParams &d = drafter_->hparams();
    widest = std::max(
        {widest, d.nFf, static_cast<int64_t>(d.tapLayers.size()) * d.nEmbd});
  }
  ops_ = std::make_unique<Ops>(stream_, B, widest);

  const int64_t windowFloats = (hp_.ssmConv - 1) * convChannels;
  convSlab_ = alloc<float>(recurrent * windowFloats);
  for (int64_t i = 0; i < recurrent; ++i) {
    convState_.push_back(convSlab_ + i * windowFloats);
    ssmState_.push_back(alloc<float>(Hv * Ds * Ds));
    if (step::rules(Hk, Hv, Ds, hp_.ssmConv))
      ruleLog_.push_back(allocRuleLog());
  }
  if (hp_.pleLayer >= 0)
    pleState_ = alloc<float>((hp_.pleConv - 1) * hp_.pleNgram * hcE);

  tokens_ = alloc<int32_t>(B);
  pos_ = alloc<int64_t>(kStepRows + 3);
  ruleHeldDev_ = reinterpret_cast<const int32_t *>(pos_ + kStepRows);
  signal_ = reinterpret_cast<int32_t *>(pos_ + kStepRows + 1);
  lastPos_ = pos_ + kStepRows + 2;
  HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&stagePos_),
                          (kStepRows + 3) * sizeof(int64_t)));
  HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&stageTokens_),
                          B * sizeof(int32_t)));
  HIPEP_HIP(
      hipHostMalloc(reinterpret_cast<void **>(&stagePle_),
                    std::max<int64_t>(1, B * hp_.pleHeads) * sizeof(int32_t)));
  res_ = alloc<float>(B * hcE);
  xn_ = alloc<float>(B * hcE);
  gate_ = alloc<float>(B * hcE);
  loInj_ = alloc<float>(B * loWidth);
  lo_ = alloc<float>(B * hp_.hcLowRank);
  injw_ = alloc<float>(B * hc);
  injwNext_ = alloc<float>(B * hc);
  hcScales_ = alloc<float>(hc);
  cur_ = alloc<float>(B * E);
  blk_ = alloc<float>(B * E);

  qkvz_ = alloc<float>(B * qkvzWidth);
  ba_ = alloc<float>(B * 2 * Hv);
  conv_ = alloc<float>(B * convChannels);
  q_ = alloc<float>(B * Hk * Ds);
  k_ = alloc<float>(B * Hk * Ds);
  v_ = alloc<float>(B * Hv * Ds);
  g_ = alloc<float>(B * Hv);
  beta_ = alloc<float>(B * Hv);
  gdnOut_ = alloc<float>(B * Hv * Ds);
  conv16_ = alloc<uint16_t>(B * convChannels);
  gdnOut16_ = alloc<uint16_t>(B * Hv * Ds);
  // The rule is given fewer than 2 kRuleRows rows at a time.
  const int64_t ruleRows = std::min(B, 2 * kRuleRows - 1);
  if (gdn::chunks(ruleRows, Hk, Hv, Ds))
    rulePrep_ = alloc<uint16_t>(gdn::prepValues(ruleRows, Hv));
  decay_ = alloc<float>(B * Hv);
  betaRaw_ = alloc<float>(B * Hv);
  y_ = alloc<float>(B * std::max(Hv * Ds, hp_.nHead * D));

  qfull_ = alloc<float>(B * hp_.nHead * D * 2);
  kraw_ = alloc<float>(B * hp_.nHeadKv * D);
  vraw_ = alloc<float>(B * hp_.nHeadKv * D);
  qrot_ = alloc<float>(B * hp_.nHead * D);
  attnOut_ = alloc<float>(B * hp_.nHead * D);
  const int64_t kpool = hp_.indexerKpool;
  // Pools of a power of two of cells: a page of the caches holds whole ones.
  qsa_ = kpool > 1 && (kpool & (kpool - 1)) == 0 && hp_.indexerDim > 0 &&
         capacity_ > hp_.indexerTopK && !model.layers().empty();
  for (const Qwen4Layer &L : model.layers())
    if (!L.recurrent && !L.idxQ)
      qsa_ = false;
  if (mtp && !model.mtp().layer.idxQ)
    qsa_ = false;
  if (qsa_)
    qsaBudget_ = hp_.indexerTopK / kpool;
  // The dense kernel's rows: with QSA, a micro-batch whose last token sees
  // at most the budget's pools.
  const int64_t denseRows =
      qsa_ ? std::min(B, (qsaBudget_ + 1) * kpool - 1) : B;

  // The caches' pages. Dense attention reads one window of a cache in place,
  // so a page holds what it reads: with QSA the positions of a token that
  // still sees at most the budget's pools, and the whole context without.
  {
    const int64_t reads =
        qsa_ ? roundUp((qsaBudget_ + 1) * kpool - 1, kKeyTile) : capacity_;
    // The least page: that window, and with QSA the pools a workgroup of the
    // scores walks (qsa::scorePools).
    int64_t positions = qsa_ ? 4096 : 1;
    while (positions < reads)
      positions *= 2;
    if (qsa_ && options.pageTokens != 0) {
      const int64_t asked = options.pageTokens;
      if (asked < positions || (asked & (asked - 1)) != 0)
        throw std::runtime_error(
            "a page of the caches holds a power of two of positions, " +
            std::to_string(positions) + " at least");
      positions = asked;
    }
    // A context of less than a page allocates its own rows only.
    const int64_t rows = std::min(positions, capacity_);
    const int64_t G = hp_.nHeadKv, Di = hp_.indexerDim;
    poolValues_ = qsa_ && qsa::poolMajorValues();
    int64_t bytes = 0;
    auto part = [&](int64_t size) {
      const int64_t at = bytes;
      bytes += roundUp(size, 4096);
      return at;
    };
    for (int64_t i = 0; i < attention; ++i) {
      CacheParts p;
      p.keys = part(rows * G * D * 2);
      p.values = part(rows * G * D * 2);
      if (qsa_) {
        p.rawKeys = part(rows * Di * 4);
        p.pooledKeys = part(roundUp(rows / kpool, qsa::kPoolStep) * Di * 2);
        if (poolValues_)
          p.valuePools = part(roundUp(rows, kpool) * G * D * 2);
      }
      cacheParts_.push_back(p);
    }
    pagesMost_ = (capacity_ + positions - 1) / positions;
    pages_ = std::make_unique<KvPages>(
        positions, static_cast<uint64_t>(std::max<int64_t>(bytes, 4096)),
        pagesMost_);
    pages_->reserve(1, stream_); // where dense attention reads its window
    denseWindow_ = rows;
  }
  mask_ = alloc<uint16_t>(denseRows * denseWindow_);
  for (int64_t rows : {int64_t{1}, denseRows})
    attnScratchBytes_ =
        std::max(attnScratchBytes_,
                 hip_token_major_gqa_scratch_size(
                     1, rows, hp_.nHead, hp_.nHeadKv, denseWindow_, D));
  attnScratch_ = alloc<uint8_t>(attnScratchBytes_);

  if (qsa_) {
    const int64_t Di = hp_.indexerDim;
    qsaPools_ = capacity_ / kpool;
    qsaWords_ = (qsaPools_ + 31) / 32;
    idxNew_ = alloc<float>(B * Di);
    idxQ_ = alloc<float>(B * hp_.indexerHeads * Di);
    idxQRot_ = alloc<uint16_t>(B * hp_.indexerHeads * Di);
    qsaScores_ = alloc<float>(B * qsaPools_);
    qsaSel_ = alloc<uint32_t>(B * qsaWords_);
  }

  routerLogits_ = alloc<float>(B * hp_.nExpert);
  ids_ = alloc<int32_t>(B * kUsed);
  routeWeights_ = alloc<float>(B * kUsed);
  // MMQ reads past the last Q8_1 tile it packs.
  curQ8_ = alloc<uint8_t>(q8Bytes(B, E) + HIP_KQUANT_MMQ_PADDING_BYTES);
  expertHidden_ = alloc<float>(B * kUsed * hp_.nFfExp);
  hiddenQ8_ = alloc<uint8_t>(q8Bytes(B * kUsed, hp_.nFfExp) +
                             HIP_KQUANT_MMQ_PADDING_BYTES);
  if (B > 8) {
    expertGate_ = alloc<float>(B * kUsed * hp_.nFfExp);
    moeProjected_ = alloc<float>(B * kUsed * E);
    moeWorkspace_ = alloc<uint8_t>(std::max(
        hip_kquant_mmq_moe_workspace_bytes(B, kUsed, hp_.nExpert, E),
        hip_kquant_mmq_moe_workspace_bytes(B, kUsed, hp_.nExpert, hp_.nFfExp)));
  }
  if (B >= kGroupedMoeTokens) {
    cur16_ = alloc<uint16_t>(B * E);
    expertHidden16_ = alloc<uint16_t>(B * kUsed * hp_.nFfExp);
    moeProjected16_ = alloc<uint16_t>(B * kUsed * E);
    moeRows_ = alloc<int32_t>(hp_.nExpert * B);
    moeCounts_ = alloc<int32_t>(hp_.nExpert);
    moeRecords_ = alloc<int32_t>(moe::recordValues(B, kUsed, hp_.nExpert));
    // mixAfterBlock holds the normed streams of three of its steps.
    xn16_ = alloc<uint16_t>(std::max(B, 3 * std::min(B, kChainRows)) * hcE);
    resUnit_ = alloc<uint16_t>(B * hcE);
    resScale_ = alloc<float>(B * hc);
    lo16_ = alloc<uint16_t>(B * hp_.hcLowRank);
    hcPart_ = alloc<float>(
        dense::hcDownScratch(std::min(B, kMixerRows), hcE, hp_.hcLowRank));
    y16_ = alloc<uint16_t>(B * std::max(Hv * Ds, hp_.nHead * D));
    qkvz16_ = alloc<uint16_t>(B * qkvzWidth);
    blk16_ = alloc<uint16_t>(B * E);
    shDown16_ = alloc<uint16_t>(B * E);
    sh16_ = alloc<uint16_t>(B * hp_.nFfShexp);
    if (hp_.pleLayer >= 0)
      pleEmb16_ = alloc<uint16_t>(B * hp_.pleHeads * hp_.pleHeadDim);
    // The small unquantized weights a micro-batch's products read - the
    // router, PLE's projections, the indexer's - as those products take
    // them, instead of converting every value each time it is read.
    const auto half = [&](const Tensor &w) {
      if (!w || !dense::halves(w.type) || !dense::reads(w.type, w.ne[0]) ||
          halfWeights_.count(w.data))
        return;
      const int64_t count = w.ne[0] * w.ne[1];
      uint16_t *copy = alloc<uint16_t>(count);
      HIPEP_HIP(dense::halfCopy(stream_, w.data, w.type, copy, count));
      halfWeights_.emplace(w.data, copy);
    };
    for (const Qwen4Layer &L : model.layers())
      for (const Tensor *w :
           {&L.gateInp, &L.pleKey, &L.pleValue, &L.idxK, &L.idxQ})
        half(*w);
  }
  moeOut_ = alloc<float>(B * E);
  moeParts_ = alloc<float>(std::min(B, step::kRows) * kUsed * E);
  sharedGain_ = alloc<float>(std::min(B, step::kRows));
  blockCounts_ = alloc<int32_t>(kUsed + 2);
  shGate_ = alloc<float>(B * hp_.nFfShexp);
  shUp_ = alloc<float>(B * hp_.nFfShexp);
  shDown_ = alloc<float>(B * E);

  if (hp_.pleLayer >= 0) {
    pleIdx_ = alloc<int32_t>(B * hp_.pleHeads);
    pleEmb_ = alloc<float>(B * hp_.pleHeads * hp_.pleHeadDim);
    pleKey_ = alloc<float>(B * hcE);
    pleValue_ = alloc<float>(B * E);
    pleQuery_ = alloc<float>(B * hcE);
    pleGated_ = alloc<float>(B * hcE);
  }
  logitRows_ = std::min(B, kLogitRows);
  logits_ = alloc<float>(logitRows_ * hp_.nVocab);
  picked_ = alloc<head::Pick>(2);
  stagePicked_ = allocPinned<head::Pick>(2);
  late_ = reinterpret_cast<int32_t *>(picked_ + 1);
  // In the stream's order, as every fill of the engine's is: the stream does
  // not wait for the null stream, and a fill queued there (hipMemset's) is
  // not waited for either - it lands when the null stream is next waited
  // for, on what the stream has written by then.
  HIPEP_HIP(hipMemsetAsync(picked_, 0, 2 * sizeof(head::Pick), stream_));
  std::memset(stagePicked_, 0, 2 * sizeof(head::Pick));
  if (draft_ > 0)
    setUpDrafts();
  reset();
}

Qwen4Engine::~Qwen4Engine() {
  if (stream_)
    (void)hipStreamSynchronize(stream_);
  for (hipEvent_t e : profileEvents_)
    (void)hipEventDestroy(e);
  for (int v = 0; v < kStepGraphs; ++v) {
    if (graphExec_[v])
      (void)hipGraphExecDestroy(graphExec_[v]);
    if (graph_[v])
      (void)hipGraphDestroy(graph_[v]);
  }
  for (void *p :
       {static_cast<void *>(stagePos_), static_cast<void *>(stageTokens_),
        static_cast<void *>(stagePle_)})
    if (p)
      (void)hipHostFree(p);
  for (void *p : pinned_)
    (void)hipHostFree(p);
  for (void *p : allocations_)
    (void)hipFree(p);
  (void)hipFree(hostRows_);
  if (hostLogits_)
    (void)hipHostFree(hostLogits_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

void Qwen4Engine::reset() {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, Ds = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * Ds + Hv * Ds;
  for (float *p : convState_)
    HIPEP_HIP(
        hipMemsetAsync(p, 0, (hp_.ssmConv - 1) * convChannels * 4, stream_));
  for (float *p : ssmState_)
    HIPEP_HIP(hipMemsetAsync(p, 0, Hv * Ds * Ds * 4, stream_));
  // Rows past the sequence are masked, but a masked row still meets a zero
  // weight: the pages the last sequence reached are zero again, as a page is
  // when it is mapped. Those a saved sequence holds too are left to it.
  pages_->clear(stream_);
  pages_->reserve(1, stream_);
  if (pleState_)
    HIPEP_HIP(hipMemsetAsync(
        pleState_, 0, (hp_.pleConv - 1) * hp_.pleNgram * hp_.hc * hp_.nEmbd * 4,
        stream_));
  if (carry_)
    HIPEP_HIP(hipMemsetAsync(carry_, 0, hp_.hc * hp_.nEmbd * 4, stream_));
  if (drafter_) {
    const Dflash2HParams &d = drafter_->hparams();
    const size_t bytes = dfRows_ * d.nHeadKv * d.headDim * 2;
    for (size_t i = 0; i < dfK_.size(); ++i) {
      HIPEP_HIP(hipMemsetAsync(dfK_[i], 0, bytes, stream_));
      HIPEP_HIP(hipMemsetAsync(dfV_[i], 0, bytes, stream_));
    }
  }
  HIPEP_HIP(hipStreamSynchronize(stream_));
  position_ = 0;
  ruleHeld_ = 0;
  history_.clear();
  specPending_ = 0;
  kept_.clear();
  draftPos_ = -1;
  drafterDrafts_ = drafter_ && !mtp_;
  dfHeld_ = 0;
  lately_ = Lately();
  turnLeft_ = 0;
  turn_ = kTurnRounds;
  standByTokens_.clear();
}

PagedRows Qwen4Engine::paged(int64_t offset, bool pools) const {
  PagedRows rows;
  rows.table = pages_->table();
  rows.offset = offset;
  rows.shift = pages_->shift();
  if (pools)
    for (int64_t k = hp_.indexerKpool; k > 1; k /= 2)
      --rows.shift;
  return rows;
}

void Qwen4Engine::reservePages(int64_t upTo) {
  const int64_t end = std::min(upTo + kPagesAhead, capacity_);
  pages_->reserve(end, stream_);
  pages_->own(position_, end, stream_);
}

void Qwen4Engine::admit(int64_t n) {
  if (position_ + n > capacity_)
    throw std::runtime_error("the sequence would pass the context of " +
                             std::to_string(capacity_) + " tokens");
  draftPos_ = -1; // the pending drafts follow a token this does not run
  reservePages(position_ + n);
  // Attention is dense: what QSA computes while its budget holds every cell a
  // query sees, an approximation of it past that.
  if (!qsa_ && !qsaWarned_ && hp_.indexerKpool > 0 &&
      position_ + n > hp_.indexerTopK) {
    std::fprintf(stderr,
                 "hipep-gguf: past %lld tokens the full-attention layers "
                 "attend densely; the model's sparse (QSA) selection is not "
                 "implemented yet\n",
                 (long long)hp_.indexerTopK);
    qsaWarned_ = true;
  }
}

void Qwen4Engine::decode(const int32_t *tokens, int64_t n, int64_t logitsFrom,
                         std::vector<float> &logits) {
  admit(n);
  const int64_t wanted =
      std::max<int64_t>(0, n - std::max<int64_t>(logitsFrom, 0));
  logits.resize(static_cast<size_t>(wanted * hp_.nVocab));
  int64_t written = 0;
  for (int64_t a = 0; a < n; a += options_.maxBatch) {
    const int64_t T = std::min(options_.maxBatch, n - a);
    const int64_t from = std::max<int64_t>(logitsFrom - a, 0);
    float *dst = from < T ? logits.data() + written * hp_.nVocab : nullptr;
    forward(tokens + a, T, from, dst);
    if (from < T)
      written += T - from;
  }
}

void Qwen4Engine::setUpPick() {
  pickSetUp_ = true;
  const Tensor &w = model_.output;
  const int64_t V = hp_.nVocab, E = hp_.nEmbd;
  if (!options_.headSketch || !head::sketched(w.type, V, E) ||
      !step::reads(w.type, E))
    return;
  // A step screens its one row; a drafted round's pass, and a DFlash2
  // drafter's block, their few rows at once.
  const int64_t T = draft_ > 0 ? head::kRows : 1;
  pickMany_ = T;
  pickSigns_ = alloc<uint32_t>(head::sketchWords(V, E));
  pickHalves_ = alloc<uint32_t>(head::sketchWords(V, E));
  pickRows_ = alloc<float>(V * head::kRowFloats);
  pickInput_ = alloc<uint32_t>(T * head::inputWords(E));
  pickFloats_ = alloc<float>(T * head::kInputFloats);
  pickLower_ = alloc<float>(T * V);
  pickUpper_ = alloc<float>(T * V);
  pickBest_ = alloc<float>(T * head::boundBlocks(V));
  pickCandidates_ = alloc<int32_t>(T * head::kCandidates);
  pickCount_ = alloc<int32_t>(T);
  stagePickCount_ = allocPinned<int32_t>(T);
  pickLogits_ = alloc<float>(T * head::kCandidates);
  passPicks_ = alloc<head::Pick>(T);
  stagePassPicks_ = allocPinned<head::Pick>(T);
  HIPEP_HIP(head::sketchQ8_0(stream_, w.data, pickSigns_, pickHalves_,
                             pickRows_, V, E));
  HIPEP_HIP(hipStreamSynchronize(stream_));
}

int32_t Qwen4Engine::greedy(int32_t token) {
  admit(1);
  if (!pickSetUp_)
    setUpPick();
  forward(&token, 1, 0, nullptr, /*pick=*/true);
  return stagePicked_->token;
}

void Qwen4Engine::pleRows(const int32_t *tokens, int64_t T,
                          std::vector<int32_t> &rows) {
  // Each token's n-gram hashes, over the tokens before it in the sequence:
  // an EOS in the window, or the sequence's start, cuts everything at or
  // before it, which then reads as EOS.
  const int64_t n = hp_.pleNgram, heads = hp_.pleHeads;
  const int64_t perGram = hp_.pleHeadsPerNgram;
  const int64_t eos = hp_.pleEos;
  rows.assign(static_cast<size_t>(T * heads), 0);
  std::vector<int64_t> ctx(n);
  const int64_t base = static_cast<int64_t>(history_.size()) - T;
  for (int64_t i = 0; i < T; ++i) {
    const int64_t p = base + i;
    ctx[0] = tokens[i];
    bool cut = false;
    for (int64_t s = 1; s < n; ++s) {
      const int64_t t = (cut || p - s < 0) ? -1 : history_[p - s];
      cut = cut || t < 0 || t == eos;
      ctx[s] = cut ? eos : t;
    }
    for (int64_t g = 2; g <= n; ++g) {
      uint64_t mixed = static_cast<uint64_t>(ctx[0]) * hp_.pleMultipliers[0];
      for (int64_t j = 1; j < g; ++j)
        mixed ^= static_cast<uint64_t>(ctx[j]) * hp_.pleMultipliers[j];
      for (int64_t h = 0; h < perGram; ++h) {
        const int64_t head = (g - 2) * perGram + h;
        rows[i * heads + head] = static_cast<int32_t>(
            mixed % hp_.pleHeadVocab[head] + hp_.pleHeadOffsets[head]);
      }
    }
  }
}

bool Qwen4Engine::halfMixer(const Tensor &downInject, const Tensor &up,
                            int64_t T) const {
  const int64_t hcE = hp_.hc * hp_.nEmbd, lr = up.ne[0];
  return xn16_ && T >= kGroupedMoeTokens && downInject.type == kQ8_0 &&
         up.type == kQ8_0 && downInject.ne[0] == hcE && up.ne[1] == hcE &&
         downInject.ne[1] >= lr && dense::mixes(hp_.hc, hp_.nEmbd, lr);
}

void Qwen4Engine::halfMixRows(const Tensor &downInject, const Tensor &up,
                              int64_t xnRow, int64_t t0, int64_t n, float *out,
                              float *injw) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc;
  const uint16_t *xn = static_cast<const uint16_t *>(xn16_) + xnRow * hc * E;
  const dense::Mixer m = mixer(nullptr, downInject, up);
  // The gates read what the low-rank product leaves: two calls.
  HIPEP_HIP(dense::mixerStep(
      stream_, m, {}, {xn, lo16_, injw ? injw + t0 * hc : nullptr, n}, {}));
  HIPEP_HIP(dense::mixerStep(stream_, m, {}, {},
                             {lo16_, xn, out ? out + t0 * E : nullptr,
                              static_cast<uint16_t *>(cur16_) + t0 * E, n}));
}

dense::Mixer Qwen4Engine::mixer(const float *gamma, const Tensor &downInject,
                                const Tensor &up) const {
  return {gamma,
          downInject.data,
          up.data,
          hcPart_,
          hp_.hc,
          hp_.nEmbd,
          downInject.ne[1],
          up.ne[0],
          hp_.rmsEps,
          1.0f / static_cast<float>(hp_.hc)};
}

void Qwen4Engine::streamsToFloat(int64_t T) {
  if (!resHalf_)
    return;
  HIPEP_PROFILE("hc.streams");
  HIPEP_HIP(dense::streamRows(stream_, resUnit_, resScale_, res_, T, hp_.hc,
                              hp_.nEmbd));
  resHalf_ = false;
}

void Qwen4Engine::blockProduct(const float *act, const void *act16,
                               const Tensor &w, int64_t T) {
  blkHalf_ = blk16_ && act16 && dense::reads(w.type, w.ne[0]);
  if (blkHalf_)
    HIPEP_HIP(dense::product(stream_, act16, w.data, w.type, blk16_,
                             /*outHalf=*/true, T, w.ne[1], w.ne[0]));
  else
    product(act, act16, nullptr, w, blk_, T);
}

void Qwen4Engine::blockToFloat(int64_t T) {
  if (!blkHalf_)
    return;
  HIPEP_HIP(moe::toFloat(stream_, blk16_, blk_, T * hp_.nEmbd));
  blkHalf_ = false;
}

const float *Qwen4Engine::curFloat(int64_t T) {
  if (!curFloat_) {
    HIPEP_HIP(moe::toFloat(stream_, cur16_, cur_, T * hp_.nEmbd));
    curFloat_ = true;
  }
  return cur_;
}

bool Qwen4Engine::stepsMixer(const Tensor &downInject, const Tensor &up) const {
  return downInject.type == kQ8_0 && up.type == kQ8_0 &&
         kernels::hcSteps(downInject.ne[1], downInject.ne[0], up.ne[0], hp_.hc,
                          hp_.nEmbd);
}

void Qwen4Engine::mixStep(float *res, const float *blk, const Tensor &norm,
                          const Tensor &downInject, const Tensor &up,
                          float *out, bool inject) {
  HIPEP_PROFILE("hc.step");
  const int64_t N = downInject.ne[1];
  HIPEP_HIP(kernels::hcStep(
      stream_, res, blk, injw_, static_cast<const float *>(norm.data),
      downInject.data, up.data, lo_, inject ? injwNext_ : nullptr, hcScales_,
      out, signal_, signalBase_, late_, N, downInject.ne[0], up.ne[0], hp_.hc,
      hp_.nEmbd, hp_.rmsEps));
  signalBase_ += kernels::hcStepCount(N);
  if (inject)
    std::swap(injw_, injwNext_);
  curHalf_ = false;
  if (out == cur_)
    curFloat_ = true;
}

void Qwen4Engine::checkWaits() {
  if (*reinterpret_cast<const int32_t *>(stagePicked_ + 1))
    throw std::runtime_error(
        "blocks of a launch ran before those they wait for");
}

void Qwen4Engine::hcMix(const float *res, const Tensor &norm,
                        const Tensor &downInject, const Tensor &up, float *out,
                        float *injw, int64_t T, bool normed) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, lr = up.ne[0];
  const bool half = halfMixer(downInject, up, T);
  // A few rows of a mixer that steps: one row is one launch, and more take
  // the norm that makes each of them the row that launch leaves.
  const bool steps = !half && T <= kernels::kHcFusedRows &&
                     stepsMixer(downInject, up) &&
                     (injw || downInject.ne[1] == lr);
  if (!normed) {
    if (steps && T == 1) {
      mixStep(const_cast<float *>(res), nullptr, norm, downInject, up, out,
              injw != nullptr);
      return;
    }
    HIPEP_PROFILE("hc.norm");
    const float *gamma = static_cast<const float *>(norm.data);
    if (steps)
      HIPEP_HIP(kernels::hcPostMixNorm(stream_, const_cast<float *>(res),
                                       nullptr, nullptr, gamma, xn_, T, hc, E,
                                       hp_.rmsEps));
    else
      HIPEP_HIP(kernels::rmsNormRows(stream_, res, E, gamma, hc, xn_, E, T * hc,
                                     E, hp_.rmsEps));
    if (half)
      HIPEP_HIP(moe::toHalf(stream_, xn_, xn16_, T * hc * E));
  }
  curHalf_ = false;
  if (out == cur_)
    curFloat_ = true;
  if (half) {
    HIPEP_PROFILE("hc.mix");
    for (int64_t t0 = 0; t0 < T; t0 += kMixerRows)
      halfMixRows(downInject, up, t0, t0, std::min(kMixerRows, T - t0), out,
                  injw);
    curHalf_ = out == cur_;
    return;
  }
  // A few tokens: both products read Q8_0 in place, their epilogues fused.
  if (T <= kernels::kHcFusedRows && downInject.type == kQ8_0 &&
      up.type == kQ8_0) {
    {
      HIPEP_PROFILE("hc.down");
      HIPEP_HIP(kernels::hcDownQ8_0(stream_, xn_, downInject.data, lo_, injw, T,
                                    downInject.ne[1], downInject.ne[0], lr, hc,
                                    1.0f / static_cast<float>(hc)));
    }
    HIPEP_PROFILE("hc.up");
    HIPEP_HIP(
        kernels::hcUpMixQ8_0(stream_, lo_, up.data, xn_, out, T, hc, E, lr));
    return;
  }
  {
    HIPEP_PROFILE("hc.down");
    ops_->matmul(xn_, downInject, loInj_, T);
  }
  {
    HIPEP_PROFILE("hc.lowrank");
    HIPEP_HIP(kernels::hcLowRank(stream_, loInj_, downInject.ne[1], lo_, injw,
                                 T, lr, hc, 1.0f / static_cast<float>(hc)));
  }
  {
    HIPEP_PROFILE("hc.up");
    ops_->matmul(lo_, up, gate_, T);
  }
  HIPEP_PROFILE("hc.premix");
  HIPEP_HIP(kernels::hcPreMix(stream_, xn_, gate_, out, T, hc, E));
}

void Qwen4Engine::mixAfterBlock(const Tensor &norm, const Tensor &downInject,
                                const Tensor &up, int64_t T) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc;
  const float *gamma = static_cast<const float *>(norm.data);
  if (!halfMixer(downInject, up, T)) {
    streamsToFloat(T);
    blockToFloat(T);
    if (T == 1 && stepsMixer(downInject, up)) {
      mixStep(res_, blk_, norm, downInject, up, cur_, /*inject=*/true);
      return;
    }
    {
      HIPEP_PROFILE("hc.postmix");
      HIPEP_HIP(kernels::hcPostMixNorm(stream_, res_, blk_, injw_, gamma, xn_,
                                       T, hc, E, hp_.rmsEps));
    }
    hcMix(res_, norm, downInject, up, cur_, injw_, T, /*normed=*/true);
    return;
  }
  // kChainRows at a time through the post-mix and both products: the normed
  // streams of that many rows are read again while they are near, and only
  // the streams themselves pass through memory, as unit rows. Each stage
  // alone leaves part of the device idle, so a launch holds the post-mix of
  // one step, the low-rank product of the step before it and the gate
  // product of the step before that, and the normed streams of three steps
  // are kept in turn.
  HIPEP_PROFILE("hc.chain");
  const dense::Mixer m = mixer(gamma, downInject, up);
  uint16_t *unit = static_cast<uint16_t *>(resUnit_);
  const uint16_t *blk16 = static_cast<const uint16_t *>(blk16_);
  uint16_t *cur16 = static_cast<uint16_t *>(cur16_);
  const int64_t steps = (T + kChainRows - 1) / kChainRows;
  // Step i's rows (none before the first step or past the last) and the
  // buffer of its normed streams.
  const auto rows = [&](int64_t i) {
    return i < 0 || i >= steps ? 0 : std::min(kChainRows, T - i * kChainRows);
  };
  const auto xn = [&](int64_t i) {
    return static_cast<uint16_t *>(xn16_) + (i + 3) % 3 * kChainRows * hc * E;
  };
  for (int64_t i = -1; i <= steps; ++i) {
    const int64_t p0 = (i + 1) * kChainRows, d0 = i * kChainRows,
                  u0 = (i - 1) * kChainRows;
    dense::PostMixRows post{};
    if (rows(i + 1) > 0)
      post = {resHalf_ ? nullptr : res_ + p0 * hc * E,
              unit + p0 * hc * E,
              resScale_ + p0 * hc,
              blkHalf_ ? static_cast<const void *>(blk16 + p0 * E)
                       : static_cast<const void *>(blk_ + p0 * E),
              blkHalf_,
              injw_ + p0 * hc,
              xn(i + 1),
              rows(i + 1)};
    dense::DownRows down{};
    if (rows(i) > 0)
      down = {xn(i), lo16_, injw_ + d0 * hc, rows(i)};
    dense::UpMixRows upMix{};
    if (rows(i - 1) > 0)
      upMix = {lo16_, xn(i - 1), nullptr, cur16 + u0 * E, rows(i - 1)};
    HIPEP_HIP(dense::mixerStep(stream_, m, post, down, upMix));
  }
  resHalf_ = true;
  curHalf_ = true;
  curFloat_ = false;
}

bool Qwen4Engine::halfRows(const Tensor &w, int64_t T) const {
  return y16_ && T >= kGroupedMoeTokens && dense::reads(w.type, w.ne[0]);
}

void Qwen4Engine::product(const float *act, const void *act16, const void *q8,
                          const Tensor &w, float *out, int64_t T) {
  if (act16 && dense::reads(w.type, w.ne[0])) {
    const auto half = halfWeights_.find(w.data);
    const bool copied = half != halfWeights_.end();
    HIPEP_HIP(dense::product(stream_, act16, copied ? half->second : w.data,
                             copied ? static_cast<uint32_t>(kF16) : w.type, out,
                             /*outHalf=*/false, T, w.ne[1], w.ne[0]));
    return;
  }
  ops_->matmul(act == cur_ ? curFloat(T) : act, q8, w, out, T);
}

bool Qwen4Engine::fuses(const void *act16, const Projection *ps, int count,
                        dense::Product *parts) const {
  if (!act16 || count < 2 || count > dense::kMaxProducts)
    return false;
  dense::Product own[dense::kMaxProducts];
  if (!parts)
    parts = own;
  const int64_t K = ps[0].w->ne[0];
  for (int i = 0; i < count; ++i) {
    const Tensor &w = *ps[i].w;
    const Tensor *up = ps[i].up;
    if (w.ne[0] != K ||
        (up && (up->type != w.type || up->ne[0] != K || up->ne[1] != w.ne[1])))
      return false;
    const auto half = halfWeights_.find(w.data);
    const bool copied = half != halfWeights_.end();
    parts[i] = {copied ? half->second : w.data,
                copied ? static_cast<uint32_t>(kF16) : w.type,
                ps[i].out,
                ps[i].outHalf,
                w.ne[1],
                up ? up->data : nullptr};
  }
  return dense::fuses(parts, count, K);
}

void Qwen4Engine::products(const float *act, const void *act16, const void *q8,
                           const Projection *ps, int count, int64_t T) {
  dense::Product parts[dense::kMaxProducts];
  if (fuses(act16, ps, count, parts)) {
    HIPEP_HIP(dense::products(stream_, act16, parts, count, T, ps[0].w->ne[0]));
    return;
  }
  for (int i = 0; i < count; ++i) {
    const Tensor &w = *ps[i].w;
    if (ps[i].up)
      HIPEP_HIP(dense::swiglu(stream_, act16, w.data, ps[i].up->data, w.type,
                              ps[i].out, T, w.ne[1], w.ne[0]));
    else if (ps[i].outHalf)
      HIPEP_HIP(dense::product(stream_, act16, w.data, w.type, ps[i].out,
                               /*outHalf=*/true, T, w.ne[1], w.ne[0]));
    else
      product(act, act16, q8, w, static_cast<float *>(ps[i].out), T);
  }
}

void Qwen4Engine::ple(const Qwen4Layer &L, int64_t T) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  {
    HIPEP_PROFILE("ple.proj");
    const void *emb16 = nullptr;
    if (pleEmb16_ && T >= kGroupedMoeTokens) {
      HIPEP_HIP(moe::toHalf(stream_, pleEmb_, pleEmb16_,
                            T * hp_.pleHeads * hp_.pleHeadDim));
      emb16 = pleEmb16_;
    }
    product(pleEmb_, emb16, nullptr, L.pleKey, pleKey_, T);
    product(pleEmb_, emb16, nullptr, L.pleValue, pleValue_, T);
  }
  HIPEP_PROFILE("ple.rest");
  // kPleRows at a time, so that what one stage writes is near for the next:
  // only the keys, the values and the streams pass through memory, once. A
  // step's normed keys and its convolution's input share the head of xn_,
  // its normed queries and the convolution's output that of pleQuery_. A
  // speculative pass, whose convolution leaves its inputs and not its state,
  // is one step.
  const float *conv1d = static_cast<const float *>(L.pleConv1d.data);
  const int64_t window = (hp_.pleConv - 1) * hp_.pleNgram;
  const int64_t step = spec_ ? T : kPleRows;
  for (int64_t t0 = 0; t0 < T; t0 += step) {
    const int64_t n = std::min(step, T - t0);
    float *res = res_ + t0 * hcE;
    HIPEP_HIP(
        kernels::rmsNormRows(stream_, pleKey_ + t0 * hcE, E,
                             static_cast<const float *>(L.pleNormKey.data), hc,
                             xn_, E, n * hc, E, hp_.rmsEps));
    HIPEP_HIP(kernels::rmsNormRows(
        stream_, res, E, static_cast<const float *>(L.pleNormQuery.data), hc,
        pleQuery_, E, n * hc, E, hp_.rmsEps));
    HIPEP_HIP(kernels::pleGate(stream_, xn_, pleQuery_, pleValue_ + t0 * E,
                               pleGated_, n, hc, E));
    HIPEP_HIP(kernels::rmsNormRows(
        stream_, pleGated_, E, static_cast<const float *>(L.pleNormConv.data),
        hc, xn_, E, n * hc, E, hp_.rmsEps));
    // The same outputs and state either way; a thread a value where the
    // rows cover the state, a thread a channel for fewer.
    if (n >= window && !spec_)
      HIPEP_HIP(kernels::causalConvSiluTokens(
          stream_, xn_, /*xF16=*/false, hcE, pleState_, conv1d, pleQuery_,
          /*outF16=*/false, n, hcE, hp_.pleConv, hp_.pleNgram));
    else
      HIPEP_HIP(kernels::causalConvSilu(
          stream_, xn_, hcE, pleState_, conv1d, pleQuery_, n, hcE, hp_.pleConv,
          hp_.pleNgram, spec_ ? specPleIn_ : nullptr));
    HIPEP_HIP(kernels::add3(stream_, res, pleGated_, pleQuery_, n * hcE));
  }
}

const void *
Qwen4Engine::quantizeCur(int64_t T,
                         std::initializer_list<const Tensor *> weights) {
  // Several products of a few rows of cur_ share one Q8_1 copy of it; MMQ
  // (more rows) packs its own, and the products of Step.h read cur_ as it
  // is.
  if (T > 8)
    return nullptr;
  bool read = false;
  for (const Tensor *w : weights)
    read = read || !step::reads(w->type, w->ne[0]);
  if (!read)
    return nullptr;
  ops_->quantize(curFloat(T), curQ8_, T, hp_.nEmbd);
  return curQ8_;
}

step::GdnLog Qwen4Engine::allocRuleLog() {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, D = hp_.ssmState;
  step::GdnLog log;
  log.delta = alloc<float>(step::gdnDeltaFloats(Hv, D));
  log.keys = alloc<float>(step::gdnKeyFloats(Hk, D));
  log.decay = alloc<float>(step::gdnDecayFloats(Hv));
  return log;
}

bool Qwen4Engine::logsRules(int64_t T) const {
  return !ruleLog_.empty() && T <= step::kRows;
}

void Qwen4Engine::prepareRules(int64_t T) {
  // A full log is folded here whatever the pass, as a step would find it:
  // the states a row reads are the same however its pass is cut.
  if (ruleHeld_ == 0 || (ruleHeld_ < step::kLogTerms && logsRules(T)))
    return;
  HIPEP_PROFILE("gdn.fold");
  for (size_t i = 0; i < ssmState_.size(); ++i)
    HIPEP_HIP(step::gdnFold(stream_, ssmState_[i], ssmState_[i], ruleLog_[i],
                            ruleHeld_, hp_.ssmGroups, hp_.ssmDtRank,
                            hp_.ssmState));
  ruleHeld_ = 0;
}

void Qwen4Engine::gatedDeltaRule(const Qwen4Layer &L, int64_t slot, int64_t T) {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, D = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * D + Hv * D;
  const int64_t width = L.qkvGate.ne[1];
  // Many tokens take the chunked rule, which reads F16 rows; a few the
  // recurrent one in F32. Both keep the state in F32, in one layout.
  const bool chunked = T >= kChunkedRuleTokens;
  const bool half = halfRows(L.ssmOut, T);
  // The fused projection of many tokens is written as F16 too: the
  // convolution and the gate read it once each, from memory.
  const bool halfProj = qkvz16_ && chunked && curHalf_ &&
                        convChannels % 8 == 0 &&
                        dense::reads(L.qkvGate.type, L.qkvGate.ne[0]);
  const uint16_t *qkvz16 = static_cast<const uint16_t *>(qkvz16_);
  const int64_t window = hp_.ssmConv - 1;
  // A speculative pass (a few tokens) leaves the window and the state as they
  // are and keeps, per layer, what commit() advances them by: the
  // convolution's inputs and the rule's.
  float *conv = conv_, *decay = decay_, *beta = betaRaw_, *pending = nullptr;
  if (spec_) {
    const int64_t at = slot * specRows_;
    conv = specConv_ + at * convChannels;
    decay = specDecay_ + at * Hv;
    beta = specBeta_ + at * Hv;
    pending = specConvIn_ + at * convChannels;
  }
  {
    HIPEP_PROFILE("gdn.proj");
    const void *q8 = quantizeCur(T, {&L.qkvGate, &L.betaAlpha});
    const Projection ps[] = {
        {&L.qkvGate, halfProj ? qkvz16_ : static_cast<void *>(qkvz_), halfProj},
        {&L.betaAlpha, ba_}};
    products(cur_, curHalf(), q8, ps, 2, T);
  }
  if (logsRules(T)) {
    // The convolution, the rule and the gated norm at once, the states read
    // and the rows' terms logged. The log takes `cut` of the rows; the rest
    // read the states it is folded into, as they would in a pass of their
    // own. A speculative pass folds elsewhere, and logs those rows there.
    {
      HIPEP_PROFILE("gdn.rule");
      const float *w = static_cast<const float *>(L.conv1d.data);
      const float *aLog = static_cast<const float *>(L.ssmALog.data);
      const float *dt = static_cast<const float *>(L.ssmDt.data);
      const float *norm = static_cast<const float *>(L.ssmNorm.data);
      float *state = ssmState_[slot];
      const step::GdnLog log = ruleLog_[slot];
      const int64_t cut = std::min(T, step::kLogTerms - ruleHeld_);
      HIPEP_HIP(step::gdnRule(stream_, qkvz_, ba_, convState_[slot], w, pending,
                              state, log, ruleHeldDev_, 0, aLog, dt, norm, y_,
                              cut, 0, Hk, Hv, D, hp_.ssmConv, hp_.rmsEps));
      if (cut < T) {
        float *folded = spec_ ? ssmAlt_[slot] : state;
        HIPEP_HIP(step::gdnFold(stream_, state, folded, log, step::kLogTerms,
                                Hk, Hv, D));
        HIPEP_HIP(step::gdnRule(
            stream_, qkvz_ + cut * width, ba_ + cut * 2 * Hv, convState_[slot],
            w, pending ? pending + cut * convChannels : nullptr, folded,
            spec_ ? ruleLogAlt_[slot] : log, nullptr, 0, aLog, dt, norm,
            y_ + cut * Hv * D, T - cut, pending ? cut : 0, Hk, Hv, D,
            hp_.ssmConv, hp_.rmsEps));
      }
    }
    HIPEP_PROFILE("gdn.out");
    blockProduct(y_, nullptr, L.ssmOut, T);
    return;
  }
  // Rows t0..t0 + n through the convolution, the rule and the gated norm.
  // The convolution's and the rule's outputs are those rows' only, at the
  // front of their buffers.
  auto rows = [&](int64_t t0, int64_t n, bool stages) {
    {
      HIPEP_PROFILE(stages ? "gdn.conv" : nullptr);
      const float *w = static_cast<const float *>(L.conv1d.data);
      const float *in = qkvz_ + t0 * width;
      void *convOut = chunked ? conv16_ : static_cast<void *>(conv);
      if (n >= window && !pending)
        HIPEP_HIP(kernels::causalConvSiluTokens(
            stream_,
            halfProj ? static_cast<const void *>(qkvz16 + t0 * width) : in,
            halfProj, width, convState_[slot], w, convOut, chunked, n,
            convChannels, hp_.ssmConv, 1));
      else
        HIPEP_HIP(kernels::causalConvSilu(stream_, in, width, convState_[slot],
                                          w, conv, n, convChannels, hp_.ssmConv,
                                          1, pending));
    }
    {
      HIPEP_PROFILE(stages ? "gdn.rule" : nullptr);
      float *state = ssmState_[slot];
      const float *aLog = static_cast<const float *>(L.ssmALog.data);
      const float *dt = static_cast<const float *>(L.ssmDt.data);
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      // The same rule either way, bit for bit: Gdn.h's makes once what the
      // library's chunked kernel makes in every slice of a state.
      if (chunked && rulePrep_ && gdn::chunks(n, Hk, Hv, D))
        HIPEP_HIP(gdn::rule(stream_, conv16_, decay + t0 * Hv, beta + t0 * Hv,
                            state, aLog, dt, rulePrep_, gdnOut16_,
                            spec_ ? ssmAlt_[slot] : state, n, Hk, Hv, D,
                            scale));
      else
        HIPEP_KERNEL(hip_gated_delta_net(
            stream_, chunked ? conv16_ : static_cast<void *>(conv),
            decay + t0 * Hv, beta + t0 * Hv, nullptr, state, aLog, dt,
            chunked ? gdnOut16_ : static_cast<void *>(gdnOut_),
            spec_ ? ssmAlt_[slot] : state, n, 1, Hk, Hv, D, D, scale,
            chunked ? 2 : 4, 0, 0, nullptr));
    }
    HIPEP_PROFILE(stages ? "gdn.norm" : nullptr);
    // z: the last Hv*D columns of the fused projection.
    void *y =
        half ? static_cast<void *>(static_cast<uint16_t *>(y16_) + t0 * Hv * D)
             : static_cast<void *>(y_ + t0 * Hv * D);
    const int64_t zAt = t0 * width + convChannels;
    HIPEP_HIP(kernels::gatedRmsNorm(
        stream_, chunked ? gdnOut16_ : static_cast<const void *>(gdnOut_),
        chunked,
        halfProj ? static_cast<const void *>(qkvz16 + zAt)
                 : static_cast<const void *>(qkvz_ + zAt),
        halfProj, width, static_cast<const float *>(L.ssmNorm.data), y, half, n,
        Hv, D, hp_.rmsEps));
  };
  HIPEP_HIP(kernels::splitGates(stream_, ba_, decay, beta, T, Hv));
  if (T < 2 * kRuleRows) {
    rows(0, T, /*stages=*/true);
  } else {
    // kRuleRows at a time, so the rule reads the convolution's output, and
    // the norm the rule's, while they are near; the last step takes what is
    // left. The steps are whole chunks of the rule: it runs as over all T.
    HIPEP_PROFILE("gdn.chain");
    for (int64_t t0 = 0; t0 < T;) {
      const int64_t n = T - t0 < 2 * kRuleRows ? T - t0 : kRuleRows;
      rows(t0, n, /*stages=*/false);
      t0 += n;
    }
  }
  HIPEP_PROFILE("gdn.out");
  blockProduct(y_, half ? y16_ : nullptr, L.ssmOut, T);
}

void Qwen4Engine::attention(const Qwen4Layer &L, int64_t slot, int64_t T,
                            bool oneToken, bool keysOnly) {
  const int64_t H = hp_.nHead, G = hp_.nHeadKv, D = hp_.headDim;
  const int64_t pos0 = position_;
  // The layer's caches: the kernels that go by position read the pages'
  // table, dense attention its window in the first page.
  const CacheParts &parts = cacheParts_[slot];
  const PagedRows keys = paged(parts.keys), values = paged(parts.values);
  const PagedRows valuePools = paged(parts.valuePools, /*pools=*/true);
  const void *keyWindow = firstPage(parts.keys);
  const void *valueWindow = firstPage(parts.values);
  const int64_t kpool = hp_.indexerKpool;
  // A micro-batch whose every token sees at most the budget's pools attends
  // to every cell before it: the dense kernel computes exactly that. A
  // one-token step's variant was chosen by forward() (stepSelects_).
  const bool select =
      !keysOnly && qsa_ &&
      (oneToken ? stepSelects_ : (pos0 + T) / kpool > qsaBudget_);
  bool indexerProjected = false;
  {
    HIPEP_PROFILE("attn.proj");
    const void *q8 = quantizeCur(T, {&L.wq, &L.wk, &L.wv});
    Projection ps[dense::kMaxProducts];
    int count = 0;
    // wq's rows hold each head's query, then its gate.
    if (!keysOnly)
      ps[count++] = {&L.wq, qfull_};
    ps[count++] = {&L.wk, kraw_};
    ps[count++] = {&L.wv, vraw_};
    // The indexer's projections are of the same rows: a launch that takes
    // the layer's takes them too.
    if (qsa_) {
      const int own = count;
      ps[count++] = {&L.idxK, idxNew_};
      if (select)
        ps[count++] = {&L.idxQ, idxQ_};
      indexerProjected = fuses(curHalf(), ps, count);
      if (!indexerProjected)
        count = own;
    }
    products(cur_, curHalf(), q8, ps, count, T);
  }
  {
    HIPEP_PROFILE("attn.normrope");
    if (!keysOnly)
      HIPEP_HIP(kernels::headNormRope(
          stream_, qfull_, H * D * 2, D * 2,
          static_cast<const float *>(L.qNorm.data), qrot_, false, false, H * D,
          T, H, D, hp_.nRot, pos_, hp_.ropeBase, hp_.rmsEps));
    HIPEP_HIP(kernels::headNormRope(
        stream_, kraw_, G * D, D, static_cast<const float *>(L.kNorm.data),
        nullptr, true, true, G * D, T, G, D, hp_.nRot, pos_, hp_.ropeBase,
        hp_.rmsEps, &keys));
    HIPEP_HIP(kernels::headNormRope(stream_, vraw_, G * D, D, nullptr, nullptr,
                                    true, true, G * D, T, G, D, 0, pos_,
                                    hp_.ropeBase, hp_.rmsEps, &values));
    if (poolValues_)
      HIPEP_HIP(qsa::poolValues(stream_, values, valuePools, pos_, T, capacity_,
                                G, D, hp_.indexerKpool));
  }
  if (keysOnly) {
    if (qsa_)
      indexer(L, slot, T, /*select=*/false, indexerProjected);
    return;
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  if (qsa_)
    indexer(L, slot, T, select, indexerProjected);
  if (!oneToken && T <= kStepRows) {
    // A few tokens each attend as their steps do: both kernels' key tiles go
    // by the tokens they are given together, and with them the rounding of
    // their half-precision terms. The tokens of at most the budget's pools
    // are the dense kernel's, a call each; the rest have a workgroup each.
    const int64_t dense =
        qsa_ ? std::clamp<int64_t>((qsaBudget_ + 1) * kpool - 1 - pos0, 0, T)
             : T;
    HIPEP_PROFILE(dense < T ? "qsa.attend" : "attn.dense");
    if (dense > 0)
      HIPEP_HIP(kernels::causalMask(stream_, mask_, dense, denseWindow_, pos_));
    for (int64_t t = 0; t < dense; ++t)
      HIPEP_KERNEL(hip_token_major_gqa(
          stream_, qrot_ + t * H * D, keyWindow, valueWindow,
          static_cast<const uint16_t *>(mask_) + t * denseWindow_,
          attnOut_ + t * H * D, 1, 1, H, G, denseWindow_, pos_ + t, 1, D, 1,
          scale, nullptr, attnScratch_, attnScratchBytes_));
    if (dense < T)
      HIPEP_HIP(qsa::attend(stream_, qrot_ + dense * H * D, keys, values,
                            poolValues_ ? &valuePools : nullptr,
                            qsaSel_ + dense * qsaWords_, qsaWords_,
                            pos_ + dense, T - dense, H, G, D, kpool, qsaBudget_,
                            scale, attnOut_ + dense * H * D,
                            /*alone=*/true));
  } else if (select) {
    HIPEP_PROFILE("qsa.attend");
    HIPEP_HIP(qsa::attend(stream_, qrot_, keys, values,
                          poolValues_ ? &valuePools : nullptr, qsaSel_,
                          qsaWords_, pos_, T, H, G, D, hp_.indexerKpool,
                          qsaBudget_, scale, attnOut_));
  } else {
    HIPEP_PROFILE("attn.dense");
    // One token reads the whole window of the first page up to the row it
    // wrote (the kernel bounds its key tiles by that row, read from device
    // memory), so a captured step runs at any position dense attention is
    // run at. More tokens read the window that holds them.
    const int64_t window =
        oneToken ? denseWindow_ : roundUp(pos0 + T, kKeyTile);
    HIPEP_HIP(kernels::causalMask(stream_, mask_, T, window, pos_));
    HIPEP_KERNEL(hip_token_major_gqa(
        stream_, qrot_, keyWindow, valueWindow, mask_, attnOut_, 1, T, H, G,
        window, oneToken ? pos_ : nullptr, oneToken ? 1 : 0, D, 1, scale,
        nullptr, attnScratch_, attnScratchBytes_));
  }
  HIPEP_PROFILE("attn.out");
  const bool half = halfRows(L.wo, T);
  HIPEP_HIP(kernels::sigmoidGateMul(
      stream_, attnOut_, qfull_ + D, H * D * 2, D * 2,
      half ? y16_ : static_cast<void *>(y_), half, T, H, D));
  blockProduct(y_, half ? y16_ : nullptr, L.wo, T);
}

bool Qwen4Engine::endsInLastRow(int64_t T, int64_t logitsFrom) const {
  const std::vector<Qwen4Layer> &layers = model_.layers();
  return T >= kLastRowTokens && logitsFrom >= T - 1 && !mtp_ && !spec_ &&
         !layers.empty() && !layers.back().recurrent && !layers.back().ple;
}

void Qwen4Engine::lastRow(const Qwen4Layer &L, int64_t slot, int64_t T,
                          bool wanted) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  const int64_t cached = wanted ? T - 1 : T;
  attention(L, slot, cached, /*oneToken=*/false, /*keysOnly=*/true);
  if (!wanted)
    return;
  // The last row's input, streams and injection weights to row 0, where a
  // step reads them.
  const int64_t at = T - 1;
  auto move = [&](void *rows, size_t rowBytes) {
    HIPEP_HIP(hipMemcpyAsync(rows, static_cast<uint8_t *>(rows) + at * rowBytes,
                             rowBytes, hipMemcpyDeviceToDevice, stream_));
  };
  if (curFloat_)
    move(cur_, E * sizeof(float));
  else
    HIPEP_HIP(moe::toFloat(
        stream_, static_cast<const uint16_t *>(cur16_) + at * E, cur_, E));
  curHalf_ = false;
  curFloat_ = true;
  if (resHalf_) {
    move(resUnit_, hcE * sizeof(uint16_t));
    move(resScale_, hc * sizeof(float));
  } else {
    move(res_, hcE * sizeof(float));
  }
  move(injw_, hc * sizeof(float));
  const int64_t sequencePosition = position_;
  int64_t *const sequencePos = pos_;
  const bool sequenceSelects = stepSelects_;
  position_ += at;
  pos_ = lastPos_;
  stepSelects_ = qsa_ && (position_ + 1) / hp_.indexerKpool > qsaBudget_;
  attention(L, slot, 1, /*oneToken=*/true);
  mixAfterBlock(L.hcFfnNorm, L.hcFfnDownInject, L.hcFfnUp, 1);
  moe(L, 1);
  streamsToFloat(1);
  blockToFloat(1);
  {
    HIPEP_PROFILE("hc.postmix");
    HIPEP_HIP(kernels::hcPostMix(stream_, res_, blk_, injw_, 1, hc, E));
  }
  position_ = sequencePosition;
  pos_ = sequencePos;
  stepSelects_ = sequenceSelects;
}

void Qwen4Engine::indexer(const Qwen4Layer &L, int64_t slot, int64_t T,
                          bool select, bool projected) {
  const int64_t Di = hp_.indexerDim, Hi = hp_.indexerHeads;
  const int64_t kpool = hp_.indexerKpool;
  const PagedRows rawKeys = paged(cacheParts_[slot].rawKeys);
  const PagedRows pooledKeys =
      paged(cacheParts_[slot].pooledKeys, /*pools=*/true);
  {
    HIPEP_PROFILE("qsa.keys");
    // Raw keys into the cache at the tokens' rows, then the pools they
    // complete.
    if (!projected)
      product(cur_, curHalf(), nullptr, L.idxK, idxNew_, T);
    HIPEP_HIP(kernels::headNormRope(stream_, idxNew_, Di, Di, nullptr, nullptr,
                                    false, true, Di, T, 1, Di, 0, pos_,
                                    hp_.ropeBase, hp_.rmsEps, &rawKeys));
    HIPEP_HIP(qsa::updatePools(stream_, rawKeys, pooledKeys,
                               static_cast<const float *>(L.idxKNorm.data),
                               pos_, T, kpool, Di, hp_.nRot, hp_.ropeBase,
                               hp_.rmsEps));
  }
  if (!select)
    return;
  {
    HIPEP_PROFILE("qsa.query");
    if (!projected)
      product(cur_, curHalf(), nullptr, L.idxQ, idxQ_, T);
    HIPEP_HIP(kernels::headNormRope(stream_, idxQ_, Hi * Di, Di,
                                    static_cast<const float *>(L.idxQNorm.data),
                                    idxQRot_, true, false, Hi * Di, T, Hi, Di,
                                    hp_.nRot, pos_, hp_.ropeBase, hp_.rmsEps));
  }
  // The pools any token of the micro-batch can see; a one-token step (a
  // graph, whose position is in device memory) bounds them by the context.
  const int64_t visible =
      T == 1 ? qsaPools_ : std::min(qsaPools_, (position_ + T) / kpool);
  {
    HIPEP_PROFILE("qsa.score");
    HIPEP_HIP(qsa::scorePools(stream_, idxQRot_, pooledKeys, qsaScores_,
                              qsaPools_, pos_, T, Hi, Di, kpool, visible));
  }
  HIPEP_PROFILE("qsa.select");
  HIPEP_HIP(qsa::selectPools(stream_, qsaScores_, qsaPools_, qsaSel_, qsaWords_,
                             pos_, T, kpool, qsaBudget_));
}

void Qwen4Engine::moe(const Qwen4Layer &L, int64_t T) {
  const int64_t E = hp_.nEmbd, kUsed = hp_.nExpertUsed, F = hp_.nFfExp;
  const int64_t Fs = hp_.nFfShexp;
  const bool grouped = cur16_ && T >= kGroupedMoeTokens &&
                       moe::supported(L.gateExps.type, L.upExps.type,
                                      L.downExps.type, E, F, hp_.nExpert);
  const int gateFormat = formatOf(L.gateExps), upFormat = formatOf(L.upExps);
  const int downFormat = formatOf(L.downExps);
  // Gate and up of one format share the expert-sorted activations.
  const bool sorted =
      !grouped && moeWorkspace_ && gateFormat == upFormat &&
      hip_kquant_mmq_moe_is_supported(T, kUsed, hp_.nExpert, F, E, gateFormat);
  // The Q4_K and Q5_K products read a sum of each activation block, which
  // one row holds as an integer and several rounded to binary16. A few
  // tokens' routed products read integers as well, so that a token's output
  // is the one it has alone in a pass (kStepRows). The shared expert reads
  // the same blocks: only when its formats read no sums.
  const bool integerSums = !grouped && !sorted && T > 1 && T <= kStepRows &&
                           !readsSums(L.gateShexp.type) &&
                           !readsSums(L.upShexp.type);
  // A few tokens, each through its own experts as its step is: the products
  // of Step.h and StepMoe.h, which read the rows as they are.
  const bool stepped =
      !grouped && T <= step::kRows && L.gateExps.type == L.upExps.type &&
      step::routes(L.gateExps.type, L.downExps.type, hp_.nExpert, kUsed, E,
                   F) &&
      step::reads(L.gateInp.type, E) && L.gateShexp.type == L.upShexp.type &&
      step::reads(L.gateShexp.type, E) && step::reads(L.downShexp.type, Fs);
  if (stepped) {
    const float *x = curFloat(T);
    // One token's layer is one launch.
    if (T == 1 && step::blocks(L.gateInp.type, L.gateShexp.type,
                               L.downShexp.type, L.gateExps.type,
                               L.downExps.type, hp_.nExpert, kUsed, E, F, Fs)) {
      HIPEP_PROFILE("moe.block");
      step::Block at;
      at.x = x;
      at.router = L.gateInp.data;
      at.sharedGate = static_cast<const float *>(L.gateInpShexp.data);
      at.gate = L.gateExps.data;
      at.up = L.upExps.data;
      at.down = L.downExps.data;
      at.sharedIn = L.gateShexp.data;
      at.sharedUp = L.upShexp.data;
      at.sharedDown = L.downShexp.data;
      at.logits = routerLogits_;
      at.ids = ids_;
      at.weights = routeWeights_;
      at.gain = sharedGain_;
      at.hidden = expertHidden_;
      at.parts = moeParts_;
      at.sharedHidden = shUp_;
      at.out = blk_;
      at.counts = blockCounts_;
      HIPEP_HIP(step::block(stream_, at, L.gateInp.type, L.gateExps.type,
                            L.downExps.type, signal_, signalBase_, late_,
                            hp_.nExpert, kUsed, E, F, Fs,
                            hp_.expertWeightsScale));
      signalBase_ += step::blockCount(hp_.nExpert, E, Fs);
      blkHalf_ = false;
      return;
    }
    {
      HIPEP_PROFILE("moe.router");
      HIPEP_HIP(step::product(stream_, x, L.gateInp.data, L.gateInp.type,
                              routerLogits_, T, hp_.nExpert, E));
    }
    {
      HIPEP_PROFILE("moe.route");
      HIPEP_HIP(step::route(stream_, routerLogits_, x,
                            static_cast<const float *>(L.gateInpShexp.data),
                            ids_, routeWeights_, sharedGain_, T, hp_.nExpert,
                            kUsed, E, hp_.expertWeightsScale));
    }
    {
      HIPEP_PROFILE("moe.gate_up");
      HIPEP_HIP(step::expertSwiglu(stream_, x, L.gateExps.data, L.upExps.data,
                                   L.gateExps.type, ids_, expertHidden_, T,
                                   kUsed, F, E));
    }
    {
      HIPEP_PROFILE("moe.down");
      HIPEP_HIP(step::expertDown(stream_, expertHidden_, L.downExps.data,
                                 L.downExps.type, ids_, routeWeights_,
                                 moeParts_, T, kUsed, E, F));
    }
    // The block's output: the experts' parts, and the shared expert's times
    // its gate.
    HIPEP_PROFILE("moe.shared");
    HIPEP_HIP(step::swiglu(stream_, x, L.gateShexp.data, L.upShexp.data,
                           L.gateShexp.type, shUp_, T, Fs, E));
    HIPEP_HIP(step::product(stream_, shUp_, L.downShexp.data, L.downShexp.type,
                            blk_, T, E, Fs, moeParts_, kUsed, sharedGain_));
    blkHalf_ = false;
    return;
  }
  // The shared expert reads binary16 rows where Dense.h reads its weights;
  // the grouped combine reads its output as binary16.
  bool sharedDense = false, sharedHidden = false;
  {
    HIPEP_PROFILE("moe.router");
    if (cur16_ && T >= kGroupedMoeTokens && !curHalf_) {
      HIPEP_HIP(moe::toHalf(stream_, cur_, cur16_, T * E));
      curHalf_ = true;
    }
    sharedDense = curHalf_ && L.gateShexp.type == L.upShexp.type &&
                  dense::reads(L.gateShexp.type, E) && halfRows(L.downShexp, T);
    // That expert's SwiGLU is of the rows the router reads: a launch that
    // takes both leaves its hidden rows in sh16_.
    const Projection ps[] = {
        {&L.gateInp, routerLogits_},
        {&L.gateShexp, sh16_, /*outHalf=*/true, &L.upShexp}};
    sharedHidden = sharedDense && fuses(curHalf(), ps, 2);
    products(cur_, curHalf(), nullptr, ps, sharedHidden ? 2 : 1, T);
  }
  {
    HIPEP_PROFILE("moe.route");
    HIPEP_HIP(kernels::moeRoute(stream_, routerLogits_, ids_, routeWeights_, T,
                                hp_.nExpert, kUsed, hp_.expertWeightsScale));
    if (grouped)
      HIPEP_HIP(moe::group(stream_, ids_, moeRows_, moeCounts_, moeRecords_, T,
                           kUsed, hp_.nExpert, options_.maxBatch));
    else
      ops_->quantize(curFloat(T), curQ8_, T, E, integerSums);
  }
  if (grouped) {
    {
      HIPEP_PROFILE("moe.gate_up");
      HIPEP_HIP(moe::gateUp(stream_, cur16_, L.gateExps.data, L.upExps.data,
                            L.gateExps.type, moeRows_, moeRecords_,
                            expertHidden16_, T, kUsed, hp_.nExpert, F, E,
                            options_.maxBatch));
    }
    HIPEP_PROFILE("moe.down");
    HIPEP_HIP(moe::down(stream_, expertHidden16_, L.downExps.data,
                        L.downExps.type, moeRows_, moeRecords_, moeProjected16_,
                        T, kUsed, hp_.nExpert, E, F, options_.maxBatch));
  } else {
    HIPEP_PROFILE("moe.gate_up");
    if (sorted) {
      HIPEP_KERNEL(hip_kquant_mmq_moe_prepare(
          stream_, curQ8_, ids_, T, 1, kUsed, hp_.nExpert, E, gateFormat,
          moeWorkspace_, ops_->errorFlag()));
      HIPEP_KERNEL(hip_kquant_mmq_moe_matmul(
          stream_, moeWorkspace_, curQ8_, L.gateExps.data, expertGate_, T,
          kUsed, hp_.nExpert, F, E, gateFormat));
      HIPEP_KERNEL(hip_kquant_mmq_moe_matmul(
          stream_, moeWorkspace_, curQ8_, L.upExps.data, expertHidden_, T,
          kUsed, hp_.nExpert, F, E, upFormat));
      HIPEP_KERNEL(hip_kquant_glu_f32(stream_, expertGate_, expertHidden_,
                                      expertHidden_, T * kUsed * F,
                                      HIP_KQUANT_GLU_SILU));
    } else {
      const auto swiglu = integerSums
                              ? hip_kquant_mul_mat_id_swiglu_q8_1_integer_sums
                              : hip_kquant_mul_mat_id_swiglu_q8_1;
      HIPEP_KERNEL(swiglu(stream_, curQ8_, L.gateExps.data, L.upExps.data, ids_,
                          expertHidden_, T, 1, kUsed, hp_.nExpert, F, E,
                          gateFormat, upFormat, nullptr, nullptr, 1.0f, 0.0f,
                          0.0f, ops_->errorFlag()));
    }
  }
  if (!grouped) {
    HIPEP_PROFILE("moe.down");
    ops_->quantize(expertHidden_, hiddenQ8_, T * kUsed, F);
    if (moeWorkspace_ && hip_kquant_mmq_moe_is_supported(T, kUsed, hp_.nExpert,
                                                         E, F, downFormat)) {
      HIPEP_KERNEL(hip_kquant_mmq_moe_prepare(
          stream_, hiddenQ8_, ids_, T, kUsed, kUsed, hp_.nExpert, F, downFormat,
          moeWorkspace_, ops_->errorFlag()));
      HIPEP_KERNEL(hip_kquant_mmq_moe_matmul(
          stream_, moeWorkspace_, hiddenQ8_, L.downExps.data, moeProjected_, T,
          kUsed, hp_.nExpert, E, F, downFormat));
      HIPEP_KERNEL(hip_kquant_moe_weighted_sum_f32(
          stream_, moeProjected_, ids_, routeWeights_, nullptr, moeOut_, T,
          kUsed, E, hp_.nExpert, ops_->errorFlag()));
    } else {
      HIPEP_KERNEL(hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream_, hiddenQ8_, L.downExps.data, ids_, routeWeights_, nullptr,
          moeOut_, T, kUsed, hp_.nExpert, E, F, downFormat, ops_->errorFlag()));
    }
  }

  const bool sharedHalf = sharedDense && grouped && shDown16_;
  {
    HIPEP_PROFILE("moe.shared");
    if (sharedDense) {
      if (!sharedHidden)
        HIPEP_HIP(dense::swiglu(stream_, cur16_, L.gateShexp.data,
                                L.upShexp.data, L.gateShexp.type, sh16_, T, Fs,
                                E));
      if (sharedHalf)
        HIPEP_HIP(dense::product(stream_, sh16_, L.downShexp.data,
                                 L.downShexp.type, shDown16_, /*outHalf=*/true,
                                 T, E, Fs));
      else
        product(nullptr, sh16_, nullptr, L.downShexp, shDown_, T);
    } else {
      if (T <= 8) {
        HIPEP_KERNEL(hip_kquant_swiglu_q8_1(
            stream_, curQ8_, L.gateShexp.data, L.upShexp.data, shUp_, T, Fs, E,
            1, formatOf(L.gateShexp), formatOf(L.upShexp), HIP_KQUANT_GLU_SILU,
            shGate_, static_cast<size_t>(T * Fs) * sizeof(float)));
      } else {
        ops_->matmul(curFloat(T), L.gateShexp, shGate_, T);
        ops_->matmul(curFloat(T), L.upShexp, shUp_, T);
        HIPEP_KERNEL(hip_kquant_glu_f32(stream_, shGate_, shUp_, shUp_, T * Fs,
                                        HIP_KQUANT_GLU_SILU));
      }
      ops_->matmul(shUp_, L.downShexp, shDown_, T);
    }
  }
  HIPEP_PROFILE("moe.combine");
  const float *sharedGate = static_cast<const float *>(L.gateInpShexp.data);
  blkHalf_ = grouped && blk16_;
  if (grouped) {
    HIPEP_HIP(moe::combine(
        stream_, cur16_, sharedGate, moeProjected16_, routeWeights_,
        sharedHalf ? shDown16_ : static_cast<const void *>(shDown_), sharedHalf,
        blkHalf_ ? blk16_ : static_cast<void *>(blk_), blkHalf_, T, kUsed, E));
  } else {
    HIPEP_HIP(kernels::sharedExpertCombine(stream_, curFloat(T), sharedGate,
                                           moeOut_, shDown_, blk_, T, E));
  }
}

void Qwen4Engine::stage(const int32_t *tokens, int64_t T) {
  history_.insert(history_.end(), tokens, tokens + T);

  // Stage what the step reads from the host; the copies are in stream order
  // ahead of the work, captured or not.
  for (int64_t t = 0; t < kStepRows; ++t)
    stagePos_[t] = position_ + t;
  stagePos_[kStepRows] = ruleHeld_;
  stagePos_[kStepRows + 1] = 0;
  stagePos_[kStepRows + 2] = position_ + T - 1;
  signalBase_ = 0;
  std::copy(tokens, tokens + T, stageTokens_);
  HIPEP_HIP(hipMemcpyAsync(pos_, stagePos_, (kStepRows + 3) * sizeof(int64_t),
                           hipMemcpyHostToDevice, stream_));
  HIPEP_HIP(hipMemcpyAsync(tokens_, stageTokens_, T * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream_));
  if (hp_.pleLayer >= 0) {
    std::vector<int32_t> rows;
    pleRows(tokens, T, rows);
    std::copy(rows.begin(), rows.end(), stagePle_);
    HIPEP_HIP(hipMemcpyAsync(pleIdx_, stagePle_, rows.size() * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_));
  }
  // A one-token step selects once its token sees more pools than the budget.
  stepSelects_ = qsa_ && (position_ + 1) / hp_.indexerKpool > qsaBudget_;
}

void Qwen4Engine::forward(const int32_t *tokens, int64_t T, int64_t logitsFrom,
                          float *logitsHost, bool pick) {
  // The MTP block's rows of this pass follow those it has yet to cache, and
  // the drafter's features of it those it has yet to inject.
  flushStandBy();
  if (drafter_)
    dflashInject();
  prepareRules(T);
  stage(tokens, T);
  const bool wantLogits = logitsHost && logitsFrom < T;
  if (T == 1 && (wantLogits || pick) && useGraph_) {
    // The first step of a variant runs eagerly, so lazily initialized kernels
    // set up before its capture; later steps replay its graph.
    const int v = (stepSelects_ ? 1 : 0) + (pick ? 2 : 0);
    if (!graphExec_[v] && oneTokenSteps_[v] > 0) {
      graphFirst_[v] = pages_->page(0);
      HIPEP_HIP(hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed));
      run(1, 0, /*oneToken=*/true, nullptr, nullptr, pick);
      HIPEP_HIP(hipStreamEndCapture(stream_, &graph_[v]));
      HIPEP_HIP(
          hipGraphInstantiate(&graphExec_[v], graph_[v], nullptr, nullptr, 0));
      graphSignals_[v] = signalBase_;
    }
    if (graphHolds(v)) {
      HIPEP_HIP(hipGraphLaunch(graphExec_[v], stream_));
      signalBase_ = graphSignals_[v];
    } else
      run(1, 0, /*oneToken=*/true, nullptr, nullptr, pick);
    ++oneTokenSteps_[v];
    // The copy to the host is no part of the graph.
    if (!pick)
      HIPEP_HIP(hipMemcpyAsync(logitsHost, logits_, hp_.nVocab * sizeof(float),
                               hipMemcpyDeviceToHost, stream_));
  } else {
    run(T, wantLogits || pick || hostFrom_ >= 0 ? logitsFrom : T,
        /*oneToken=*/T == 1, logitsHost, nullptr, pick);
  }
  // A sketched pick is settled while cur_ holds the head's input: before the
  // drafter's rows, or else after the step's one synchronization.
  const bool drafts = drafter_ || draft_ > 0;
  if (pick) {
    // With no drafter's rows to follow, the copy takes the waits' flag too.
    HIPEP_HIP(hipMemcpyAsync(stagePicked_, picked_,
                             (drafts ? 1 : 2) * sizeof(head::Pick),
                             hipMemcpyDeviceToHost, stream_));
    ++headStats_.picks;
    if (pickSigns_ && drafts) {
      HIPEP_HIP(hipStreamSynchronize(stream_));
      settlePick();
    }
  }
  // The drafter's rows for these tokens. The MTP block's each read the
  // streams after the token before it, the first the row carried from the
  // pass before.
  if (drafter_) {
    dflashKeep(T, position_);
    dflashInject();
  }
  if (mtp_)
    mtpRows(tokens_, carry_, res_, res_ + (T - 1) * hp_.hc * hp_.nEmbd, T,
            position_, pos_, /*predict=*/false);
  if (!pick || drafts)
    HIPEP_HIP(hipMemcpyAsync(stagePicked_ + 1, picked_ + 1, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
  checkWaits();
  if (pick && pickSigns_ && !drafts)
    settlePick();
  position_ += T;
  // The rows' terms, past a fold where they filled the logs.
  if (logsRules(T)) {
    ruleHeld_ += T;
    if (ruleHeld_ > step::kLogTerms)
      ruleHeld_ -= step::kLogTerms;
  }
}

void Qwen4Engine::settlePick() {
  const head::Pick sketched = *stagePicked_;
  if (sketched.token >= 0 && sketched.count <= head::kCandidates) {
    headStats_.candidates += sketched.count;
    return;
  }
  ++headStats_.whole;
  ops_->matmul(cur_, model_.output, logits_, 1);
  HIPEP_HIP(draft::pick(stream_, logits_, 1, hp_.nVocab, nullptr,
                        &picked_->token, nullptr));
  HIPEP_HIP(hipMemcpyAsync(stagePicked_, picked_, sizeof(head::Pick),
                           hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
}

void Qwen4Engine::settlePassPicks(int64_t T, int32_t *top, int32_t *stageTop) {
  bool sketched = true;
  for (int64_t i = 0; i < T; ++i) {
    const head::Pick p = stagePassPicks_[i];
    sketched = sketched && p.token >= 0 && p.count <= head::kCandidates;
  }
  headStats_.picks += T;
  if (sketched) {
    for (int64_t i = 0; i < T; ++i) {
      stageTop[i] = stagePassPicks_[i].token;
      headStats_.candidates += stagePassPicks_[i].count;
    }
    return;
  }
  headStats_.whole += T;
  ops_->matmul(cur_, model_.output, logits_, T);
  HIPEP_HIP(
      draft::pick(stream_, logits_, T, hp_.nVocab, nullptr, top, nullptr));
  HIPEP_HIP(hipMemcpyAsync(stageTop, top, T * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
}

void Qwen4Engine::run(int64_t T, int64_t logitsFrom, bool oneToken,
                      float *logitsHost, int32_t *top, bool pick) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  {
    HIPEP_PROFILE("embed");
    HIPEP_KERNEL(hip_kquant_get_rows(
        stream_, model_.tokEmbd.data, tokens_, cur_, T, model_.tokEmbd.ne[1], E,
        formatOf(model_.tokEmbd), ops_->errorFlag()));
    HIPEP_HIP(kernels::repeatStreams(stream_, cur_, res_, T, hc, E));
    resHalf_ = false;
    curFloat_ = true;
    blkHalf_ = false;
  }

  if (hp_.pleLayer >= 0) {
    HIPEP_PROFILE("ple.embed");
    HIPEP_KERNEL(hip_kquant_get_rows(stream_, model_.pleTable.data, pleIdx_,
                                     pleEmb_, T * hp_.pleHeads, hp_.pleRows,
                                     hp_.pleHeadDim, formatOf(model_.pleTable),
                                     ops_->errorFlag()));
  }

  // A block's post-mix runs with the mixer that follows it (mixAfterBlock),
  // unless PLE (which reads the streams itself) or the head comes next.
  const std::vector<Qwen4Layer> &layers = model_.layers();
  // Whether the last layer keeps only the pass's last row, at row 0 then.
  const bool lastAlone = !oneToken && endsInLastRow(T, logitsFrom);
  bool mixed = false; // the layer's first mixer ran with the post-mix before it
  for (size_t il = 0; il < layers.size(); ++il) {
    const Qwen4Layer &L = layers[il];
    if (L.ple) {
      streamsToFloat(T);
      ple(L, T);
    }
    if (!mixed) {
      streamsToFloat(T);
      hcMix(res_, L.hcAttnNorm, L.hcAttnDownInject, L.hcAttnUp, cur_, injw_, T);
    }
    if (drafter_ && tapOf_[il] >= 0)
      dflashTap(tapOf_[il], T);
    if (lastAlone && il + 1 == layers.size()) {
      lastRow(L, slot_[il], T, logitsFrom < T);
      break;
    }
    if (L.recurrent)
      gatedDeltaRule(L, slot_[il], T);
    else
      attention(L, slot_[il], T, oneToken);
    mixAfterBlock(L.hcFfnNorm, L.hcFfnDownInject, L.hcFfnUp, T);
    moe(L, T);
    const Qwen4Layer *next = il + 1 < layers.size() ? &layers[il + 1] : nullptr;
    mixed = next && !next->ple;
    if (mixed) {
      mixAfterBlock(next->hcAttnNorm, next->hcAttnDownInject, next->hcAttnUp,
                    T);
    } else {
      streamsToFloat(T);
      blockToFloat(T);
      HIPEP_PROFILE("hc.postmix");
      HIPEP_HIP(kernels::hcPostMix(stream_, res_, blk_, injw_, T, hc, E));
    }
  }

  // The final mixer is the output norm; only the rows asked for go on, as
  // many at a time as logits_ holds. The MTP block reads every row's streams.
  if (logitsFrom < T || mtp_)
    streamsToFloat(lastAlone ? 1 : T);
  // The rows the head reads: the last one is at row 0 where it went on
  // alone.
  const int64_t headFrom = lastAlone ? 0 : logitsFrom;
  const int64_t headEnd = lastAlone ? T - logitsFrom : T;
  for (int64_t r = headFrom; r < headEnd; r += logitRows_) {
    const int64_t n = std::min(logitRows_, headEnd - r);
    hcMix(res_ + r * hcE, model_.headNorm, model_.headDown, model_.headUp, cur_,
          nullptr, n);
    if (hostFrom_ >= 0) {
      const int64_t at = r + logitsFrom - headFrom; // row r's in the pass
      const int64_t skip = std::max<int64_t>(0, hostFrom_ - at);
      if (skip < n)
        HIPEP_HIP(hipMemcpyAsync(
            hostRows_ + (hostAt_ + at + skip - hostFrom_) * E, cur_ + skip * E,
            (n - skip) * E * sizeof(float), hipMemcpyDeviceToDevice, stream_));
    }
    // A step's pick, or those of a pass whose rows the sketch takes at once:
    // cur_ then holds every row's input for settlePassPicks().
    const bool passPicks = (top || hostFrom_ >= 0) && r == headFrom &&
                           n == headEnd - headFrom && n <= pickMany_;
    if (pickSigns_ && (pick || passPicks)) {
      HIPEP_PROFILE("head.pick");
      const int64_t V = hp_.nVocab;
      HIPEP_HIP(head::screen(stream_, cur_, pickSigns_, pickHalves_, pickRows_,
                             pickInput_, pickFloats_, pickLower_, pickUpper_,
                             pickBest_, pickCandidates_, pickCount_, V, E, n));
      HIPEP_HIP(step::rows(stream_, cur_, model_.output.data,
                           model_.output.type, pickCandidates_, pickCount_,
                           pickLogits_, head::kCandidates, E, n));
      HIPEP_HIP(head::pick(stream_, pickLogits_, pickCandidates_, pickCount_,
                           pick ? picked_ : passPicks_, n));
      passSketched_ = !pick;
      continue;
    }
    if (hostFrom_ >= 0 && !top)
      continue; // the host asks for the logits it reads
    {
      HIPEP_PROFILE("head.output");
      ops_->matmul(cur_, model_.output, logits_, n);
    }
    if (pick)
      HIPEP_HIP(draft::pick(stream_, logits_, n, hp_.nVocab, nullptr,
                            &picked_->token, nullptr));
    if (top)
      HIPEP_HIP(draft::pick(stream_, logits_, n, hp_.nVocab, nullptr,
                            top + (r - headFrom), nullptr));
    if (logitsHost)
      HIPEP_HIP(hipMemcpyAsync(logitsHost + (r - headFrom) * hp_.nVocab,
                               logits_, n * hp_.nVocab * sizeof(float),
                               hipMemcpyDeviceToHost, stream_));
  }
}

} // namespace hipep::gguf
