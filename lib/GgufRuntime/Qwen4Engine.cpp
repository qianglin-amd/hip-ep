/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Qwen4Engine.h"

#include "HipCheck.h"
#include "Kernels.h"
#include "Moe.h"
#include "Qsa.h"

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

// Attention's key tiles: a cache window of whole tiles takes the grouped
// kernel, the rest of the last tile masked.
constexpr int64_t kKeyTile = 256;

// From this many tokens the gated delta rule runs chunked (the kernel's own
// threshold).
constexpr int64_t kChunkedRuleTokens = 16;

// From this many tokens the routed experts run grouped by expert (Moe.h);
// with fewer, most experts have a single route and the per-route kernels are
// as fast.
constexpr int64_t kGroupedMoeTokens = 32;

int64_t roundUp(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

int formatOf(const Tensor &t) {
  const int f = kquantFormat(t.type);
  if (f < 0)
    throw std::runtime_error("a packed weight has GGML type " +
                             std::to_string(t.type) +
                             ", which no K-quant kernel reads");
  return f;
}

} // namespace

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
  if (!engine.profile_)
    return;
  start = engine.profileEvent();
  HIPEP_HIP(hipEventRecord(start, engine.stream_));
}

Qwen4Engine::ProfileScope::~ProfileScope() {
  if (!engine.profile_)
    return;
  hipEvent_t end = engine.profileEvent();
  (void)hipEventRecord(end, engine.stream_);
  engine.profileMarks_.push_back({name, start, end});
}

void Qwen4Engine::printProfile() {
  HIPEP_HIP(hipStreamSynchronize(stream_));
  std::map<std::string, ProfileEntry> totals;
  for (const ProfileMark &m : profileMarks_) {
    float ms = 0.0f;
    HIPEP_HIP(hipEventElapsedTime(&ms, m.start, m.end));
    ProfileEntry &entry = totals[m.name];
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

template <typename T> T *Qwen4Engine::alloc(size_t count) {
  void *p = nullptr;
  HIPEP_HIP(hipMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  allocations_.push_back(p);
  return static_cast<T *>(p);
}

Qwen4Engine::Qwen4Engine(const Qwen4Model &model, const EngineOptions &options)
    : model_(model), hp_(model.hparams()), options_(options) {
  const char *profile = std::getenv("HIPEP_GGUF_PROFILE");
  profile_ = profile && std::strcmp(profile, "0") != 0;
  const char *graph = std::getenv("HIPEP_GGUF_GRAPH");
  useGraph_ = !profile_ && !(graph && std::strcmp(graph, "0") == 0);
  HIPEP_HIP(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  const int64_t B = std::max<int64_t>(1, options.maxBatch);
  options_.maxBatch = B;
  capacity_ = roundUp(std::max<int64_t>(options.context, 1), kKeyTile);

  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  const int64_t D = hp_.headDim;
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, Ds = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * Ds + Hv * Ds;
  const int64_t kUsed = hp_.nExpertUsed;

  int64_t qkvzWidth = 0, loWidth = 0;
  int64_t recurrent = 0, attention = 0;
  for (const Qwen4Layer &L : model.layers()) {
    loWidth = std::max({loWidth, L.hcAttnDownInject.ne[1], L.hcFfnDownInject.ne[1]});
    if (L.recurrent) {
      qkvzWidth = std::max(qkvzWidth, L.qkvGate.ne[1]);
      slot_.push_back(recurrent++);
    } else {
      slot_.push_back(attention++);
    }
  }
  loWidth = std::max(loWidth, model.headDown.ne[1]);

  ops_ = std::make_unique<Ops>(stream_, B, std::max({hcE, hp_.ssmInner, hp_.nHead * D, E}));

  for (int64_t i = 0; i < recurrent; ++i) {
    convState_.push_back(alloc<float>((hp_.ssmConv - 1) * convChannels));
    ssmState_.push_back(alloc<float>(Hv * Ds * Ds));
  }
  for (int64_t i = 0; i < attention; ++i) {
    kCache_.push_back(alloc<uint16_t>(capacity_ * hp_.nHeadKv * D));
    vCache_.push_back(alloc<uint16_t>(capacity_ * hp_.nHeadKv * D));
  }
  if (hp_.pleLayer >= 0)
    pleState_ = alloc<float>((hp_.pleConv - 1) * hp_.pleNgram * hcE);

  tokens_ = alloc<int32_t>(B);
  pos_ = alloc<int64_t>(1);
  HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&stagePos_), sizeof(int64_t)));
  HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&stageTokens_), B * sizeof(int32_t)));
  HIPEP_HIP(hipHostMalloc(reinterpret_cast<void **>(&stagePle_),
                          std::max<int64_t>(1, B * hp_.pleHeads) * sizeof(int32_t)));
  res_ = alloc<float>(B * hcE);
  xn_ = alloc<float>(B * hcE);
  gate_ = alloc<float>(B * hcE);
  loInj_ = alloc<float>(B * loWidth);
  lo_ = alloc<float>(B * hp_.hcLowRank);
  injw_ = alloc<float>(B * hc);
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
  decay_ = alloc<float>(B * Hv);
  betaRaw_ = alloc<float>(B * Hv);
  y_ = alloc<float>(B * std::max(Hv * Ds, hp_.nHead * D));

  qfull_ = alloc<float>(B * hp_.nHead * D * 2);
  kraw_ = alloc<float>(B * hp_.nHeadKv * D);
  vraw_ = alloc<float>(B * hp_.nHeadKv * D);
  qrot_ = alloc<float>(B * hp_.nHead * D);
  attnOut_ = alloc<float>(B * hp_.nHead * D);
  mask_ = alloc<uint16_t>(B * capacity_);
  for (int64_t rows : {int64_t{1}, B})
    attnScratchBytes_ = std::max(
        attnScratchBytes_,
        hip_token_major_gqa_scratch_size(1, rows, hp_.nHead, hp_.nHeadKv,
                                         capacity_, D));
  attnScratch_ = alloc<uint8_t>(attnScratchBytes_);

  const int64_t kpool = hp_.indexerKpool;
  qsa_ = kpool > 1 && hp_.indexerDim > 0 && capacity_ > hp_.indexerTopK &&
         !model.layers().empty();
  for (const Qwen4Layer &L : model.layers())
    if (!L.recurrent && !L.idxQ)
      qsa_ = false;
  if (qsa_) {
    const int64_t Di = hp_.indexerDim;
    qsaBudget_ = hp_.indexerTopK / kpool;
    qsaPools_ = capacity_ / kpool;
    qsaWords_ = (qsaPools_ + 31) / 32;
    qsaTile_ = std::min<int64_t>(B, 256);
    for (int64_t i = 0; i < attention; ++i) {
      idxRaw_.push_back(alloc<float>(capacity_ * Di));
      idxPooled_.push_back(alloc<float>(qsaPools_ * Di));
    }
    idxNew_ = alloc<float>(B * Di);
    idxQ_ = alloc<float>(B * hp_.indexerHeads * Di);
    idxQRot_ = alloc<float>(B * hp_.indexerHeads * Di);
    qsaScores_ = alloc<float>(B * qsaPools_);
    qsaSel_ = alloc<uint32_t>(B * qsaWords_);
    qsaUnion_ = alloc<int32_t>(qsaPools_);
    qsaCells_ = alloc<int32_t>(capacity_);
    qsaLastRow_ = alloc<int64_t>(1);
    qsaK_ = alloc<uint16_t>(capacity_ * hp_.nHeadKv * D);
    qsaV_ = alloc<uint16_t>(capacity_ * hp_.nHeadKv * D);
    qsaMask_ = alloc<uint16_t>(qsaTile_ * capacity_);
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
  }
  moeOut_ = alloc<float>(B * E);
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
    pleConv_ = alloc<float>(B * hcE);
  }
  logits_ = alloc<float>(B * hp_.nVocab);
  reset();
}

Qwen4Engine::~Qwen4Engine() {
  if (stream_)
    (void)hipStreamSynchronize(stream_);
  for (hipEvent_t e : profileEvents_)
    (void)hipEventDestroy(e);
  for (int v = 0; v < 2; ++v) {
    if (graphExec_[v])
      (void)hipGraphExecDestroy(graphExec_[v]);
    if (graph_[v])
      (void)hipGraphDestroy(graph_[v]);
  }
  for (void *p : {static_cast<void *>(stagePos_), static_cast<void *>(stageTokens_),
                  static_cast<void *>(stagePle_)})
    if (p)
      (void)hipHostFree(p);
  for (void *p : allocations_)
    (void)hipFree(p);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

void Qwen4Engine::reset() {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, Ds = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * Ds + Hv * Ds;
  for (float *p : convState_)
    HIPEP_HIP(hipMemsetAsync(p, 0, (hp_.ssmConv - 1) * convChannels * 4, stream_));
  for (float *p : ssmState_)
    HIPEP_HIP(hipMemsetAsync(p, 0, Hv * Ds * Ds * 4, stream_));
  // Rows past the sequence are masked, but a masked row still meets a zero
  // weight: keep them finite.
  for (size_t i = 0; i < kCache_.size(); ++i) {
    HIPEP_HIP(hipMemsetAsync(kCache_[i], 0, capacity_ * hp_.nHeadKv * hp_.headDim * 2, stream_));
    HIPEP_HIP(hipMemsetAsync(vCache_[i], 0, capacity_ * hp_.nHeadKv * hp_.headDim * 2, stream_));
  }
  if (qsa_) {
    HIPEP_HIP(hipMemsetAsync(qsaK_, 0, capacity_ * hp_.nHeadKv * hp_.headDim * 2, stream_));
    HIPEP_HIP(hipMemsetAsync(qsaV_, 0, capacity_ * hp_.nHeadKv * hp_.headDim * 2, stream_));
  }
  if (pleState_)
    HIPEP_HIP(hipMemsetAsync(pleState_, 0,
                             (hp_.pleConv - 1) * hp_.pleNgram * hp_.hc * hp_.nEmbd * 4,
                             stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
  position_ = 0;
  history_.clear();
}

void Qwen4Engine::decode(const int32_t *tokens, int64_t n, int64_t logitsFrom,
                         std::vector<float> &logits) {
  if (position_ + n > capacity_)
    throw std::runtime_error("the sequence would pass the context of " +
                             std::to_string(capacity_) + " tokens");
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
  const int64_t wanted = std::max<int64_t>(0, n - std::max<int64_t>(logitsFrom, 0));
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

void Qwen4Engine::hcMix(const float *res, const Tensor &norm,
                        const Tensor &downInject, const Tensor &up, float *out,
                        float *injw, int64_t T, bool normed) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, lr = up.ne[0];
  if (!normed) {
    HIPEP_PROFILE("hc.norm");
    HIPEP_HIP(kernels::rmsNormRows(stream_, res, E,
                                   static_cast<const float *>(norm.data), hc,
                                   xn_, E, T * hc, E, hp_.rmsEps));
  }
  // A few tokens: both products read Q8_0 in place, their epilogues fused.
  if (T <= 4 && downInject.type == kQ8_0 && up.type == kQ8_0) {
    {
      HIPEP_PROFILE("hc.down");
      HIPEP_HIP(kernels::hcDownQ8_0(stream_, xn_, downInject.data, lo_, injw, T,
                                    downInject.ne[1], downInject.ne[0], lr, hc,
                                    1.0f / static_cast<float>(hc)));
    }
    HIPEP_PROFILE("hc.up");
    HIPEP_HIP(kernels::hcUpMixQ8_0(stream_, lo_, up.data, xn_, out, T, hc, E, lr));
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

void Qwen4Engine::ple(const Qwen4Layer &L, int64_t T) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  {
    HIPEP_PROFILE("ple.proj");
    ops_->matmul(pleEmb_, L.pleKey, pleKey_, T);
    ops_->matmul(pleEmb_, L.pleValue, pleValue_, T);
  }
  HIPEP_PROFILE("ple.rest");
  HIPEP_HIP(kernels::rmsNormRows(stream_, pleKey_, E,
                                 static_cast<const float *>(L.pleNormKey.data),
                                 hc, pleKey_, E, T * hc, E, hp_.rmsEps));
  HIPEP_HIP(kernels::rmsNormRows(stream_, res_, E,
                                 static_cast<const float *>(L.pleNormQuery.data),
                                 hc, pleQuery_, E, T * hc, E, hp_.rmsEps));
  HIPEP_HIP(kernels::pleGate(stream_, pleKey_, pleQuery_, pleValue_, pleGated_,
                             T, hc, E));
  HIPEP_HIP(kernels::rmsNormRows(stream_, pleGated_, E,
                                 static_cast<const float *>(L.pleNormConv.data),
                                 hc, xn_, E, T * hc, E, hp_.rmsEps));
  HIPEP_HIP(kernels::causalConvSilu(stream_, xn_, hcE, pleState_,
                                    static_cast<const float *>(L.pleConv1d.data),
                                    pleConv_, T, hcE, hp_.pleConv,
                                    hp_.pleNgram));
  HIPEP_HIP(kernels::add3(stream_, res_, pleGated_, pleConv_, T * hcE));
}

const void *Qwen4Engine::quantizeCur(int64_t T) {
  // Several products of a few rows of cur_ share one Q8_1 copy of it; MMQ
  // (more rows) packs its own.
  if (T > 8)
    return nullptr;
  ops_->quantize(cur_, curQ8_, T, hp_.nEmbd);
  return curQ8_;
}

void Qwen4Engine::gatedDeltaRule(const Qwen4Layer &L, int64_t slot, int64_t T) {
  const int64_t Hk = hp_.ssmGroups, Hv = hp_.ssmDtRank, D = hp_.ssmState;
  const int64_t convChannels = 2 * Hk * D + Hv * D;
  const int64_t width = L.qkvGate.ne[1];
  {
    HIPEP_PROFILE("gdn.proj");
    const void *q8 = quantizeCur(T);
    ops_->matmul(cur_, q8, L.qkvGate, qkvz_, T);
    ops_->matmul(cur_, q8, L.betaAlpha, ba_, T);
  }
  // Many tokens take the chunked rule, which reads F16 rows; a few the
  // recurrent one in F32. Both keep the state in F32, in one layout.
  const bool chunked = T >= kChunkedRuleTokens;
  const int64_t window = hp_.ssmConv - 1;
  {
    HIPEP_PROFILE("gdn.conv");
    const float *w = static_cast<const float *>(L.conv1d.data);
    void *convOut = chunked ? conv16_ : static_cast<void *>(conv_);
    if (T >= window)
      HIPEP_HIP(kernels::causalConvSiluTokens(stream_, qkvz_, width,
                                              convState_[slot], w, convOut,
                                              chunked, T, convChannels,
                                              hp_.ssmConv, 1));
    else
      HIPEP_HIP(kernels::causalConvSilu(stream_, qkvz_, width, convState_[slot],
                                        w, conv_, T, convChannels, hp_.ssmConv,
                                        1));
    HIPEP_HIP(kernels::splitGates(stream_, ba_, decay_, betaRaw_, T, Hv));
  }
  {
    HIPEP_PROFILE("gdn.rule");
    float *state = ssmState_[slot];
    HIPEP_KERNEL(hip_gated_delta_net(
        stream_, chunked ? conv16_ : static_cast<void *>(conv_), decay_,
        betaRaw_, nullptr, state, static_cast<const float *>(L.ssmALog.data),
        static_cast<const float *>(L.ssmDt.data),
        chunked ? gdnOut16_ : static_cast<void *>(gdnOut_), state, T, 1, Hk,
        Hv, D, D, 1.0f / std::sqrt(static_cast<float>(D)), chunked ? 2 : 4, 0,
        0, nullptr));
  }
  {
    HIPEP_PROFILE("gdn.norm");
    // z: the last Hv*D columns of the fused projection.
    HIPEP_HIP(kernels::gatedRmsNorm(
        stream_, chunked ? gdnOut16_ : static_cast<const void *>(gdnOut_),
        chunked, qkvz_ + convChannels, width,
        static_cast<const float *>(L.ssmNorm.data), y_, T, Hv, D, hp_.rmsEps));
  }
  HIPEP_PROFILE("gdn.out");
  ops_->matmul(y_, L.ssmOut, blk_, T);
}

void Qwen4Engine::attention(const Qwen4Layer &L, int64_t slot, int64_t T,
                            bool oneToken) {
  const int64_t H = hp_.nHead, G = hp_.nHeadKv, D = hp_.headDim;
  const int64_t pos0 = position_;
  {
    HIPEP_PROFILE("attn.proj");
    // wq's rows hold each head's query, then its gate.
    const void *q8 = quantizeCur(T);
    ops_->matmul(cur_, q8, L.wq, qfull_, T);
    ops_->matmul(cur_, q8, L.wk, kraw_, T);
    ops_->matmul(cur_, q8, L.wv, vraw_, T);
  }
  {
  HIPEP_PROFILE("attn.normrope");
  HIPEP_HIP(kernels::headNormRope(stream_, qfull_, H * D * 2, D * 2,
                                  static_cast<const float *>(L.qNorm.data),
                                  qrot_, false, false, H * D, T, H, D,
                                  hp_.nRot, pos_, hp_.ropeBase, hp_.rmsEps));
  HIPEP_HIP(kernels::headNormRope(stream_, kraw_, G * D, D,
                                  static_cast<const float *>(L.kNorm.data),
                                  kCache_[slot], true, true, G * D, T, G, D,
                                  hp_.nRot, pos_, hp_.ropeBase, hp_.rmsEps));
  HIPEP_HIP(kernels::headNormRope(stream_, vraw_, G * D, D, nullptr,
                                  vCache_[slot], true, true, G * D, T, G, D, 0,
                                  pos_, hp_.ropeBase, hp_.rmsEps));
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  // A micro-batch whose every token sees at most the budget's pools attends
  // to every cell before it: the dense kernel computes exactly that. A
  // one-token step's variant was chosen by forward() (stepSelects_).
  const bool select =
      qsa_ && (oneToken ? stepSelects_
                        : (pos0 + T) / hp_.indexerKpool > qsaBudget_);
  if (qsa_)
    indexer(L, slot, T, select);
  if (select) {
    HIPEP_PROFILE("qsa.attend");
    // Measured crossover: eight tokens a workgroup pays up to four budgets'
    // pools (about 8K tokens), two past it.
    HIPEP_HIP(qsa::attend(stream_, qrot_, kCache_[slot], vCache_[slot], qsaSel_,
                          qsaWords_, pos_, T, H, G, D, hp_.indexerKpool, scale,
                          attnOut_, (pos0 + T) / hp_.indexerKpool,
                          4 * qsaBudget_));
  } else {
    HIPEP_PROFILE("attn.dense");
    // One token reads the whole cache's window up to the row it wrote (the
    // kernel bounds its key tiles by that row, read from device memory), so
    // a captured step runs at any position. More tokens read the window that
    // holds them.
    const int64_t window = oneToken ? capacity_ : roundUp(pos0 + T, kKeyTile);
    HIPEP_HIP(kernels::causalMask(stream_, mask_, T, window, pos_));
    HIPEP_KERNEL(hip_token_major_gqa(
        stream_, qrot_, kCache_[slot], vCache_[slot], mask_, attnOut_, 1, T, H,
        G, window, oneToken ? pos_ : nullptr, oneToken ? 1 : 0, D, 1, scale,
        nullptr, attnScratch_, attnScratchBytes_));
  }
  HIPEP_PROFILE("attn.out");
  HIPEP_HIP(kernels::sigmoidGateMul(stream_, attnOut_, qfull_ + D, H * D * 2,
                                    D * 2, y_, T, H, D));
  ops_->matmul(y_, L.wo, blk_, T);
}

void Qwen4Engine::indexer(const Qwen4Layer &L, int64_t slot, int64_t T,
                          bool select) {
  const int64_t Di = hp_.indexerDim, Hi = hp_.indexerHeads;
  const int64_t kpool = hp_.indexerKpool;
  {
    HIPEP_PROFILE("qsa.keys");
    // Raw keys into the cache at the tokens' rows, then the pools they
    // complete.
    ops_->matmul(cur_, L.idxK, idxNew_, T);
    HIPEP_HIP(kernels::headNormRope(stream_, idxNew_, Di, Di, nullptr,
                                    idxRaw_[slot], false, true, Di, T, 1, Di,
                                    0, pos_, hp_.ropeBase, hp_.rmsEps));
    HIPEP_HIP(qsa::updatePools(stream_, idxRaw_[slot], idxPooled_[slot],
                               static_cast<const float *>(L.idxKNorm.data),
                               pos_, T, kpool, Di, hp_.nRot, hp_.ropeBase,
                               hp_.rmsEps));
  }
  if (!select)
    return;
  {
    HIPEP_PROFILE("qsa.query");
    ops_->matmul(cur_, L.idxQ, idxQ_, T);
    HIPEP_HIP(kernels::headNormRope(stream_, idxQ_, Hi * Di, Di,
                                    static_cast<const float *>(L.idxQNorm.data),
                                    idxQRot_, false, false, Hi * Di, T, Hi, Di,
                                    hp_.nRot, pos_, hp_.ropeBase, hp_.rmsEps));
  }
  // The pools any token of the micro-batch can see; a one-token step (a
  // graph, whose position is in device memory) bounds them by the context.
  const int64_t visible =
      T == 1 ? qsaPools_ : std::min(qsaPools_, (position_ + T) / kpool);
  {
    HIPEP_PROFILE("qsa.score");
    HIPEP_HIP(qsa::scorePools(stream_, idxQRot_, idxPooled_[slot], qsaScores_,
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
  {
    HIPEP_PROFILE("moe.router");
    ops_->matmul(cur_, L.gateInp, routerLogits_, T);
    HIPEP_HIP(kernels::moeRoute(stream_, routerLogits_, ids_, routeWeights_, T,
                                hp_.nExpert, kUsed, hp_.expertWeightsScale));
    if (grouped) {
      HIPEP_HIP(moe::toHalf(stream_, cur_, cur16_, T * E));
      HIPEP_HIP(moe::group(stream_, ids_, moeRows_, moeCounts_, moeRecords_, T,
                           kUsed, hp_.nExpert, options_.maxBatch));
    } else {
      ops_->quantize(cur_, curQ8_, T, E);
    }
  }
  const int gateFormat = formatOf(L.gateExps), upFormat = formatOf(L.upExps);
  const int downFormat = formatOf(L.downExps);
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
    // Gate and up of one format share the expert-sorted activations.
    if (moeWorkspace_ && gateFormat == upFormat &&
        hip_kquant_mmq_moe_is_supported(T, kUsed, hp_.nExpert, F, E,
                                        gateFormat)) {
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
      HIPEP_KERNEL(hip_kquant_mul_mat_id_swiglu_q8_1(
          stream_, curQ8_, L.gateExps.data, L.upExps.data, ids_, expertHidden_,
          T, 1, kUsed, hp_.nExpert, F, E, gateFormat, upFormat, nullptr,
          nullptr, 1.0f, 0.0f, 0.0f, ops_->errorFlag()));
    }
  }
  if (!grouped) {
    HIPEP_PROFILE("moe.down");
    ops_->quantize(expertHidden_, hiddenQ8_, T * kUsed, F);
    if (moeWorkspace_ && hip_kquant_mmq_moe_is_supported(
                             T, kUsed, hp_.nExpert, E, F, downFormat)) {
      HIPEP_KERNEL(hip_kquant_mmq_moe_prepare(
          stream_, hiddenQ8_, ids_, T, kUsed, kUsed, hp_.nExpert, F,
          downFormat, moeWorkspace_, ops_->errorFlag()));
      HIPEP_KERNEL(hip_kquant_mmq_moe_matmul(
          stream_, moeWorkspace_, hiddenQ8_, L.downExps.data, moeProjected_, T,
          kUsed, hp_.nExpert, E, F, downFormat));
      HIPEP_KERNEL(hip_kquant_moe_weighted_sum_f32(
          stream_, moeProjected_, ids_, routeWeights_, nullptr, moeOut_, T,
          kUsed, E, hp_.nExpert, ops_->errorFlag()));
    } else {
      HIPEP_KERNEL(hip_kquant_mul_mat_id_weighted_sum_q8_1(
          stream_, hiddenQ8_, L.downExps.data, ids_, routeWeights_, nullptr,
          moeOut_, T, kUsed, hp_.nExpert, E, F, downFormat,
          ops_->errorFlag()));
    }
  }

  HIPEP_PROFILE("moe.shared");
  if (T <= 8) {
    HIPEP_KERNEL(hip_kquant_swiglu_q8_1(
        stream_, curQ8_, L.gateShexp.data, L.upShexp.data, shUp_, T, Fs, E, 1,
        formatOf(L.gateShexp), formatOf(L.upShexp), HIP_KQUANT_GLU_SILU,
        shGate_, static_cast<size_t>(T * Fs) * sizeof(float)));
  } else {
    ops_->matmul(cur_, L.gateShexp, shGate_, T);
    ops_->matmul(cur_, L.upShexp, shUp_, T);
    HIPEP_KERNEL(hip_kquant_glu_f32(stream_, shGate_, shUp_, shUp_, T * Fs,
                                    HIP_KQUANT_GLU_SILU));
  }
  ops_->matmul(shUp_, L.downShexp, shDown_, T);
  const float *sharedGate = static_cast<const float *>(L.gateInpShexp.data);
  if (grouped) {
    HIPEP_HIP(moe::combine(stream_, cur_, sharedGate, moeProjected16_,
                           routeWeights_, shDown_, blk_, T, kUsed, E));
  } else {
    HIPEP_HIP(kernels::sharedExpertCombine(stream_, cur_, sharedGate, moeOut_,
                                           shDown_, blk_, T, E));
  }
}

void Qwen4Engine::forward(const int32_t *tokens, int64_t T, int64_t logitsFrom,
                          float *logitsHost) {
  history_.insert(history_.end(), tokens, tokens + T);

  // Stage what the step reads from the host; the copies are in stream order
  // ahead of the work, captured or not.
  *stagePos_ = position_;
  std::copy(tokens, tokens + T, stageTokens_);
  HIPEP_HIP(hipMemcpyAsync(pos_, stagePos_, sizeof(int64_t),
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

  const bool wantLogits = logitsHost && logitsFrom < T;
  // A one-token step selects once its token sees more pools than the budget.
  stepSelects_ = qsa_ && (position_ + 1) / hp_.indexerKpool > qsaBudget_;
  if (T == 1 && wantLogits && useGraph_) {
    // The first step of a variant runs eagerly, so lazily initialized kernels
    // set up before its capture; later steps replay its graph.
    const int v = stepSelects_ ? 1 : 0;
    if (!graphExec_[v] && oneTokenSteps_[v] > 0) {
      HIPEP_HIP(hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed));
      run(1, 0, /*oneToken=*/true);
      HIPEP_HIP(hipStreamEndCapture(stream_, &graph_[v]));
      HIPEP_HIP(hipGraphInstantiate(&graphExec_[v], graph_[v], nullptr, nullptr, 0));
    }
    if (graphExec_[v])
      HIPEP_HIP(hipGraphLaunch(graphExec_[v], stream_));
    else
      run(1, 0, /*oneToken=*/true);
    ++oneTokenSteps_[v];
  } else {
    run(T, wantLogits ? logitsFrom : T, /*oneToken=*/T == 1);
  }
  if (wantLogits)
    HIPEP_HIP(hipMemcpyAsync(logitsHost, logits_,
                             (T - logitsFrom) * hp_.nVocab * sizeof(float),
                             hipMemcpyDeviceToHost, stream_));
  HIPEP_HIP(hipStreamSynchronize(stream_));
  position_ += T;
}

void Qwen4Engine::run(int64_t T, int64_t logitsFrom, bool oneToken) {
  const int64_t E = hp_.nEmbd, hc = hp_.hc, hcE = hc * E;
  {
    HIPEP_PROFILE("embed");
    HIPEP_KERNEL(hip_kquant_get_rows(stream_, model_.tokEmbd.data, tokens_,
                                     cur_, T, model_.tokEmbd.ne[1], E,
                                     formatOf(model_.tokEmbd),
                                     ops_->errorFlag()));
    HIPEP_HIP(kernels::repeatStreams(stream_, cur_, res_, T, hc, E));
  }

  if (hp_.pleLayer >= 0) {
    HIPEP_PROFILE("ple.embed");
    HIPEP_KERNEL(hip_kquant_get_rows(stream_, model_.pleTable.data, pleIdx_,
                                     pleEmb_, T * hp_.pleHeads, hp_.pleRows,
                                     hp_.pleHeadDim, formatOf(model_.pleTable),
                                     ops_->errorFlag()));
  }

  // Each post-mix also norms the streams for the mixer that follows it,
  // unless PLE (which reads the streams itself) or the head comes next.
  const std::vector<Qwen4Layer> &layers = model_.layers();
  bool normed = false;
  for (size_t il = 0; il < layers.size(); ++il) {
    const Qwen4Layer &L = layers[il];
    if (L.ple)
      ple(L, T);
    hcMix(res_, L.hcAttnNorm, L.hcAttnDownInject, L.hcAttnUp, cur_, injw_, T,
          normed && !L.ple);
    if (L.recurrent)
      gatedDeltaRule(L, slot_[il], T);
    else
      attention(L, slot_[il], T, oneToken);
    {
      HIPEP_PROFILE("hc.postmix");
      HIPEP_HIP(kernels::hcPostMixNorm(
          stream_, res_, blk_, injw_, static_cast<const float *>(L.hcFfnNorm.data),
          xn_, T, hc, E, hp_.rmsEps));
    }
    hcMix(res_, L.hcFfnNorm, L.hcFfnDownInject, L.hcFfnUp, cur_, injw_, T,
          /*normed=*/true);
    moe(L, T);
    const Qwen4Layer *next = il + 1 < layers.size() ? &layers[il + 1] : nullptr;
    normed = next && !next->ple;
    HIPEP_PROFILE("hc.postmix");
    if (normed)
      HIPEP_HIP(kernels::hcPostMixNorm(
          stream_, res_, blk_, injw_,
          static_cast<const float *>(next->hcAttnNorm.data), xn_, T, hc, E,
          hp_.rmsEps));
    else
      HIPEP_HIP(kernels::hcPostMix(stream_, res_, blk_, injw_, T, hc, E));
  }

  if (logitsFrom < T) {
    // The final mixer is the output norm; only the rows asked for go on.
    const int64_t rowsOut = T - logitsFrom;
    hcMix(res_ + logitsFrom * hcE, model_.headNorm, model_.headDown,
          model_.headUp, cur_, nullptr, rowsOut);
    HIPEP_PROFILE("head.output");
    ops_->matmul(cur_, model_.output, logits_, rowsOut);
  }
}

} // namespace hipep::gguf
