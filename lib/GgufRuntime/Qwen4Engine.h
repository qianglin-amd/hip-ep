/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// One sequence of a Qwen4 model: its caches (attention keys and values, the
// gated delta rule's convolution windows and states, PLE's convolution window
// and the tokens its n-gram hashes read) and the forward pass over a batch of
// new tokens, in micro-batches of at most maxBatch tokens.

#ifndef HIPEP_GGUF_QWEN4ENGINE_H
#define HIPEP_GGUF_QWEN4ENGINE_H

#include "Ops.h"
#include "Qwen4Model.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace hipep::gguf {

struct EngineOptions {
  int64_t context = 4096;  // tokens the caches hold
  int64_t maxBatch = 512;  // tokens a micro-batch runs at once
};

class Qwen4Engine {
public:
  Qwen4Engine(const Qwen4Model &model, const EngineOptions &options);
  ~Qwen4Engine();
  Qwen4Engine(const Qwen4Engine &) = delete;
  Qwen4Engine &operator=(const Qwen4Engine &) = delete;

  // Forgets the sequence.
  void reset();

  // Appends n tokens to the sequence and runs them. The logits of tokens
  // logitsFrom..n-1 (none when logitsFrom >= n) go to `logits` on the host,
  // nVocab floats a token.
  void decode(const int32_t *tokens, int64_t n, int64_t logitsFrom,
              std::vector<float> &logits);

  int64_t position() const { return position_; }
  int64_t context() const { return capacity_; }
  hipStream_t stream() const { return stream_; }

  // With HIPEP_GGUF_PROFILE=1 each stage of a forward pass is timed on the
  // device by a pair of events (no graph then); this prints and clears the
  // totals.
  void printProfile();

private:
  struct ProfileScope {
    ProfileScope(Qwen4Engine &engine, const char *name);
    ~ProfileScope();
    Qwen4Engine &engine;
    const char *name;
    hipEvent_t start = nullptr;
  };
  struct ProfileEntry {
    int64_t calls = 0;
    double seconds = 0.0;
  };
  struct ProfileMark {
    const char *name;
    hipEvent_t start, end;
  };
  hipEvent_t profileEvent();

  void forward(const int32_t *tokens, int64_t T, int64_t logitsFrom,
               float *logitsHost);
  // The device work of a micro-batch whose inputs are staged: layers, then
  // the logits of rows logitsFrom.. when logitsFrom < T. With `oneToken` it is
  // the one-token step a graph captures: nothing in it depends on the
  // position but device memory.
  void run(int64_t T, int64_t logitsFrom, bool oneToken);
  // A hyper-connection mixer; `normed`: xn_ already holds res's grouped norm
  // (a fused post-mix wrote it).
  void hcMix(const float *res, const Tensor &norm, const Tensor &downInject,
             const Tensor &up, float *out, float *injw, int64_t T,
             bool normed = false);
  void ple(const Qwen4Layer &L, int64_t T);
  const void *quantizeCur(int64_t T);
  void gatedDeltaRule(const Qwen4Layer &L, int64_t slot, int64_t T);
  void attention(const Qwen4Layer &L, int64_t slot, int64_t T, bool oneToken);
  void moe(const Qwen4Layer &L, int64_t T);
  void pleRows(const int32_t *tokens, int64_t T, std::vector<int32_t> &rows);

  const Qwen4Model &model_;
  const Qwen4HParams &hp_;
  EngineOptions options_;
  hipStream_t stream_ = nullptr;
  std::unique_ptr<Ops> ops_;
  int64_t capacity_ = 0;
  int64_t position_ = 0;
  std::vector<int32_t> history_;
  bool qsaWarned_ = false;
  bool profile_ = false;
  std::vector<ProfileMark> profileMarks_;
  std::vector<hipEvent_t> profileEvents_; // all created
  size_t profileEventsUsed_ = 0;

  // The one-token step as a HIP graph (HIPEP_GGUF_GRAPH=0: launched each
  // time), captured at the second step so the first initializes the kernels.
  // Two graphs: [0] attends densely, [1] selects (QSA); a step takes [1]
  // once its position sees more pools than the budget, where the dense one
  // would differ.
  bool useGraph_ = true;
  int64_t oneTokenSteps_[2] = {0, 0};
  hipGraph_t graph_[2] = {nullptr, nullptr};
  hipGraphExec_t graphExec_[2] = {nullptr, nullptr};
  bool stepSelects_ = false; // the one-token step being run or captured

  // What a step reads from the host, staged in pinned memory: the position,
  // the tokens and PLE's rows.
  int64_t *stagePos_ = nullptr;
  int32_t *stageTokens_ = nullptr;
  int32_t *stagePle_ = nullptr;
  int64_t *pos_ = nullptr; // device

  std::vector<void *> allocations_;
  template <typename T> T *alloc(size_t count);

  // Per-layer state, by slot among the layers of a kind.
  std::vector<float *> convState_, ssmState_;
  std::vector<void *> kCache_, vCache_;
  std::vector<int64_t> slot_;
  float *pleState_ = nullptr;

  // Activations of a micro-batch.
  int32_t *tokens_ = nullptr, *pleIdx_ = nullptr, *ids_ = nullptr;
  float *res_ = nullptr, *xn_ = nullptr, *gate_ = nullptr, *loInj_ = nullptr,
        *lo_ = nullptr, *injw_ = nullptr, *cur_ = nullptr, *blk_ = nullptr;
  float *qkvz_ = nullptr, *ba_ = nullptr, *conv_ = nullptr, *q_ = nullptr,
        *k_ = nullptr, *v_ = nullptr, *g_ = nullptr, *beta_ = nullptr,
        *gdnOut_ = nullptr, *y_ = nullptr;
  // The chunked rule (many tokens) reads F16 rows and writes F16 output.
  void *conv16_ = nullptr, *gdnOut16_ = nullptr;
  float *decay_ = nullptr, *betaRaw_ = nullptr;
  float *qfull_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr,
        *qrot_ = nullptr, *attnOut_ = nullptr;
  void *mask_ = nullptr;
  void *attnScratch_ = nullptr;
  size_t attnScratchBytes_ = 0;

  // QSA (Qsa.h): kept whenever the context can pass the indexer's budget.
  bool qsa_ = false;
  int64_t qsaBudget_ = 0;     // pools a token attends to
  int64_t qsaPools_ = 0;      // pools the context holds
  int64_t qsaWords_ = 0;      // 32-bit words of a token's selection
  int64_t qsaTile_ = 256;     // tokens a compact cache serves
  std::vector<float *> idxRaw_, idxPooled_; // per attention layer
  float *idxNew_ = nullptr, *idxQ_ = nullptr, *idxQRot_ = nullptr,
        *qsaScores_ = nullptr;
  uint32_t *qsaSel_ = nullptr;
  int32_t *qsaUnion_ = nullptr, *qsaCells_ = nullptr;
  int64_t *qsaLastRow_ = nullptr;
  void *qsaK_ = nullptr, *qsaV_ = nullptr, *qsaMask_ = nullptr;
  void indexer(const Qwen4Layer &L, int64_t slot, int64_t T, bool select);
  float *routerLogits_ = nullptr, *routeWeights_ = nullptr, *expertHidden_ = nullptr,
        *moeOut_ = nullptr, *shGate_ = nullptr, *shUp_ = nullptr,
        *shDown_ = nullptr;
  void *curQ8_ = nullptr, *hiddenQ8_ = nullptr;
  // Many tokens: the experts' MMQ products, routed rows sorted by expert.
  float *expertGate_ = nullptr, *moeProjected_ = nullptr;
  void *moeWorkspace_ = nullptr;
  // Many tokens, where Moe.h has products for the layer's expert tensors:
  // binary16 activations, hidden and projected rows, and each expert's routes
  // cut into records.
  void *cur16_ = nullptr, *expertHidden16_ = nullptr,
       *moeProjected16_ = nullptr;
  int32_t *moeRows_ = nullptr, *moeCounts_ = nullptr, *moeRecords_ = nullptr;
  float *pleEmb_ = nullptr, *pleKey_ = nullptr, *pleValue_ = nullptr,
        *pleQuery_ = nullptr, *pleGated_ = nullptr, *pleConv_ = nullptr;
  float *logits_ = nullptr;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_QWEN4ENGINE_H
