/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// One sequence of a Qwen4 model: its caches (attention keys and values, the
// gated delta rule's convolution windows and states, PLE's convolution window
// and the tokens its n-gram hashes read) and the forward pass over a batch of
// new tokens, in micro-batches of at most maxBatch tokens.
//
// With EngineOptions::draft the model's multi-token prediction (MTP) block
// follows the sequence too, and generate() decodes a round at a time: the
// block drafts the tokens after the next one, one pass runs them all, and the
// sequence keeps the ones the model itself would have produced
// (Qwen4Draft.cpp). With EngineOptions::drafter the drafts are a DFlash2
// drafter's instead, a block of them a pass of its own (Qwen4Dflash2.cpp).

#ifndef HIPEP_GGUF_QWEN4ENGINE_H
#define HIPEP_GGUF_QWEN4ENGINE_H

#include "Dflash2Model.h"
#include "Ops.h"
#include "Qwen4Model.h"

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace hipep::gguf {

struct EngineOptions {
  int64_t context = 4096; // tokens the caches hold
  int64_t maxBatch = 512; // tokens a micro-batch runs at once
  // Tokens a round of generate() drafts at most (up to kMaxDraft, and fewer
  // than maxBatch); 0: no drafter is run and generate() is not there.
  int64_t draft = 0;
  // What drafts them: this DFlash2 drafter (whose blocks also bound `draft`),
  // or, when null, the model's MTP block.
  const Dflash2Model *drafter = nullptr;
  // A round's drafts end where the drafter's confidence falls below this. The
  // MTP block's is its probabilities of the drafts so far, one times the
  // next: the chance that the model keeps a draft and every one before it. A
  // DFlash2 drafter's is its selector's probability of the draft alone. A
  // pass over a token the model rejects is work thrown away. Negative: 0.4
  // for the MTP block, 0.6 for a DFlash2 drafter.
  float draftMinProb = -1.0f;
  // The MTP block's drafts are picked among the tokens a sketch of the output
  // head ranks best (draft::screen; a Q8_0 head). false: by the head itself,
  // a read of it a draft.
  bool draftScreen = true;
};

// What generate()'s rounds came to.
struct DraftStats {
  int64_t rounds = 0;   // passes
  int64_t drafted = 0;  // tokens drafted into them
  int64_t accepted = 0; // drafted tokens the model agreed with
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

  // A round of greedy generation with drafts (EngineOptions::draft). `token`
  // follows the sequence: the caller's pick from the last logits, or the last
  // token the round before returned. It is run together with the tokens the
  // drafter drafts after it, and `out` is how the model itself goes on: the
  // drafts it agrees with, then its own next token, which the sequence does
  // not hold yet (one to draft + 1 tokens).
  void generate(int32_t token, std::vector<int32_t> &out);
  const DraftStats &draftStats() const { return draftStats_; }
  // The most tokens a round drafts: a pass over them and the token before
  // them is one whose every token is computed as its one-token step would
  // compute it, so a round's picks are the picks of greedy decoding.
  static constexpr int64_t kMaxDraft = 7;
  // Attention's key tiles: a cache window of whole tiles takes the grouped
  // kernel, the rest of the last tile masked.
  static constexpr int64_t kKeyTile = 256;

  int64_t position() const { return position_; }
  int64_t context() const { return capacity_; }
  hipStream_t stream() const { return stream_; }

  // With HIPEP_GGUF_PROFILE=1 each stage of a forward pass is timed on the
  // device by a pair of events (no graph then); this prints and clears the
  // totals.
  void printProfile();

private:
  // Times a stage; a null name times nothing (a stage inside a timed loop).
  struct ProfileScope {
    ProfileScope(Qwen4Engine &engine, const char *name);
    ~ProfileScope();
    Qwen4Engine &engine;
    const char *name;
    hipEvent_t start = nullptr;
    std::chrono::steady_clock::time_point began;
  };
  struct ProfileEntry {
    int64_t calls = 0;
    double seconds = 0.0;
  };
  struct ProfileMark {
    const char *name;
    hipEvent_t start, end;
    double hostMs;      // profileSync_: timed on the host, no events
    const char *prefix; // profilePrefix_ when the stage ended
  };
  hipEvent_t profileEvent();
  // Set while the MTP block runs, so the profile lists its stages apart from
  // the trunk's of the same names.
  const char *profilePrefix_ = nullptr;

  void forward(const int32_t *tokens, int64_t T, int64_t logitsFrom,
               float *logitsHost);
  // Appends T tokens to the history and stages what a pass over them reads
  // from the host.
  void stage(const int32_t *tokens, int64_t T);
  // The device work of a micro-batch whose inputs are staged: layers, then
  // the logits of rows logitsFrom.. when logitsFrom < T. With `oneToken` it is
  // the one-token step a graph captures: nothing in it depends on the
  // position but device memory. The logits are copied to logitsHost when it
  // is not null, and are left in logits_ (a step of up to logitRows_ rows)
  // otherwise; `top` (device memory), when not null, gets each row's largest.
  void run(int64_t T, int64_t logitsFrom, bool oneToken, float *logitsHost,
           int32_t *top = nullptr);
  // Whether a mixer of T tokens takes Dense.h's products, its normed streams
  // binary16 (xn16_).
  bool halfMixer(const Tensor &downInject, const Tensor &up, int64_t T) const;
  // Rows t0..t0 + n of a halfMixer, whose normed streams are rows xnRow.. of
  // xn16_: cur16_ rows t0.., and out and injw rows t0.. when not null.
  void halfMixRows(const Tensor &downInject, const Tensor &up, int64_t xnRow,
                   int64_t t0, int64_t n, float *out, float *injw);
  // A hyper-connection mixer; `normed`: the streams' grouped norm is already
  // held (a fused post-mix wrote it).
  void hcMix(const float *res, const Tensor &norm, const Tensor &downInject,
             const Tensor &up, float *out, float *injw, int64_t T,
             bool normed = false);
  // The post-mix of the block just computed (streams += blk_ * injw_) and the
  // mixer after it (into injw_ and cur_ or cur16_), which reads the new
  // streams' norm. A halfMixer leaves the streams in resUnit_ and resScale_.
  void mixAfterBlock(const Tensor &norm, const Tensor &downInject,
                     const Tensor &up, int64_t T);
  // res_ holding the streams: written from resUnit_ and resScale_ where the
  // last mixer left them there.
  void streamsToFloat(int64_t T);
  // cur_ holding the last mix: written from cur16_ where the last mixer wrote
  // only that.
  const float *curFloat(int64_t T);
  // out [T, N] = act * w^T. `act16`, when not null, is act as binary16:
  // Dense.h's product takes it where it reads the weight. Otherwise
  // Ops::matmul, `q8` as there.
  void product(const float *act, const void *act16, const void *q8,
               const Tensor &w, float *out, int64_t T);
  // The block's output, act * w^T, into blk_, or, where Dense.h's product
  // takes act16, into blk16_.
  void blockProduct(const float *act, const void *act16, const Tensor &w,
                    int64_t T);
  // blk_ holding the block's output: written from blk16_ where the block
  // wrote only that.
  void blockToFloat(int64_t T);
  // cur16_ where it holds cur_, or null.
  const void *curHalf() const { return curHalf_ ? cur16_ : nullptr; }
  // Whether the rows a product of T tokens by `w` reads are written as
  // binary16 for Dense.h's product.
  bool halfRows(const Tensor &w, int64_t T) const;
  void ple(const Qwen4Layer &L, int64_t T);
  const void *quantizeCur(int64_t T);
  void gatedDeltaRule(const Qwen4Layer &L, int64_t slot, int64_t T);
  // `keysOnly`: the tokens' rows enter the layer's caches and nothing is
  // attended.
  void attention(const Qwen4Layer &L, int64_t slot, int64_t T, bool oneToken,
                 bool keysOnly = false);
  void moe(const Qwen4Layer &L, int64_t T);
  void pleRows(const int32_t *tokens, int64_t T, std::vector<int32_t> &rows);
  // The custom kernels' format of a packed weight.
  static int formatOf(const Tensor &t);

  // Drafted generation (Qwen4Draft.cpp).
  void setUpDrafts();
  // A pass over T tokens that commits nothing: the sequence's position, its
  // convolution windows and its delta rule states stay, and what commit()
  // needs to advance them is kept. Each row's largest logit goes to
  // stageTop_.
  void speculate(const int32_t *tokens, int64_t T);
  // The sequence advanced by the first `rows` tokens of the last speculate().
  void commit(int64_t rows);
  // The MTP block's rows for R tokens (device memory) at positions pos..:
  // row 0 reads the streams at `first`, row r > 0 row r - 1 of `rest`. The
  // rows enter the block's caches, which is all a later row reads of them;
  // with `predict` the last row runs the whole block, whose streams for it
  // are left in res_. `posDev` holds pos, and for a last row that is not the
  // first, its position after that. `carryFrom`, when not null, is the row of
  // streams carry_ holds from here on, copied before res_ is overwritten.
  void mtpRows(const int32_t *tokens, const float *first, const float *rest,
               const float *carryFrom, int64_t R, int64_t pos, int64_t *posDev,
               bool predict);
  // The MTP block's pick for the token after the row whose streams res_
  // holds, into draft `step` (device and host).
  void mtpPick(int64_t step);
  // MTP rows for R tokens at positions pos.. (mtpRows), then drafts_: the
  // tokens the block predicts after the last of them.
  void draftAfter(const int32_t *tokens, int64_t R, const float *first,
                  const float *rest, const float *carryFrom, int64_t pos);

  // A DFlash2 drafter's drafts (Qwen4Dflash2.cpp).
  void setUpDflash();
  // Feature `tap` of the pass's T rows: the mix the layer being run reads.
  void dflashTap(int64_t tap, int64_t T);
  // The first n rows of the last pass, whose features dfTaps_ holds, enter
  // the drafter's caches at the positions the pass ran them at (pos_).
  void dflashInject(int64_t n);
  // drafts_: the drafter's block after `token` at the sequence's position.
  void dflashDraft(int32_t token);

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
  // HIPEP_GGUF_PROFILE=2: the stream is synchronized at each stage's ends and
  // the stage timed on the host. Stream events are stamped as batches of
  // commands complete, which can move time between neighbouring stages.
  bool profileSync_ = false;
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
  int64_t *pos_ = nullptr; // device: the pass's first rows' positions

  // Device memory, and pinned host memory, the dtor frees.
  std::vector<void *> allocations_, pinned_;
  void *allocBytes(size_t bytes, bool pinned);
  template <typename T> T *alloc(size_t count) {
    return static_cast<T *>(allocBytes((count ? count : 1) * sizeof(T), false));
  }
  template <typename T> T *allocPinned(size_t count) {
    return static_cast<T *>(allocBytes((count ? count : 1) * sizeof(T), true));
  }

  // Per-layer state, by slot among the layers of a kind. The convolution
  // windows are one allocation, layer after layer (convSlab_).
  float *convSlab_ = nullptr;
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
  float *qfull_ = nullptr, *kraw_ = nullptr, *vraw_ = nullptr, *qrot_ = nullptr,
        *attnOut_ = nullptr;
  void *mask_ = nullptr;
  void *attnScratch_ = nullptr;
  size_t attnScratchBytes_ = 0;

  // QSA (Qsa.h): kept whenever the context can pass the indexer's budget.
  bool qsa_ = false;
  int64_t qsaBudget_ = 0; // pools a token attends to
  int64_t qsaPools_ = 0;  // pools the context holds
  int64_t qsaWords_ = 0;  // 32-bit words of a token's selection
  // Per attention layer: the raw indexer keys and the pooled ones (binary16).
  std::vector<float *> idxRaw_;
  std::vector<void *> idxPooled_;
  // The values again, pool-major (qsa::poolValues), where the sparse kernel
  // reads them so.
  std::vector<void *> vPool_;
  int64_t valuePoolHalves() const { // whole pools over the context
    const int64_t kpool = hp_.indexerKpool;
    return (capacity_ + kpool - 1) / kpool * kpool * hp_.nHeadKv * hp_.headDim;
  }
  float *idxNew_ = nullptr, *idxQ_ = nullptr, *qsaScores_ = nullptr;
  void *idxQRot_ = nullptr; // the indexer's queries, binary16
  uint32_t *qsaSel_ = nullptr;
  void indexer(const Qwen4Layer &L, int64_t slot, int64_t T, bool select);
  float *routerLogits_ = nullptr, *routeWeights_ = nullptr,
        *expertHidden_ = nullptr, *moeOut_ = nullptr, *shGate_ = nullptr,
        *shUp_ = nullptr, *shDown_ = nullptr;
  void *curQ8_ = nullptr, *hiddenQ8_ = nullptr;
  // Many tokens: the experts' MMQ products, routed rows sorted by expert.
  float *expertGate_ = nullptr, *moeProjected_ = nullptr;
  void *moeWorkspace_ = nullptr;
  // Many tokens, where Moe.h has products for the layer's expert tensors:
  // binary16 activations, hidden and projected rows, and each expert's routes
  // cut into records.
  void *cur16_ = nullptr, *expertHidden16_ = nullptr,
       *moeProjected16_ = nullptr;
  // A halfMixer's normed streams, low-rank rows and the low-rank product's
  // scratch, and whether cur16_ holds cur_ (the last mixer left its mix in
  // both).
  void *xn16_ = nullptr, *lo16_ = nullptr;
  float *hcPart_ = nullptr;
  bool curHalf_ = false;
  // Whether cur_ holds the last mix (a mixer fused with a post-mix writes
  // only cur16_), and the streams as such a mixer keeps them (Dense.h), with
  // whether they, not res_, hold the streams.
  bool curFloat_ = true;
  void *resUnit_ = nullptr;
  float *resScale_ = nullptr;
  bool resHalf_ = false;
  // Binary16 rows Dense.h's products read: the attention's or the delta
  // rule's gated output, the shared expert's hidden rows, PLE's embeddings.
  void *y16_ = nullptr, *sh16_ = nullptr, *pleEmb16_ = nullptr;
  // The delta rule's fused projection of many tokens, binary16.
  void *qkvz16_ = nullptr;
  // A block's output and the shared expert's of many tokens, binary16, and
  // whether blk16_, not blk_, holds the block's output.
  void *blk16_ = nullptr, *shDown16_ = nullptr;
  bool blkHalf_ = false;
  int32_t *moeRows_ = nullptr, *moeCounts_ = nullptr, *moeRecords_ = nullptr;
  float *pleEmb_ = nullptr, *pleKey_ = nullptr, *pleValue_ = nullptr,
        *pleQuery_ = nullptr, *pleGated_ = nullptr, *pleConv_ = nullptr;
  float *logits_ = nullptr; // [logitRows_, nVocab]
  int64_t logitRows_ = 1;

  // Drafted generation.
  int64_t draft_ = 0;       // drafts a round; 0: none of the below
  int64_t specRows_ = 0;    // rows a speculative pass holds: draft_ + 1
  bool spec_ = false;       // the pass being run is speculative
  int64_t specPending_ = 0; // rows of the last speculative pass, until commit
  int64_t mtpSlot_ = -1;    // the MTP block's slot among attention's caches
  // Per delta rule layer, specRows_ rows each: the convolution's inputs and
  // the rule's (the convolved rows and the gates).
  float *specConvIn_ = nullptr, *specConv_ = nullptr, *specDecay_ = nullptr,
        *specBeta_ = nullptr;
  // The state a speculative pass's rule leaves, per delta rule layer: the
  // sequence's once every row of the pass is kept (commit() swaps the two).
  std::vector<float *> ssmAlt_;
  float *specPleIn_ = nullptr; // PLE's convolution inputs, specRows_ rows
  // The trunk's streams after the sequence's last token, [hc, E]: what the
  // MTP block's row for the next token reads.
  float *carry_ = nullptr;
  int32_t *specTop_ = nullptr, *stageTop_ = nullptr; // device, host
  int32_t *draftTok_ = nullptr, *stageDraftTok_ = nullptr;
  float *draftProb_ = nullptr, *stageDraftProb_ = nullptr;
  // The positions of a round's MTP passes: the rows' first, their last
  // row's, then a draft's each.
  int64_t *mtpPos_ = nullptr, *stageMtpPos_ = nullptr;
  // The output head's sketch (null: drafts are picked by the head itself),
  // a draft's row as bits against it, and the tokens it ranks best.
  uint32_t *headBits_ = nullptr, *signPlanes_ = nullptr;
  float *headScale_ = nullptr;
  int32_t *candidates_ = nullptr;
  // The drafts after draftToken_ at position draftPos_ (-1: none pending).
  std::vector<int32_t> drafts_;
  int32_t draftToken_ = -1;
  int64_t draftPos_ = -1;
  DraftStats draftStats_;

  // A DFlash2 drafter (null: the drafts are the MTP block's).
  const Dflash2Model *drafter_ = nullptr;
  // Per trunk layer: which feature the mix it reads is, or -1.
  std::vector<int64_t> tapOf_;
  // Per drafter layer, the keys and values of the sequence's tokens at their
  // positions' rows, and of the block being drafted at the rows after them
  // (binary16, dfRows_ rows of [KV heads, head]).
  std::vector<void *> dfK_, dfV_;
  int64_t dfRows_ = 0;
  // A pass's rows: their features, the features' projection, and a layer's
  // keys and values of them.
  float *dfTaps_ = nullptr, *dfCtx_ = nullptr, *dfKraw_ = nullptr,
        *dfVraw_ = nullptr;
  // A block: its tokens and first position (device, and staged), its rows
  // through a layer, and what attention needs.
  int32_t *dfBlock_ = nullptr, *stageDfBlock_ = nullptr;
  int64_t *dfPos_ = nullptr, *stageDfPos_ = nullptr;
  float *dfX_ = nullptr, *dfH_ = nullptr, *dfDyn_ = nullptr, *dfConv_ = nullptr,
        *dfQ_ = nullptr, *dfQrot_ = nullptr, *dfAttn_ = nullptr,
        *dfOut_ = nullptr, *dfFfn_ = nullptr, *dfFfnGate_ = nullptr;
  void *dfQ8_ = nullptr, *dfMask_ = nullptr, *dfScratch_ = nullptr;
  size_t dfScratchBytes_ = 0;
  // The selector: each row's candidates, their logits and the row's
  // projection, then the walk's picks and confidences (device, and staged).
  int32_t *dfCand_ = nullptr, *dfPick_ = nullptr, *stageDfPick_ = nullptr;
  float *dfUnary_ = nullptr, *dfSel_ = nullptr, *dfConf_ = nullptr,
        *stageDfConf_ = nullptr, *dfRunMax_ = nullptr;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_QWEN4ENGINE_H
