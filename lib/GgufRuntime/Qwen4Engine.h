/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// One sequence of a Qwen4 model: its caches (attention keys and values, the
// gated delta rule's convolution windows and states, PLE's convolution window
// and the tokens its n-gram hashes read) and the forward pass over a batch of
// new tokens, in micro-batches of at most maxBatch tokens. Others can be put
// aside and taken up in turn, those that begin alike sharing the pages of
// their caches (save(), restore()).
//
// With EngineOptions::draft the model's multi-token prediction (MTP) block
// follows the sequence too, and generate() decodes a round at a time: the
// block drafts the tokens after the next one, one pass runs them all, and the
// sequence keeps the ones the model itself would have produced
// (Qwen4Draft.cpp). With EngineOptions::drafter the drafts are a DFlash2
// drafter's instead, a block of them a pass of its own (Qwen4Dflash2.cpp).

#ifndef HIPEP_GGUF_QWEN4ENGINE_H
#define HIPEP_GGUF_QWEN4ENGINE_H

#include "Dense.h"
#include "DevicePool.h"
#include "Dflash2Model.h"
#include "HeadPick.h"
#include "KvPages.h"
#include "Ops.h"
#include "Qwen4Model.h"
#include "StepGdn.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace hipep::gguf {

struct EngineOptions {
  int64_t context = 4096; // tokens the caches hold at most
  // Positions a page of the caches holds (KvPages.h): a power of two, and at
  // least what dense attention reads as one window. 0: 4096.
  int64_t pageTokens = 0;
  int64_t maxBatch = 512; // tokens a micro-batch runs at once
  // Tokens a round of generate() drafts at most (up to kMaxDraft, and fewer
  // than maxBatch); 0: no drafter is run and generate() is not there.
  int64_t draft = 0;
  // What drafts them: this DFlash2 drafter (whose blocks also bound `draft`),
  // or, when null, the model's MTP block.
  const Dflash2Model *drafter = nullptr;
  // With a drafter, where the model holds an MTP block: both keep their
  // caches. The block drafts, and the drafter where many drafts a round are
  // kept, for as long as it gives more tokens for its time (generate()).
  bool drafterAuto = false;
  // A round's drafts end where the drafter's confidence falls below this. The
  // MTP block's is its probabilities of the drafts so far, one times the
  // next: the chance that the model keeps a draft and every one before it. A
  // DFlash2 drafter's is its selector's probability of the draft alone. A
  // pass over a token the model rejects is work thrown away. Negative: 0.4
  // for the MTP block, 0.6 for a DFlash2 drafter.
  float draftMinProb = -1.0f;
  // The MTP block makes another draft only after one that is at least this
  // likely kept, plus draftMoreStep for each row the pass then has past
  // kCheapRows: a draft costs a row of the block whether it is run or not,
  // and a row of the pass costs more the more rows there are (its dense
  // products then take longer than their weights' bytes to arrive).
  // Negative: draftMinProb and no step where that is given, or else 0.5 and
  // 0.1.
  float draftMoreProb = -1.0f;
  float draftMoreStep = -1.0f;
  // The MTP block's drafts are picked among the tokens a sketch of the output
  // head ranks best (draft::screen; a Q8_0 head). false: by the head itself,
  // a read of it a draft.
  bool draftScreen = true;
  // greedy()'s picks are made with a sketch of the output head (HeadPick.h;
  // a Q8_0 head). false: by a pass over the head, as decode()'s logits are.
  bool headSketch = true;
};

// What greedy()'s picks took.
struct HeadStats {
  int64_t picks = 0;      // steps
  int64_t candidates = 0; // tokens the sketch left to score, over them all
  int64_t whole = 0;      // picks that took a pass over the head after all
  // A DFlash2 drafter's rows, whose best few logits the sketch finds: the
  // rows, the tokens scored for them, and the rows of blocks that took a
  // pass over the head.
  int64_t draftRows = 0;
  int64_t draftCandidates = 0;
  int64_t draftWhole = 0;
};

// What generate()'s rounds came to.
struct DraftStats {
  int64_t rounds = 0;   // passes
  int64_t drafted = 0;  // tokens drafted into them
  int64_t accepted = 0; // drafted tokens the model agreed with
  // Of the rounds, those a DFlash2 drafter drafted: all of them, or, with
  // EngineOptions::drafterAuto, those the MTP block did not.
  int64_t drafterRounds = 0;
  // With EngineOptions::drafterAuto: the times the drafter took over on
  // trial, and those of them it went on past the trial.
  int64_t trials = 0, switches = 0;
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

  // Appends `token` to the sequence, runs it, and returns the token of its
  // largest logit, the lowest of equals: the one a scan of decode()'s logits
  // for it finds. With EngineOptions::headSketch the step makes no pass over
  // the output head (HeadPick.h), unless more tokens than the sketch scores
  // could be the largest.
  int32_t greedy(int32_t token);
  const HeadStats &headStats() const { return headStats_; }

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
  // Rows of a pass that cost what their experts' bytes do, and little more.
  static constexpr int64_t kCheapRows = 4;
  // Attention's key tiles: a cache window of whole tiles takes the grouped
  // kernel, the rest of the last tile masked.
  static constexpr int64_t kKeyTile = 256;

  // Several sequences (Qwen4Sequence.cpp). save() puts the sequence aside as
  // it stands, and goes on with it; restore() makes a saved one the engine's,
  // in place of the one it has, any number of times. They take turns: one is
  // the engine's at a time. What each then computes is, bit for bit, what it
  // would have with no other beside it. Sequences that go on from one saved
  // hold the pages of its positions together, and copy the one page they
  // both write to; a page returns to the engine when the last sequence that
  // holds it is gone. The states of the last position, which are no pages,
  // are copied by both calls (about 75 MiB for Qwen4-35B).
  struct Saved;
  using SavedSequence = std::shared_ptr<const Saved>;
  SavedSequence save();
  void restore(const SavedSequence &saved);
  static int64_t savedPosition(const Saved &saved); // the tokens it holds

  // A saved sequence's bytes on the host. With `pages` they are all of the
  // sequence. Without, they are the states of its last position alone: read
  // back into a sequence that still holds the positions before it, they take
  // that sequence back to it. stateBytes() are the bytes exportState()
  // writes of the sequence as it stands.
  int64_t stateBytes(bool pages);
  void exportState(void *to, bool pages);
  void importState(const void *from, int64_t bytes);

  // A host that picks the tokens itself (Qwen4Serve.cpp).
  //
  // push() appends n tokens and runs them, and keeps what the output head
  // reads of tokens from..n-1 as rows `row`.. of the host's: rowPick() is a
  // row's largest logit's token, or -1 where that takes the logits, and
  // rowLogits() are the logits of rows 0..rows-1, made when first asked for,
  // until the next push(). With drafts (EngineOptions::draft), a push of at
  // most that many tokens and one is pending: keep() makes its first `rows`
  // tokens the sequence's and drops the others; whatever comes next keeps
  // them all. draft() then gives the drafts after `token`, the host's own
  // pick, which the sequence does not hold yet: at most `most`.
  void push(const int32_t *tokens, int64_t n, int64_t from, int64_t row);
  int64_t pending() const { return specPending_; }
  void keep(int64_t rows);
  int32_t rowPick(int64_t row) const { return hostPicks_[row]; }
  const float *rowLogits(int64_t rows);
  const std::vector<int32_t> &draft(int32_t token, int64_t most);
  int64_t draftsMost() const { return draft_; }

  int64_t position() const { return position_; }
  int64_t context() const { return capacity_; }
  // The caches' pages: positions of one, bytes of one, how many the sequence
  // has reached, and how many the context can come to; of those reached, how
  // many a saved sequence holds too; and of all sequences', how many there
  // are, how many of them no one holds, and how many were made as copies.
  struct PageUse {
    int64_t positions, mapped, most;
    uint64_t bytes;
    int64_t shared, allocated, spare, copied;
  };
  PageUse pageUse() const {
    return {pages_->positions(), pages_->mapped(), pagesMost_,
            pages_->bytes(),     pages_->shared(), pages_->allocated(),
            pages_->spare(),     pages_->copied()};
  }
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

  // A micro-batch. With `pick` (one token) its largest logit's token is left
  // in stagePicked_ and no logits are copied.
  void forward(const int32_t *tokens, int64_t T, int64_t logitsFrom,
               float *logitsHost, bool pick = false);
  // Before n more tokens are run: throws where they pass the context, and
  // drops the drafts pending after the sequence.
  void admit(int64_t n);
  // Appends T tokens to the history and stages what a pass over them reads
  // from the host.
  void stage(const int32_t *tokens, int64_t T);
  // The device work of a micro-batch whose inputs are staged: layers, then
  // the logits of rows logitsFrom.. when logitsFrom < T. With `oneToken` it is
  // the one-token step a graph captures: nothing in it depends on the
  // position but device memory. The logits are copied to logitsHost when it
  // is not null, and are left in logits_ (a step of up to logitRows_ rows)
  // otherwise; `top` (device memory), when not null, gets each row's largest.
  // With `pick` (one row) picked_ gets its largest instead, by the head's
  // sketch where there is one, and no logits are left.
  void run(int64_t T, int64_t logitsFrom, bool oneToken, float *logitsHost,
           int32_t *top = nullptr, bool pick = false);
  // Whether a mixer of T tokens takes Dense.h's products, its normed streams
  // binary16 (xn16_).
  bool halfMixer(const Tensor &downInject, const Tensor &up, int64_t T) const;
  // Rows t0..t0 + n of a halfMixer, whose normed streams are rows xnRow.. of
  // xn16_: cur16_ rows t0.., and out and injw rows t0.. when not null.
  // Whether one row of this mixer runs as one launch (kernels::hcStep), and
  // that launch: the post-mix of `blk` (none when null), the norm and the
  // mixer of the streams `res`, into `out` and, with `inject`, the weights
  // the next post-mix reads (injw_ from then on).
  bool stepsMixer(const Tensor &downInject, const Tensor &up) const;
  void mixStep(float *res, const float *blk, const Tensor &norm,
               const Tensor &downInject, const Tensor &up, float *out,
               bool inject);
  // Throws where a launch whose blocks wait for others of it (hcStep) saw
  // them run out of order; the pass's rows are then not to be used. Read
  // with the stream synchronized, after the flag's copy to the host.
  void checkWaits();
  void halfMixRows(const Tensor &downInject, const Tensor &up, int64_t xnRow,
                   int64_t t0, int64_t n, float *out, float *injw);
  // A halfMixer as Dense.h takes it; gamma may be null where no post-mix is
  // asked for.
  dense::Mixer mixer(const float *gamma, const Tensor &downInject,
                     const Tensor &up) const;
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
  // Binary16 copies of the unquantized weights the many-token products read
  // (dense::halfCopy), by the weight's data.
  std::unordered_map<const void *, const void *> halfWeights_;
  // out [T, N] = act * w^T. `act16`, when not null, is act as binary16:
  // Dense.h's product takes it where it reads the weight, or its copy in
  // halfWeights_. Otherwise Ops::matmul, `q8` as there.
  void product(const float *act, const void *act16, const void *q8,
               const Tensor &w, float *out, int64_t T);
  // One of several products of the same rows: out [T, N] = act * w^T, F32
  // or, `outHalf`, binary16. With `up`, a SwiGLU whose gate is w: out is
  // its hidden rows, binary16 (Dense.h's swiglu).
  struct Projection {
    const Tensor *w;
    void *out;
    bool outHalf = false;
    const Tensor *up = nullptr;
  };
  // Whether one launch (dense::products) takes all of these products of
  // act16; `parts`, when not null, receives them as that launch reads them.
  bool fuses(const void *act16, const Projection *ps, int count,
             dense::Product *parts = nullptr) const;
  // The products: one launch where fuses() holds, so that the rows pass
  // through memory once. Otherwise each is product()'s; a binary16 output
  // and a SwiGLU (asked for only where Dense.h reads the weight) are
  // Dense.h's.
  void products(const float *act, const void *act16, const void *q8,
                const Projection *ps, int count, int64_t T);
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
  const void *quantizeCur(int64_t T,
                          std::initializer_list<const Tensor *> weights);
  void gatedDeltaRule(const Qwen4Layer &L, int64_t slot, int64_t T);
  // `keysOnly`: the tokens' rows enter the layer's caches and nothing is
  // attended.
  void attention(const Qwen4Layer &L, int64_t slot, int64_t T, bool oneToken,
                 bool keysOnly = false);
  // Whether the last layer of a pass of T rows, logits wanted from row
  // logitsFrom, runs as lastRow(): nothing reads what that layer makes of a
  // row but the row's logits (and the MTP block, which reads every row's), so
  // a long pass that wants at most its last row's stops the others at the
  // layer's caches.
  bool endsInLastRow(int64_t T, int64_t logitsFrom) const;
  // The last layer L (attention) of such a pass, after its first mixer: the
  // rows before the last leave their keys and values, and the last one, with
  // `wanted`, goes on as a step at its own position, its streams left at
  // row 0 of res_.
  void lastRow(const Qwen4Layer &L, int64_t slot, int64_t T, bool wanted);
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
  // While a drafter drafts, the MTP block's rows for R tokens at positions
  // pos.., which read `streams` [R, hc, E]: held until flushStandBy() runs
  // them into its caches, many at a time.
  void mtpStandBy(const int32_t *tokens, int64_t R, const float *streams,
                  int64_t pos);
  void flushStandBy();
  // The MTP block's drafts after a round's R tokens, its caches up to them.
  void draftByMtp(const int32_t *tokens, int64_t R);

  // A DFlash2 drafter's drafts (Qwen4Dflash2.cpp).
  void setUpDflash();
  // Feature `tap` of the pass's T rows: the mix the layer being run reads.
  void dflashTap(int64_t tap, int64_t T);
  // The first n rows of the last pass, run from position `pos`, are the
  // sequence's: their features stay in dfTaps_ for dflashInject().
  void dflashKeep(int64_t n, int64_t pos);
  // The rows kept enter the drafter's caches at their positions: before a
  // block is drafted, and while the drafter stands by, many at a time.
  void dflashInject();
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
  // Two graphs of a step that leaves logits: [0] attends densely, [1]
  // selects (QSA); a step takes [1] once its position sees more pools than
  // the budget, where the dense one would differ. [2] and [3] are the same
  // of a step that leaves its pick.
  bool useGraph_ = true;
  static constexpr int kStepGraphs = 4;
  int64_t oneTokenSteps_[kStepGraphs] = {};
  hipGraph_t graph_[kStepGraphs] = {};
  hipGraphExec_t graphExec_[kStepGraphs] = {};
  bool stepSelects_ = false; // the one-token step being run or captured

  // What a step reads from the host, staged in pinned memory: the position,
  // the tokens and PLE's rows.
  int64_t *stagePos_ = nullptr;
  int32_t *stageTokens_ = nullptr;
  int32_t *stagePle_ = nullptr;
  // Device: the pass's first rows' positions, then the terms the delta
  // rules' logs hold (ruleHeldDev_ reads it there), then signal_, then the
  // pass's last row's position (lastPos_).
  int64_t *pos_ = nullptr;
  int64_t *lastPos_ = nullptr;
  // What the blocks of a launch that wait for others of it count in: zero
  // when a pass starts (staged), and signalBase_ once the launches so far
  // are done. late_ is set by a block that waited in vain; it is copied to
  // the host with a pick, after stagePicked_.
  int32_t *signal_ = nullptr, *late_ = nullptr;
  int64_t signalBase_ = 0;
  // signalBase_ after a step graph's launches, as its capture left it.
  int64_t graphSignals_[kStepGraphs] = {};
  // The first page as a graph's capture had it: a graph that attends densely
  // reads that page's address, not the table. Another first page (a restored
  // sequence's, or a copy) has its steps launched one by one.
  void *graphFirst_[kStepGraphs] = {};
  bool graphHolds(int v) const {
    return graphExec_[v] && ((v & 1) != 0 || graphFirst_[v] == pages_->page(0));
  }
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
  // Where StepGdn.h runs the model's delta rule, a pass of a few rows leaves
  // the states as they are and logs its rows' terms: each layer's log, and
  // the terms they hold, every layer's as many. A pass of more rows writes
  // the states whole, after prepareRules() has made them the sequence's.
  std::vector<step::GdnLog> ruleLog_;
  int64_t ruleHeld_ = 0;
  const int32_t *ruleHeldDev_ = nullptr;
  step::GdnLog allocRuleLog();
  bool logsRules(int64_t T) const; // whether a pass of T rows logs
  // Before a pass of T rows: a full log, or any ahead of a pass that does
  // not log, goes into the states.
  void prepareRules(int64_t T);
  // The attention layers' caches, in pages (KvPages.h). A page holds, for
  // each attention layer (slot), its positions' keys and values [G, D]
  // (binary16) and, with QSA, the raw indexer keys [Di] (F32), the pooled
  // ones of its pools [Di] (binary16) and, where the sparse kernel reads them
  // so, the values again pool-major (qsa::poolValues). The first page is
  // where dense attention reads its window (denseWindow_), in place.
  struct CacheParts { // bytes from a page's start
    int64_t keys = 0, values = 0, rawKeys = 0, pooledKeys = 0, valuePools = 0;
  };
  std::unique_ptr<KvPages> pages_;
  std::vector<CacheParts> cacheParts_; // per slot
  int64_t pagesMost_ = 0;
  int64_t denseWindow_ = 0;
  bool poolValues_ = false;
  // A cache of positions, or (`pools`) of pools, as its kernels take it.
  PagedRows paged(int64_t offset, bool pools = false) const;
  void *firstPage(int64_t offset) const {
    return static_cast<uint8_t *>(pages_->page(0)) + offset;
  }
  // Maps the pages of the positions before `upTo` and of those a round may
  // write past them (its pass's rows, the drafts after the rows it keeps),
  // as far as the context goes, and makes those from position_ on the
  // sequence's alone: nothing is written before it. Before the work that
  // writes them is queued.
  static constexpr int64_t kPagesAhead = 4 * (kMaxDraft + 1);
  void reservePages(int64_t upTo);
  // What a sequence has that is not in pages, as save() copies it: device
  // memory whose bytes are the sequence's as it stands, or (`most`) of as
  // many bytes as that can come to.
  struct StatePart {
    uint8_t *data;
    int64_t bytes;
  };
  std::vector<StatePart> stateParts(bool most) const;
  void settleAll(); // before the sequence is copied
  void dropHeld();  // what was held for a sequence that has been replaced
  std::unique_ptr<DevicePool> states_; // the saved ones; made at the first
  std::vector<int64_t> slot_;
  float *pleState_ = nullptr;

  // Activations of a micro-batch.
  int32_t *tokens_ = nullptr, *pleIdx_ = nullptr, *ids_ = nullptr;
  float *res_ = nullptr, *xn_ = nullptr, *gate_ = nullptr, *loInj_ = nullptr,
        *lo_ = nullptr, *injw_ = nullptr, *cur_ = nullptr, *blk_ = nullptr;
  // hcStep writes the next post-mix's weights beside those it reads (the two
  // then change places), and passes the streams' norms between its blocks.
  float *injwNext_ = nullptr, *hcScales_ = nullptr;
  float *qkvz_ = nullptr, *ba_ = nullptr, *conv_ = nullptr, *q_ = nullptr,
        *k_ = nullptr, *v_ = nullptr, *g_ = nullptr, *beta_ = nullptr,
        *gdnOut_ = nullptr, *y_ = nullptr;
  // The chunked rule (many tokens) reads F16 rows and writes F16 output.
  void *conv16_ = nullptr, *gdnOut16_ = nullptr;
  // What the chunked rule prepares of the rows it is given (Gdn.h).
  void *rulePrep_ = nullptr;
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
  float *idxNew_ = nullptr, *idxQ_ = nullptr, *qsaScores_ = nullptr;
  void *idxQRot_ = nullptr; // the indexer's queries, binary16
  uint32_t *qsaSel_ = nullptr;
  // `projected`: idxNew_ and, with `select`, idxQ_ already hold the rows'
  // projections.
  void indexer(const Qwen4Layer &L, int64_t slot, int64_t T, bool select,
               bool projected = false);
  float *routerLogits_ = nullptr, *routeWeights_ = nullptr,
        *expertHidden_ = nullptr, *moeOut_ = nullptr, *shGate_ = nullptr,
        *shUp_ = nullptr, *shDown_ = nullptr;
  void *curQ8_ = nullptr, *hiddenQ8_ = nullptr;
  // A few tokens, where StepMoe.h has products for the layer's expert
  // tensors: each expert's weighted output, and the shared expert's gate.
  float *moeParts_ = nullptr, *sharedGain_ = nullptr;
  // The counts of a layer's one launch (step::Block::counts).
  int32_t *blockCounts_ = nullptr;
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
        *pleQuery_ = nullptr, *pleGated_ = nullptr;
  float *logits_ = nullptr; // [logitRows_, nVocab]
  int64_t logitRows_ = 1;

  // greedy(): a step's pick (device, and staged), and, where the head has a
  // sketch (set up at the first pick; null: picks are by the head), the
  // sketch, a step's input against it, the tokens' bounds, and the tokens
  // left to score with their logits.
  head::Pick *picked_ = nullptr, *stagePicked_ = nullptr;
  bool pickSetUp_ = false;
  void setUpPick();
  // A sketched pick whose step has run, stagePicked_ read back: counted, or,
  // where the sketch left no token (logits that are not numbers) or more
  // than it scores, made by the head from its input, which cur_ still holds.
  void settlePick();
  uint32_t *pickSigns_ = nullptr, *pickHalves_ = nullptr, *pickInput_ = nullptr;
  float *pickRows_ = nullptr, *pickFloats_ = nullptr, *pickLower_ = nullptr,
        *pickUpper_ = nullptr, *pickBest_ = nullptr, *pickLogits_ = nullptr;
  int32_t *pickCandidates_ = nullptr, *pickCount_ = nullptr;
  // With drafts the sketch takes the rows of a round's pass at once
  // (pickMany_ of them at most, each with the buffers above): their picks
  // (device, and staged), and whether the pass last run left them.
  int64_t pickMany_ = 0;
  head::Pick *passPicks_ = nullptr, *stagePassPicks_ = nullptr;
  int32_t *stagePickCount_ = nullptr;
  bool passSketched_ = false;
  // stagePassPicks_ of a pass of T rows read back, into stageTop: counted,
  // or, where a row's are not the sketch's to make (settlePick), all made by
  // the head from the rows' inputs in cur_, through `top`.
  void settlePassPicks(int64_t T, int32_t *top, int32_t *stageTop);
  HeadStats headStats_;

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
  // A speculative pass that logs its rules' terms leaves them as the logs'
  // last, uncounted. Where the logs fill before its last row, the rows after
  // read the folded states in ssmAlt_ and log to ruleLogAlt_: the sequence's
  // once a row past the first specCut_ is kept. specCut_ < 0: the pass did
  // not log.
  std::vector<step::GdnLog> ruleLogAlt_;
  int64_t specCut_ = -1;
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

  // push(): the head's inputs [hostRowsMost_, E] (device), the picks, and the
  // logits on the host (pinned; of rows 0..hostLogitsRows_ - 1 so far).
  // While hostFrom_ >= 0 a pass copies the inputs of its rows from there on
  // to rows hostAt_.., and leaves their logits to be asked for.
  float *hostRows_ = nullptr, *hostLogits_ = nullptr;
  int64_t hostRowsMost_ = 0, hostLogitsMost_ = 0, hostLogitsRows_ = 0;
  int64_t hostFrom_ = -1, hostAt_ = 0;
  std::vector<int32_t> hostPicks_;
  void reserveHostRows(int64_t rows);
  // The tokens the last pass kept whose rows the MTP block has yet to cache
  // (all but the first where passEntered_), and those rows entered.
  std::vector<int32_t> kept_;
  bool passEntered_ = false;
  void settlePass();

  // A DFlash2 drafter (null: the drafts are the MTP block's).
  const Dflash2Model *drafter_ = nullptr;
  // The MTP block is set up: it drafts, or stands by for the drafter.
  bool mtp_ = false;
  // The drafts that are pending, or the next to be made, are the drafter's.
  bool drafterDrafts_ = false;
  float dflashMinProb_ = 0.0f; // the least confidence its drafts are run at
  // With both (EngineOptions::drafterAuto), whose drafts a round runs. The
  // MTP block's start a sequence: its pass costs a draft at a time, the
  // drafter's the same whatever it leaves, which pays only where drafts are
  // kept many a round. Where the block's last kTrialRounds rounds kept
  // kTrialKept drafts, the drafter takes over on trial: it goes on past its
  // first kTrialRounds rounds where their tokens, for the time they took,
  // are kTrialMargin of the block's before it (it is given up before, once
  // kTrialRoundsLeast rounds are under kTrialLeast of it), and from then on
  // for as long as its last kTrialRounds rounds give no less than the block
  // did. A trial lost doubles the rounds before the next. The two are
  // compared over rounds each drafted itself: drafts made beside the other's
  // rounds start where the other's failed, which flatters them (see the
  // design document).
  static constexpr int64_t kTrialRounds = 8;
  static constexpr int64_t kTrialKept = 28;
  static constexpr int64_t kTurnRounds = 32, kTurnRoundsMost = 256;
  static constexpr double kTrialMargin = 1.05;
  static constexpr int64_t kTrialRoundsLeast = 3;
  static constexpr double kTrialLeast = 0.8;
  struct Lately { // the last rounds of the one drafting, since it took over
    float tokens[kTrialRounds] = {}, ms[kTrialRounds] = {};
    int64_t rounds = 0;
    void add(int64_t roundTokens, double roundMs) {
      tokens[rounds % kTrialRounds] = static_cast<float>(roundTokens);
      ms[rounds % kTrialRounds] = static_cast<float>(roundMs);
      ++rounds;
    }
    double sum(const float *of) const {
      double s = 0.0;
      for (int64_t i = 0; i < std::min(rounds, kTrialRounds); ++i)
        s += of[i];
      return s;
    }
    // Tokens a millisecond.
    double rate() const { return sum(tokens) / std::max(sum(ms), 1e-6); }
  };
  Lately lately_;
  double level_ = 0.0; // the block's rate before the drafter took over
  int64_t turnLeft_ = 0, turn_ = kTurnRounds;
  double draftMs_ = 0.0; // what the pending drafts took to make
  // After a round that gave `tokens` in `ms`: which of the two drafts next.
  void routeDrafts(int64_t tokens, double ms);
  // Rows the MTP block that stands by has not cached yet: their tokens and,
  // a row each, the streams they read, the first at standByPos_. A round's
  // few rows cost the block a pass's launches; kStandByRows of them cost
  // little more.
  static constexpr int64_t kStandByRows = 64;
  float *standBy_ = nullptr;
  int64_t standByCap_ = 0;
  std::vector<int32_t> standByTokens_;
  int64_t standByPos_ = 0;
  // What a flush stages, apart from what a pass or a draft stages after it
  // before the stream has read either.
  int32_t *stageStandBy_ = nullptr;
  int64_t *stageStandByPos_ = nullptr;
  // Per trunk layer: which feature the mix it reads is, or -1.
  std::vector<int64_t> tapOf_;
  // Per drafter layer, the keys and values of the sequence's tokens at their
  // positions' rows, and of the block being drafted at the rows after them
  // (binary16, dfRows_ rows of [KV heads, head]).
  std::vector<void *> dfK_, dfV_;
  int64_t dfRows_ = 0;
  // Rows' features (dfHeld_ rows kept from dfHeldPos_ on, then the pass's),
  // the features' projection, and a layer's keys and values of them.
  float *dfTaps_ = nullptr, *dfCtx_ = nullptr, *dfKraw_ = nullptr,
        *dfVraw_ = nullptr;
  int64_t dfHeld_ = 0, dfHeldPos_ = 0, dfHeldMost_ = 0;
  bool dfHeldOfPass_ = false; // they are the last pass's, at pos_
  // A block: its tokens and first position, then that of the rows being
  // injected (device, and staged), its rows through a layer, and what
  // attention needs.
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
