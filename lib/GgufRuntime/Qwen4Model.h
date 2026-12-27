/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Qwen4's mixture of experts (GGUF architecture "qwen4exp"): its
// hyperparameters and its weights in device memory, where each tensor is read
// in place by the kernels - packed blocks as GGUF stores them, but for the
// few the load rewrites where they lie (bindBlock).
//
// A layer keeps hc parallel residual streams (hyper-connections) in place of
// layer norms; its token mixer is a gated delta rule (most layers) or full
// attention under a sparse (QSA) selection (every full_attention_interval-th
// layer), and its feed-forward is 256 routed experts plus a gated shared one.
// One layer adds n-gram hash embeddings (PLE).

#ifndef HIPEP_GGUF_QWEN4MODEL_H
#define HIPEP_GGUF_QWEN4MODEL_H

#include "GgufFile.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hipep::gguf {

// A weight in device memory.
struct Tensor {
  const void *data = nullptr;
  uint32_t type = 0;
  int64_t ne[4] = {1, 1, 1, 1};
  uint64_t bytes = 0;
  explicit operator bool() const { return data != nullptr; }
};

struct Qwen4HParams {
  int64_t nVocab = 0;
  int64_t nEmbd = 0;
  int64_t nLayer = 0; // trunk layers, without the MTP block
  int64_t nHead = 0;
  int64_t nHeadKv = 0;
  int64_t headDim = 0;
  int64_t nRot = 0;
  float ropeBase = 10000.0f;
  float rmsEps = 1e-6f;

  int64_t nExpert = 0;
  int64_t nExpertUsed = 0;
  int64_t nFfExp = 0;
  int64_t nFfShexp = 0;
  float expertWeightsScale = 0.0f;

  // Gated delta rule.
  int64_t ssmConv = 0;   // conv kernel width
  int64_t ssmState = 0;  // head width of q, k and v
  int64_t ssmGroups = 0; // q/k heads
  int64_t ssmDtRank = 0; // v heads
  int64_t ssmInner = 0;

  // Hyper-connections.
  int64_t hc = 0;
  int64_t hcLowRank = 0;

  // Sparse attention (QSA) indexer.
  int64_t indexerHeads = 0;
  int64_t indexerDim = 0;
  int64_t indexerTopK = 0;
  int64_t indexerKpool = 0;

  // PLE n-gram hash embeddings.
  int64_t pleLayer = -1;
  int64_t pleNgram = 0;
  int64_t pleHeadsPerNgram = 0;
  int64_t pleHeads = 0;
  int64_t pleHeadDim = 0;
  int64_t pleConv = 0;
  int64_t pleEos = 0;
  int64_t pleRows = 0;
  std::vector<uint64_t> pleMultipliers;
  std::vector<uint32_t> pleHeadOffsets;
  std::vector<uint32_t> pleHeadVocab;

  std::vector<bool> recurrent; // per trunk layer
  int64_t eos = -1;
  std::vector<int64_t> extraEos;
};

struct Qwen4Layer {
  bool recurrent = false;
  bool ple = false;

  Tensor hcAttnNorm, hcAttnDownInject, hcAttnUp;
  Tensor hcFfnNorm, hcFfnDownInject, hcFfnUp;

  // Full attention.
  Tensor wq, wk, wv, wo, qNorm, kNorm;
  Tensor idxQ, idxK, idxQNorm, idxKNorm;

  // Gated delta rule.
  Tensor qkvGate, conv1d, ssmDt, ssmA, betaAlpha, ssmNorm, ssmOut;
  // log(-ssm_a): the file stores -exp(A_log), the kernel reads A_log.
  Tensor ssmALog;

  // PLE.
  Tensor pleKey, pleValue, pleNormKey, pleNormQuery, pleNormConv, pleConv1d;

  // Mixture of experts.
  Tensor gateInp, gateExps, upExps, downExps;
  Tensor gateInpShexp, gateShexp, upShexp, downShexp;
};

// The multi-token prediction (MTP) block, blk.<nLayer>: a full-attention
// layer with caches of its own. Its row for the token at position p reads that
// token's embedding and the trunk's streams after position p - 1 (the rows the
// trunk's output mixer reads), and predicts the token at p + 1; its own
// streams stand in for the trunk's when it drafts further.
struct Qwen4Mtp {
  Qwen4Layer layer;
  Tensor embdNorm;   // [E]
  Tensor hiddenNorm; // [hc, E]
  // nextn.eh_proj [E, 2 * E], cut where its input is: the embedding's
  // columns, then a stream's.
  Tensor projEmbd, projHidden;
  Tensor headNorm, headDown, headUp; // its output mixer
  explicit operator bool() const { return static_cast<bool>(projEmbd); }
};

class Qwen4Model {
public:
  // Reads the GGUF file (every shard of a split model) and uploads its weights.
  static std::unique_ptr<Qwen4Model> load(const std::string &path,
                                          bool verbose);
  ~Qwen4Model();

  const Qwen4HParams &hparams() const { return hp_; }
  const std::vector<Qwen4Layer> &layers() const { return layers_; }
  // Empty when the file holds no MTP block.
  const Qwen4Mtp &mtp() const { return mtp_; }
  const GgufFile &file() const { return *file_; }

  Tensor tokEmbd, output, headNorm, headDown, headUp, pleTable;

private:
  Qwen4Model() = default;
  Tensor bind(const std::string &name, bool required = true);
  void bindBlock(Qwen4Layer &L, int64_t il);
  void bindMtp(int64_t il);

  std::unique_ptr<GgufFile> file_;
  Qwen4HParams hp_;
  std::vector<Qwen4Layer> layers_;
  Qwen4Mtp mtp_;
  std::vector<void *> shardMemory_;
  std::vector<void *> converted_; // weights converted at load
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_QWEN4MODEL_H
