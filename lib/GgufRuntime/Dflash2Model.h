/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A DFlash2 drafter (GGUF architecture "qwen3_dflash2"): a few layers that
// draft a block of tokens in one pass. The block is the sequence's next token
// and mask tokens after it, and it attends to the sequence through features
// of the target model: some of the target's layers' inputs, projected into
// the drafter's width. Each layer is a dynamic convolution over the block's
// rows around attention and around a gated feed-forward. The drafter has no
// embeddings and no output head; it reads the target's. A selector then
// walks the block, picking each token among the head's best by how well it
// follows the pick before it.

#ifndef HIPEP_GGUF_DFLASH2MODEL_H
#define HIPEP_GGUF_DFLASH2MODEL_H

#include "GgufFile.h"
#include "Qwen4Model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hipep::gguf {

struct Dflash2HParams {
  int64_t nLayer = 0;
  int64_t nEmbd = 0;
  int64_t nFf = 0;
  int64_t nHead = 0;
  int64_t nHeadKv = 0;
  int64_t headDim = 0;
  int64_t window = 0; // positions back a row attends to, its own included
  float ropeBase = 10000.0f;
  float rmsEps = 1e-6f;

  int64_t block = 0; // rows of a block: the token drafted after, then masks
  int64_t maskToken = 0;
  bool causal = true; // a block's row attends to no row of it after itself

  // The dynamic convolution: convKernel rows back, a weight per convGroup
  // channels.
  int64_t convKernel = 0;
  int64_t convGroup = 0;

  int64_t selectorRank = 0;
  int64_t selectorTopK = 0;

  // The target layers whose attention-side mix of the streams (the row the
  // layer's token mixer reads) is a feature, in the order the projection
  // reads them.
  std::vector<int64_t> tapLayers;
};

struct Dflash2Layer {
  Tensor attnNorm, attnConvProj, attnConvBase;
  Tensor wq, wk, wv, wo, qNorm, kNorm;
  Tensor ffnNorm, ffnConvProj, ffnConvBase;
  Tensor ffnGate, ffnUp, ffnDown;
};

class Dflash2Model {
public:
  // Reads the GGUF file and uploads its weights.
  static std::unique_ptr<Dflash2Model> load(const std::string &path,
                                            bool verbose);
  ~Dflash2Model();

  const Dflash2HParams &hparams() const { return hp_; }
  const std::vector<Dflash2Layer> &layers() const { return layers_; }

  // The features' projection [nEmbd, taps * nEmbd] and its norm, the output
  // norm, and the selector: its projection of a row [rank, nEmbd] and a row
  // of [vocabulary, rank] a token as the one before and as the one after.
  Tensor fc, encNorm, outputNorm;
  Tensor selectorHidden, selectorPredecessor, selectorSuccessor;

private:
  Dflash2Model() = default;
  // What reads a tensor: F32 values, a product by any packed type, or a
  // kernel of Q8_0 rows.
  enum class Kind { F32, Packed, Q8_0 };
  Tensor bind(const std::string &name, Kind kind);

  std::unique_ptr<GgufFile> file_;
  Dflash2HParams hp_;
  std::vector<Dflash2Layer> layers_;
  void *memory_ = nullptr;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_DFLASH2MODEL_H
