/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Dflash2Model.h"

#include "HipCheck.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace hipep::gguf {

namespace {

// RadixArk's Qwen4 drafters read the mix of the streams that layers 20, 24,
// 28, 32 and 36 of the target attend from (their config's target_layer_ids
// name the layers before those). The GGUF conversion carries no such list.
constexpr int64_t kTapLayers[] = {20, 24, 28, 32, 36};

} // namespace

Dflash2Model::~Dflash2Model() {
  if (memory_)
    (void)hipFree(memory_);
}

Tensor Dflash2Model::bind(const std::string &name, Kind kind) {
  const TensorInfo *info = file_->tensor(name);
  if (!info)
    throw std::runtime_error("the drafter has no tensor " + name);
  const bool known = kind == Kind::F32    ? info->type == kF32
                     : kind == Kind::Q8_0 ? info->type == kQ8_0
                                          : kquantFormat(info->type) >= 0;
  if (!known)
    throw std::runtime_error("the drafter's " + name + " has GGML type " +
                             std::to_string(info->type) +
                             ", which nothing here reads");
  Tensor t;
  t.data = static_cast<const uint8_t *>(memory_) + info->offset;
  t.type = info->type;
  std::copy(info->ne, info->ne + 4, t.ne);
  t.bytes = info->bytes;
  return t;
}

std::unique_ptr<Dflash2Model> Dflash2Model::load(const std::string &path,
                                                 bool verbose) {
  std::unique_ptr<Dflash2Model> model(new Dflash2Model());
  model->file_ = GgufFile::open(path);
  const GgufFile &f = *model->file_;

  const std::string arch = f.getString("general.architecture", "");
  if (arch != "qwen3_dflash2")
    throw std::runtime_error("the drafter's architecture '" + arch +
                             "' is not supported; --drafter takes "
                             "qwen3_dflash2");
  if (f.shardCount() != 1)
    throw std::runtime_error("a drafter in several files is not supported");
  Dflash2HParams &hp = model->hp_;
  hp.nLayer = f.getInt("qwen3.block_count", 0);
  hp.nEmbd = f.getInt("qwen3.embedding_length", 0);
  hp.nFf = f.getInt("qwen3.feed_forward_length", 0);
  hp.nHead = f.getInt("qwen3.attention.head_count", 0);
  hp.nHeadKv = f.getInt("qwen3.attention.head_count_kv", 0);
  hp.headDim = f.getInt("qwen3.attention.key_length", 0);
  hp.window = f.getInt("qwen3.attention.sliding_window", 0);
  hp.ropeBase = static_cast<float>(f.getFloat("qwen3.rope.freq_base", 10000.0));
  hp.rmsEps = static_cast<float>(
      f.getFloat("qwen3.attention.layer_norm_rms_epsilon", 1e-6));
  hp.block = f.getInt("dflash2.block_size", 0);
  hp.maskToken = f.getInt("dflash2.mask_token_id", -1);
  hp.causal = f.getInt("dflash2.is_causal", 1) != 0;
  hp.convKernel = f.getInt("dflash2.conv_kernel_size", 0);
  hp.convGroup = f.getInt("dflash2.conv_group_size", 0);
  hp.selectorRank = f.getInt("dflash2.selector_rank", 0);
  hp.selectorTopK = f.getInt("dflash2.selector_top_k", 0);
  hp.tapLayers.assign(std::begin(kTapLayers), std::end(kTapLayers));
  if (hp.nLayer <= 0 || hp.nEmbd <= 0 || hp.nFf <= 0 || hp.nHead <= 0 ||
      hp.nHeadKv <= 0 || hp.nHead % hp.nHeadKv != 0 || hp.headDim <= 0 ||
      hp.nHead * hp.headDim != hp.nEmbd || hp.window <= 0 || hp.block < 2 ||
      hp.maskToken < 0 || hp.convKernel <= 0 || hp.convGroup <= 0 ||
      hp.nEmbd % hp.convGroup != 0 || hp.selectorRank <= 0 ||
      hp.selectorTopK <= 0)
    throw std::runtime_error("the qwen3_dflash2 metadata is incomplete");

  HIPEP_HIP(hipMalloc(&model->memory_, f.shardDataBytes(0)));
  constexpr uint64_t kChunk = uint64_t{64} << 20;
  for (uint64_t at = 0; at < f.shardDataBytes(0); at += kChunk)
    HIPEP_HIP(hipMemcpy(
        static_cast<uint8_t *>(model->memory_) + at, f.shardData(0) + at,
        std::min(kChunk, f.shardDataBytes(0) - at), hipMemcpyHostToDevice));
  if (verbose)
    std::fprintf(stderr,
                 "hipep-gguf: drafter of %lld layers, blocks of %lld tokens "
                 "(%.2f GiB)\n",
                 (long long)hp.nLayer, (long long)hp.block,
                 static_cast<double>(f.shardDataBytes(0)) / (1 << 30));

  const int64_t E = hp.nEmbd, taps = static_cast<int64_t>(hp.tapLayers.size());
  const int64_t kvWidth = hp.nHeadKv * hp.headDim;
  // Both stages of a convolution: a weight per group and row back, and a
  // base weight per channel and row back.
  const int64_t convWidth = 2 * hp.convKernel * (E / hp.convGroup);
  auto expect = [](const Tensor &t, int64_t in, int64_t out, const char *name) {
    if (t.ne[0] != in || t.ne[1] != out)
      throw std::runtime_error(std::string("the drafter's ") + name +
                               " has another shape than its metadata gives");
  };
  model->fc = model->bind("fc.weight", Kind::Packed);
  expect(model->fc, taps * E, E, "fc.weight");
  model->encNorm = model->bind("enc.output_norm.weight", Kind::F32);
  model->outputNorm = model->bind("output_norm.weight", Kind::F32);
  model->selectorHidden = model->bind("selector_hidden.weight", Kind::Packed);
  expect(model->selectorHidden, E, hp.selectorRank, "selector_hidden.weight");
  model->selectorPredecessor =
      model->bind("selector_predecessor.weight", Kind::Q8_0);
  model->selectorSuccessor =
      model->bind("selector_successor.weight", Kind::Q8_0);
  if (model->selectorPredecessor.ne[0] != hp.selectorRank ||
      model->selectorSuccessor.ne[0] != hp.selectorRank ||
      model->selectorPredecessor.ne[1] != model->selectorSuccessor.ne[1])
    throw std::runtime_error(
        "the drafter's selector has another shape than its metadata gives");
  model->layers_.resize(hp.nLayer);
  for (int64_t il = 0; il < hp.nLayer; ++il) {
    Dflash2Layer &L = model->layers_[il];
    auto b = [&](const char *name, Kind kind) {
      return model->bind("blk." + std::to_string(il) + "." + name, kind);
    };
    L.attnNorm = b("attn_norm.weight", Kind::F32);
    L.attnConvProj = b("attn_conv_proj.weight", Kind::Packed);
    L.attnConvBase = b("attn_conv_base", Kind::F32);
    L.wq = b("attn_q.weight", Kind::Packed);
    L.wk = b("attn_k.weight", Kind::Packed);
    L.wv = b("attn_v.weight", Kind::Packed);
    L.wo = b("attn_output.weight", Kind::Packed);
    L.qNorm = b("attn_q_norm.weight", Kind::F32);
    L.kNorm = b("attn_k_norm.weight", Kind::F32);
    L.ffnNorm = b("ffn_norm.weight", Kind::F32);
    L.ffnConvProj = b("ffn_conv_proj.weight", Kind::Packed);
    L.ffnConvBase = b("ffn_conv_base", Kind::F32);
    L.ffnGate = b("ffn_gate.weight", Kind::Packed);
    L.ffnUp = b("ffn_up.weight", Kind::Packed);
    L.ffnDown = b("ffn_down.weight", Kind::Packed);
    expect(L.attnConvProj, E, convWidth, "attn_conv_proj.weight");
    expect(L.ffnConvProj, E, convWidth, "ffn_conv_proj.weight");
    expect(L.wq, E, E, "attn_q.weight");
    expect(L.wk, E, kvWidth, "attn_k.weight");
    expect(L.wv, E, kvWidth, "attn_v.weight");
    expect(L.wo, E, E, "attn_output.weight");
    expect(L.ffnGate, E, hp.nFf, "ffn_gate.weight");
    expect(L.ffnUp, E, hp.nFf, "ffn_up.weight");
    expect(L.ffnDown, hp.nFf, E, "ffn_down.weight");
    for (const Tensor *base : {&L.attnConvBase, &L.ffnConvBase})
      if (base->bytes != static_cast<uint64_t>(2 * hp.convKernel * E) * 4)
        throw std::runtime_error("a convolution's base weights have another "
                                 "shape than the drafter's metadata gives");
    expect(L.attnNorm, E, 1, "attn_norm.weight");
    expect(L.ffnNorm, E, 1, "ffn_norm.weight");
    expect(L.qNorm, hp.headDim, 1, "attn_q_norm.weight");
    expect(L.kNorm, hp.headDim, 1, "attn_k_norm.weight");
  }
  expect(model->encNorm, E, 1, "enc.output_norm.weight");
  expect(model->outputNorm, E, 1, "output_norm.weight");
  return model;
}

} // namespace hipep::gguf
