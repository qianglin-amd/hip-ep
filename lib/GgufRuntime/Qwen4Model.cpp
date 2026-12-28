/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Qwen4Model.h"

#include "Dense.h"
#include "HipCheck.h"
#include "Step.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hipep::gguf {

namespace {

float halfToFloat(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exponent = (h >> 10) & 0x1fu;
  uint32_t mantissa = h & 0x3ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      exponent = 127 - 15 + 1;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        --exponent;
      }
      mantissa &= 0x3ffu;
      bits = sign | (exponent << 23) | (mantissa << 13);
    }
  } else if (exponent == 0x1f) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// A shard's data section copied to device memory through two pinned staging
// buffers, so reading the file overlaps the copies.
void uploadShard(const uint8_t *src, uint64_t bytes, void *dst) {
  constexpr size_t kChunk = size_t{64} << 20;
  void *staging[2] = {nullptr, nullptr};
  hipEvent_t done[2];
  hipStream_t stream;
  HIPEP_HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  for (int i = 0; i < 2; ++i) {
    HIPEP_HIP(hipHostMalloc(&staging[i], kChunk, hipHostMallocDefault));
    HIPEP_HIP(hipEventCreateWithFlags(&done[i], hipEventDisableTiming));
    HIPEP_HIP(hipEventRecord(done[i], stream));
  }
  uint64_t offset = 0;
  for (int i = 0; offset < bytes; i ^= 1) {
    const size_t n =
        static_cast<size_t>(std::min<uint64_t>(kChunk, bytes - offset));
    HIPEP_HIP(hipEventSynchronize(done[i]));
    std::memcpy(staging[i], src + offset, n);
    HIPEP_HIP(hipMemcpyAsync(static_cast<uint8_t *>(dst) + offset, staging[i],
                             n, hipMemcpyHostToDevice, stream));
    HIPEP_HIP(hipEventRecord(done[i], stream));
    offset += n;
  }
  HIPEP_HIP(hipStreamSynchronize(stream));
  for (int i = 0; i < 2; ++i) {
    HIPEP_HIP(hipEventDestroy(done[i]));
    HIPEP_HIP(hipHostFree(staging[i]));
  }
  HIPEP_HIP(hipStreamDestroy(stream));
}

// The gated delta rule's value heads in the order hip_gated_delta_net pairs
// them with q/k heads: it gives value head p the q/k head p * Hk / Hv, while
// GGUF's weights (GGML's convention) give value head h the q/k head h % Hk.
// New head p = i * r + j (r = Hv / Hk) is old head j * Hk + i; both read q/k
// head i.
int64_t valueHeadSource(int64_t p, int64_t Hk, int64_t Hv) {
  const int64_t r = Hv / Hk;
  return (p % r) * Hk + p / r;
}

// Rows [first, first + heads * headRows) of a row-major tensor of `rowBytes`
// rows, reordered head by head: new head p holds old head source(p).
void permuteRowHeads(const Tensor &t, uint64_t rowBytes, int64_t first,
                     int64_t heads, int64_t headRows, int64_t Hk, int64_t Hv) {
  const uint64_t headBytes = static_cast<uint64_t>(headRows) * rowBytes;
  uint8_t *base = static_cast<uint8_t *>(const_cast<void *>(t.data)) +
                  static_cast<uint64_t>(first) * rowBytes;
  std::vector<uint8_t> old(heads * headBytes), out(heads * headBytes);
  HIPEP_HIP(hipMemcpy(old.data(), base, old.size(), hipMemcpyDeviceToHost));
  for (int64_t p = 0; p < heads; ++p)
    std::memcpy(out.data() + p * headBytes,
                old.data() + valueHeadSource(p, Hk, Hv) * headBytes, headBytes);
  HIPEP_HIP(hipMemcpy(base, out.data(), out.size(), hipMemcpyHostToDevice));
}

// Each row's input features reordered head by head (heads of headWidth
// values, whole blocks of the row's type).
void permuteColumnHeads(const Tensor &t, int64_t heads, int64_t headWidth,
                        int64_t Hk, int64_t Hv) {
  const TypeTraits *traits = typeTraits(t.type);
  if (headWidth % traits->blockElements != 0 || heads * headWidth != t.ne[0])
    throw std::runtime_error("ssm_out's blocks do not split at value heads");
  const uint64_t headBytes =
      static_cast<uint64_t>(headWidth / traits->blockElements) *
      traits->blockBytes;
  const uint64_t rowBytes = heads * headBytes;
  const int64_t rows = t.ne[1];
  std::vector<uint8_t> data(rows * rowBytes), row(rowBytes);
  uint8_t *base = static_cast<uint8_t *>(const_cast<void *>(t.data));
  HIPEP_HIP(hipMemcpy(data.data(), base, data.size(), hipMemcpyDeviceToHost));
  for (int64_t n = 0; n < rows; ++n) {
    uint8_t *r = data.data() + n * rowBytes;
    for (int64_t p = 0; p < heads; ++p)
      std::memcpy(row.data() + p * headBytes,
                  r + valueHeadSource(p, Hk, Hv) * headBytes, headBytes);
    std::memcpy(r, row.data(), rowBytes);
  }
  HIPEP_HIP(hipMemcpy(base, data.data(), data.size(), hipMemcpyHostToDevice));
}

uint64_t rowBytesOf(const Tensor &t) {
  const TypeTraits *traits = typeTraits(t.type);
  return static_cast<uint64_t>(t.ne[0] / traits->blockElements) *
         traits->blockBytes;
}

// An F32 weight whose values all fit BF16 - the low half of every word is
// zero, as a weight trained in BF16 and stored wide is - becomes BF16 where
// it lies: the same values in half the bytes a pass reads.
void packBf16(Tensor &t) {
  if (!t || t.type != kF32)
    return;
  const uint64_t n = t.bytes / 4;
  std::vector<uint32_t> wide(n);
  void *data = const_cast<void *>(t.data);
  HIPEP_HIP(hipMemcpy(wide.data(), data, n * 4, hipMemcpyDeviceToHost));
  std::vector<uint16_t> high(n);
  for (uint64_t i = 0; i < n; ++i) {
    if (wide[i] & 0xffffu)
      return;
    high[i] = static_cast<uint16_t>(wide[i] >> 16);
  }
  HIPEP_HIP(hipMemcpy(data, high.data(), n * 2, hipMemcpyHostToDevice));
  t.type = kBF16;
  t.bytes = n * 2;
}

// A Q8_0 weight becomes rows of values first (kQ8_0Rows) where it lies: a
// row's K values, then its K / 32 scales - the bytes its blocks had. What
// reads a row 32 or 64 values a thread then loads them from one line of the
// cache, and the scales of a wave's threads from one more; a block's 34
// bytes straddle two lines as often as not. Only the projections that the
// products of Step.h and Dense.h read, and only where both do: nothing else
// reads the type.
void rowsFirst(Tensor &t) {
  if (!t || t.type != kQ8_0 || !step::reads(kQ8_0Rows, t.ne[0]) ||
      !dense::reads(kQ8_0Rows, t.ne[0]))
    return;
  const uint64_t blocks = static_cast<uint64_t>(t.ne[0]) / 32;
  const uint64_t rowBytes = blocks * 34;
  const uint64_t rows = t.bytes / rowBytes;
  std::vector<uint8_t> data(rows * rowBytes), row(rowBytes);
  uint8_t *base = static_cast<uint8_t *>(const_cast<void *>(t.data));
  HIPEP_HIP(hipMemcpy(data.data(), base, data.size(), hipMemcpyDeviceToHost));
  for (uint64_t n = 0; n < rows; ++n) {
    uint8_t *r = data.data() + n * rowBytes;
    for (uint64_t b = 0; b < blocks; ++b) {
      std::memcpy(row.data() + 32 * b, r + 34 * b + 2, 32);
      std::memcpy(row.data() + 32 * blocks + 2 * b, r + 34 * b, 2);
    }
    std::memcpy(r, row.data(), rowBytes);
  }
  HIPEP_HIP(hipMemcpy(base, data.data(), data.size(), hipMemcpyHostToDevice));
  t.type = kQ8_0Rows;
}

} // namespace

Qwen4Model::~Qwen4Model() {
  for (void *p : converted_)
    (void)hipFree(p);
  for (void *p : shardMemory_)
    (void)hipFree(p);
}

Tensor Qwen4Model::bind(const std::string &name, bool required) {
  const TensorInfo *info = file_->tensor(name);
  if (!info) {
    if (required)
      throw std::runtime_error("the model has no tensor " + name);
    return {};
  }
  Tensor t;
  t.data =
      static_cast<const uint8_t *>(shardMemory_[info->shard]) + info->offset;
  t.type = info->type;
  std::copy(info->ne, info->ne + 4, t.ne);
  t.bytes = info->bytes;
  return t;
}

std::unique_ptr<Qwen4Model> Qwen4Model::load(const std::string &path,
                                             bool verbose) {
  std::unique_ptr<Qwen4Model> model(new Qwen4Model());
  model->file_ = GgufFile::open(path);
  const GgufFile &f = *model->file_;

  const std::string arch = f.getString("general.architecture", "");
  if (arch != "qwen4exp")
    throw std::runtime_error("architecture '" + arch +
                             "' is not supported; hipep-gguf runs qwen4exp");
  const std::string p = arch + ".";
  Qwen4HParams &hp = model->hp_;

  const int64_t blocks = f.getInt(p + "block_count", 0);
  hp.nLayer = blocks - f.getInt(p + "nextn_predict_layers", 0);
  hp.nEmbd = f.getInt(p + "embedding_length", 0);
  hp.nHead = f.getInt(p + "attention.head_count", 0);
  hp.nHeadKv = f.getInt(p + "attention.head_count_kv", 0);
  hp.headDim = f.getInt(p + "attention.key_length", 0);
  hp.nRot = f.getInt(p + "rope.dimension_count", hp.headDim);
  hp.ropeBase = static_cast<float>(f.getFloat(p + "rope.freq_base", 10000.0));
  hp.rmsEps = static_cast<float>(
      f.getFloat(p + "attention.layer_norm_rms_epsilon", 1e-6));

  hp.nExpert = f.getInt(p + "expert_count", 0);
  hp.nExpertUsed = f.getInt(p + "expert_used_count", 0);
  hp.nFfExp = f.getInt(p + "expert_feed_forward_length", 0);
  hp.nFfShexp = f.getInt(p + "expert_shared_feed_forward_length", 0);
  hp.expertWeightsScale =
      static_cast<float>(f.getFloat(p + "expert_weights_scale", 0.0));

  hp.ssmConv = f.getInt(p + "ssm.conv_kernel", 0);
  hp.ssmState = f.getInt(p + "ssm.state_size", 0);
  hp.ssmGroups = f.getInt(p + "ssm.group_count", 0);
  hp.ssmDtRank = f.getInt(p + "ssm.time_step_rank", 0);
  hp.ssmInner = f.getInt(p + "ssm.inner_size", 0);

  hp.hc = f.getInt(p + "hyper_connection.count", 0);
  hp.hcLowRank = f.getInt(p + "hyper_connection.low_rank", 0);

  hp.indexerHeads = f.getInt(p + "attention.indexer.head_count", 0);
  hp.indexerDim = f.getInt(p + "attention.indexer.key_length", 0);
  hp.indexerTopK = f.getInt(p + "attention.indexer.top_k", 0);
  for (int64_t r : f.getIntArray(p + "attention.compress_ratios"))
    if (r > 0)
      hp.indexerKpool = r;

  const std::vector<int64_t> pleLayers = f.getIntArray(p + "ple.layers");
  if (pleLayers.size() > 1)
    throw std::runtime_error("only one PLE layer is supported");
  if (!pleLayers.empty()) {
    hp.pleLayer = pleLayers[0];
    hp.pleNgram = f.getInt(p + "ple.ngram_size", 0);
    hp.pleHeadsPerNgram = f.getInt(p + "ple.heads_per_ngram", 0);
    hp.pleHeads = (hp.pleNgram - 1) * hp.pleHeadsPerNgram;
    hp.pleHeadDim = f.getInt(p + "embedding_length_per_layer_input", 0);
    hp.pleConv = f.getInt(p + "ple.conv_kernel", 0);
    hp.pleEos = f.getInt(p + "ple.eos_token_id", 0);
    hp.pleMultipliers = f.getUIntArray(p + "ple.layer_multipliers");
    for (uint64_t v : f.getUIntArray(p + "ple.head_offsets"))
      hp.pleHeadOffsets.push_back(static_cast<uint32_t>(v));
    for (uint64_t v : f.getUIntArray(p + "ple.head_vocab_sizes"))
      hp.pleHeadVocab.push_back(static_cast<uint32_t>(v));
    if (hp.pleNgram < 2 ||
        static_cast<int64_t>(hp.pleMultipliers.size()) < hp.pleNgram ||
        static_cast<int64_t>(hp.pleHeadOffsets.size()) < hp.pleHeads ||
        static_cast<int64_t>(hp.pleHeadVocab.size()) < hp.pleHeads)
      throw std::runtime_error("the PLE metadata is incomplete");
  }

  std::vector<int64_t> recurrent =
      f.getIntArray(p + "attention.recurrent_layers");
  const int64_t interval = f.getInt(p + "full_attention_interval", 4);
  hp.recurrent.resize(hp.nLayer);
  for (int64_t i = 0; i < hp.nLayer; ++i)
    hp.recurrent[i] = i < static_cast<int64_t>(recurrent.size())
                          ? recurrent[i] != 0
                          : (i + 1) % interval != 0;

  hp.eos = f.getInt("tokenizer.ggml.eos_token_id", -1);
  if (hp.pleEos > 0 && hp.pleEos != hp.eos)
    hp.extraEos.push_back(hp.pleEos);

  if (hp.nLayer <= 0 || hp.nEmbd <= 0 || hp.nHead <= 0 || hp.nHeadKv <= 0 ||
      hp.headDim <= 0 || hp.nExpert <= 0 || hp.nExpertUsed <= 0 || hp.hc <= 1 ||
      hp.ssmState <= 0 || hp.ssmGroups <= 0 || hp.ssmDtRank <= 0)
    throw std::runtime_error("the qwen4exp metadata is incomplete");

  // Weights: each shard's data section in one allocation, the tensors views of
  // it, read in place.
  const auto start = std::chrono::steady_clock::now();
  uint64_t total = 0;
  for (int s = 0; s < f.shardCount(); ++s) {
    void *mem = nullptr;
    HIPEP_HIP(hipMalloc(&mem, f.shardDataBytes(s)));
    model->shardMemory_.push_back(mem);
    if (verbose)
      std::fprintf(stderr, "hipep-gguf: uploading shard %d/%d (%.2f GiB)\n",
                   s + 1, f.shardCount(),
                   static_cast<double>(f.shardDataBytes(s)) / (1 << 30));
    uploadShard(f.shardData(s), f.shardDataBytes(s), mem);
    total += f.shardDataBytes(s);
  }
  if (verbose)
    std::fprintf(
        stderr, "hipep-gguf: %.2f GiB of weights in %.1f s\n",
        static_cast<double>(total) / (1 << 30),
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());

  model->tokEmbd = model->bind("token_embd.weight");
  model->output = model->bind("output.weight", false);
  if (!model->output)
    model->output = model->tokEmbd;
  model->headNorm = model->bind("output_hc_norm.weight");
  model->headDown = model->bind("output_hc_down.weight");
  model->headUp = model->bind("output_hc_up.weight");
  hp.nVocab = model->output.ne[1];
  if (hp.pleLayer >= 0) {
    model->pleTable = model->bind("per_layer_token_embd.weight");
    hp.pleRows = model->pleTable.ne[1];
  }

  model->layers_.resize(hp.nLayer);
  for (int64_t il = 0; il < hp.nLayer; ++il) {
    Qwen4Layer &L = model->layers_[il];
    L.recurrent = hp.recurrent[il];
    L.ple = il == hp.pleLayer;
    model->bindBlock(L, il);
  }
  if (blocks > hp.nLayer &&
      f.tensor("blk." + std::to_string(hp.nLayer) + ".nextn.eh_proj.weight"))
    model->bindMtp(hp.nLayer);
  return model;
}

void Qwen4Model::bindBlock(Qwen4Layer &L, int64_t il) {
  const Qwen4HParams &hp = hp_;
  auto b = [&](const char *name, bool required = true) {
    return bind("blk." + std::to_string(il) + "." + name, required);
  };
  L.hcAttnNorm = b("hc_attn_norm.weight");
  L.hcAttnDownInject = b("hc_attn_down_inject.weight");
  L.hcAttnUp = b("hc_attn_up.weight");
  L.hcFfnNorm = b("hc_ffn_norm.weight");
  L.hcFfnDownInject = b("hc_ffn_down_inject.weight");
  L.hcFfnUp = b("hc_ffn_up.weight");
  if (L.recurrent) {
    L.qkvGate = b("attn_qkv_gate.weight");
    L.conv1d = b("ssm_conv1d.weight");
    L.ssmDt = b("ssm_dt.bias");
    L.ssmA = b("ssm_a");
    L.betaAlpha = b("ssm_beta_alpha.weight");
    L.ssmNorm = b("ssm_norm.weight");
    L.ssmOut = b("ssm_out.weight");
  } else {
    L.wq = b("attn_q.weight");
    L.wk = b("attn_k.weight");
    L.wv = b("attn_v.weight");
    L.wo = b("attn_output.weight");
    L.qNorm = b("attn_q_norm.weight");
    L.kNorm = b("attn_k_norm.weight");
    L.idxQ = b("indexer.q_proj.weight", false);
    L.idxK = b("indexer.k_proj.weight", false);
    L.idxQNorm = b("indexer.q_norm.weight", false);
    L.idxKNorm = b("indexer.k_norm.weight", false);
  }
  if (L.ple) {
    L.pleKey = b("ple_key.weight");
    L.pleValue = b("ple_value.weight");
    L.pleNormKey = b("ple_norm_key.weight");
    L.pleNormQuery = b("ple_norm_query.weight");
    L.pleNormConv = b("ple_norm_conv.weight");
    L.pleConv1d = b("ple_conv1d.weight");
  }
  L.gateInp = b("ffn_gate_inp.weight");
  packBf16(L.gateInp);
  L.gateExps = b("ffn_gate_exps.weight");
  L.upExps = b("ffn_up_exps.weight");
  L.downExps = b("ffn_down_exps.weight");
  L.gateInpShexp = b("ffn_gate_inp_shexp.weight");
  L.gateShexp = b("ffn_gate_shexp.weight");
  L.upShexp = b("ffn_up_shexp.weight");
  L.downShexp = b("ffn_down_shexp.weight");

  if (L.recurrent) {
    if (L.ssmA.type != kF32)
      throw std::runtime_error("ssm_a must be F32");
    const int64_t n = L.ssmA.ne[0];
    std::vector<float> a(n);
    HIPEP_HIP(hipMemcpy(a.data(), L.ssmA.data, n * 4, hipMemcpyDeviceToHost));
    for (float &v : a)
      v = std::log(-v);
    void *mem = nullptr;
    HIPEP_HIP(hipMalloc(&mem, n * 4));
    HIPEP_HIP(hipMemcpy(mem, a.data(), n * 4, hipMemcpyHostToDevice));
    converted_.push_back(mem);
    L.ssmALog = L.ssmA;
    L.ssmALog.data = mem;

    // Value heads into hip_gated_delta_net's pairing (valueHeadSource),
    // everywhere a value head's rows or columns are.
    const int64_t Hk = hp.ssmGroups, Hv = hp.ssmDtRank, D = hp.ssmState;
    const int64_t qkWidth = 2 * Hk * D, convChannels = qkWidth + Hv * D;
    if (Hv % Hk != 0)
      throw std::runtime_error("value heads must be a multiple of q/k heads");
    const uint64_t qkvRow = rowBytesOf(L.qkvGate);
    permuteRowHeads(L.qkvGate, qkvRow, qkWidth, Hv, D, Hk, Hv);      // v
    permuteRowHeads(L.qkvGate, qkvRow, convChannels, Hv, D, Hk, Hv); // z
    permuteRowHeads(L.conv1d, rowBytesOf(L.conv1d), qkWidth, Hv, D, Hk, Hv);
    const uint64_t baRow = rowBytesOf(L.betaAlpha);
    permuteRowHeads(L.betaAlpha, baRow, 0, Hv, 1, Hk, Hv);  // beta
    permuteRowHeads(L.betaAlpha, baRow, Hv, Hv, 1, Hk, Hv); // alpha
    permuteRowHeads(L.ssmDt, 4, 0, Hv, 1, Hk, Hv);
    permuteRowHeads(L.ssmALog, 4, 0, Hv, 1, Hk, Hv);
    permuteColumnHeads(L.ssmOut, Hv, D, Hk, Hv);
  }

  // The projections of the layer's input and output, in the layout the
  // passes' products read fastest.
  for (Tensor *t : {&L.qkvGate, &L.ssmOut, &L.wq, &L.wk, &L.wv, &L.wo})
    rowsFirst(*t);

  // The convolution kernels run in F32: a narrower file type is widened once.
  for (Tensor *t : {&L.conv1d, &L.pleConv1d}) {
    if (!*t || t->type == kF32)
      continue;
    if (t->type != kF16)
      throw std::runtime_error("a convolution kernel must be F32 or F16");
    const int64_t n = t->ne[0] * t->ne[1];
    std::vector<uint16_t> half(n);
    HIPEP_HIP(hipMemcpy(half.data(), t->data, n * 2, hipMemcpyDeviceToHost));
    std::vector<float> wide(n);
    for (int64_t i = 0; i < n; ++i)
      wide[i] = halfToFloat(half[i]);
    void *mem = nullptr;
    HIPEP_HIP(hipMalloc(&mem, n * 4));
    HIPEP_HIP(hipMemcpy(mem, wide.data(), n * 4, hipMemcpyHostToDevice));
    converted_.push_back(mem);
    t->data = mem;
    t->type = kF32;
    t->bytes = n * 4;
  }
}

void Qwen4Model::bindMtp(int64_t il) {
  Qwen4Mtp &m = mtp_;
  auto b = [&](const char *name) {
    return bind("blk." + std::to_string(il) + ".nextn." + name);
  };
  bindBlock(m.layer, il);
  m.embdNorm = b("enorm.weight");
  m.hiddenNorm = b("hnorm.weight");
  m.headNorm = b("hc_head_norm.weight");
  m.headDown = b("hc_head_down.weight");
  m.headUp = b("hc_head_up.weight");

  // eh_proj reads rows of [embedding | stream]. Each half of a weight row is
  // whole blocks, so the halves are weights of their own: the embedding's
  // product is then computed once a token, not once a stream.
  const Tensor proj = b("eh_proj.weight");
  const TypeTraits *traits = typeTraits(proj.type);
  const int64_t E = hp_.nEmbd;
  if (!traits || proj.ne[0] != 2 * E || proj.ne[1] != E ||
      E % traits->blockElements != 0 || m.hiddenNorm.ne[0] != hp_.hc * E)
    throw std::runtime_error(
        "the MTP block's projection does not split at the embedding");
  const uint64_t halfBytes =
      static_cast<uint64_t>(E / traits->blockElements) * traits->blockBytes;
  const int64_t rows = proj.ne[1];
  std::vector<uint8_t> both(rows * 2 * halfBytes), half(rows * halfBytes);
  HIPEP_HIP(
      hipMemcpy(both.data(), proj.data, both.size(), hipMemcpyDeviceToHost));
  for (int side = 0; side < 2; ++side) {
    for (int64_t r = 0; r < rows; ++r)
      std::memcpy(half.data() + r * halfBytes,
                  both.data() + (2 * r + side) * halfBytes, halfBytes);
    void *mem = nullptr;
    HIPEP_HIP(hipMalloc(&mem, half.size()));
    HIPEP_HIP(hipMemcpy(mem, half.data(), half.size(), hipMemcpyHostToDevice));
    converted_.push_back(mem);
    Tensor &t = side == 0 ? m.projEmbd : m.projHidden;
    t = proj;
    t.data = mem;
    t.ne[0] = E;
    t.bytes = half.size();
  }
}

} // namespace hipep::gguf
