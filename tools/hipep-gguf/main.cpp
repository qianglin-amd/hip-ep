/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hipep-gguf: a GGUF model run on hip-ep's kernels by a runtime of its own.
//
//   hipep-gguf info     -m model.gguf
//   hipep-gguf kld      -m model.gguf --base base.kld [--chunks N]
//   hipep-gguf bench    -m model.gguf [-p 512] [-n 128] [-r 3]
//                       [--prompt ids.txt] [--draft 7] [--drafter d.gguf]
//   hipep-gguf generate -m model.gguf --tokens 1,2,3 | --prompt ids.txt
//                       [-n 32] [-b N] [--draft 7] [--drafter d.gguf]
//                       [--branch a.txt,b.txt [--turn 8] [--check]]
//
// `bench` prefills made-up token ids, or the first -p ids of --prompt (a text
// file of decimal ids, as `llama-tokenize --ids` prints); `generate` the ids
// of --tokens or all of --prompt's. Both prefill the prompt as one
// micro-batch unless -b gives another (generate: as far as the device's free
// memory holds one).
// A step without drafts leaves its pick, the token of its largest logit, made
// with a sketch of the output head (--pick-exact: by a pass over the head,
// as are then the picks of a drafted round's pass and a DFlash2 drafter's
// candidates); with --logits it copies its logits to the host instead, which
// picks.
// --draft N decodes in rounds of up to N tokens drafted by the model's MTP
// block (--draft-p: the least chance of being kept a draft is run at;
// --draft-more, --draft-more-step: the least such chance it drafts on after;
// --draft-exact: drafts picked by the output head itself, not its sketch),
// or, with --drafter, by that DFlash2 drafter, a block of drafts a pass
// (--draft-p: the least confidence of its selector a draft is run at;
// --drafter-auto: the MTP block drafts, and the drafter where many drafts a
// round are kept, for as long as it gives more tokens for its time).
// `bench --check` also decodes a token at a time from each step's logits and
// reports where the two sequences part and, with drafts, how far apart the
// states they leave are.
// `generate --branch` runs the prompt once and goes on from it as several
// sequences, one for each file of ids: they hold the prompt's cache pages
// together and decode in turns of --turn steps or rounds. --check then runs
// each alone from an empty context and compares.
// `kld` reads the log-probabilities llama-perplexity wrote with
// --kl-divergence-base and compares this runtime's against them, as
// llama-perplexity --kl-divergence does.

#include "Dflash2Model.h"
#include "Qwen4Engine.h"
#include "Qwen4Model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace hipep::gguf;

namespace {

struct Args {
  std::string command;
  std::map<std::string, std::string> options;
  std::string get(const std::string &key,
                  const std::string &fallback = "") const {
    auto it = options.find(key);
    return it == options.end() ? fallback : it->second;
  }
  int64_t getInt(const std::string &key, int64_t fallback) const {
    auto it = options.find(key);
    return it == options.end() ? fallback : std::stoll(it->second);
  }
  float getFloat(const std::string &key, float fallback) const {
    auto it = options.find(key);
    return it == options.end() ? fallback : std::stof(it->second);
  }
};

Args parse(int argc, char **argv) {
  Args a;
  if (argc > 1)
    a.command = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string key = argv[i];
    if (key.rfind("-", 0) != 0)
      throw std::runtime_error("unexpected argument " + key);
    while (!key.empty() && key[0] == '-')
      key.erase(0, 1);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("-", 0) != 0)
      a.options[key] = argv[++i];
    else
      a.options[key] = "1";
  }
  return a;
}

void usage() {
  std::fprintf(
      stderr,
      "usage:\n"
      "  hipep-gguf info     -m model.gguf\n"
      "  hipep-gguf kld      -m model.gguf --base base.kld [--chunks N] [-b "
      "512]\n"
      "  hipep-gguf bench    -m model.gguf [-p 512] [-n 128] [-r 3] [-c 4096]\n"
      "                      [--prompt ids.txt] [--draft 7] [--check]\n"
      "  hipep-gguf generate -m model.gguf --tokens 1,2,3 | --prompt ids.txt\n"
      "                      [-n 32] [-c 4096] [-b N] [--draft 7]\n"
      "                      [--branch a.txt,b.txt [--turn 8] [--check]]\n"
      "several sequences:\n"
      "  --branch F,F...  generate: the ids of each file follow the prompt as\n"
      "                   a sequence of its own; the prompt is run once, and\n"
      "                   the sequences share the pages of its caches\n"
      "  --turn N         steps, or rounds of drafts, a sequence decodes\n"
      "                   before the next one's turn (8)\n"
      "  --check          generate --branch: compare each with the same "
      "tokens\n"
      "                   run alone from an empty context\n"
      "drafted decoding:\n"
      "  --draft N        tokens drafted a round at most\n"
      "  --drafter F      drafts by the DFlash2 drafter F (a GGUF file), not\n"
      "                   the model's MTP block; --draft 7 unless given\n"
      "  --drafter-auto   with --drafter: the MTP block drafts, and the\n"
      "                   drafter where many drafts a round are kept, for as\n"
      "                   long as it gives more tokens for its time\n"
      "  --draft-p P      least confidence a draft is run at: the MTP\n"
      "                   block's chance that it and the drafts before it\n"
      "                   are kept, a DFlash2 selector's of the draft alone\n"
      "  --draft-more P   the MTP block drafts on after a draft at least\n"
      "                   this likely kept (--draft-p's P unless given)\n"
      "  --draft-more-step S  and S more for each row of the pass past\n"
      "                   four (0 with --draft-p, unless given)\n"
      "  --draft-exact    MTP drafts picked by the output head, not its "
      "sketch\n"
      "  --check          bench: compare with decoding a token at a time from\n"
      "                   each step's logits\n"
      "the caches:\n"
      "  -c N             tokens the context holds at most; its caches are\n"
      "                   mapped a page at a time as the sequence grows\n"
      "  --kv-page N      tokens a page holds: a power of two, 4096 or more\n"
      "                   (4096)\n"
      "a step without drafts:\n"
      "  --pick-exact     its pick by a pass over the output head, not the\n"
      "                   head's sketch\n"
      "  --logits         its logits copied to the host, which picks\n");
}

double seconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
      .count();
}

int32_t argmax(const float *x, int64_t n) {
  return static_cast<int32_t>(std::max_element(x, x + n) - x);
}

// KL(softmax(p) || softmax(q)).
double divergence(const float *p, const float *q, int64_t n) {
  const double topP = *std::max_element(p, p + n);
  const double topQ = *std::max_element(q, q + n);
  double sumP = 0, sumQ = 0;
  for (int64_t i = 0; i < n; ++i) {
    sumP += std::exp(p[i] - topP);
    sumQ += std::exp(q[i] - topQ);
  }
  const double logP = topP + std::log(sumP), logQ = topQ + std::log(sumQ);
  double kl = 0;
  for (int64_t i = 0; i < n; ++i)
    kl += std::exp(p[i] - logP) * ((p[i] - logP) - (q[i] - logQ));
  return kl;
}

EngineOptions engineOptions(const Args &a, const Dflash2Model *drafter,
                            int64_t minContext) {
  EngineOptions o;
  o.drafter = drafter;
  o.draft = std::min(a.getInt("draft", drafter ? Qwen4Engine::kMaxDraft : 0),
                     Qwen4Engine::kMaxDraft);
  o.draftMinProb = a.getFloat("draft-p", o.draftMinProb);
  o.draftMoreProb = a.getFloat("draft-more", o.draftMoreProb);
  o.draftMoreStep = a.getFloat("draft-more-step", o.draftMoreStep);
  o.drafterAuto = a.options.count("drafter-auto") > 0;
  o.draftScreen = !a.options.count("draft-exact");
  o.headSketch = !a.options.count("pick-exact");
  // A round's pass runs up to draft tokens past the ones it keeps.
  o.context = std::max(a.getInt("c", 4096), minContext + 2 * (o.draft + 1));
  o.pageTokens = a.getInt("kv-page", 0);
  o.maxBatch = a.getInt("b", 512);
  return o;
}

void printPageUse(const Qwen4Engine &engine) {
  const Qwen4Engine::PageUse u = engine.pageUse();
  std::fprintf(stderr,
               "cache pages: %lld of %lld mapped, %lld tokens and %.1f MiB a "
               "page\n",
               (long long)u.mapped, (long long)u.most, (long long)u.positions,
               static_cast<double>(u.bytes) / (1 << 20));
}

void printHeadStats(const HeadStats &s) {
  if (s.picks == 0)
    return;
  std::fprintf(stderr,
               "picks: %lld steps, %.1f tokens scored a step, %lld by a pass "
               "over the head\n",
               (long long)s.picks,
               static_cast<double>(s.candidates) / static_cast<double>(s.picks),
               (long long)s.whole);
  if (s.draftRows > 0)
    std::fprintf(stderr,
                 "drafter: %lld rows, %.1f tokens scored a row, %lld by a "
                 "pass over the head\n",
                 (long long)s.draftRows,
                 static_cast<double>(s.draftCandidates) /
                     static_cast<double>(s.draftRows),
                 (long long)s.draftWhole);
}

// A step without drafts: the engine's pick, or, with --logits, the host's
// from the step's logits.
int32_t step(Qwen4Engine &engine, int32_t token, bool wholeLogits,
             std::vector<float> &logits) {
  if (!wholeLogits)
    return engine.greedy(token);
  engine.decode(&token, 1, 0, logits);
  return argmax(logits.data(), static_cast<int64_t>(logits.size()));
}

void printDraftStats(const DraftStats &s, int64_t tokens) {
  std::fprintf(stderr,
               "drafts: %lld rounds, %.2f tokens a round, %lld of %lld drafted "
               "tokens kept (%.0f %%)\n",
               (long long)s.rounds,
               s.rounds ? static_cast<double>(tokens) / s.rounds : 0.0,
               (long long)s.accepted, (long long)s.drafted,
               s.drafted ? 100.0 * s.accepted / s.drafted : 0.0);
  if (s.trials > 0 || (s.drafterRounds > 0 && s.drafterRounds < s.rounds))
    std::fprintf(stderr,
                 "drafts: the drafter's in %lld of the rounds, the MTP "
                 "block's in the others; %lld trials of the drafter, %lld "
                 "it went on after\n",
                 (long long)s.drafterRounds, (long long)s.trials,
                 (long long)s.switches);
}

int runInfo(const Qwen4Model &model) {
  const Qwen4HParams &hp = model.hparams();
  int64_t attention = 0;
  for (bool r : hp.recurrent)
    attention += r ? 0 : 1;
  std::printf(
      "architecture   qwen4exp\n"
      "layers         %lld (%lld full attention, %lld gated delta rule)\n"
      "embedding      %lld, %lld hyper-connection streams (low rank %lld)\n"
      "attention      %lld heads, %lld KV heads, head %lld, rope %lld dims "
      "base %.0f\n"
      "experts        %lld, %lld per token, ffn %lld, shared ffn %lld\n"
      "delta rule     %lld q/k heads, %lld v heads, head %lld, conv %lld\n"
      "QSA            %lld indexer heads of %lld, top %lld, pool %lld\n"
      "PLE            layer %lld, %lld-grams, %lld heads of %lld, %lld rows\n"
      "vocabulary     %lld\n"
      "MTP block      %s\n",
      (long long)hp.nLayer, (long long)attention,
      (long long)(hp.nLayer - attention), (long long)hp.nEmbd, (long long)hp.hc,
      (long long)hp.hcLowRank, (long long)hp.nHead, (long long)hp.nHeadKv,
      (long long)hp.headDim, (long long)hp.nRot, hp.ropeBase,
      (long long)hp.nExpert, (long long)hp.nExpertUsed, (long long)hp.nFfExp,
      (long long)hp.nFfShexp, (long long)hp.ssmGroups, (long long)hp.ssmDtRank,
      (long long)hp.ssmState, (long long)hp.ssmConv, (long long)hp.indexerHeads,
      (long long)hp.indexerDim, (long long)hp.indexerTopK,
      (long long)hp.indexerKpool, (long long)hp.pleLayer,
      (long long)hp.pleNgram, (long long)hp.pleHeads, (long long)hp.pleHeadDim,
      (long long)hp.pleRows, (long long)hp.nVocab,
      model.mtp() ? "present (drafts for --draft)" : "none");
  return 0;
}

// llama-perplexity's comparison of a row of logits with a row of the base
// file's log-probabilities (uint16 codes after a float scale and minimum).
struct KldTotals {
  double nll = 0, nll2 = 0, nllBase = 0, nllBase2 = 0, kld = 0, kld2 = 0;
  double pDiff2 = 0;
  float maxKld = 0;
  size_t sameTop = 0, count = 0;
};

void compareRow(const float *logits, const uint16_t *base, int64_t nVocab,
                int32_t token, KldTotals &k) {
  float maxLogit = logits[0];
  int64_t imax = 0;
  for (int64_t i = 1; i < nVocab; ++i)
    if (logits[i] > maxLogit) {
      maxLogit = logits[i];
      imax = i;
    }
  double sumExp = 0.0;
  for (int64_t i = 0; i < nVocab; ++i)
    sumExp += std::exp(logits[i] - maxLogit);
  const float logSumExp = static_cast<float>(std::log(sumExp));
  float scale, minLogProb;
  std::memcpy(&scale, base, 4);
  std::memcpy(&minLogProb, base + 2, 4);
  const uint16_t *codes = base + 4;
  const float nll = maxLogit + logSumExp - logits[token];
  const float nllBase = -(scale * codes[token] + minLogProb);
  const float top = maxLogit + logSumExp;
  double sum = 0.0;
  int64_t imaxBase = 0;
  float maxBase = 0.0f;
  for (int64_t i = 0; i < nVocab; ++i) {
    const float pLogBase = scale * codes[i] + minLogProb;
    if (i == 0 || pLogBase > maxBase) {
      maxBase = pLogBase;
      imaxBase = i;
    }
    if (pLogBase > -16.0f)
      sum += std::exp(pLogBase) * (pLogBase - logits[i] + top);
  }
  k.nll += nll;
  k.nll2 += static_cast<double>(nll) * nll;
  k.nllBase += nllBase;
  k.nllBase2 += static_cast<double>(nllBase) * nllBase;
  k.kld += sum;
  k.kld2 += sum * sum;
  k.maxKld = std::max(k.maxKld, static_cast<float>(sum));
  const double pDiff = std::exp(-nll) - std::exp(-nllBase);
  k.pDiff2 += pDiff * pDiff;
  k.sameTop += imax == imaxBase;
  ++k.count;
}

int runKld(const Qwen4Model &model, const Dflash2Model *drafter,
           const Args &a) {
  std::ifstream in(a.get("base"), std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open --base " + a.get("base"));
  char magic[8];
  in.read(magic, 8);
  if (std::strncmp(magic, "_logits_", 8) != 0)
    throw std::runtime_error(a.get("base") +
                             " is not a llama-perplexity base file");
  uint32_t nCtx = 0;
  int32_t nVocab = 0, nChunk = 0;
  in.read(reinterpret_cast<char *>(&nCtx), 4);
  in.read(reinterpret_cast<char *>(&nVocab), 4);
  in.read(reinterpret_cast<char *>(&nChunk), 4);
  if (nVocab != model.hparams().nVocab)
    throw std::runtime_error(
        "the base file's vocabulary differs from the model's");
  std::vector<int32_t> tokens(static_cast<size_t>(nCtx) * nChunk);
  in.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * 4);
  const int64_t chunks = std::min<int64_t>(a.getInt("chunks", nChunk), nChunk);
  const int64_t first = nCtx / 2;
  const int64_t rows = nCtx - 1 - first;
  const int64_t nv = 2 * ((nVocab + 1) / 2) + 4;
  std::vector<uint16_t> base(static_cast<size_t>(rows * nv));

  EngineOptions o = engineOptions(a, drafter, nCtx);
  if (!a.options.count("b"))
    o.maxBatch = nCtx;
  Qwen4Engine engine(model, o);
  std::vector<float> logits;
  KldTotals k;
  double elapsed = 0.0;
  std::printf("chunk        PPL      KLD     same top\n");
  for (int64_t c = 0; c < chunks; ++c) {
    in.read(reinterpret_cast<char *>(base.data()), base.size() * 2);
    if (!in)
      throw std::runtime_error("the base file ends before chunk " +
                               std::to_string(c + 1));
    engine.reset();
    const auto start = std::chrono::steady_clock::now();
    engine.decode(tokens.data() + c * nCtx, nCtx, first, logits);
    elapsed += seconds(start);
    for (int64_t r = 0; r < rows; ++r)
      compareRow(logits.data() + r * nVocab, base.data() + r * nv, nVocab,
                 tokens[c * nCtx + first + r + 1], k);
    std::printf("%5lld %10.4f %8.5f %8.3f%%\n", (long long)(c + 1),
                std::exp(k.nll / k.count), k.kld / k.count,
                100.0 * k.sameTop / k.count);
    std::fflush(stdout);
  }
  const double n = static_cast<double>(k.count);
  const double meanKld = k.kld / n;
  const double kldErr =
      std::sqrt(std::max(0.0, k.kld2 / n - meanKld * meanKld) / (n - 1));
  std::printf("\nMean PPL(Q)     : %.6f\n", std::exp(k.nll / n));
  std::printf("Mean PPL(base)  : %.6f\n", std::exp(k.nllBase / n));
  std::printf("Mean KLD        : %.6f +/- %.6f\n", meanKld, kldErr);
  std::printf("Maximum KLD     : %.6f\n", k.maxKld);
  std::printf("RMS dp          : %.3f %%\n", 100.0 * std::sqrt(k.pDiff2 / n));
  std::printf("Same top p      : %.3f %%\n", 100.0 * k.sameTop / n);
  std::printf("Prefill         : %.1f tokens/s (%lld chunks of %u)\n",
              chunks * nCtx / elapsed, (long long)chunks, nCtx);
  return 0;
}

// The decimal token ids of a text file, whatever separates them (the form
// `llama-tokenize --ids` prints).
std::vector<int32_t> readTokenIds(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open " + path);
  std::vector<int32_t> ids;
  int64_t value = -1;
  for (char c; in.get(c);) {
    if (c >= '0' && c <= '9') {
      value = std::max<int64_t>(value, 0) * 10 + (c - '0');
      if (value > INT32_MAX)
        throw std::runtime_error(path +
                                 " holds a number that is not a token id");
    } else if (value >= 0) {
      ids.push_back(static_cast<int32_t>(value));
      value = -1;
    }
  }
  if (value >= 0)
    ids.push_back(static_cast<int32_t>(value));
  return ids;
}

int runBench(const Qwen4Model &model, const Dflash2Model *drafter,
             const Args &a) {
  const int64_t p = a.getInt("p", 512), n = a.getInt("n", 128),
                reps = a.getInt("r", 3);
  EngineOptions o = engineOptions(a, drafter, p + n + 1);
  if (!a.options.count("b"))
    o.maxBatch = std::max<int64_t>(p, 1);
  Qwen4Engine engine(model, o);
  std::vector<int32_t> prompt;
  if (a.options.count("prompt")) {
    // Text's tokens: what attention selects, and so its cost, follows them.
    prompt = readTokenIds(a.get("prompt"));
    if (static_cast<int64_t>(prompt.size()) < p)
      throw std::runtime_error("--prompt holds fewer than -p tokens");
    prompt.resize(p);
    for (int32_t t : prompt)
      if (t < 0 || t >= model.hparams().nVocab)
        throw std::runtime_error(
            "--prompt holds a token outside the vocabulary");
  } else {
    // Deterministic, varied token ids.
    prompt.resize(p);
    for (int64_t i = 0; i < p; ++i)
      prompt[i] = static_cast<int32_t>(
          (i * 7919 + 13) % (model.hparams().nVocab - 1000) + 100);
  }
  const bool wholeLogits = a.options.count("logits") > 0;
  std::vector<float> logits;
  // Warm-up: one prefill and a few steps.
  engine.decode(prompt.data(), p, p - 1, logits);
  int32_t tok = argmax(logits.data(), model.hparams().nVocab);
  for (int i = 0; i < 4; ++i)
    tok = step(engine, tok, wholeLogits || o.draft > 0, logits);
  const char *profile = std::getenv("HIPEP_GGUF_PROFILE");
  if (profile && std::strcmp(profile, "0") != 0) {
    engine.printProfile(); // drops the warm-up's totals
    engine.reset();
    engine.decode(prompt.data(), p, p - 1, logits);
    std::fprintf(stderr, "\nprefill of %lld tokens:\n", (long long)p);
    engine.printProfile();
    tok = argmax(logits.data(), model.hparams().nVocab);
    std::vector<int32_t> round;
    for (int64_t i = 0; i < n;) {
      if (o.draft > 0)
        engine.generate(tok, round);
      else
        round.assign(1, step(engine, tok, wholeLogits, logits));
      tok = round.back();
      i += static_cast<int64_t>(round.size());
    }
    std::fprintf(stderr, "\n%lld tokens decoded:\n", (long long)n);
    engine.printProfile();
    if (o.draft > 0)
      printDraftStats(engine.draftStats(), n);
    return 0;
  }
  // --check: the sequence a token at a time from each step's logits first,
  // which the drafted one, or the steps' own picks, must equal, and each
  // token's runner-up, to tell a close call from a wrong pick should they
  // part.
  std::vector<int32_t> plain, second;
  std::vector<float> lead;
  const bool check = a.options.count("check") && (o.draft > 0 || !wholeLogits);
  if (check) {
    engine.reset();
    engine.decode(prompt.data(), p, p - 1, logits);
    tok = argmax(logits.data(), model.hparams().nVocab);
    for (int64_t i = 0; i < n; ++i) {
      engine.decode(&tok, 1, 0, logits);
      tok = argmax(logits.data(), model.hparams().nVocab);
      plain.push_back(tok);
      const float top = logits[tok];
      logits[tok] = -INFINITY;
      second.push_back(argmax(logits.data(), model.hparams().nVocab));
      lead.push_back(top - logits[second.back()]);
    }
  }
  std::vector<double> pp, tg;
  std::vector<int32_t> drafted, round;
  DraftStats before = engine.draftStats();
  const HeadStats headBefore = engine.headStats();
  int64_t draftedTokens = 0;
  for (int64_t r = 0; r < reps; ++r) {
    engine.reset();
    auto start = std::chrono::steady_clock::now();
    engine.decode(prompt.data(), p, p - 1, logits);
    pp.push_back(p / seconds(start));
    tok = argmax(logits.data(), model.hparams().nVocab);
    start = std::chrono::steady_clock::now();
    if (o.draft > 0) {
      drafted.clear();
      while (static_cast<int64_t>(drafted.size()) < n) {
        engine.generate(tok, round);
        drafted.insert(drafted.end(), round.begin(), round.end());
        tok = round.back();
      }
      tg.push_back(drafted.size() / seconds(start));
      draftedTokens += static_cast<int64_t>(drafted.size());
      continue;
    }
    drafted.clear();
    for (int64_t i = 0; i < n; ++i) {
      tok = step(engine, tok, wholeLogits, logits);
      drafted.push_back(tok);
    }
    tg.push_back(n / seconds(start));
  }
  auto report = [](const char *name, std::vector<double> v) {
    double mean = 0;
    for (double x : v)
      mean += x;
    mean /= v.size();
    double var = 0;
    for (double x : v)
      var += (x - mean) * (x - mean);
    std::printf("%-8s %10.2f +/- %.2f tokens/s\n", name, mean,
                v.size() > 1 ? std::sqrt(var / (v.size() - 1)) : 0.0);
  };
  std::printf("prefill of %lld, then %lld decode steps, %lld runs\n",
              (long long)p, (long long)n, (long long)reps);
  report("pp", pp);
  report("tg", tg);
  if (o.draft > 0) {
    DraftStats s = engine.draftStats();
    s.rounds -= before.rounds;
    s.drafted -= before.drafted;
    s.accepted -= before.accepted;
    s.drafterRounds -= before.drafterRounds;
    s.trials -= before.trials;
    s.switches -= before.switches;
    printDraftStats(s, draftedTokens);
  }
  if (o.draft > 0 || !wholeLogits) {
    HeadStats s = engine.headStats();
    s.picks -= headBefore.picks;
    s.candidates -= headBefore.candidates;
    s.whole -= headBefore.whole;
    s.draftRows -= headBefore.draftRows;
    s.draftCandidates -= headBefore.draftCandidates;
    s.draftWhole -= headBefore.draftWhole;
    printHeadStats(s);
  }
  printPageUse(engine);
  if (check) {
    int64_t same = 0;
    while (same < n && drafted[same] == plain[same])
      ++same;
    const char *reference =
        o.draft > 0 ? "decoded without drafts" : "picked from their logits";
    std::printf("the first %lld of %lld tokens are those %s\n", (long long)same,
                (long long)n, reference);
    if (same < n)
      std::printf("token %lld is %d, and %s %d, ahead of %d by %.4f\n",
                  (long long)same, drafted[same], reference, plain[same],
                  second[same], lead[same]);
    if (o.draft == 0)
      return 0;
    // The state the rounds left, against the one the same tokens leave a
    // token at a time: the distributions of the token after them.
    const int64_t V = model.hparams().nVocab;
    std::vector<float> after(V);
    engine.decode(&drafted.back(), 1, 0, after);
    engine.reset();
    engine.decode(prompt.data(), p, p - 1, logits);
    tok = argmax(logits.data(), V);
    engine.decode(&tok, 1, 0, logits);
    for (int32_t t : drafted)
      engine.decode(&t, 1, 0, logits);
    std::printf("after them the next token's distribution is %.6f (KLD) from "
                "the one a token at a time leaves, the pick %s\n",
                divergence(logits.data(), after.data(), V),
                argmax(logits.data(), V) == argmax(after.data(), V)
                    ? "the same"
                    : "another");
  }
  return 0;
}

// The micro-batch a prompt of `tokens` is prefilled in unless -b gives one:
// the whole prompt where the device holds a micro-batch's buffers for it.
// The experts' weights pass through memory once a micro-batch, so a long
// prompt takes a third longer 512 tokens at a time than at once.
int64_t promptBatch(int64_t tokens) {
  constexpr int64_t kLeast = 512, kMost = 32768;
  // About what the buffers take a row of a micro-batch, and the part of the
  // device's free memory they may.
  constexpr double kRowBytes = 1024.0 * 1024.0, kShare = 0.6;
  int64_t rows = std::min(std::max(tokens, kLeast), kMost);
  size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess)
    return kLeast;
  while (rows > kLeast && rows * kRowBytes > kShare * static_cast<double>(free))
    rows = (rows + 1) / 2;
  return rows;
}

// The token ids of --prompt's file, or of --tokens.
std::vector<int32_t> promptIds(const Args &a) {
  if (a.options.count("prompt"))
    return readTokenIds(a.get("prompt"));
  std::vector<int32_t> ids;
  std::stringstream ss(a.get("tokens"));
  for (std::string item; std::getline(ss, item, ',');)
    if (!item.empty())
      ids.push_back(static_cast<int32_t>(std::stol(item)));
  return ids;
}

void checkIds(const Qwen4Model &model, const std::vector<int32_t> &ids) {
  for (int32_t t : ids)
    if (t < 0 || t >= model.hparams().nVocab)
      throw std::runtime_error("the prompt holds a token outside the "
                               "vocabulary");
}

// A sequence of `generate --branch`: the ids after the prompt, then what it
// decodes.
struct Branch {
  std::string name;
  std::vector<int32_t> ids, out;
  std::vector<float> first; // the logits its first token is picked from
  std::vector<float> last;  // without drafts: those after its last token
  Qwen4Engine::SavedSequence at;
  double firstMs = 0.0;
  bool ended = false;
};

// The branch's own ids, after the prompt the engine holds.
void enterBranch(Qwen4Engine &engine, Branch &b, int64_t n, int32_t eos) {
  engine.decode(b.ids.data(), b.ids.size(), b.ids.size() - 1, b.first);
  b.out.assign(1, argmax(b.first.data(), b.first.size()));
  b.ended = b.out[0] == eos || n <= 1;
}

// `turns` steps or rounds more, up to n tokens.
void continueBranch(Qwen4Engine &engine, Branch &b, int64_t turns, int64_t n,
                    int32_t eos, bool drafts) {
  std::vector<int32_t> round;
  for (int64_t i = 0; i < turns && !b.ended; ++i) {
    if (drafts)
      engine.generate(b.out.back(), round);
    else
      round.assign(1, engine.greedy(b.out.back()));
    for (int32_t t : round) {
      b.out.push_back(t);
      b.ended = t == eos || static_cast<int64_t>(b.out.size()) >= n;
      if (b.ended)
        break;
    }
  }
  // A round of drafts may have run past the last token; a step has not.
  if (b.ended && !drafts)
    engine.decode(&b.out.back(), 1, 0, b.last);
}

int runBranches(const Qwen4Model &model, const Dflash2Model *drafter,
                const Args &a, const std::vector<int32_t> &prompt) {
  const int64_t n = a.getInt("n", 32);
  const int64_t turn = std::max<int64_t>(1, a.getInt("turn", 8));
  const int32_t eos = model.hparams().eos;
  std::vector<Branch> branches;
  int64_t longest = 0;
  std::stringstream files(a.get("branch"));
  for (std::string file; std::getline(files, file, ',');) {
    if (file.empty())
      continue;
    Branch b;
    b.name = file;
    b.ids = readTokenIds(file);
    if (b.ids.empty())
      throw std::runtime_error("no token ids in " + file);
    checkIds(model, b.ids);
    longest = std::max(longest, static_cast<int64_t>(b.ids.size()));
    branches.push_back(std::move(b));
  }
  if (branches.empty())
    throw std::runtime_error("--branch needs files of token ids");
  const int64_t P = static_cast<int64_t>(prompt.size());
  EngineOptions o = engineOptions(a, drafter, P + longest + n + 1);
  if (!a.options.count("b"))
    o.maxBatch = promptBatch(std::max(P, longest));
  const bool drafts = o.draft > 0;
  Qwen4Engine engine(model, o);
  const auto wait = [&] {
    if (hipStreamSynchronize(engine.stream()) != hipSuccess)
      throw std::runtime_error("the engine's stream failed");
  };
  std::vector<float> none;

  auto start = std::chrono::steady_clock::now();
  engine.decode(prompt.data(), P, P, none);
  const double promptS = seconds(start);
  const Qwen4Engine::SavedSequence root = engine.save();
  for (Branch &b : branches) {
    start = std::chrono::steady_clock::now();
    engine.restore(root);
    enterBranch(engine, b, n, eos);
    b.firstMs = seconds(start) * 1e3;
    if (!b.ended)
      b.at = engine.save();
  }
  const Qwen4Engine::PageUse entered = engine.pageUse();

  // Turns, until every sequence has ended. A sequence that has the engine is
  // let go of as a saved one: its pages are then its own to write.
  double switchS = 0.0;
  int64_t switches = 0, tokens = 0;
  start = std::chrono::steady_clock::now();
  for (bool more = true; more;) {
    more = false;
    for (Branch &b : branches) {
      if (b.ended)
        continue;
      auto t = std::chrono::steady_clock::now();
      engine.restore(b.at);
      b.at.reset();
      wait();
      switchS += seconds(t);
      const size_t had = b.out.size();
      continueBranch(engine, b, turn, n, eos, drafts);
      tokens += static_cast<int64_t>(b.out.size() - had);
      if (b.ended)
        continue;
      more = true;
      t = std::chrono::steady_clock::now();
      b.at = engine.save();
      wait();
      switchS += seconds(t);
      ++switches;
    }
  }
  const double decode = seconds(start);

  for (const Branch &b : branches) {
    for (size_t i = 0; i < b.out.size(); ++i)
      std::printf("%s%d", i ? "," : "", b.out[i]);
    std::printf("\n");
  }
  std::fprintf(stderr, "prompt: %lld tokens in %.3f s, once\n", (long long)P,
               promptS);
  for (const Branch &b : branches)
    std::fprintf(stderr,
                 "%s: %zu tokens after it, the first token in %.1f ms\n",
                 b.name.c_str(), b.ids.size(), b.firstMs);
  std::fprintf(stderr,
               "%zu sequences in turns of %lld: %lld tokens at %.2f tokens/s "
               "in all, %.2f ms a switch\n",
               branches.size(), (long long)turn, (long long)tokens,
               tokens > 0 ? tokens / decode : 0.0,
               switches > 0 ? switchS * 1e3 / switches : 0.0);
  std::fprintf(stderr,
               "cache pages: %lld for the prompt and %zu sequences, of which "
               "%lld are copies; %.1f MiB a page\n",
               (long long)(entered.allocated - entered.spare), branches.size(),
               (long long)entered.copied,
               static_cast<double>(entered.bytes) / (1 << 20));
  if (drafts)
    printDraftStats(engine.draftStats(), tokens);
  if (!a.options.count("check"))
    return 0;

  // Each alone: an empty context, the prompt, its own ids, its tokens.
  bool all = true;
  for (const Branch &b : branches) {
    Branch alone;
    alone.ids = b.ids;
    engine.reset();
    engine.decode(prompt.data(), P, P, none);
    enterBranch(engine, alone, n, eos);
    while (!alone.ended)
      continueBranch(engine, alone, turn, n, eos, drafts);
    size_t same = 0;
    while (same < b.out.size() && same < alone.out.size() &&
           b.out[same] == alone.out[same])
      ++same;
    const bool logits = b.first == alone.first && b.last == alone.last;
    all = all && logits && same == b.out.size() && same == alone.out.size();
    std::fprintf(stderr,
                 "%s: %zu of %zu tokens are those it has alone, the logits of "
                 "the first%s %s\n",
                 b.name.c_str(), same, alone.out.size(),
                 drafts ? "" : " and after the last",
                 logits ? "bit for bit" : "DIFFER");
  }
  std::fprintf(stderr, "check: %s\n", all ? "ok" : "FAILED");
  return all ? 0 : 1;
}

int runGenerate(const Qwen4Model &model, const Dflash2Model *drafter,
                const Args &a) {
  const std::vector<int32_t> prompt = promptIds(a);
  if (prompt.empty())
    throw std::runtime_error(
        "generate needs --tokens id,id,... or --prompt ids.txt");
  checkIds(model, prompt);
  if (a.options.count("branch"))
    return runBranches(model, drafter, a, prompt);
  const int64_t n = a.getInt("n", 32);
  EngineOptions o = engineOptions(a, drafter, prompt.size() + n + 1);
  if (!a.options.count("b"))
    o.maxBatch = promptBatch(static_cast<int64_t>(prompt.size()));
  Qwen4Engine engine(model, o);
  const bool wholeLogits = a.options.count("logits") > 0;
  std::vector<float> logits;
  auto start = std::chrono::steady_clock::now();
  engine.decode(prompt.data(), prompt.size(), prompt.size() - 1, logits);
  const double prefill = seconds(start);
  int32_t tok = argmax(logits.data(), model.hparams().nVocab);
  std::vector<int32_t> out{tok};
  start = std::chrono::steady_clock::now();
  std::vector<int32_t> round;
  bool ended = tok == model.hparams().eos;
  while (!ended && static_cast<int64_t>(out.size()) < n) {
    if (o.draft > 0)
      engine.generate(tok, round);
    else
      round.assign(1, step(engine, tok, wholeLogits, logits));
    // A round may run past the end of the text: what follows it is dropped.
    for (int32_t t : round) {
      out.push_back(t);
      ended = t == model.hparams().eos;
      if (ended || static_cast<int64_t>(out.size()) == n)
        break;
    }
    tok = round.back();
  }
  const double decode = seconds(start);
  for (size_t i = 0; i < out.size(); ++i)
    std::printf("%s%d", i ? "," : "", out[i]);
  std::printf("\n");
  std::fprintf(stderr,
               "prefill %zu tokens in %.3f s (micro-batches of %lld), %zu "
               "tokens decoded at %.2f tokens/s\n",
               prompt.size(), prefill, static_cast<long long>(o.maxBatch),
               out.size() - 1,
               out.size() > 1 ? (out.size() - 1) / decode : 0.0);
  if (o.draft > 0)
    printDraftStats(engine.draftStats(), static_cast<int64_t>(out.size()) - 1);
  else
    printHeadStats(engine.headStats());
  printPageUse(engine);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  try {
    Args a = parse(argc, argv);
    if (a.command.empty() || a.command == "help" || !a.options.count("m")) {
      usage();
      return a.command.empty() || a.command == "help" ? 0 : 2;
    }
    auto model = Qwen4Model::load(a.get("m"), /*verbose=*/true);
    if (a.command == "info")
      return runInfo(*model);
    std::unique_ptr<Dflash2Model> drafter;
    if (a.options.count("drafter"))
      drafter = Dflash2Model::load(a.get("drafter"), /*verbose=*/true);
    else if (a.options.count("drafter-auto"))
      throw std::runtime_error("--drafter-auto needs --drafter");
    if (a.command == "kld")
      return runKld(*model, drafter.get(), a);
    if (a.command == "bench")
      return runBench(*model, drafter.get(), a);
    if (a.command == "generate")
      return runGenerate(*model, drafter.get(), a);
    usage();
    return 2;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "hipep-gguf: %s\n", e.what());
    return 1;
  }
}
