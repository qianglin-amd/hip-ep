/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hipep_gguf.h: the engine behind a table of C functions, with the sequences
// of a host's context over the one sequence an engine runs.

#include "hipep_gguf.h"

#include "Dflash2Model.h"
#include "GgufFile.h"
#include "Qwen4Engine.h"
#include "Qwen4Model.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// The architecture the kernels are compiled for (CMakeLists.txt).
#define HIPEP_GGUF_STRING_OF(x) #x
#define HIPEP_GGUF_STRING(x) HIPEP_GGUF_STRING_OF(x)
#define HIPEP_GGUF_ARCH_NAME HIPEP_GGUF_STRING(HIPEP_GGUF_ARCH)

namespace {

using namespace hipep::gguf;

thread_local std::string lastError;

// What `f` returns, or `failed` with the reason kept.
template <typename R, typename F> R guarded(R failed, F &&f) {
  lastError.clear();
  try {
    return f();
  } catch (const std::exception &e) {
    lastError = e.what();
  } catch (...) {
    lastError = "unknown error";
  }
  return failed;
}

void useDevice(int32_t device) {
  if (hipSetDevice(device) != hipSuccess)
    throw std::runtime_error("no HIP device " + std::to_string(device));
}

struct Model {
  int32_t device = 0;
  std::unique_ptr<Qwen4Model> model;
};

class Context {
public:
  Context(const Model &model, int64_t nCtx, int64_t nBatch, int32_t nSeq,
          int32_t drafts, const char *drafter, float draftP)
      : device_(model.device), seqs_(std::max(nSeq, 1)) {
    EngineOptions o;
    o.context = nCtx;
    o.maxBatch = std::max<int64_t>(nBatch, Qwen4Engine::kMaxDraft + 1);
    if (drafts > 0) {
      if (drafter && *drafter)
        drafter_ = Dflash2Model::load(drafter, /*verbose=*/true);
      if (drafter_ || model.model->mtp()) {
        o.drafter = drafter_.get();
        o.draft = drafts;
        o.draftMinProb = draftP;
      }
    }
    engine_ = std::make_unique<Qwen4Engine>(*model.model, o);
  }

  int32_t device() const { return device_; }
  Qwen4Engine &engine() { return *engine_; }

  int32_t decode(int32_t seq, const int32_t *tokens, int64_t n, int64_t from,
                 int64_t row) {
    check(seq);
    if (n <= 0)
      return 0;
    if (length(seq) + n > engine_->context())
      return 1;
    if (row == 0)
      rows_ = 0;
    select(seq);
    engine_->push(tokens, n, from, row);
    rows_ = std::max(rows_, row + n - std::clamp<int64_t>(from, 0, n));
    return 0;
  }

  int32_t greedy(int64_t row) const {
    return row >= 0 && row < rows_ ? engine_->rowPick(row) : -1;
  }
  const float *logits() {
    if (rows_ == 0)
      throw std::runtime_error("the last batch asked for no logits");
    return engine_->rowLogits(rows_);
  }

  int32_t draft(int32_t seq, int32_t token, int32_t most, int32_t *out) {
    check(seq);
    if (seq != current_)
      return 0;
    const std::vector<int32_t> &d = engine_->draft(token, most);
    const int32_t n = std::min(static_cast<int32_t>(d.size()), most);
    std::copy(d.begin(), d.begin() + n, out);
    return n;
  }

  bool remove(int32_t seq, int64_t p0, int64_t p1) {
    check(seq);
    const int64_t end = length(seq);
    p0 = std::max<int64_t>(p0, 0);
    if (p1 < 0)
      p1 = end;
    if (p0 >= end || p0 >= p1)
      return true; // nothing there
    if (p1 < end)
      return false;
    if (p0 == 0) {
      if (seq == current_)
        current_ = -1; // its pages go when the next sequence comes
      seqs_[seq].reset();
      return true;
    }
    if (seq != current_ || p0 < engine_->position())
      return false;
    engine_->keep(p0 - engine_->position());
    return true;
  }

  void copy(int32_t src, int32_t dst) {
    check(src);
    check(dst);
    if (src == dst)
      return;
    if (dst == current_)
      current_ = -1;
    seqs_[dst] = src == current_ ? engine_->save() : seqs_[src];
  }

  int64_t length(int32_t seq) {
    check(seq);
    if (seq == current_)
      return engine_->position() + engine_->pending();
    return seqs_[seq] ? Qwen4Engine::savedPosition(*seqs_[seq]) : 0;
  }

  int64_t stateSize(int32_t seq, bool whole) {
    check(seq);
    select(seq);
    return engine_->stateBytes(whole);
  }
  int64_t stateGet(int32_t seq, bool whole, void *to, int64_t size) {
    const int64_t bytes = stateSize(seq, whole);
    if (bytes > size)
      throw std::runtime_error("no room for the sequence's state");
    engine_->exportState(to, whole);
    return bytes;
  }
  void stateSet(int32_t seq, const void *from, int64_t size) {
    check(seq);
    select(seq);
    engine_->importState(from, size);
  }

private:
  void check(int32_t seq) const {
    if (seq < 0 || seq >= static_cast<int32_t>(seqs_.size()))
      throw std::runtime_error("no sequence " + std::to_string(seq));
  }

  // The engine's sequence is `seq` from here on; the one it had is put aside.
  void select(int32_t seq) {
    if (seq == current_)
      return;
    if (current_ >= 0)
      seqs_[current_] = engine_->save();
    current_ = -1;
    if (seqs_[seq]) {
      engine_->restore(seqs_[seq]);
      seqs_[seq].reset(); // its pages are the engine's alone to write
    } else {
      engine_->reset();
    }
    current_ = seq;
  }

  int32_t device_;
  std::unique_ptr<Dflash2Model> drafter_;
  std::unique_ptr<Qwen4Engine> engine_;
  // The sequences but the engine's own (current_; -1: it has none), null
  // where one is empty.
  std::vector<Qwen4Engine::SavedSequence> seqs_;
  int32_t current_ = -1;
  int64_t rows_ = 0; // of the last batch
};

Context &of(void *context) {
  Context &c = *static_cast<Context *>(context);
  // The device is a thread's, and a host may call from several.
  useDevice(c.device());
  return c;
}

const char *apiLastError() { return lastError.c_str(); }

int32_t apiSupports(const char *path, int32_t device) {
  return guarded<int32_t>(0, [&] {
    useDevice(device);
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, device) != hipSuccess)
      throw std::runtime_error("the device does not say what it is");
    const std::string arch = props.gcnArchName;
    if (arch.substr(0, arch.find(':')) != HIPEP_GGUF_ARCH_NAME)
      throw std::runtime_error(
          "built for " HIPEP_GGUF_ARCH_NAME ", the device is " + arch);
    const std::unique_ptr<GgufFile> file = GgufFile::open(path);
    const std::string model = file->getString("general.architecture", "");
    if (model != "qwen4exp")
      throw std::runtime_error("the runtime has no engine for architecture '" +
                               model + "'");
    return 1;
  });
}

void *apiModelLoad(const char *path, int32_t device) {
  return guarded<void *>(nullptr, [&] {
    useDevice(device);
    auto m = std::make_unique<Model>();
    m->device = device;
    m->model = Qwen4Model::load(path, /*verbose=*/true);
    return static_cast<void *>(m.release());
  });
}

void apiModelFree(void *model) { delete static_cast<Model *>(model); }

void *apiContextNew(void *model, int64_t nCtx, int64_t nBatch, int32_t nSeq,
                    int32_t drafts, const char *drafter, float draftP) {
  return guarded<void *>(nullptr, [&] {
    const Model &m = *static_cast<const Model *>(model);
    useDevice(m.device);
    return static_cast<void *>(
        new Context(m, nCtx, nBatch, nSeq, drafts, drafter, draftP));
  });
}

void apiContextFree(void *context) { delete static_cast<Context *>(context); }

int32_t apiContextDrafts(void *context) {
  return static_cast<int32_t>(
      static_cast<Context *>(context)->engine().draftsMost());
}

int32_t apiDecode(void *context, int32_t seq, const int32_t *tokens, int64_t n,
                  int64_t from, int64_t row) {
  return guarded<int32_t>(
      -1, [&] { return of(context).decode(seq, tokens, n, from, row); });
}

int32_t apiGreedy(void *context, int64_t row) {
  return static_cast<Context *>(context)->greedy(row);
}

const float *apiLogits(void *context) {
  return guarded<const float *>(nullptr, [&] { return of(context).logits(); });
}

int32_t apiDraft(void *context, int32_t seq, int32_t token, int32_t most,
                 int32_t *out) {
  return guarded<int32_t>(
      -1, [&] { return of(context).draft(seq, token, most, out); });
}

int32_t apiSeqRm(void *context, int32_t seq, int64_t p0, int64_t p1) {
  return guarded<int32_t>(
      0, [&] { return of(context).remove(seq, p0, p1) ? 1 : 0; });
}

int32_t apiSeqCopy(void *context, int32_t src, int32_t dst) {
  return guarded<int32_t>(0, [&] {
    of(context).copy(src, dst);
    return 1;
  });
}

int64_t apiSeqLength(void *context, int32_t seq) {
  return guarded<int64_t>(
      0, [&] { return static_cast<Context *>(context)->length(seq); });
}

int64_t apiStateSize(void *context, int32_t seq, int32_t whole) {
  return guarded<int64_t>(
      0, [&] { return of(context).stateSize(seq, whole != 0); });
}

int64_t apiStateGet(void *context, int32_t seq, int32_t whole, void *to,
                    int64_t size) {
  return guarded<int64_t>(
      0, [&] { return of(context).stateGet(seq, whole != 0, to, size); });
}

int32_t apiStateSet(void *context, int32_t seq, const void *from,
                    int64_t size) {
  return guarded<int32_t>(0, [&] {
    of(context).stateSet(seq, from, size);
    return 1;
  });
}

const hipep_gguf_functions functions = {
    HIPEP_GGUF_ABI_VERSION,
    apiLastError,
    apiSupports,
    apiModelLoad,
    apiModelFree,
    apiContextNew,
    apiContextFree,
    apiContextDrafts,
    apiDecode,
    apiGreedy,
    apiLogits,
    apiDraft,
    apiSeqRm,
    apiSeqCopy,
    apiSeqLength,
    apiStateSize,
    apiStateGet,
    apiStateSet,
};

} // namespace

const hipep_gguf_functions *hipep_gguf_api(int32_t abi_version) {
  return abi_version == HIPEP_GGUF_ABI_VERSION ? &functions : nullptr;
}
