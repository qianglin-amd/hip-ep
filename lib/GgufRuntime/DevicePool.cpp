/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "DevicePool.h"

#include <hip/hip_runtime.h>

#include <vector>

namespace hipep::gguf {

struct DevicePool::State {
  uint64_t bytes = 0;
  int64_t allocated = 0;
  std::vector<void *> spare;
  void trim() {
    for (void *p : spare)
      (void)hipFree(p);
    allocated -= static_cast<int64_t>(spare.size());
    spare.clear();
  }
  ~State() { trim(); }
};

DevicePool::DevicePool(uint64_t bytes) : state_(std::make_shared<State>()) {
  state_->bytes = bytes;
}

DevicePool::Block DevicePool::take() {
  State &s = *state_;
  void *p = nullptr;
  if (!s.spare.empty()) {
    p = s.spare.back();
    s.spare.pop_back();
  } else {
    // Room for every block to come back, so that letting go never allocates.
    s.spare.reserve(static_cast<size_t>(s.allocated) + 1);
    if (hipMalloc(&p, s.bytes) != hipSuccess)
      return nullptr;
    ++s.allocated;
  }
  return Block(p, [state = state_](void *q) { state->spare.push_back(q); });
}

void DevicePool::trim() { state_->trim(); }

uint64_t DevicePool::bytes() const { return state_->bytes; }
int64_t DevicePool::allocated() const { return state_->allocated; }
int64_t DevicePool::spare() const {
  return static_cast<int64_t>(state_->spare.size());
}

} // namespace hipep::gguf
