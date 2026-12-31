/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "KvPages.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace hipep::gguf {

namespace {

void check(hipError_t e, const char *what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

} // namespace

KvPages::KvPages(int64_t positions, uint64_t bytes, int64_t pages)
    : positions_(positions), most_(pages), pool_(bytes) {
  if (positions <= 0 || (positions & (positions - 1)) != 0 || bytes == 0 ||
      pages <= 0)
    throw std::runtime_error("a cache page is a power of two of positions");
  while ((int64_t{1} << shift_) < positions_)
    ++shift_;
  const size_t tableBytes = static_cast<size_t>(most_) * sizeof(uint64_t);
  check(hipMalloc(reinterpret_cast<void **>(&table_), tableBytes),
        "the cache pages' table");
  check(hipHostMalloc(reinterpret_cast<void **>(&staged_), tableBytes),
        "the cache pages' table");
  std::memset(staged_, 0, tableBytes);
}

KvPages::~KvPages() {
  (void)hipFree(table_);
  (void)hipHostFree(staged_);
}

DevicePool::Block KvPages::take(int64_t page) {
  DevicePool::Block b = pool_.take();
  if (!b)
    throw std::runtime_error("no device memory for cache page " +
                             std::to_string(page) + " (" +
                             std::to_string(bytes() >> 20) + " MiB a page of " +
                             std::to_string(positions_) + " tokens)");
  return b;
}

// The copy reads the host's table when the stream reaches it, which may be
// after a later call has set entries. Entries that are added do no harm:
// nothing queued before reads them. A call that changes one waits for the
// stream first.
void KvPages::copyTable(hipStream_t s) {
  check(hipMemcpyAsync(table_, staged_,
                       static_cast<size_t>(most_) * sizeof(uint64_t),
                       hipMemcpyHostToDevice, s),
        "the cache pages' table");
}

void KvPages::reserve(int64_t positions, hipStream_t s) {
  const int64_t wanted = (positions + positions_ - 1) >> shift_;
  if (wanted > most_)
    throw std::runtime_error("the sequence would pass its cache pages");
  if (mapped() >= wanted)
    return;
  while (mapped() < wanted) {
    DevicePool::Block page = take(mapped());
    // Rows no token has written are masked, but a masked row still meets a
    // zero weight: they are finite from the start. On the kernels' stream:
    // a fill that is not on it is not in its order, and would land on rows
    // the stream has written since.
    check(hipMemsetAsync(page.get(), 0, bytes(), s), "a cache page");
    staged_[mapped()] = reinterpret_cast<uint64_t>(page.get());
    pages_.push_back(std::move(page));
  }
  copyTable(s);
}

void KvPages::own(int64_t from, int64_t to, hipStream_t s) {
  bool changed = false;
  const int64_t end = std::min((to + positions_ - 1) >> shift_, mapped());
  for (int64_t i = from >> shift_; i < end; ++i) {
    if (pages_[i].use_count() == 1)
      continue;
    DevicePool::Block page = take(i);
    if (!changed)
      check(hipStreamSynchronize(s), "the cache pages' stream");
    changed = true;
    check(hipMemcpyAsync(page.get(), pages_[i].get(), bytes(),
                         hipMemcpyDeviceToDevice, s),
          "a cache page's copy");
    staged_[i] = reinterpret_cast<uint64_t>(page.get());
    pages_[i] = std::move(page);
    ++copied_;
  }
  if (changed)
    copyTable(s);
}

KvPages::Run KvPages::hold(int64_t positions) const {
  const int64_t n = (positions + positions_ - 1) >> shift_;
  if (n > mapped())
    throw std::runtime_error("the sequence has not reached these positions");
  return Run(pages_.begin(), pages_.begin() + n);
}

void KvPages::adopt(const Run &run, hipStream_t s) {
  if (static_cast<int64_t>(run.size()) > most_)
    throw std::runtime_error("the sequence would pass its cache pages");
  check(hipStreamSynchronize(s), "the cache pages' stream");
  pages_ = run;
  std::memset(staged_, 0, static_cast<size_t>(most_) * sizeof(uint64_t));
  for (size_t i = 0; i < pages_.size(); ++i)
    staged_[i] = reinterpret_cast<uint64_t>(pages_[i].get());
  copyTable(s);
}

void KvPages::clear(hipStream_t s) {
  if (shared() > 0) {
    Run own;
    for (DevicePool::Block &p : pages_)
      if (p.use_count() == 1)
        own.push_back(std::move(p));
    adopt(own, s);
  }
  for (const DevicePool::Block &p : pages_)
    check(hipMemsetAsync(p.get(), 0, bytes(), s), "a cache page");
}

int64_t KvPages::shared() const {
  return std::count_if(
      pages_.begin(), pages_.end(),
      [](const DevicePool::Block &p) { return p.use_count() > 1; });
}

} // namespace hipep::gguf
