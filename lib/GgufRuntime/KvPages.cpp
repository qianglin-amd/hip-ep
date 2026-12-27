/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "KvPages.h"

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
    : positions_(positions), bytes_(bytes), most_(pages) {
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
  for (void *p : pages_)
    (void)hipFree(p);
  (void)hipFree(table_);
  (void)hipHostFree(staged_);
}

void KvPages::reserve(int64_t positions, hipStream_t s) {
  const int64_t wanted = (positions + positions_ - 1) >> shift_;
  if (wanted > most_)
    throw std::runtime_error("the sequence would pass its cache pages");
  if (mapped() >= wanted)
    return;
  while (mapped() < wanted) {
    void *page = nullptr;
    if (hipMalloc(&page, bytes_) != hipSuccess)
      throw std::runtime_error(
          "no device memory for cache page " + std::to_string(mapped()) + " (" +
          std::to_string(bytes_ >> 20) + " MiB a page of " +
          std::to_string(positions_) + " tokens)");
    staged_[mapped()] = reinterpret_cast<uint64_t>(page);
    pages_.push_back(page);
    // Rows no token has written are masked, but a masked row still meets a
    // zero weight: they are finite from the start. On the kernels' stream:
    // a fill that is not on it is not in its order, and would land on rows
    // the stream has written since.
    check(hipMemsetAsync(page, 0, bytes_, s), "a cache page");
  }
  // The whole table, whose other entries are what they were: the copy reads
  // the host's when the stream reaches it, which may be after a later call
  // has added to them.
  check(hipMemcpyAsync(table_, staged_,
                       static_cast<size_t>(most_) * sizeof(uint64_t),
                       hipMemcpyHostToDevice, s),
        "the cache pages' table");
}

void KvPages::zero(hipStream_t s) {
  for (void *p : pages_)
    check(hipMemsetAsync(p, 0, bytes_, s), "a cache page");
}

} // namespace hipep::gguf
