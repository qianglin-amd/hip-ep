/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A sequence's caches in pages. What a sequence keeps for each of its
// positions - the attention layers' keys and values, the indexer's keys and
// pools - lies in pages of a fixed count of positions, each one allocation
// that holds those positions' rows of every cache. A page is mapped when the
// sequence first reaches it, so a context costs the memory of the positions
// it has held, not of those it may hold, and the caches' addresses are one
// table of the pages', which the kernels read: what a position's rows are is
// a table entry, not a place in an allocation of the whole context.

#ifndef HIPEP_GGUF_KVPAGES_H
#define HIPEP_GGUF_KVPAGES_H

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace hipep::gguf {

// One cache as a kernel is handed it: its row r is row r % (1 << shift) of
// page r >> shift, and a page's rows of it start `offset` bytes into the
// page (KvPageRows.h).
struct PagedRows {
  const uint64_t *table = nullptr; // device memory: the pages' addresses
  int64_t offset = 0;
  int shift = 0;
};

class KvPages {
public:
  // Pages of `positions` positions (a power of two) and `bytes` bytes each,
  // `pages` of them at most. None is mapped yet.
  KvPages(int64_t positions, uint64_t bytes, int64_t pages);
  ~KvPages();
  KvPages(const KvPages &) = delete;
  KvPages &operator=(const KvPages &) = delete;

  // Maps the pages of positions [0, positions). A new page is zeroed and
  // enters the table in the order of `s`, the stream of the kernels that
  // read the table: what is queued on it after this call sees the page. Not
  // while a stream is being captured: it allocates. A mapped page stays
  // where it is.
  void reserve(int64_t positions, hipStream_t s);
  // Zeroes every mapped page.
  void zero(hipStream_t s);

  int64_t positions() const { return positions_; } // of a page
  int shift() const { return shift_; }
  uint64_t bytes() const { return bytes_; } // of a page
  int64_t mapped() const { return static_cast<int64_t>(pages_.size()); }
  const uint64_t *table() const { return table_; }
  void *page(int64_t i) const { return pages_[i]; }

private:
  int64_t positions_;
  int shift_ = 0;
  uint64_t bytes_;
  int64_t most_;
  uint64_t *table_ = nullptr;  // device memory, [most_]
  uint64_t *staged_ = nullptr; // pinned: the table as the host last set it
  std::vector<void *> pages_;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_KVPAGES_H
