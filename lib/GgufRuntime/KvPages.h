/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A sequence's caches in pages. What a sequence keeps for each of its
// positions - the attention layers' keys and values, the indexer's keys and
// pools - lies in pages of a fixed count of positions, each one block of
// memory that holds those positions' rows of every cache. A page is mapped
// when the sequence first reaches it, so a context costs the memory of the
// positions it has held, not of those it may hold, and the caches' addresses
// are one table of the pages', which the kernels read: what a position's rows
// are is a table entry, not a place in an allocation of the whole context.
//
// So sequences that begin alike hold the same pages. hold() gives out the
// pages of a sequence's first positions, adopt() makes such pages the
// sequence's, and a page more than one holds is copied before the sequence
// writes to it (own()). A page no one holds goes back to a pool.

#ifndef HIPEP_GGUF_KVPAGES_H
#define HIPEP_GGUF_KVPAGES_H

#include "DevicePool.h"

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
  // A sequence's pages, from its first position on.
  using Run = std::vector<DevicePool::Block>;

  // Pages of `positions` positions (a power of two) and `bytes` bytes each,
  // `pages` of them at most. None is mapped yet.
  KvPages(int64_t positions, uint64_t bytes, int64_t pages);
  ~KvPages();
  KvPages(const KvPages &) = delete;
  KvPages &operator=(const KvPages &) = delete;

  // `s` below is the stream of the kernels that read the table: what is
  // queued on it after a call sees what the call did. Not while a stream is
  // being captured: they allocate.

  // Maps the pages of positions [0, positions). A new page is zeroed.
  void reserve(int64_t positions, hipStream_t s);
  // Before positions [from, to), which are mapped, are written: a page of
  // theirs that is held elsewhere too becomes a copy of it.
  void own(int64_t from, int64_t to, hipStream_t s);
  // The pages of positions [0, positions), which are mapped, to be held by
  // the caller as well. What they hold of those positions stays as it is.
  Run hold(int64_t positions) const;
  // The sequence's pages are `run`; it lets go of those it had.
  void adopt(const Run &run, hipStream_t s);
  // An empty sequence: lets go of the pages held elsewhere too, and zeroes
  // the others, which stay mapped.
  void clear(hipStream_t s);
  // Frees the pages no one holds.
  void trim() { pool_.trim(); }

  int64_t positions() const { return positions_; } // of a page
  int shift() const { return shift_; }
  uint64_t bytes() const { return pool_.bytes(); } // of a page
  int64_t mapped() const { return static_cast<int64_t>(pages_.size()); }
  int64_t shared() const; // of the mapped pages, those held elsewhere too
  int64_t allocated() const { return pool_.allocated(); } // whoever holds them
  int64_t spare() const { return pool_.spare(); }
  int64_t copied() const { return copied_; } // pages own() has copied
  const uint64_t *table() const { return table_; }
  void *page(int64_t i) const { return pages_[i].get(); }

private:
  DevicePool::Block take(int64_t page);
  void copyTable(hipStream_t s);

  int64_t positions_;
  int shift_ = 0;
  int64_t most_;
  int64_t copied_ = 0;
  uint64_t *table_ = nullptr;  // device memory, [most_]
  uint64_t *staged_ = nullptr; // pinned: the table as the host last set it
  DevicePool pool_;
  Run pages_;
};

} // namespace hipep::gguf

#endif // HIPEP_GGUF_KVPAGES_H
