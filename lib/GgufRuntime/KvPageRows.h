/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Device code's view of a paged cache (KvPages.h). Rows of one page are
// contiguous: a kernel that reads a run of rows within a page looks its
// address up once.

#ifndef HIPEP_GGUF_KVPAGEROWS_H
#define HIPEP_GGUF_KVPAGEROWS_H

#include "KvPages.h"

namespace hipep::gguf {

// Row r of a cache whose rows are `rowBytes` bytes each.
__device__ __forceinline__ uint8_t *pagedRow(const PagedRows &c, int64_t r,
                                             int64_t rowBytes) {
  const uint64_t page = c.table[r >> c.shift];
  return reinterpret_cast<uint8_t *>(page + c.offset) +
         (r & ((int64_t{1} << c.shift) - 1)) * rowBytes;
}

template <typename T>
__device__ __forceinline__ T *pagedRowOf(const PagedRows &c, int64_t r,
                                         int64_t rowValues) {
  return reinterpret_cast<T *>(
      pagedRow(c, r, rowValues * static_cast<int64_t>(sizeof(T))));
}

} // namespace hipep::gguf

#endif // HIPEP_GGUF_KVPAGEROWS_H
