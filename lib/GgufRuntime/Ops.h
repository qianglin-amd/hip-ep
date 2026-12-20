/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Products by a model's weights on one stream: a packed weight by the custom
// kernels' K-quant products (MMVQ for a few rows, MMQ for more), a dense one by
// the runtime's own kernel. Owns the Q8_1 and MMQ scratch they share.

#ifndef HIPEP_GGUF_OPS_H
#define HIPEP_GGUF_OPS_H

#include "Qwen4Model.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf {

class Ops {
public:
  // Scratch for products of up to maxRows rows of up to maxK values.
  Ops(hipStream_t stream, int64_t maxRows, int64_t maxK);
  ~Ops();
  Ops(const Ops &) = delete;
  Ops &operator=(const Ops &) = delete;

  hipStream_t stream() const { return stream_; }

  // out [M, N] = act [M, K] * w^T, w [N, K] (GGML's ne = {K, N}).
  void matmul(const float *act, const Tensor &w, float *out, int64_t M);

  // The same, with act already in Q8_1 blocks (q8): a few rows by a packed
  // weight then skip quantizing it again. Otherwise as matmul().
  void matmul(const float *act, const void *q8, const Tensor &w, float *out,
              int64_t M);

  // Q8_1 blocks of act [M, K] into q8 (M * K / 32 * 36 bytes).
  // `integerSums`: for a product that reads every row's block sums as
  // integers (hip_quantize_q8_1_integer_sums).
  void quantize(const float *act, void *q8, int64_t M, int64_t K,
                bool integerSums = false);

  // A device int the custom kernels set when an index is out of range.
  int *errorFlag() const { return errorFlag_; }

private:
  hipStream_t stream_;
  int64_t maxRows_;
  int64_t maxK_;
  void *q8_ = nullptr;
  size_t q8Bytes_ = 0;
  void *mmq_ = nullptr;
  size_t mmqBytes_ = 0;
  int *errorFlag_ = nullptr;
};

// Bytes of M rows of K values in Q8_1 blocks.
inline size_t q8Bytes(int64_t M, int64_t K) {
  return static_cast<size_t>(M) * static_cast<size_t>(K / 32) * 36;
}

} // namespace hipep::gguf

#endif // HIPEP_GGUF_OPS_H
