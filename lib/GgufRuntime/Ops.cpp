/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Ops.h"

#include "HipCheck.h"
#include "Kernels.h"
#include "Step.h"

#include "hip_custom_kernels.h"

#include <algorithm>
#include <stdexcept>

namespace hipep::gguf {

Ops::Ops(hipStream_t stream, int64_t maxRows, int64_t maxK)
    : stream_(stream), maxRows_(maxRows), maxK_(maxK) {
  q8Bytes_ = std::max(q8Bytes(maxRows, maxK),
                      hip_kquant_mmq_scratch_bytes(maxRows, maxK));
  mmqBytes_ = hip_kquant_mmq_scratch_bytes(maxRows, maxK);
  HIPEP_HIP(hipMalloc(&q8_, q8Bytes_));
  HIPEP_HIP(hipMalloc(&mmq_, mmqBytes_));
  HIPEP_HIP(hipMalloc(&errorFlag_, sizeof(int)));
  // On the stream whose kernels raise it: a fill on the null stream is not
  // in that stream's order.
  HIPEP_HIP(hipMemsetAsync(errorFlag_, 0, sizeof(int), stream_));
}

Ops::~Ops() {
  (void)hipFree(q8_);
  (void)hipFree(mmq_);
  (void)hipFree(errorFlag_);
}

void Ops::quantize(const float *act, void *q8, int64_t M, int64_t K,
                   bool integerSums) {
  if (integerSums)
    HIPEP_KERNEL(hip_quantize_q8_1_integer_sums(stream_, act, q8, M, K, 1));
  else
    HIPEP_KERNEL(hip_quantize_q8_1(stream_, act, q8, M, K, 1));
}

void Ops::matmul(const float *act, const void *q8, const Tensor &w, float *out,
                 int64_t M) {
  const int format = kquantFormat(w.type);
  if (q8 && M <= 8 && format >= 0 && !step::reads(w.type, w.ne[0])) {
    HIPEP_KERNEL(hip_kquant_matmul_q8_1(stream_, q8, w.data, out, M, w.ne[1],
                                        w.ne[0], 1, format));
    return;
  }
  matmul(act, w, out, M);
}

void Ops::matmul(const float *act, const Tensor &w, float *out, int64_t M) {
  const int64_t K = w.ne[0];
  const int64_t N = w.ne[1];
  if (M <= 0)
    return;
  if (M > maxRows_ || K > maxK_)
    throw std::runtime_error(
        "a product is larger than the scratch was sized for");
  if (M <= step::kRows && step::reads(w.type, K)) {
    HIPEP_HIP(step::product(stream_, act, w.data, w.type, out, M, N, K));
    return;
  }
  // Rows-first Q8_0 is read by the products of a few rows and by Dense.h's
  // of binary16 rows. Rows that came here as floats - more than a step's,
  // fewer than Dense.h's are made for - go a step's worth at a time.
  if (w.type == kQ8_0Rows && step::reads(w.type, K)) {
    for (int64_t at = 0; at < M; at += step::kRows)
      HIPEP_HIP(step::product(stream_, act + at * K, w.data, w.type,
                              out + at * N, std::min(step::kRows, M - at), N,
                              K));
    return;
  }
  if (w.type == kF32 || w.type == kF16 || w.type == kBF16) {
    HIPEP_HIP(kernels::denseMatmul(stream_, act, w.data, w.type, out, M, N, K));
    return;
  }
  const int format = kquantFormat(w.type);
  if (format < 0)
    throw std::runtime_error("no product reads GGML type " +
                             std::to_string(w.type));
  bool mmq = M > 8 && hip_kquant_mmq_is_supported(M, N, K, 1, format);
  const bool fromQ8 = mmq && hip_kquant_mmq_reads_q8_1(K, format);
  if (mmq && !fromQ8 &&
      reinterpret_cast<uintptr_t>(act) % HIP_KQUANT_MMQ_F32_ALIGNMENT != 0)
    mmq = false;
  if (mmq && fromQ8) {
    quantize(act, q8_, M, K);
    HIPEP_KERNEL(hip_kquant_mmq_from_q8_1(stream_, q8_, mmq_, w.data, out, M, N,
                                          K, 1, format));
  } else if (mmq) {
    HIPEP_KERNEL(
        hip_kquant_mmq_f32(stream_, act, q8_, w.data, out, M, N, K, 1, format));
  } else {
    HIPEP_KERNEL(hip_kquant_matmul(stream_, act, w.data, out, M, N, K, 1,
                                   format, q8_, q8Bytes_));
  }
}

} // namespace hipep::gguf
