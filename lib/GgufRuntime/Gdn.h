/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The gated delta rule over many rows: the chunked form of the kernel
// library (hip_gated_delta_net), with what a chunk computes apart from the
// state made once by a launch of its own. Same sums in the same order, so
// the same output and state bit for bit.

#ifndef HIPEP_GGUF_GDN_H
#define HIPEP_GGUF_GDN_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::gdn {

// Whether rule() runs n rows of these shapes on this device: where the
// library runs its chunked kernel, and what that computes.
bool chunks(int64_t n, int64_t headsQk, int64_t headsV, int64_t headDim);

// Binary16 values of rule()'s `prep` for n rows.
int64_t prepValues(int64_t n, int64_t headsV);

// hip_gated_delta_net's packed form for one request of n rows that chunks()
// holds for: qkv [n, (2 headsQk + headsV) headDim] and out [n, headsV,
// headDim] binary16, decay and beta [n, headsV], the state [headsV, headDim,
// headDim]; `state` may be `stateOut`. `prep` is scratch of prepValues(n,
// headsV) values. Clears HIP's last error before its launches and returns
// hipGetLastError() after them.
hipError_t rule(hipStream_t s, const void *qkv, const float *decay,
                const float *beta, const float *state, const float *aLog,
                const float *dtBias, void *prep, void *out, float *stateOut,
                int64_t n, int64_t headsQk, int64_t headsV, int64_t headDim,
                float scale);

} // namespace hipep::gguf::gdn

#endif // HIPEP_GGUF_GDN_H
