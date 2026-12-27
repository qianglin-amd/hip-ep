/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The routed experts of the few rows of a one-token step or of a drafted
// round's pass, in the way of Step.h: each thread holds 64 values of one
// expert's weight row, issues their loads together, and multiplies the row
// of the token that was routed to the expert, F32 as it is.
//
// Every product is of one token and one of its experts: a token of a pass has
// the result it has alone. Each launcher clears HIP's last error before its
// launch and returns hipGetLastError() after it.

#ifndef HIPEP_GGUF_STEPMOE_H
#define HIPEP_GGUF_STEPMOE_H

#include <hip/hip_runtime.h>

#include <cstdint>

namespace hipep::gguf::step {

// Whether route(), expertSwiglu() and expertDown() run a layer of `experts`
// experts, k a token, whose gate and up weights [F, E] are of one GGML type
// and whose down weights [E, F] of another.
bool routes(uint32_t gateUpType, uint32_t downType, int64_t experts, int64_t k,
            int64_t E, int64_t F);

// Each token's k experts by router logits [T, experts], largest first, and
// their weights: the softmax over all experts, the picked ones' normalized to
// sum to one, times `scale` unless it is 0. ids and weights [T, k]. Also the
// shared expert's gate [T]: the sigmoid of x [T, E] times sharedGate [E].
hipError_t route(hipStream_t s, const float *logits, const float *x,
                 const float *sharedGate, int32_t *ids, float *weights,
                 float *gate, int64_t T, int64_t experts, int64_t k, int64_t E,
                 float scale);

// hidden [T, k, F] = SiLU(x gate_e^T) * (x up_e^T) for x [T, E] and the
// token's experts e = ids [T, k]; gate and up hold every expert's [F, E].
hipError_t expertSwiglu(hipStream_t s, const float *x, const void *gate,
                        const void *up, uint32_t type, const int32_t *ids,
                        float *hidden, int64_t T, int64_t k, int64_t F,
                        int64_t E);

// parts [T, k, E] = weights [T, k] times hidden [T, k, F] * down_e^T, an
// expert at a time; down holds every expert's [E, F]. A token's output is the
// sum of its k parts (Step.h's product() adds them to a product of its own).
hipError_t expertDown(hipStream_t s, const float *hidden, const void *down,
                      uint32_t type, const int32_t *ids, const float *weights,
                      float *parts, int64_t T, int64_t k, int64_t E, int64_t F);

// A layer of one token in one launch: the router's product, route(),
// expertSwiglu(), expertDown(), and the shared expert's swiglu() and
// product() with the experts' parts as terms (Step.h), each value the one
// those leave. What a launch takes is mostly what its weights' bytes take to
// arrive; between launches nothing is on its way, so the stages are blocks
// of one launch, and a block that reads another stage's output has its own
// weights coming while it waits for that.
struct Block {
  const float *x;                  // [E]
  const void *router;              // [experts, E], F32 or BF16
  const float *sharedGate;         // [E]
  const void *gate, *up;           // every expert's [F, E]
  const void *down;                // every expert's [E, F]
  const void *sharedIn, *sharedUp; // the shared expert's [Fs, E], Q8_0
  const void *sharedDown;          // [E, Fs], Q8_0
  // What the stages leave, as their launchers do.
  float *logits;       // [experts]
  int32_t *ids;        // [k]
  float *weights;      // [k]
  float *gain;         // [1]
  float *hidden;       // [k, F]
  float *parts;        // [k, E]
  float *sharedHidden; // [Fs]
  float *out;          // [E]: the layer's
  int32_t *counts;     // [k + 2]: the launch's own
};

// Whether block() runs a layer of these weight types and sizes.
bool blocks(uint32_t routerType, uint32_t sharedType, uint32_t sharedDownType,
            uint32_t gateUpType, uint32_t downType, int64_t experts, int64_t k,
            int64_t E, int64_t F, int64_t Fs);

// What a block() adds to its count.
int64_t blockCount(int64_t experts, int64_t E, int64_t Fs);

// `done` is device memory that counts the blocks of launches like this one
// as they end, and `base` what it holds when this launch starts: its blocks
// wait for each other by it. Should blocks start in another order than the
// launch relies on, *late is set to 1 and what is left is not the layer's.
hipError_t block(hipStream_t s, const Block &at, uint32_t routerType,
                 uint32_t gateUpType, uint32_t downType, int32_t *done,
                 int64_t base, int32_t *late, int64_t experts, int64_t k,
                 int64_t E, int64_t F, int64_t Fs, float scale);

} // namespace hipep::gguf::step

#endif // HIPEP_GGUF_STEPMOE_H
