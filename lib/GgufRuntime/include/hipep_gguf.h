/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/*
 * hipep_gguf: whole GGUF models run by hip-ep's own runtime
 * (docs/design/gguf-runtime.md), for a host that has the rest of an inference
 * server - tokenizer, sampling, HTTP. The host loads the library at run time
 * and gets one table of functions, hipep_gguf_api().
 *
 * A context holds sequences, each a line of tokens from position 0 on. They
 * share the pages of what they have in common, and are run one at a time. No
 * function is to be called while another call on the same context runs. A
 * function that fails says so by its result and leaves the reason in
 * last_error() of the calling thread.
 */

#ifndef HIPEP_GGUF_H
#define HIPEP_GGUF_H

#include <stdint.h>

#ifdef _WIN32
#ifdef HIPEP_GGUF_BUILD
#define HIPEP_GGUF_API __declspec(dllexport)
#else
#define HIPEP_GGUF_API __declspec(dllimport)
#endif
#else
#define HIPEP_GGUF_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Of this header: the table and what its functions mean. */
#define HIPEP_GGUF_ABI_VERSION 1

typedef struct hipep_gguf_functions {
  int32_t abi_version; /* HIPEP_GGUF_ABI_VERSION of the library */

  /* Why the last call on this thread failed; "" when it did not. */
  const char *(*last_error)(void);

  /* Whether the library runs the model of this file (its first shard) on HIP
   * device `device`: 1, or 0 with the reason. Reads the file's metadata. */
  int32_t (*supports)(const char *path, int32_t device);

  /* The model in device memory, or null. */
  void *(*model_load)(const char *path, int32_t device);
  void (*model_free)(void *model);

  /* A context for sequences of up to n_ctx tokens, `n_seq` of them (ids
   * 0..n_seq - 1), whose prompts run n_batch tokens at a time; or null. With
   * drafts > 0 draft() gives up to that many tokens a call (context_drafts()
   * says how many at most): by the DFlash2 drafter in the file `drafter`, or,
   * with null, by the model's own prediction block. draft_p is the least
   * confidence a draft is given at; negative: the library's. The model
   * outlives its contexts. */
  void *(*context_new)(void *model, int64_t n_ctx, int64_t n_batch,
                       int32_t n_seq, int32_t drafts, const char *drafter,
                       float draft_p);
  void (*context_free)(void *context);
  int32_t (*context_drafts)(void *context);

  /* Runs n tokens at the end of sequence `seq`. The logits of tokens
   * from..n - 1 can then be asked for as rows row..: a batch of several
   * sequences is a call each, its rows numbered on, and row 0 starts a new
   * batch, which ends the last one's rows. The last call's tokens can still
   * be taken back one by one where they are at most context_drafts() + 1
   * (seq_rm()), until another call runs or reads a sequence.
   * 0, 1 where the context has no room for them, or -1. */
  int32_t (*decode)(void *context, int32_t seq, const int32_t *tokens,
                    int64_t n, int64_t from, int64_t row);
  /* The token of the row's largest logit, the first of equals; -1 where only
   * the logits tell. */
  int32_t (*greedy)(void *context, int64_t row);
  /* The logits of the batch's rows, one after another, until the next
   * decode(); null on failure. The first call of a batch computes them. */
  const float *(*logits)(void *context);

  /* Drafts after `token`, which follows sequence `seq` and is not part of it
   * yet: at most `most`, into out. Their count, 0 where there are none to
   * give - also of a sequence that is not the last one run -, or -1. */
  int32_t (*draft)(void *context, int32_t seq, int32_t token, int32_t most,
                   int32_t *out);

  /* Sequence memory. Positions p0..p1 - 1; p0 < 0: from the start, p1 < 0:
   * to the end. */
  /* 1, or 0 where the sequence cannot be cut there: it can be dropped whole,
   * and cut within the last decode() call's tokens. */
  int32_t (*seq_rm)(void *context, int32_t seq, int64_t p0, int64_t p1);
  /* dst becomes src, whole, their pages shared. 1, or 0. */
  int32_t (*seq_copy)(void *context, int32_t src, int32_t dst);
  /* The sequence's tokens. */
  int64_t (*seq_length)(void *context, int32_t seq);

  /* A sequence's bytes. With `whole` 0 they are the states of its end alone:
   * read into a sequence that begins with the same tokens and is as long or
   * longer, they take it back to there. Else they are all of it.
   * Bytes written or needed, 0 on failure; state_set(): 1, or 0. */
  int64_t (*state_size)(void *context, int32_t seq, int32_t whole);
  int64_t (*state_get)(void *context, int32_t seq, int32_t whole, void *to,
                       int64_t size);
  int32_t (*state_set)(void *context, int32_t seq, const void *from,
                       int64_t size);
} hipep_gguf_functions;

/* The library's functions; null where it is of another ABI than asked for. */
HIPEP_GGUF_API const hipep_gguf_functions *hipep_gguf_api(int32_t abi_version);

#ifdef __cplusplus
}
#endif

#endif /* HIPEP_GGUF_H */
