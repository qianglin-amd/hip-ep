<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# hipep-gguf: a standalone GGUF runtime

hipep-gguf loads a GGUF model into device memory and runs it with a runtime
of its own: no compiler, no graph capture of llama.cpp's splits, no llama.cpp.
The model's forward pass is written per architecture in C++, its weights are
read in place as GGUF stores them, and the work runs on hip-ep's custom
kernels plus a few of the runtime's own. It is a second path beside
[the ggml backend](ggml-backend.md), which compiles the splits llama.cpp hands
it; the two share the K-quant, Q8_1 and token-major GQA kernels.

The first architecture is Qwen4's mixture of experts (`qwen4exp`).

## Building and running

```bash
python build.py --cmake_extra_defines HIPDNN_EP_BUILD_GGML=ON \
                --cmake_extra_defines HIPDNN_EP_BUILD_GGUF_RUNTIME=ON
```

| Option | Default | |
|---|---|---|
| `HIPDNN_EP_BUILD_GGUF_RUNTIME` | OFF | `lib/GgufRuntime` (`hipep_gguf`) and `tools/hipep-gguf`; needs `HIPDNN_EP_BUILD_GGML` (its kernels) and the real runtime |

The library and the tool are compiled by hipcc for the first of
`HIP_ARCHITECTURES` and link `custom_kernels_<arch>`; the tool needs that
library and the HIP runtime on the path.

```bash
hipep-gguf info     -m model-00001-of-00002.gguf
hipep-gguf generate -m model.gguf --tokens 760,6722,314 [-n 32] [-c 4096]
hipep-gguf bench    -m model.gguf [-p 512] [-n 128] [-r 3]
hipep-gguf kld      -m model.gguf --base base.kld [--chunks N] [-b 512]
```

A split model is opened by its first shard; the others are found by name.
`kld` reads the log-probabilities `llama-perplexity --kl-divergence-base`
wrote (the tokens are in the file, so no tokenizer is involved) and compares
this runtime's against them as `llama-perplexity --kl-divergence` does; `-b`
sets the micro-batch, so `-b 1` checks the one-token path.

| Environment | |
|---|---|
| `HIPEP_GGUF_GRAPH=0` | launch the one-token step's kernels each step instead of replaying its HIP graph |
| `HIPEP_GGUF_PROFILE=1` | time each stage on the device (event pairs; no graph); `bench` prints a prefill and a decode breakdown |

## Layout

| | |
|---|---|
| `GgufFile` | GGUF metadata and tensor table over every shard, memory-mapped |
| `Qwen4Model` | hyperparameters; each shard's data section uploaded as one allocation, tensors views of it |
| `Qwen4Engine` | one sequence: its caches and the forward pass over micro-batches |
| `Ops` | products by a weight: packed blocks by the K-quant kernels (MMVQ for up to 8 rows, MMQ for more), dense F32/F16/BF16 by the runtime's own GEMV or tiled kernel |
| `Kernels` | the runtime's own kernels (`Kernels.h` lists them) |

## The forward pass

A layer keeps `hc` residual streams (hyper-connections) in place of layer
norms. Before its token mixer and before its feed-forward a mixer narrows them
to one row: a grouped RMSNorm, a low-rank product (its last `hc` columns the
weights the block output is added back with), a gate product and a sigmoid-
gated mean over the streams. The token mixer is a gated delta rule (depthwise
causal convolution, L2-normed q and k, `hip_gated_delta_net_ggml`, a
sigmoid-gated RMSNorm) or full attention (q with a per-head gate, per-head
RMSNorm, rotary embedding of the first `rope.dimension_count` values, an F16
token-major cache, `hip_token_major_gqa`). The feed-forward is a softmax
router's top `expert_used_count` experts (`hip_kquant_mmq_moe_*` for many
tokens, `hip_kquant_mul_mat_id_*` for a few) plus a shared expert gated by a
sigmoid of one dot product. One layer first adds PLE, n-gram hash embeddings:
the hashes are computed on the host from the sequence's tokens, the rows
gathered from the packed table, and a gated value and its dilated causal
convolution added to every stream. The final mixer is the output norm.

What a step reads from the host (its position, tokens and PLE rows) is staged
in pinned memory and copied into device memory ahead of the work. Every
position-dependent kernel reads the position from there, and one-token
attention reads the cache's whole window, bounded on the device by the row it
wrote; so the one-token step is captured once as a HIP graph and replayed at
every position. A few tokens' hyper-connection products read their Q8_0
weights in place with their epilogues fused, and the activation the
projections of a token mixer share is quantized to Q8_1 once.

Full attention follows Qwen4's sparse selection (QSA, `Qsa.h`): the raw
indexer keys and the pooled keys of complete pools are kept per layer, each
token scores its visible pools, a radix select keeps the budget's best as a
bitmap, and a WMMA kernel attends over the union of two consecutive tokens'
selections and tails, masked per token, reading the caches in place. A
micro-batch whose tokens see at most the budget's pools runs the dense
kernel, which computes the same. The gated delta rule runs on
`hip_gated_delta_net` (chunked over F16 rows for many tokens); its value
heads are reordered at load into that kernel's q/k pairing.

## Limits

- One sequence at a time; token ids in and logits out (no tokenizer yet).
- The QSA kernel needs gfx11 (wave32 WMMA) and Qwen4's shapes (D 256, 8
  query heads a KV head, pools of 4); a one-token step's sparse attention
  runs two workgroups.
- The multi-token prediction block is loaded by nothing yet.
