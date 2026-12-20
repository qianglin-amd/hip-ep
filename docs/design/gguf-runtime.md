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
| `Moe` | the routed experts of many tokens, grouped by expert (`Moe.h`) |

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
router's top `expert_used_count` experts (grouped products for 32 tokens or
more, see below; the K-quant kernels' `hip_kquant_mmq_moe_*` and
`hip_kquant_mul_mat_id_*` for fewer) plus a shared expert gated by a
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
bitmap (equal scores from the lowest pool up, so that the selection repeats
from run to run: scores of exactly zero tie often), and a WMMA kernel attends
over the union of two consecutive tokens' selections and tails, masked per
token, reading the caches in place. A micro-batch whose tokens see at most
the budget's pools runs the dense kernel, which computes the same. The gated
delta rule runs on `hip_gated_delta_net` (chunked over F16 rows for many
tokens); its value heads are reordered at load into that kernel's q/k
pairing.

### Routed experts of many tokens

A route is a (token, slot) pair. For a micro-batch of 32 tokens or more
(`Moe.h`) the routes are bucketed by expert on the device and each expert's
routes cut into records of at most 128. A record is one dense product per
tile of output channels: a workgroup stages the record's activation rows, as
binary16, through shared memory 64 values at a time, while each lane
dequantizes its channel's packed row (Q4_K, Q5_K, Q6_K or IQ4_XS) to binary16
in registers, and WMMA accumulates in binary32. So an expert's weights are
read and decoded once for all of its routes, and the activations are never
quantized. Gate and up share a workgroup, which writes their SwiGLU; the down
product writes each route's row, and one kernel a token sums its routes by
their router weights and adds the gated shared expert.

Two points the kernel depends on:

- Shared memory has 32 banks of four bytes, and the lanes of one instruction
  that read the same bank take turns. A stage's rows are 128 bytes, so the
  sixteen rows a wave reads a chunk of would share four banks; the 16-byte
  chunks of a row are stored XOR-swizzled by the row index so they spread
  over all of them. Stored plainly the products run about four times slower.
- Activation rows and packed weights are loaded a stage ahead of their use,
  and the stage barrier waits on shared memory only, so those loads stay in
  flight across it.

The hidden and projected rows are binary16, saturated; the layer's input and
output stay binary32. Other expert formats, other devices than gfx11 and
smaller micro-batches keep the K-quant kernels' paths.

## Limits

- One sequence at a time; token ids in and logits out (no tokenizer yet).
- The QSA kernel needs gfx11 (wave32 WMMA) and Qwen4's shapes (D 256, 8
  query heads a KV head, pools of 4); a one-token step's sparse attention
  runs two workgroups.
- The grouped expert products need gfx11 as well, expert tensors of Q4_K,
  Q5_K, Q6_K or IQ4_XS (gate and up of one type) and widths that are
  multiples of 256.
- The multi-token prediction block is loaded by nothing yet.
