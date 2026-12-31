<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# hipep-gguf: a standalone GGUF runtime

hipep-gguf loads a GGUF model into device memory and runs it with a runtime
of its own: no compiler, no graph capture of llama.cpp's splits, no llama.cpp.
The model's forward pass is written per architecture in C++, its weights are
read in place as GGUF stores them (but for
[what the load prepares](#weights-prepared-at-load)), and the work runs on hip-ep's custom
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
| `HIPDNN_EP_BUILD_GGUF_RUNTIME` | OFF | `lib/GgufRuntime` (`hipep_gguf`, and the library a host loads) and `tools/hipep-gguf`; needs `HIPDNN_EP_BUILD_GGML` (its kernels) and the real runtime |

The library and the tool are compiled by hipcc for the first of
`HIP_ARCHITECTURES` and link `custom_kernels_<arch>`; the tool needs that
library and the HIP runtime on the path.

```bash
hipep-gguf info     -m model-00001-of-00002.gguf
hipep-gguf generate -m model.gguf --tokens 760,6722,314 | --prompt ids.txt
                    [-n 32] [-c 4096] [--kv-page 4096] [-b N]
                    [--draft 7 | --drafter drafter.gguf [--drafter-auto]]
                    [--branch a.txt,b.txt [--turn 8] [--check]]
hipep-gguf bench    -m model.gguf [-p 512] [-n 128] [-r 3] [-b N] [--prompt ids.txt]
                    [-c N] [--kv-page 4096]
                    [--draft 7 | --drafter drafter.gguf [--drafter-auto]] [--check]
                    [--pick-exact | --logits]
hipep-gguf kld      -m model.gguf --base base.kld [--chunks N] [-b 512]
```

`--draft N` decodes with the model's multi-token prediction block, up to N
drafted tokens a round, at most 7 (see
[Drafted generation](#drafted-generation)); `--draft-p P` sets the confidence
a draft is run at, `--draft-more P` and `--draft-more-step S` the confidence
the block drafts on after, and `--draft-exact` picks drafts with the output
head itself. `--drafter F` takes the drafts from a DFlash2 drafter instead, a
GGUF file of its own (see
[Drafts from a DFlash2 drafter](#drafts-from-a-dflash2-drafter)); `--draft`
then defaults to 7, and `--drafter-auto` keeps the MTP block drafting beside
it, each where it gives more ([Drafts from both](#drafts-from-both)).
`bench --check` also decodes the same tokens without
drafts: the drafted sequence must be that one, and the distribution after it
the same. It reports where they part if they do, and by how much the
undrafted pick led there.

Without drafts `bench` and `generate` decode by `Qwen4Engine::greedy()`,
whose step leaves its pick and reads no logits back; the pick is made through
a sketch of the output head (see
[The few rows of a step](#the-few-rows-of-a-step)). `--pick-exact` makes it,
a round's picks and a DFlash2 drafter's candidates by a pass over the head
instead, and `--logits` copies a step's logits to the host, which picks.
`bench --check` then compares the steps' picks with those made from their
logits.

`-c N` is the context, the positions a sequence may come to hold, and
`--kv-page N` the positions a page of its caches holds (see
[The caches in pages](#the-caches-in-pages)); both commands end by reporting
how many pages the sequence mapped.

`generate --branch a.txt,b.txt` runs the prompt once and goes on from it as
several sequences, one for each file of token ids: that file's ids follow the
prompt, and the sequences decode in turns of `--turn` steps (or rounds of
drafts), each printed on a line of its own. They hold the pages of the
prompt's caches together (see
[Sequences that share pages](#sequences-that-share-pages)). With `--check`
each is then run alone from an empty context: its tokens, the logits its first
one is picked from and, without drafts, those after its last must be the same
bit for bit, or the command fails.

The same runtime is a library too, `hipep_gguf.dll` / `libhipep_gguf.so`,
which `llama-server` runs a model by: see
[Behind llama.cpp](#behind-llamacpp).

A split model is opened by its first shard; the others are found by name.
`kld` reads the log-probabilities `llama-perplexity --kl-divergence-base`
wrote (the tokens are in the file, so no tokenizer is involved) and compares
this runtime's against them as `llama-perplexity --kl-divergence` does; `-b`
sets the micro-batch, so `-b 1` checks the one-token path.

`bench` prefills made-up token ids, or the first `-p` ids of `--prompt`, a
text file of decimal ids as `llama-tokenize --ids` prints: what sparse
attention selects, and so its cost, follows the tokens, and real text selects
far more alike from token to token than made-up ids do. `generate` takes its
prompt from `--tokens` or from all of such a file. Without `-b` the prompt is
one micro-batch: of `bench` always, of `generate` where about a mebibyte a
row fits in six tenths of the device's free memory, and halved until it does
otherwise. A larger micro-batch reads the expert weights fewer times a token
and is faster for it, at the cost of activation buffers that grow with it: a
prompt of 32768 tokens takes about a third longer 512 tokens at a time than
at once.

| Environment | |
|---|---|
| `HIPEP_GGUF_GRAPH=0` | launch the one-token step's kernels each step instead of replaying its HIP graph |
| `HIPEP_GGUF_PROFILE=1` | time each stage on the device (event pairs; no graph); `bench` prints a prefill and a decode breakdown |
| `HIPEP_GGUF_PROFILE=2` | the same breakdown with the stream synchronized at both ends of a stage and the stage timed on the host |

Event pairs cost almost nothing, but the device works ahead of them: a stage
that ends in a large write is charged little, and the next one pays for the
lines it evicts. Mode 2 attributes the time to the stage that caused it, for
a few percent more in total, and is the one to decide by.

## Layout

| | |
|---|---|
| `GgufFile` | GGUF metadata and tensor table over every shard, memory-mapped |
| `Qwen4Model` | hyperparameters; each shard's data section uploaded as one allocation, tensors views of it |
| `Qwen4Engine` | one sequence: its caches and the forward pass over micro-batches |
| `Qwen4Sequence.cpp` | sequences put aside and taken up again (`save()`, `restore()`), and their bytes on the host (`exportState()`, `importState()`) |
| `Qwen4Serve.cpp` | passes for a host that picks the tokens itself (`push()`, `keep()`, `draft()`) |
| `include/hipep_gguf.h`, `Api.cpp` | the runtime as a library: a table of C functions over a context of several sequences |
| `KvPages`, `KvPageRows.h` | the caches' pages: a sequence's pages, shared or its own, and the table of their addresses, and the device code that finds a row through it |
| `DevicePool` | equal blocks of device memory with any number of owners each: the pages, and the saved sequences' states |
| `Ops` | products by a weight: up to 8 rows by `Step` where it reads the weight; packed blocks by the K-quant kernels (MMVQ for up to 8 rows, MMQ for more), dense F32/F16/BF16 by the runtime's own GEMV or tiled kernel |
| `Kernels` | the runtime's own kernels (`Kernels.h` lists them) |
| `Moe` | the routed experts of many tokens, grouped by expert (`Moe.h`) |
| `Dense` | products of many tokens by a dense weight and the hyper-connection mixer built on them (`Dense.h`) |
| `WmmaProduct.h` | the device code `Moe` and `Dense` share: a block of rows staged through shared memory against weight rows dequantized in registers |
| `Gdn` | the gated delta rule of many rows: the kernel library's chunked rule, with what a chunk computes apart from the state made once (`Gdn.h`) |
| `Qsa` | sparse attention: pooled keys, scores, selection and the attention kernel (`Qsa.h`) |
| `Step`, `StepWeights.h` | products of the few rows of a one-token step or a round's pass by a dense weight read in place (`Step.h`) |
| `StepMoe`, `StepQuants.h` | the routed experts of those rows, and a one-token layer's feed-forward as one launch (`StepMoe.h`) |
| `StepGdn` | their gated delta rule over a state that is read and not written (`StepGdn.h`) |
| `HeadPick` | the token of a row's largest logit, or the tokens of its largest few, through a sketch of the output head (`HeadPick.h`) |
| `Qwen4Draft.cpp`, `Draft` | drafted generation: the MTP block's passes, the speculative pass and its commit, and their kernels (`Draft.h`) |
| `Dflash2Model`, `Qwen4Dflash2.cpp`, `Dflash2` | a DFlash2 drafter: its file, its pass over a block of drafts, and that pass's kernels (`Dflash2.h`) |

### Weights prepared at load

A tensor is a view of its shard's allocation, and most are read as the file
holds them. A few are rewritten once, where they lie, into what their kernels
read best (`Qwen4Model::bindBlock`):

- The gated delta rule's value heads are reordered into
  `hip_gated_delta_net`'s q/k pairing, everywhere a value head's rows or
  columns are.
- A convolution kernel stored as F16 is widened to F32, and the MTP block's
  `eh_proj` is cut into its embedding's columns and a stream's.
- The router (`ffn_gate_inp`, F32) is packed to BF16 when every one of its
  values fits - the low half of each word is zero, as a weight trained in
  BF16 and stored wide is. The values are the same, so every product is bit
  for bit what it was, in half the bytes: a megabyte less of a layer's
  weights for a pass to read.
- The large Q8_0 projections - the delta rule's `attn_qkv_gate` and
  `ssm_out`, attention's `attn_q`, `attn_k`, `attn_v` and `attn_output` -
  are re-laid row by row (`rowsFirst`, `kQ8_0Rows`). GGUF keeps a row as
  34-byte blocks, a scale and its 32 values; re-laid, a row is all its
  values and then all its scales, in the same bytes at the same place. The
  32 values a step's thread holds are then 32 bytes at a 32-byte place of
  the row, and the 64 of a prefill stage 64 at a 64-byte place, where a
  block's lie two bytes past a multiple of 34. The values and their order
  are the same, so every product is bit for bit what it was. Only the
  steps' products and the dense products of many tokens read the layout;
  the K-quant kernels do not, so a product of 9 to 31 rows of such a weight
  is the steps', eight rows at a time. The smaller Q8_0 weights (the
  mixers', the shared expert's) gain nothing from it and stay as they are.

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

Nothing reads what the last layer makes of a row but that row's logits, and
the MTP block where it drafts. A pass of 1024 rows or more that is asked for
its last row's logits at most, a prompt's micro-batch, therefore stops the
other rows at that layer's caches (`Qwen4Engine::lastRow()`): they leave
their keys and values, as the rows the MTP block only caches do, and the
last row goes on alone as a step at its own position. That is the layer's
attention, mixer and experts saved for all rows but one, about 3 % of a long
prompt's prefill. The last row's logits are then the step path's, which
agree with the pass's as two paths over the same weights do (a KL divergence
of 2e-7 at 32768 tokens); shorter passes, and passes asked for more rows
(`kld`, a drafted round), run as before.

What a step reads from the host (its position, tokens and PLE rows) is staged
in pinned memory and copied into device memory ahead of the work. Every
position-dependent kernel reads the position from there, and one-token
attention reads the cache's whole window, bounded on the device by the row it
wrote; so the one-token step is captured once as a HIP graph and replayed at
every position. A step, and a pass of up to eight rows, run on kernels of
their own (see [The few rows of a step](#the-few-rows-of-a-step)).

Full attention follows Qwen4's sparse selection (QSA, `Qsa.h`): the raw
indexer keys and the pooled keys of complete pools are kept per layer, each
token scores its visible pools, a radix select keeps the budget's best as a
bitmap (equal scores from the lowest pool up, so that the selection repeats
from run to run: scores of exactly zero tie often), and a WMMA kernel attends
over the union of two consecutive tokens' selections and tails, masked per
token, reading the caches in place (see below). A micro-batch whose tokens
see at most the budget's pools runs the dense kernel, which computes the
same. The gated
delta rule runs on `hip_gated_delta_net`, and for many tokens on the
runtime's launches of that kernel's chunked rule over F16 rows (`Gdn.h`, see
[The delta rule of many tokens](#the-delta-rule-of-many-tokens)); its value
heads are reordered at load into that kernel's q/k pairing.

### The caches in pages

What a sequence keeps for each position - every attention layer's keys and
values, the indexer's raw keys, and per pool its pooled key and the values
again pool-major - is not held in allocations of the whole context. It lies
in pages (`KvPages`): a page holds a fixed count of positions, 4096 unless
`--kv-page` says otherwise (a power of two), and is one allocation with those
positions' rows of every cache of every attention layer, the MTP block's
among them: about 39 KiB a position for Qwen4-35B, 156.8 MiB a page.

A page is mapped when the sequence first comes within a round's rows of it
(`Qwen4Engine::reservePages`, called before the work that writes the page is
queued), so a context costs the memory of the positions a sequence has
reached, not of those it may reach: a context of 262144 positions starts as
one page where it would otherwise be 10 GiB of caches before the first token.
`reset()` zeroes the pages the last sequence reached and keeps them mapped,
but for those a saved sequence holds too, which it lets go of.

The pages' addresses are a table in device memory, and that table is all a
kernel knows of where the caches are. A kernel that goes by position - the
caches' writers, the pools, the scores, sparse attention - is handed a cache
as `PagedRows`: the table, the cache's byte offset in a page and the page's
shift. It finds row `r` at `table[r >> shift] + offset` plus the row's place
in the page (`KvPageRows.h`), one more load a row from a table that stays in
the cache. A cache indexed by pool has the shift less the pool's, so a
pool's cells are always in one page, and a page holds whole blocks of the
pools a workgroup of the scores walks. Which memory holds a range of a
sequence is therefore the host's to decide, an entry at a time.

That load stands between a kernel and the rows its pools name. The WMMA
attention kernel reads the caches a step of four pools at a time, and a pass
of a few rows is a few workgroups, each waiting on its loads in turn: a step
that looks its own rows up is a load's latency longer, 16 % of the kernel.
So a pass's workgroups look up the pages of the next step's rows while they
work on this one's (`attendPairKernel<true>`), and are as fast as they were
without pages. A micro-batch's grid fills the device; it is not latency that
holds it but what its waves keep in registers, and there a step looks its
own rows up (`attendPairKernel<false>`): looking ahead is 5 % slower for
such a grid. A copy of the table in the workgroup's shared memory was slower
than either for both.

Dense attention is the one reader that takes a cache as a run of memory:
`hip_token_major_gqa` reads a window in place. It is only run for tokens
that see at most the budget's pools - the first 2051 positions of Qwen4-35B
- so a page is never smaller than that window, and the first page is where
the kernel reads it. Its window is the first page's rows whatever the
context (all of a context shorter than a page, which allocates its own rows
only), so a context of a page or more computes what any other does. A model
without QSA attends densely throughout and has one page of the whole
context.

A new page is zeroed, and the table copied, on the engine's stream. Every
fill of the engine's is: the stream is non-blocking, so it does not wait for
the null stream, and `hipMemset` queues its fill there without waiting for
it either. Such a fill lands when the null stream is next waited for, on
whatever the engine's stream has written by then; only work on the engine's
own stream is in its order.

What paging costs is those loads. A prompt of 32768 tokens over nine pages
decodes, drafted or not, within the percent that two runs differ by, and to
the same tokens; its prefill's sparse attention is 4 % slower, 0.4 % of the
prefill.

### Sequences that share pages

`Qwen4Engine::save()` puts the sequence aside as it stands and `restore()`
makes a saved one the engine's again, any number of times: a prompt that
several sequences begin with is run once, a conversation goes back to the
turn before, and several sequences are held at once and decoded in turns.

What is in pages is shared, not copied. A page is a block of a `DevicePool`
with any number of owners, and a saved sequence is one of them for each page
of its positions. Nothing writes to a sequence before its last position, so
only the page that position is in can be written by two that share it:
`reservePages()`, which every pass goes through before its work is queued,
gives the sequence a copy of each such page that it is not the only owner of
(`KvPages::own`). A sequence that starts on a page's boundary copies none. The
table then changes under work that may still be queued, so a call that
changes an entry, and does not only add one, waits for the stream first. A
page goes back to the pool when its last owner lets go of it.

The rest of a sequence is of its last position alone and is copied by both
calls: the delta rules' states with the terms their logs hold, the convolution
windows, PLE's window, the streams the MTP block's next row reads, and the
rows of a DFlash2 drafter's caches (which are not paged) its next block sees -
up to 75 MiB, 10 more with a drafter. The logs are copied, not folded into the
states, so a sequence folds where it would have. These states are why a
sequence can go on only from where it was saved: its pages could be cut at any
position, but not its states. Drafts that were pending are not saved; they are
made again.

A graph of a step that attends densely holds the first page's address, not
the table's. Steps of a sequence with another first page are launched one by
one, which takes as long.

Measured with Qwen4-35B: after a prompt of 32768 tokens (8.6 s), three
sequences of 42 to 51 tokens of their own have their first token in 74 to 82
ms each, over eleven pages where three contexts of their own would be 27. A
switch, both copies and the wait for them, takes 2 ms. The drafts kept are the
same with a switch every round as with none.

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

The hidden and projected rows are binary16, saturated, as are the rows the
experts read and the block's output the combine writes. Other expert
formats, other devices than gfx11 and smaller micro-batches keep the K-quant
kernels' paths.

### Dense products of many tokens

For 32 tokens or more every other product takes the same block (`Dense.h`,
`WmmaProduct.h`): the rows are binary16 - the mixers, the gated norms and the
shared expert write them so - and a lane dequantizes its Q8_0, F32 or BF16
weight row as it goes. Nothing is quantized to Q8_1 and no F32 copy of the
rows is read.

Memory decides the rest. Data a kernel reads again while it is near (a few
tens of megabytes) costs a fraction of what a pass through memory does, and a
stage that follows a large write pays for evicting it. So:

- Blocks run in the grid's x order, and a pass along x reads one operand
  whole. A product gives that pass to the rows and their results while these
  stay near, so the weight is read once, and to the weight otherwise.
- A mixer runs with the post-mix before it, a few hundred rows at a time:
  add the block's output to the streams, norm them, the low-rank product, the
  gate product and the mix (`dense::mixerStep`). The normed streams of that
  many rows are read three times while they are near and never reach memory;
  only the streams themselves pass through it, once.
- The streams are the largest rows a layer moves, and every block reads and
  writes all of them. Between two such mixers they are kept in half the
  bytes: each stream's row over its RMS, as binary16, and the RMS. The norm
  needs that RMS anyway, and a row over its RMS is at most sqrt(E), so the
  magnitude of a stream never meets binary16's range. A stage that reads the
  streams as F32 (PLE, the output norm, a mixer of few tokens) has them
  written back first.
- What else passes through memory between two stages is binary16 as well:
  the mix, a block's output, the shared expert's output and the delta rule's
  fused projection. The F32 copy of the mix or of a block's output is made
  only for a kernel that reads F32 (a weight type the dense product does not
  take).
- The delta rule's convolution, the rule and its gated norm run 1024 rows at
  a time between the two projections, so the rule reads the convolution's
  output, and the norm the rule's, while they are near. The steps are whole
  chunks of the chunked rule, which therefore computes what it would over
  the micro-batch at once.
- PLE's stages after its projections (three norms, the gate, the
  convolution and the sum into the streams) run 128 rows at a time for the
  same reason: of what they read and write, only the keys, the values and
  the streams pass through memory, once. Its convolution takes a thread a
  value where a step's rows cover its state, as the delta rule's does, and
  a thread a channel for fewer rows or a speculative pass; the outputs and
  the state are the same bit for bit either way. Together that is less than
  half the time of whole micro-batches a stage.
- The low-rank product has few weight rows and many K values, so whole-K
  blocks of a few hundred rows would be few and long. It is cut along K into
  blocks whose partial sums meet in memory; the columns past the low rank
  (the streams' injection weights) are four dot products a token, computed
  apart rather than as a third tile of weight rows.
- Cut so, a step's low-rank product is still 48 blocks where the device
  runs 80 such blocks at a time, and the launches of a stream run one after
  another: the device is part idle for as long as those blocks last. Its
  throughput grows with the waves in flight well past one a SIMD - a kernel
  of plain arithmetic gets from 40 blocks of 256 threads two thirds of what
  it gets from 160, and from 80 nine tenths. Smaller blocks, or more rows a
  step, cost more than they fill. The post-mix leaves the device part idle
  too, waiting for memory. So one launch (`hcMixKernel`) holds blocks of all
  three stages, each over rows of its own: the post-mix of one step, the
  low-rank product of the step before it and the gate product of the step
  before that - the same blocks, side by side, the post-mix rows of the grid
  between the products'. The normed streams of three steps of 256 rows are
  kept in turn for it. What follows the low-rank blocks (their sums, the
  injection weights) is one more launch. The chain takes a fifth less than
  with a launch a stage, and a prefill of 32K tokens 3 % less.
- A kernel that only waits for memory can have too many waves in flight. A
  SIMD holds as many waves of a kernel as fit its registers, so a small
  kernel takes every wave place of the device. The MoE block's combine
  (`moe::combine`), which reads eleven rows a token, ran a sixth slower so
  than with half to seven eighths of the places taken; it names a register
  it has no use for, which leaves a SIMD ten of its waves, and reads as fast
  as memory gives. The other small kernels of a pass (norms, routing, the
  selection of pools) spend their time on arithmetic: fewer waves did
  nothing for them or slowed them.
- A launch's blocks start in the order of its grid, x first, and the blocks
  in flight together share what they fetch: a row's pages are looked up
  once, and what one block has read is near for the next. So a grid's x is
  the index whose neighbours read the same rows. The sparse attention's
  blocks are a group of tokens and a key head; with a group's heads along x
  (they read the same rows of both caches) a 32K prefill's attention takes
  a fifth less than with a head's groups there. The norm and rotation of
  the heads takes a fifth less with a token's heads along x, and the delta
  rule's steps a tenth less with a chunk's q/k heads along x in the launch
  that prepares its chunks. Together a prefill of 32K tokens takes 3.6 %
  less. Where a block's rows are its own (PLE's gate, the pooled values)
  the order makes no difference. A dense product orders its blocks by the
  same rule (`launchProduct`).
- Rows that several weights read are fetched for all of them by one launch
  (`dense::products`): the delta rule's fused projection with the weight of
  its decay and write strength; an attention layer's query, key and value
  projections with the indexer's two; the router with the shared expert's
  SwiGLU. A weight of few rows has little to compute and the rows to wait
  for - no product of 32K rows takes less than 2.3 ms, and the router's
  took 2.5, of which 0.8 is arithmetic - so beside the blocks of a larger
  weight, which fetch the rows anyway, it costs its arithmetic only. A
  block is the one it is in a launch of its own, so the results are the
  same bit for bit. Every 128 rows of such a launch read all of its
  weights, which must stay near together (`dense::fuses`): PLE's two
  projections, 42 MB of binary16, took half as long again in one launch and
  keep a launch each. A prefill of 32K or of 2048 tokens takes 2 % less,
  one of 8K or of 512 tokens 4 %.
- The head computes logits 512 rows at a time, and the dense attention's
  mask holds only the rows that kernel can be asked for, so neither grows
  with the micro-batch.
- A re-laid Q8_0 row (`Q80Rows`, see
  [Weights prepared at load](#weights-prepared-at-load)) gives a stage its
  64 values as one run of 64 bytes, and the projections' products of
  thousands of rows take 5 to 11 % less than over GGUF's blocks. Its
  scales are loaded a block of 256 values at a time, ahead of the block,
  as a K-quant's are. Loaded a stage at a time they are a second place of
  every weight row that each stage returns to, and a product whose weight
  streams from memory - a short prompt's `attn_qkv_gate`, whose rows are
  near - then takes a fifth longer than over blocks; loaded a block at a
  time it is within 4 % of that and the other projections are ahead.
- An unquantized weight (F32, BF16) costs a lane more to turn into binary16
  than the product it feeds: a value at a time, at every read. The few such
  weights a micro-batch's products read - the router, PLE's two projections
  and the indexer's two - are therefore written once, when the engine is
  made, as the binary16 those products make of them (`dense::halfCopy`, the
  decoders' own conversion), and the products read the copies: the same
  values, so the same sums bit for bit, with PLE's projections in half the
  time and the router's and the indexer's in two thirds to three quarters
  of it. The copies take about 110 MB for this model and exist only where
  micro-batches reach the grouped path; a step's products read the weights
  as they are.

### The delta rule of many tokens

Sixteen rows or more go through the rule a chunk of 32 at a time, as the
kernel library's chunked kernel takes them. With `G` the running sum of a
chunk's log decays and `S` the state before it,

```text
A = strictLower(beta_i e^(G_i - G_j) k_i.k_j)    T = (I + A)^-1
P = lower(e^(G_i - G_j) q_i.k_j)
U = T (beta v - beta e^G (S k))                  the chunk's updates
O = scale (e^G (S q) + P U)                      its outputs
S' = e^(G_last) S + sum_j e^(G_last - G_j) u_j k_j^T
```

and a workgroup owns 32 rows of one value head's state and walks the chunks
in order.

`T` and `P` do not read the state. The library's kernel makes them in every
workgroup - four times a value head for this model's states of 128 rows,
and the products `k.k` and `q.k` under them twice that, two value heads
sharing a q/k head - and keeps `q`, `k` and both matrices in shared memory
to do so. `gdn::rule` makes them once:

- `prepKernel`, a workgroup a chunk and q/k head: the products `k.k` and
  `q.k`, then `T` and `P` of each of the head's value heads, written as the
  two binary16 halves into which a WMMA product splits an F32 operand.
- `ruleKernel`, a workgroup a value head and 32 rows of its state: the
  library's walk with a chunk's `T` and `P` loaded into lane registers, so
  that shared memory holds `q`, `k` and the products' tiles only.

Every sum is the library's in the library's order - the same tiles, the
same splits of an operand, the same inversion - so the output and the state
are the library's bit for bit, and what a micro-batch leaves does not depend
on which of the two ran. The prepared matrices of the rows of one request
(fewer than 2048) are 17 MB of scratch.

Most of what this buys is room on the device rather than arithmetic. A
workgroup's shared memory comes out of 128 KB that a pair of compute units
shares, of which this device has 20, and its waves out of the pair's 64
places for them - fewer where a wave holds many registers: a SIMD has 1536
vector registers to give to its waves. A kernel of 256 threads therefore
runs `min(128 KB / its shared memory, 4 floor(1536 / its registers) / 8)`
workgroups on a pair. The library's kernel asks for 53.6 KB, so 40 of this
model's 128 workgroups run at a time; the walk, at 42.4 KB and 224
registers, runs 60. (Four on a pair need no more than 32 KB and 192
registers, which is where the panel products of `WmmaProduct.h` are.) The
rule takes a quarter less time, and a prefill of 32K tokens 2 % less.

The convolution before the rule and the gated norm after it are rows of
binary16 as well, and for this model's shapes each has a kernel whose
threads take them sixteen bytes at a time (`Kernels.hip`):

- `causalConvSiluHalfRowsKernel`, for four taps: a thread is eight channels
  of eight consecutive tokens. A token's input and its output are 16 KB
  each and the weights under them 128 KB, so a token at a time the weights
  are most of what the kernel reads; here a thread loads its channels'
  weights once, and a row of the input once for the four tokens whose
  windows hold it.
- `gatedRmsNormHalfKernel`, for rows of 128 values: a thread is eight
  values and a 16-lane row of a wave is one row, whose sum of squares the
  lanes make among themselves. The kernel it stands in for gives a value a
  thread and a row a workgroup, and its four waves meet in shared memory
  across two barriers.

Both make the sums of the kernels they stand in for in those kernels'
order, so a micro-batch's outputs are the same bit for bit. Two habits of
the compiler decide the last bit and are ruled out where they would differ:
a product that is added to is fused with the add unless contraction is
turned off around it, and a product that is only converted to binary16 is
rounded once, to binary16, rather than to F32 and then to binary16. The
convolution takes a quarter less time and the norm less than half, and a
prefill of 32K tokens another 2 % less.

### Sparse attention kernels

The scores are one WMMA product: a wave keeps eight tokens' indexer queries
in registers and walks the pooled keys sixteen at a time; queries and pooled
keys are binary16.

The attention kernel gives a pair of consecutive tokens (their eight query
heads of one KV head are a 16-row tile) a workgroup of two waves and four
pools, sixteen keys, a step:

- Wave 0 keeps the queries in registers and makes a step's probabilities.
  The keys are operand A, loaded in place from the cache, and the queries
  operand B, so a lane holds one query row against eight keys and the online
  softmax of a row stays in its two lanes.
- Wave 1 keeps the output in registers and multiplies the previous step's
  probabilities by the values. It reads them from a second, pool-major value
  cache laid out as operand B wants them (sixteen keys of one value column
  are four pools' 8-byte groups), which `qsa::poolValues` keeps beside the
  token-major one the dense kernel reads.
- A step crosses between the waves in shared memory: two buffers, one
  barrier a step. Each wave has its registers to itself, so nothing spills
  in the loop, and neither keys nor values are staged.

The union of a pair's selections is about a quarter larger than one
selection on text. More tokens a workgroup would share more loads but
multiply every token by a larger union; a pair is where the two balance.

## The few rows of a step

A one-token step computes next to nothing with a weight it reads: what it
takes is what the weights' bytes take to arrive from memory, and a pass of
up to `step::kRows` (8) rows, which a drafted round runs, is the same step
with a few more products per byte. The kernels of many tokens are built the other
way - activations staged and quantized, weights dequantized against them -
and pay for that in launches, copies and bytes. The steps' kernels read
every weight once, in place, F32 rows against it as they are:

- **Dense products** (`Step`). A thread holds 32 values of one weight row
  (Q8_0, F16, BF16 or F32), issues their loads together and multiplies every
  row of the pass with them; a weight row's threads then add their parts in
  an order that depends on the row's length alone. A row of a pass so has
  the sums it has alone (see
  [A round's pass is a pass of steps](#a-rounds-pass-is-a-pass-of-steps)).

  What a further row of the pass costs is not bytes - its floats are near -
  but instructions: eight loads a thread, where the weight's values took
  three, and the exchanges that add the threads' parts, five a wave for
  every row. Two things keep a pass of eight rows near the cost of the
  weights' bytes, neither changing an addition:
  - *The rows' sums are shared between the threads* (`sumWeightRow`). The
    sum of a weight row is a tree over a wave: a thread and the one `offset`
    away add each other's parts, the offset halving. Both of a pair would
    make the same sum of every row, so while they hold several rows the
    lower goes on with the lower half of them and the upper with the upper
    half, and each is sent only the half it keeps. Eight rows take four,
    two and one exchanges and then one a level - nine, not forty - and leave
    each row's sum with a thread of its own (`Held`).
  - *A thread takes two weight rows* (`productKernel`'s `Group`) where the
    rows' loads outweigh the registers that costs: a row of the pass is
    then loaded once for both, and the two chains of sums run side by side.
    The kernel exists for one, two, four and eight rows of the pass, and a
    pass takes the smallest that holds it, since a wave with fewer
    registers leaves room for more waves; which of them take two weight
    rows (those of two rows, and of five and more) is what was measured.
    The product that is added to terms (the shared expert's, to the routed
    experts' parts) is a kernel of its own (`Terms`): one that could add
    them takes 3 to 10 % longer over five rows and more of a large weight
    even when it is given none.
  - *A re-laid Q8_0 row* (`Q8_0RowValues`, see
    [Weights prepared at load](#weights-prepared-at-load)) has a thread's
    32 values as two 16-byte loads at a 32-byte place of the row and its
    scale at the row's end. Two weight rows a thread over five to eight
    rows of a pass then take 6 to 10 % less of a large projection than
    they do over GGUF's blocks, and three and four rows of a pass take two
    weight rows a thread as well (`kPairsOfFour`), which over blocks does
    not repay the registers. Why the layout gains is not established: the
    kernels hold as many registers and waves either way.

  The mixer's low-rank product of a few rows (`hcDownRowsKernel`) is built
  the same way.
- **Routed experts** (`StepMoe`). A block reads one expert of one token, a
  thread 64 values of one of its weight rows (Q4_K, Q5_K, Q6_K, IQ4_XS),
  the blocks of a launch one expert after another: the device delivers one
  such run of memory faster than several read side by side.
- **A layer's feed-forward as one launch.** Between two launches nothing is
  on its way from memory. For one token the router, the route, the shared
  expert, the experts' two products and the sum are blocks of one launch
  (`step::block`): a block that reads another stage's output issues the
  loads of its own weights and then waits for a count of the blocks it
  depends on, which each such block adds to after its last write. Blocks
  start in the order of their numbers, a few dozen under way at a time, and
  every stage's blocks come after those they wait for. Should a device start
  them otherwise, a wait gives up after a fixed number of turns and sets a
  flag that the step reads back with its pick: `forward()` then throws
  (`checkWaits`). The mixer before a block is one launch in the same way
  (`kernels::hcStep`: post-mix, norm, both low-rank products and the mix).
- **The delta rule over a logged state** (`StepGdn`). The rule's state is
  megabytes a layer, all of which a token's rule reads and, as the recurrence
  is written, stores again. A token changes it by one product of two
  vectors, so the state stays as it was at its base and a log holds the
  terms since: a token's rule reads the base's products with its key and
  query, as the recurrence does, plus a few numbers per logged term, and
  stores one float a row. `step::gdnFold` makes a new base once in
  `step::kLogTerms` (16) tokens. The convolution, the norms, the gates and
  the output's gated norm are part of the same launch. Micro-batches of more
  rows fold the log first and run the chunked kernel on the state.
- **A pick without the head** (`HeadPick`). The output head is a quarter of
  what a step reads, and a greedy step wants one number of it. At the first
  pick a sketch of a Q8_0 head is made, two bits a weight, of the head in a
  rotated basis (fixed signs, then a Walsh-Hadamard transform: a logit is the
  same there, and no value of a row or of the input outweighs the others).
  A step's input, rotated the same way, becomes a sign and four magnitude
  bits a value, and a token's logit is estimated by population counts. What
  the bits leave out of a logit is a sum of thousands of small terms of
  either sign, with a deviation the sketch holds per token: a token is kept
  when its logit could be the largest within `head::kSigma` (6) deviations
  either way, the tokens kept are scored against their own rows of the head
  exactly as the head's product scores them (`step::rows`), and the largest
  of those is the pick - the head's own pick unless two tokens' estimates
  are both off by six deviations against each other. Typically ten to a few
  hundred tokens are scored. Where more than `head::kCandidates` (8192) are
  kept, or none (logits that are not numbers), the step takes the pass over
  the head after all. `HeadStats` counts both.

`decode()` with logits asked for reads the head whole; `greedy()` is the
step above. `bench --check` without drafts verifies the picks against the
logits' own.

## Drafted generation

A pass reads every dense weight once however many tokens it runs, so a pass
over eight tokens costs less than twice a pass over one.
`EngineOptions::draft` (`--draft`) uses that: `Qwen4Engine::generate()` runs
the next token together with the tokens drafted after it and keeps the drafts
the model's own picks confirm. The sequence it produces is the greedy one,
token for token what decoding without drafts produces: no draft enters it
unless the trunk picked the same token, and a round's pass computes each
token as its one-token step would (see
[A round's pass is a pass of steps](#a-rounds-pass-is-a-pass-of-steps)).

The drafts are the model's multi-token prediction (MTP) block's: the block
after the last layer (`blk.<n_layer>.*`), one more full-attention layer with
caches of its own. Its `nextn.*` tensors are an input projection (`eh_proj`,
over the token's normed embedding and each normed stream) and an output mixer
(`hc_head_*`) before the model's output head. Its row for the token at
position p reads the trunk's streams after p - 1 and predicts the token at
p + 1. To draft further the block is run again on its own pick, its own
streams standing in for the trunk's.

A round:

1. **Draft.** The tokens the sequence gained in the round before enter the
   MTP block's caches with the streams that round's pass left (`decode()`
   does the same for each micro-batch of a prompt). Only the block's keys and
   values are needed of them, so these rows stop after the projections; the
   last row alone runs the whole block. Then a pick and a one-row pass of the
   block, a draft at a time.
2. **Speculate.** One pass of the trunk over the next token and the drafts.
   It commits nothing: attention's caches are written at the rows'
   positions, which a later pass overwrites before anything reads them, and
   the recurrent state - the convolution windows of the delta rule and of
   PLE, and the rule's states - is left as it was, with the pass's inputs to
   it kept aside. The rows' picks are made on the device, through the
   sketch of the output head that a step's pick is made through
   (`HeadPick`): the sketch is read once for all the rows of the pass, each
   row's few candidates are scored exactly, and no logits are read back. A
   pass with a row whose pick the sketch cannot make takes the head's
   product over its rows after all.
3. **Commit.** The drafts that equal the picks of the rows before them are
   kept, with the model's own token after the last of them. The windows
   advance by the rows kept. The rule's terms of the rows kept are the
   log's (`StepGdn`): a pass appends its rows' terms uncounted, and the
   commit counts as many as it keeps. A pass that fills the log folds it
   into a second set of states and logs on into a second log, which become
   the sequence's when a row past the fold is kept.

Two things keep a draft cheap beside the pass it saves:

- **A screened head.** The output head is the largest weight a step reads,
  and a draft needs only its best token. At load a sketch of a Q8_0 head is
  made: each weight's sign, and each token's mean weight magnitude. A draft's
  row becomes a word of signs and two bit planes of magnitudes per 32 values,
  so a token's score is a few population counts a word; the best of every 16
  consecutive tokens are then scored exactly against their own rows of the
  head, and the pick and its probability are those of that subset. The
  sketch is all the screen reads, so it is read as a step reads a weight
  ([The few rows of a step](#the-few-rows-of-a-step)): a token's words lie
  together and its thread issues their loads at once. The
  sketch misses the head's own pick mostly where the block is unsure, which
  are the drafts the gate below drops. A narrower sketch (fewer of a token's
  words) loses more drafts than it saves time.
- **A confidence gate.** A pass over a token that is then rejected is work
  thrown away, and it costs the rows after it as well. A round's drafts end
  where the product of their probabilities falls below
  `EngineOptions::draftMinProb`: the chance that the model keeps a draft and
  every one before it. A draft also costs a row of the MTP block before its
  probability is known, and a row of the pass costs more the more rows the
  pass has: past four its dense products take longer than their weights'
  bytes do to arrive. So the block drafts on only after a draft that is at
  least `draftMoreProb` likely kept, plus `draftMoreStep` for each row the
  pass would then have past `kCheapRows` (0.5 and 0.1: the seventh draft
  follows a sixth that is 0.9 likely kept). A gate given alone (`--draft-p`)
  is both bars, with no step.

Up to eight rows a pass stays on the kernels of a step
([The few rows of a step](#the-few-rows-of-a-step)); past that it takes the
paths of many tokens, whose fixed cost is for micro-batches to repay. A
round therefore drafts at most seven tokens (`kMaxDraft`).

What drafting gains follows the text: the tokens a round keeps are as many
as the MTP block gets right in a row, about two a round on text it finds
hard and more than six on text it finds easy. It costs a prompt the MTP
block's key and value rows, a few percent of prefill at most. A round that
drafts nothing costs a little more than a one-token step: the MTP block's
row, and kernel launches that the step replays as a graph.

### Drafts from a DFlash2 drafter

`EngineOptions::drafter` (`--drafter`) replaces the MTP block as the source
of a round's drafts; speculate and commit are the same. A DFlash2 drafter
(`Dflash2Model`, GGUF architecture `qwen3_dflash2`) is a small transformer
of its own that drafts a whole block in one pass: the block is the token the
round runs first followed by mask tokens, at the positions the round's pass
would run them at, and the drafter's row for each mask is a draft. It has no
embedding or head: the block's rows are the model's embeddings and its
drafts are picked through the model's output head.

- **Features.** The drafter sees the sequence through the model, not through
  its tokens: for some of the model's layers, the mix of the hyper-connection
  streams that the layer's block reads. A pass leaves those rows aside as it
  reaches each such layer (`dflashTap`). The GGUF file does not name the
  layers; they are the ones this drafter was trained on
  (`Dflash2Model.cpp`).
- **Context.** The rows the sequence keeps - a prompt's, and of a round's
  pass those `commit()` kept - are projected to the drafter's width, normed,
  and written as keys and values into a cache of each drafter layer
  (`dflashInject`), at their positions. The drafter attends over a sliding
  window, so of a long pass only the last window's rows are taken.
- **Block.** Each layer runs a causal dynamic convolution before and after
  its attention and its feed-forward (a row and the one before it, with
  weights the row itself projects, per channel group, on top of learned
  ones), and attends to the cached rows in its window and to the block's
  rows up to its own. The block's keys and values go to the cache rows after
  the sequence's, which the rows of the tokens that take those positions
  overwrite before another block reads them.
- **Selector.** The output head gives each draft row its 16 best tokens.
  With a sketch of the head (`HeadPick`) it is not read for them: the
  sketch, read once for the block's rows, leaves each row the tokens whose
  logit could reach a lower bound that 16 tokens reach, their own rows of
  the head score them exactly, and the best 16 of those are taken in the
  head's order (`head::top`). The bounds here are `head::kDraftSigma` (2)
  deviations from the estimates, not the six of a pick: a draft is a guess
  that the pass checks, a token among a row's best is then left out once in
  tens of thousands of rows, and a couple of thousand tokens a row are
  scored where six deviations would leave most of the vocabulary. A block
  with a row that leaves more than are scored, or a head without a sketch,
  takes the head's product over the rows and `dflash2::topK` (the best 16
  are in the 16 runs of 16 consecutive tokens whose largest logits are
  greatest, so the logits are read once). The drafts
  are then picked in order, each among its row's candidates by the head's
  logit plus a low-rank score of the candidate against the token picked
  before it (`dflash2::selectorWalk`); the confidence of a draft is its
  probability among those candidates.
- **Gate.** A round's drafts end at the first whose confidence is below
  `EngineOptions::draftMinProb`. Unlike the MTP block's it is the
  probability of that draft alone, as the drafter's selector is trained to
  give it; the product over the drafts so far gates no better.

A drafter's pass reads its own weights and the head's sketch once a round,
for up to seven drafts, where the MTP block reads itself and a sketch of the
head once a draft. It costs more than a round's MTP drafts when few of them
are kept and less when many are: it gains on text it drafts well and loses
to the MTP block, or to decoding without drafts, on text it does not. The
drafted sequence is the undrafted one either way.

### Drafts from both

Which of the two drafts better follows the text, and changes within a
sequence. A drafter's pass costs the same whatever it leaves and its round
runs a whole block, so it leads where nearly all of a block is kept; the MTP
block costs a draft at a time and stops where it is unsure, so it leads
elsewhere, by more the harder the text and the longer the context. With a
drafter, where the model has an MTP block, `EngineOptions::drafterAuto`
(`--drafter-auto`) sets both up, and a round's drafts are those of the one
that has been giving more tokens for its time. The drafted sequence is the
undrafted one whoever drafts.

- **Standing by.** The one that does not draft must still hold the
  sequence, or it could not take over, and neither is run every round for
  that. The MTP block's rows need the streams the pass left for them, which
  the next pass writes over: they are copied aside with their tokens
  (`mtpStandBy`) and enter the block's caches `kStandByRows` (64) at a time,
  or when the block is to draft (`flushStandBy`); a pass of the block over
  that many rows costs little more than one over a round's few. Every pass
  leaves the drafter's features anyway; those of the rows kept stay where
  they are (`dflashKeep`), the next pass's go after them, and they are
  injected when the buffer is full or when the drafter is to draft
  (`dflashInject`). Either way a round of the one that drafts costs a few
  tenths of a percent more.
- **Whose drafts.** The MTP block starts a sequence. Once its last
  `kTrialRounds` (8) rounds kept `kTrialKept` (28) drafts - a drafter leads
  on no other text - the drafter takes over on trial. It goes on past its
  first eight rounds if they gave `kTrialMargin` (1.05) of the tokens a
  millisecond that the block's last eight gave, and from then on for as
  long as its last eight give no less than those; a trial that is under
  `kTrialLeast` (0.8) of them after `kTrialRoundsLeast` (3) rounds is given
  up there. A trial lost doubles the rounds before the next (from
  `kTurnRounds`, 32, to 256). A round's time is that of its pass and of
  making the drafts the pass ran (`routeDrafts`).
- **Each by its own rounds.** The two are compared over rounds each drafted
  itself. Drafts of the one standing by, made at the positions of the
  other's rounds, would compare them every round, but they are not what it
  would draft alone: a round starts where the round before it failed, so
  the one standing by is asked only at positions the other found hard and
  never at those it finds hard itself. Counted so it looked 3 to 20 percent
  better than it is alone, and a rule that followed it went to the worse of
  the two. No count of a source's own drafts tells which of the two leads,
  either: the drafter leads on some text where it keeps three and a half
  tokens a round and trails on other text where it keeps four and a half.

This is for text whose kind is not known beforehand: it stays within a few
percent of the MTP block where the block leads, on hard text and at long
context as well, and takes part of the drafter's lead where the drafter
leads, since it starts with the block and tries the drafter only now and
then. Where the drafter is known to lead, `--drafter` alone is faster.

### A round's pass is a pass of steps

A draft stands when it equals the pick of the row before it. The drafted
sequence is the greedy one only if that row picks what the one-token step
picks for the same token, and rounding is enough to change a pick here: two
kernels for one product differ in the last bits, forty layers of
hyper-connection streams carry that to the logits, and a row's distribution
moves by up to a few hundredths (KL divergence), well within the lead of
many picks. A sequence that parts once continues as different text, and the
speeds of two runs are then measured on different work.

A pass of at most `kStepRows` (8) tokens therefore computes each of them bit
for bit as its step would, not merely closely:

- **Products.** The steps' kernels (`Step`, `StepMoe`, the fused mixer
  products of `kHcFusedRows`) take each row of a pass by itself: a thread's
  chain of sums over its values, and the order in which a weight row's
  threads are added, are those of a single row - whichever thread of a pair
  makes an addition, and however many weight rows a thread holds. The
  one-launch forms of a step (`step::block`, `kernels::hcStep`) are built
  from the same device functions as the launches a pass runs.
- **The delta rule.** A pass's rows go through the logged rule one after
  another, each reading the terms of the rows before it as a step reads
  them, and a fold falls on the same token in a pass as in steps: a pass
  that reaches it is cut there.
- **Picks.** A row's candidates are scored by `step::rows`, which leaves
  for a token the value the head's product leaves, so a pick through the
  sketch is the pick from the row's logits.
- **Weights of other types.** A dense weight the steps' kernels do not read
  falls back to the K-quant kernels (MMVQ for up to eight rows), which take
  each row by itself as well, but whose Q8_1 activation of one row holds
  each block's sum as an integer and one of several rows as the binary16
  `d * sum(q)`: a Q4_K or Q5_K product reads it for its minimum term, and a
  close pick could differ between a step and a pass.
- **Attention.** Both kernels accumulate in half precision over key tiles
  that go by the tokens they are given together: the dense kernel's tile
  shape and its count of parallel blocks by the query count and the window,
  the sparse kernel's steps by the union of a workgroup's selections. The
  dense kernel is called a token at a time over the window a step reads; the
  sparse kernel gives each token a workgroup of its own (`alone`), in one
  launch. Each token takes the kernel its step would: a pass that crosses
  the budget's pools has tokens of both. The positions of a pass's first
  rows are staged for this, not only the first.
- **Cells a token does not attend to.** The pool a token is in can hold
  cells after it: the rows of the pass's later tokens, or of drafts a round
  before rejected, where a step finds zeros. Their probabilities are zero,
  yet their values were seen to reach the last bit of the sparse kernel's
  value products. Its second wave takes the value of a cell that no token of
  the workgroup attends to as +0.

The MTP block's own rows are not held to this: they only propose.
`bench --draft N --check` is the test of the whole: it fails to match as
soon as one token of a pass is not its step's.

## Behind llama.cpp

llama.cpp has what this runtime has not: a tokenizer, chat templates,
sampling, an HTTP server. Its ROCm backend, ggml-hip, built with
`GGML_HIP_HIPEP` ([ggml-backend.md](ggml-backend.md)), takes a third value of
the switch it has:

| `GGML_HIP_HIPEP` | |
|---|---|
| `0` | ggml-hip alone |
| `1`, or not set | splits run by code hip-ep compiles of them |
| `highperf` | a model this runtime has an engine for (`qwen4exp`) runs by it, whole; any other as with `1` |

```bash
GGML_HIP_HIPEP=highperf llama-server -m model.gguf -ngl 99 -c 32768 \
    --spec-type draft-mtp --spec-draft-n-max 7
    # or: --spec-type draft-dflash2 -md drafter.gguf --spec-draft-n-max 7
```

The server's options and its API are what they were.
`GGML_HIP_HIPEP_HIGHPERF_LIB` names the library where the system would not
find it.

```
llama-server ── libllama ── llama_engine_* (src/llama-engine.cpp)
                    │  ggml-model-engine.h, asked of the device's backend
                    ▼
              ggml-hip (ggml-cuda/hipep/highperf.cpp): GGML_HIP_HIPEP=highperf
                    │  hipep_gguf.h, loaded at run time
                    ▼
              libhipep_gguf (Api.cpp) ── Qwen4Engine
```

The switch is the backend's; what it hands over is above ggml's graphs. A
graph is an operation at a time over tensors and caches laid out by llama.cpp,
and this runtime's speed is in what crosses those: weights laid out anew,
paged caches, launches that hold blocks of several operations, a round's pass
that commits nothing. So libllama asks the device's backend for an engine
before it loads a model's tensors, and with one it loads none: the model is
in device memory once. The context then has an engine in the place of a
scheduler, and a `llama_memory_i` over the engine's sequences in the place of
the caches.

- **Rows.** `llama_decode` becomes a `push()` a sequence of the batch. The
  engine keeps what the output head reads of the rows asked for, with each
  row's largest logit's token from the head's sketch; the logits themselves
  are made when `llama_get_logits_ith` first asks. A greedy request without
  penalties, a grammar or log-probabilities asks for none
  (`llama_engine_greedy_ith` in `common_sampler_sample`): 70 tokens/s, where
  one that samples from the whole logits has 58.
- **Drafts.** The server's rounds are the engine's: it asks for drafts,
  decodes them with the token before them, and cuts the sequence after those
  it accepts. Such a pass is speculative here, and the cut
  (`llama_memory_seq_rm` within the tokens decoded last) is `keep()`. The
  drafts are the engine's own, by the model's prediction block or a DFlash2
  drafter, so there is no draft context. The states allow a cut nowhere else,
  which llama.cpp knows of recurrent models (`llama_n_rs_seq`).
- **Sequences.** The server's slots are saved sequences that take turns. A
  batch of several is a pass each, two switches of 2 ms a batch of two. Only
  the sequence decoded last is given drafts, and its pass comes last in a
  batch, since nothing may run between a pass and its cut.
- **Checkpoints.** The states of a prompt's end, which the server keeps to
  come back to (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`), are 78 MB and take 12
  ms each way; the pages stay where they are. A whole sequence, for the
  server's prompt cache and slot files, has its pages too.

Not there: embeddings, LoRA adapters, control vectors, context shift, images,
a token of several sequences at once, copies of part of a sequence. A
context that asks for embeddings is refused, and a batch of embedding rows (an
image's) fails to decode. A model split over devices, with layers on the CPU
(`-ngl`) or with tensor overrides is not taken: it runs as with `1`.

Measured with llama-server on Qwen4-35B (gfx1151, one request at a time,
greedy, 255 tokens):

| | `0` | `1` | `highperf` | with MTP | with DFlash2 |
|---|---|---|---|---|---|
| "ball" prompt, thinking | 45.4 | 33.5 | 69.5 | 115 | 120 |
| code, no thinking | 45.2 | 33.8 | 69.6 | 126 | 125 |
| a second turn on it | 45.3 | 33.6 | 69.2 | 154 | 163 |

A prompt of 32768 tokens takes 9.9 s 2048 tokens at a time (llama.cpp's
default `-b`), and 8.9 s as one batch (`-b 32768 -ub 32768`) with the MTP
block's rows. Drafted text is the undrafted text, and requests that run
together have the text each has alone.

## Limits
- Token ids in and logits out (llama.cpp has the tokenizer). A pass is of one
  sequence: several are held and share pages, but they run in turns, so
  together they decode no faster than one does.
- A sequence is restored where it was saved, not at an earlier position, and
  only by the engine that saved it; saved sequences are in device memory.
- The QSA kernels need gfx11 (wave32 WMMA) and Qwen4's shapes (D 256, 8
  query heads a KV head, pools of 4, a budget of at most 519 pools, 4 indexer
  heads of 128); other devices take scalar kernels for the same shapes. A
  one-token step's sparse attention runs two workgroups.
- The grouped expert products need gfx11 as well, expert tensors of Q4_K,
  Q5_K, Q6_K or IQ4_XS (gate and up of one type) and widths that are
  multiples of 256. The dense products need gfx11, weights of Q8_0, F32 or
  BF16 and rows of a multiple of 256 values; the mixer's, four streams.
- Most activation buffers hold a whole micro-batch, whichever path it takes.
- A page of the caches is a power of two of positions, at least the window
  dense attention reads and the pools a workgroup of the scores walks (4096
  for Qwen4-35B; another `--kv-page` is refused); pools are a power of two
  of cells. Pages no sequence holds stay the engine's for the next that needs
  one (`KvPages::trim` frees them).
- A DFlash2 drafter must be of the model's width and vocabulary, with
  weights of types the K-quant kernels read (its selector's tables Q8_0),
  blocks of at most 8 tokens, a selector over at most 16 candidates a row,
  and heads the dense attention kernel takes. Which of the model's layers it
  reads is fixed in `Dflash2Model.cpp`, not read from its file.
- Drafted generation is greedy only, launches its kernels each step (no HIP
  graph), and sketches the head only when it is Q8_0; other heads are read
  whole for each draft, each pass and each step's pick. Its sequence is the
  undrafted one bit for bit when the dense weights are of types the steps'
  kernels read (Q8_0, F16, BF16, F32) and the routed experts Q4_K, Q5_K,
  Q6_K or IQ4_XS; see
  [A round's pass is a pass of steps](#a-rounds-pass-is-a-pass-of-steps).
- The steps' one-launch forms rely on a device starting a launch's blocks
  in order and a bounded number at a time. They check it (a wait that is
  not met sets a flag and the step throws) but have no other path.
