<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# GGML frontend: GGUF models on HIP EP through llama.cpp

This document describes how HIP EP runs GGUF models inside the llama.cpp
runtime. llama.cpp keeps its API, GGUF loader, tokenizer, sampling, KV cache
and scheduler. HIP EP plugs in underneath as a ggml backend and executes the
ggml graphs through the same compile-and-run path that the ONNX Runtime
interface uses.

```text
llama.cpp apps (llama-cli, llama-server, apps on libllama)
        |
llama.cpp runtime (GGUF, sampling, KV cache, ggml_backend_sched)
        |  ggml backend API: buffers, supports_op, graph_compute
        v
ggml-hipep  (frontends/ggml)                 ONNX Runtime plugin EP
  GGML importer: ggml_cgraph -> ONNX-dialect MLIR   ONNX subgraph -> MLIR
        \___________________________  ____________________/
                                    \/
          shared compile & run: CompilerDriver -> LLVM bitcode
          -> LlvmIrJit (in-memory) -> inference_compute(state, inputs)
                                    |
              ROCm HIP, hipBLASLt, custom kernels -> AMD GPU
```

## Components

| Piece | Path | Role |
|---|---|---|
| Backend | `frontends/ggml/src/ggml-hipep.cpp` | ggml backend registration, device, device-memory buffer type, `supports_op`, `graph_compute` |
| Importer | `frontends/ggml/src/GgmlImporter.{h,cpp}` | Converts a run of ggml nodes into an ONNX-dialect `main_graph` plus the tensor bindings |
| Engine | `frontends/ggml/src/HipEpEngine.{h,cpp}` | Compiles MLIR text with `CompilerDriver`, caches the bitcode in memory and on disk, JIT-loads it with `LlvmIrJit`, runs it with device pointers |
| Native kernels | `lib/Runtime/Kernels/hip/ggml_kernels.hip` | `hip_ggml_set_rows` and `hip_ggml_cpy` for in-place writes into persistent tensors; `hip_ggml_flash_attn_ext`, the fused attention |
| llama.cpp routing patch | `frontends/ggml/patches/` | ggml registry change that sends the GPU of a llama.cpp ROCm build to HIP EP when `GGML_HIPEP=1` |

The backend is an out-of-tree ggml backend DLL. A stock llama.cpp build loads
it through the `GGML_BACKEND_PATH` environment variable, which
`ggml_backend_load_all()` honours, and its device shows up as `HIPEP0`. A
llama.cpp built with `GGML_BACKEND_DL=ON` calls `ggml_backend_load_all()` at
start-up. A build with statically registered backends only calls it when a
device is named on the command line, so pass `-dev HIPEP0` there.

### Routing a llama.cpp ROCm build

With the routing patch applied, a llama.cpp ROCm build runs the GPU on its own
ROCm backend (`ROCm0`) by default, and on HIP EP when `GGML_HIPEP=1` is set.
The application is unchanged: `llama-cli`, `llama-server`, `llama-bench` and
every libllama app keep the llama.cpp runtime and only the ggml backend under
it changes.

With `GGML_HIPEP=1` the ggml registry loads `ggml-hipep` from
`GGML_HIPEP_PATH` (the file or its directory), or else from the backend
directory, the executable directory or the current directory. It then removes
every other GPU device whose `device_id` matches a HIPEP device. `ggml-hipep`
reports the PCI bus id in the format `ggml-cuda` uses, so `ROCm0` disappears
and the GPU is listed and selected once, as `HIPEP0`, with no `-dev` argument.
A backend left without devices is removed from the registry too. When
`ggml-hipep` cannot be loaded the registry logs a warning and keeps the
default backends.

Both backends then live in one process and share its HIP runtime: the first
`amdhip64` loaded, which is the copy next to the llama.cpp executables. The
JIT resolves hipBLASLt as `hipblaslt.dll`, or else as the ROCm SDK's
`libhipblaslt.dll`, so with only the llama.cpp ROCm runtime on `PATH` HIP EP
uses that runtime's hipBLASLt.

## Execution model

### Buffers

The buffer type allocates device memory with `hipMalloc`. llama.cpp places the
GGUF weights, the KV cache and the per-graph compute buffer in it. Weights stay
in llama.cpp's buffers: the compiled code reads them through input pointers,
so nothing is copied or baked into the artifact.

### Graph segmentation

A ggml graph is imperative. Most nodes are functional, but some write in place
into persistent tensors (`GGML_OP_SET_ROWS` into the KV cache, `GGML_OP_CPY`
into a view of a cache). The compiled `inference_compute` ABI is functional:
inputs are read-only and outputs are allocated through the output-allocator
callback.

`graph_compute` therefore splits the node list into segments:

- A **functional segment** is a maximal run of functional and view nodes. It
  becomes one `main_graph`.
- A **side-effect node** is executed natively between segments with a
  `hip_ggml_*` kernel. So is `FLASH_ATTN_EXT` in the forms the native
  attention kernel covers (see [Attention](#attention)).

Nodes without `GGML_TENSOR_FLAG_COMPUTE` are skipped. `ggml_build_forward_select`
keeps the unselected input paths (llama.cpp's token, embedding and mixed
inputs) in the graph without that flag, and ggml-alloc may give their memory
to live tensors.

Segment inputs are every tensor a segment reads that it does not produce
(weights, KV cache, graph inputs, results of earlier segments). A produced
storage is a segment output when any of these holds:

- it is flagged `GGML_TENSOR_FLAG_OUTPUT`;
- a node outside the segment reads it;
- nothing in the graph reads it (a sink);
- its `use_counts` entry exceeds the references inside the graph. A scheduler
  split is a `ggml_graph_view` of the whole graph and keeps those counts, so
  this catches tensors read by another split, for example when one op of a
  layer falls back to the CPU backend.

The output-allocator callback returns the address ggml-alloc already assigned
to the tensor. When that address overlaps an input of the same segment, the
callback returns a scratch buffer and the result is copied back afterwards.

Because weights are inputs, the segments of all transformer layers are
structurally identical. They produce identical MLIR text and share one
compiled module. A Llama graph compiles four distinct modules: the first
layer's prologue, the V projection that llama.cpp orders after the K-cache
write, the repeated layer body, and the last layer with the LM head.

### Stream ordering

Native kernels, scratch copy-backs and recorded segments (see
[HIP graphs](#hip-graphs)) are queued on the backend's own stream, in graph
order, and `graph_compute` synchronizes it once at the end. A segment that
runs eagerly uses its runtime state's stream and returns synchronized, so the
backend stream is drained before it. The backend stream is a blocking stream,
so it also orders against null-stream copies such as `cpy_tensor`.
Device-to-device `hipMemcpy` does not block the host, so copies must not be
left on the null stream while native kernels run on another stream.

### HIP graphs

Decode launches dozens of small kernels per segment, so launch overhead and
the per-segment synchronization dominate once the host has to wait for each
segment. Each plan step therefore records its segment into a HIP graph:

1. The first two runs with a given set of addresses (every input, output and
   the scratch buffer) execute eagerly. The first also performs one-time work
   such as kernel autotuning, GEMM algorithm selection and pool growth; the
   second gives the eager duration.
2. The third run captures the module's stream (`hipStreamBeginCapture` in
   thread-local mode) while calling `inference_compute`, instantiates the
   graph and times one launch on the backend stream.
3. Unless the graph is clearly slower than the eager run, later runs launch it
   on the backend stream without synchronizing.

The graph bakes in the addresses, so it is replayed only while they are
unchanged; a step whose addresses change is recaptured, and after eight
recaptures it stays eager. Freeing a backend buffer drops the plans and their
graphs. A segment whose run synchronizes to read a device value back cannot be
captured and stays eager. The runtime supports the capture by skipping, while
its stream is capturing, the synchronization at the end of
`inference_compute` and the device error-flag read (see
[output-allocator-design.md](output-allocator-design.md)); the eager runs that
precede a capture still report device errors.

### Views

ggml views carry byte strides and an offset into a root storage tensor
(`view_src`). The importer keeps each storage as a logically contiguous value
and lowers every view of it to `Reshape`, `Slice`, `Pad` and `Transpose`:

1. Flatten the storage to 1-D and slice from the view offset.
2. Sort the view dimensions by stride, reshape into the nested stride blocks,
   and slice each block to the view extent.
3. Transpose back to ggml dimension order.

Views whose strides do not nest (overlapping or broadcast views) are rejected
by `supports_op`.

### Op mapping

ggml dimensions `ne[0..3]` map to the ONNX shape `[ne3, ne2, ne1, ne0]`.

| ggml op | ONNX-dialect lowering |
|---|---|
| `MUL_MAT`, 2-D f16/bf16/f32 weight | `Cast` activations to the weight type, `Gemm` with `transB = 1`, `Cast` to f32 |
| `MUL_MAT`, 2-D block-quantized weight | `com.microsoft.MatMulNBits` on the repacked weight (see [Quantized weights](#quantized-weights)) with f16 activations |
| `MUL_MAT`, batched (attention) | Grouped-query broadcast folded into M, then f32 `MatMul` with a transposed `B` |
| `GET_ROWS` | `Gather` on axis 0 (or `GatherBlockQuantized` for symmetric quantized layouts), then `Cast` to f32 |
| `RMS_NORM` (+ `MUL` by weight) | `SimplifiedLayerNormalization` |
| `ADD` of the residual, then `RMS_NORM` + `MUL` | `com.microsoft.SkipSimplifiedLayerNormalization`, the weight rounded to f16 so that the compiler also folds the skip input's and the output's casts into the kernel |
| `ROPE` (normal, NeoX) | `com.microsoft.RotaryEmbedding` on `[1, T, H*D]`; cos/sin tables built on the host from the ggml YaRN parameters and frequency factors |
| `SOFT_MAX` (mask, scale, ALiBi, sinks) | `Mul`, `Add` of the sliced mask (times the per-head ALiBi slope), `Softmax`; sinks join the softmax as one extra logit per head |
| `FLASH_ATTN_EXT` (mask, scale, softcap, ALiBi, sinks), f16 K/V, head size 64, 96, 128 or 256 | Native `hip_ggml_flash_attn_ext` between segments (see [Attention](#attention)) |
| `FLASH_ATTN_EXT`, other forms | f32 `softmax(scale * Q K^T + mask) V` with the grouped-query heads folded into M; softcap as `Mul`, `Tanh`, `Mul` |
| `GLU` (SwiGLU), `UNARY` (SiLU) | `Sigmoid`, `Mul` |
| `ADD`, `SUB`, `MUL`, `DIV`, `SCALE` | Element-wise ops with NumPy broadcasting |
| `CPY`, `DUP`, `CONT` | `Cast` and `Reshape` |
| `VIEW`, `RESHAPE`, `PERMUTE`, `TRANSPOSE` | Strided-view lowering above |
| `SET_ROWS`, in-place `CPY` | Native `hip_ggml_set_rows` / `hip_ggml_cpy` between segments |

### Attention

`FLASH_ATTN_EXT` with f16 K/V and a head size of 64, 96, 128 or 256 runs
natively, as `hip_ggml_flash_attn_ext` between segments; it reads Q, K, V and
the mask in place through their ggml strides, applies the mask, scale,
softcap, ALiBi slopes and sinks as ggml does, and computes in f32 with an
online softmax, so the scores never reach memory. A block takes the query
rows (token, query head) of one KV head and streams the keys in tiles staged
in LDS with 16-byte loads, so every K/V tile serves all the query heads that
share it. Up to 8 rows per KV head (decode) run a key-parallel form whose key
range is split across blocks and merged by a second kernel; more rows
(prefill) run a row-tiled form. Other forms are lowered to ONNX ops (see the
table above); `GGML_HIPEP_FUSED_ATTN=0` lowers every form.

### Quantized weights

GGUF files mix quantization types per tensor (a `Q4_K_M` file holds `Q4_K`,
`Q6_K` and f32 tensors). The buffer type repacks every block-quantized weight
into a `MatMulNBits` layout when llama.cpp uploads it (`set_tensor`), and
`get_alloc_size` reserves the larger of the ggml and repacked sizes. The
importer derives the layout from the ggml type alone, so each tensor of a
mixed file gets its own layout. Packed values come first, then one fp16 scale
per block, then, for zero-point layouts, one fp16 zero point per block;
`value = (q - zero_point) * scale`.

| ggml type | Repacked layout | Accuracy |
|---|---|---|
| `Q4_0` | 4-bit, block 32, implicit zero point 8 | Exact |
| `Q4_1`, `Q4_K` | 4-bit, block 32, fp16 zero point (`min / scale`) | Exact up to fp16 rounding of the zero point |
| `Q8_0`, `Q5_0` | 8-bit, block 32 | Exact |
| Every other type with a ggml dequantizer (`Q2_K`, `Q3_K`, `Q5_K`, `Q6_K`, `Q5_1`, `IQ*`, `MXFP4`, ...) | Dequantized with ggml, requantized to symmetric 8-bit, block 32 (16 when the ggml block is not a multiple of 32) | About the error `Q8_0` adds to f16 weights |

The generic 8-bit layout uses 32-element blocks even for K-quants, whose
16-element sub-blocks carry their own scales, because the int8 WMMA prefill
kernel requires `block_size % 32 == 0`; with 16-element blocks prefill falls
back to one GEMV launch per row. `Q4_K` zero points are fractional, which the
4-bit WMMA dequant handles exactly (see the `MatMulNBits` row of
[supported-operations.md](../supported-operations.md)). `GET_ROWS` from a
zero-point layout is left to the CPU backend because `GatherBlockQuantized`
has no fp16 zero points.

### Compile cache

The engine keys compiled modules by the hash of the MLIR text and the backend
build. A miss compiles with `CompilerDriver` into
`%LOCALAPPDATA%\hip-ep\ggml-cache\<hash>` (or `$XDG_CACHE_HOME`), which also
holds the externalized constants. The bitcode is then JIT-loaded with
`LlvmIrJit`, which keeps each module's machine code in
`ggml-cache\objects`. The modules share one runtime: `LlvmIrJit` loads the
embedded runtime bitcode once per process into its own JIT
(`share_runtime`), and each module only links its own code and resolves the
runtime's symbols from there, so creating a module takes milliseconds and
the modules share the runtime's process-wide caches (GEMM algorithms, kernel
autotuning). The runtime states are initialized with the provider option
`matmul_autotune_mode=online`: GGUF shapes are mostly missing from the
offline `MatMulNBits` launch-configuration table, whose nearest entries
decode up to 15% slower than tuning each shape on the device when it is first
seen (`HIPDNN_MATMUL_AUTOTUNE_MODE` overrides). A plan cache keyed by the graph's structure skips importing when
llama.cpp submits a graph with the same topology and shapes. Plans and RoPE
tables refer to tensors by address, so freeing any backend buffer drops them.

Plans own their compiled modules; the engine only keeps weak references, so
a module, with its runtime state (stream, hipBLASLt handle, memory pools), is
released when no plan uses it and is loaded again from the disk cache when a
later plan needs it. Every new KV length of a long prompt or generation makes
a new plan whose pools are sized for it, so the cache is bounded: before a
new plan is built, the least recently used plans are released while there
are `GGML_HIPEP_MAX_PLANS` (default 8) or more, or while free device memory
is less than 1.25 times what the previous new plan took in its first run
plus 256 MiB.

## Building

The backend must be built against the ggml headers and the `ggml-base`
library of the llama.cpp build that loads it.

```powershell
cmake -B <build> -S . -DHIP_EP_BUILD_GGML_BACKEND=ON `
  -DHIP_EP_GGML_SOURCE_DIR=<llama.cpp> `
  -DHIP_EP_GGML_BASE_LIBRARY=<llama.cpp-build>/ggml/src/ggml-base.lib
cmake --build <build> --target ggml-hipep
```

To route a llama.cpp ROCm build, apply the patch to the llama.cpp checkout,
build llama.cpp with `-DGGML_HIP=ON -DGPU_TARGETS=<arch>`, and point
`HIP_EP_GGML_BASE_LIBRARY` at that build's `ggml-base.lib`:

```powershell
git -C <llama.cpp> am <hip-ep>/frontends/ggml/patches/0001-ggml-route-GPUs-to-the-HIP-EP-backend.patch
```

`ggml-hipep.dll` is written next to `custom_kernels_<arch>.dll`, which it and
the JIT load at run time. The HIP runtime DLLs (`amdhip64`, `hipblaslt`) must
be on `PATH`, because llama.cpp loads the backend with a plain
`LoadLibraryW`.

`frontends/ggml/package/make_package.ps1` assembles a self-contained Windows
package from a llama.cpp build, the backend, the ONNX Runtime plugin EP
(`hipgpu.dll`) with `onnxruntime.dll` and `hip-onnx-runner`, ONNX Runtime
GenAI with `oga-chat` (built when `HIP_EP_OGA_DIR` names an OGA
distribution), its C/C++ SDK and Python wheels, the TheRock runtime libraries
(with the hipBLASLt Tensile data for one architecture) and the MSVC runtime.
It takes the ROCm DLLs by following the imports of the packaged binaries
through the `-RocmBin` directories. From a llama.cpp ROCm build with the
routing patch, the GGUF tools run on ROCm by default and on HIP EP with
`GGML_HIPEP=1`, and the package ships that build's ROCm libraries and their
kernel data. From a CPU-only llama.cpp build, the launchers set
`GGML_BACKEND_PATH` and pass `-dev HIPEP0`. It also adds
Python helpers that register `hipgpu.dll` with ONNX Runtime and ONNX Runtime
GenAI. The `README.md` next to the script is the
package's user guide.

## Usage

```powershell
$env:GGML_BACKEND_PATH = "<build>\bin\ggml-hipep.dll"
llama-cli -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -dev HIPEP0 -ngl 99 -fa on
llama-server -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -dev HIPEP0 -ngl 99 -fa on --port 8080
```

On a llama.cpp ROCm build with the routing patch:

```powershell
llama-server -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -ngl 99 -fa on --port 8080   # ROCm0
$env:GGML_HIPEP = "1"
$env:GGML_HIPEP_PATH = "<build>\bin"
llama-server -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -ngl 99 -fa on --port 8080   # HIPEP0
```

`-fa on`, `-fa off` and `-fa auto` all run on `HIPEP0`. llama-server's fused
"flash attention over K/V rows" is reported as unsupported, and llama.cpp
then disables that fusion and keeps regular flash attention.

| Variable | Effect |
|---|---|
| `GGML_HIPEP=1` | With the routing patch, run the GPU on HIP EP instead of the llama.cpp ROCm backend |
| `GGML_HIPEP_PATH` | With the routing patch, `ggml-hipep` or the directory that contains it |
| `GGML_HIPEP_GRAPHS=0` | Run every segment eagerly instead of replaying HIP graphs |
| `GGML_HIPEP_MAX_PLANS=<n>` | Keep at most `n` graph plans (default 8); see [Compile cache](#compile-cache) |
| `GGML_HIPEP_FUSED_ATTN=0` | Lower `FLASH_ATTN_EXT` to ONNX ops instead of the native kernel |
| `GGML_HIPEP_VERBOSE=1` | Log compiles, module load times, segments, unsupported ops and the eager and graph duration of each captured segment; check for device faults after each module load |
| `GGML_HIPEP_DUMP=1` | Print each segment's MLIR |
| `GGML_HIPEP_DUMP_GRAPH=1` | Print every node of each new graph with its kind and flags |
| `GGML_HIPEP_CACHE_DIR` | Override the compile-cache directory |
| `GGML_HIPEP_NO_DISK_CACHE=1` | Recompile and re-codegen instead of reusing cached bitcode and objects |
| `GGML_HIPEP_REJECT=<substring>` | Leave nodes whose name contains the substring to the CPU backend (bisection aid) |
| `GGML_HIPEP_TRACE_MEMORY=1` | Log segment input and output ranges and report inputs that change between reads |
| `GGML_HIPEP_DUMP_INPUT=<names>` | With tracing, write the named inputs to `<name>.bin` as segments read them |
| `GGML_HIPEP_FORCE_SCRATCH=1` | Route every segment output through the scratch buffer |

## Testing

| Tool | What it checks |
|---|---|
| `ggml-import-test <dir> [T] [n_kv] [layers] [f16\|q8_0\|q4_0]` | GPU-free: imports Llama-style graphs and writes each segment's MLIR; feed them to `hip-mlir-opt --hipdnn-pipeline` |
| `tests/ggml-graph-test.cpp` | Runs Llama-style graphs (random weights in any ggml type, KV cache, ggml-alloc memory reuse) on the CPU backend and on `HIPEP0` and compares logits and checkpoints; use T >= 16 to reach the WMMA prefill kernels |
| llama.cpp `test-backend-ops -b HIPEP0 -o <op>` | Per-op comparison against the CPU backend |
| `tests/compare_llama_gguf.py` | Greedy decoding of a GGUF model on CPU and `HIPEP0` |

On Llama 3.2 1B Instruct (4 chunks of 256 tokens, `llama-perplexity`, the
whole graph on `HIPEP0` with `-fa on`):

| GGUF | Tensor types | CPU PPL | HIPEP0 PPL |
|---|---|---|---|
| F16 | f16 | 57.488 | 57.485 |
| Q8_0 | q8_0 | 57.517 | 57.645 |
| Q6_K | q6_K | 58.448 | 58.006 |
| Q5_K_M | q5_K, q6_K | 57.574 | 57.606 |
| Q4_K_M | q4_K, q6_K | 59.504 | 59.626 |
| Q4_K_S | q4_K, q5_K, q6_K | 59.376 | 59.142 |
| Q4_0 | q4_0, q4_1, q6_K | 62.327 | 61.939 |
| IQ4_XS | iq4_xs, q5_K, q6_K | 57.939 | 57.881 |
| Q3_K_L | q3_K, q5_K, q6_K | 64.846 | 65.038 |

The CPU backend quantizes activations to 8 bits for quantized dot products,
while `MatMulNBits` uses f16 activations, so quantized models differ slightly
in both directions. For the same reason `test-backend-ops` reports small
tolerance misses for `MUL_MAT` with `Q4_1`, `Q5_0`, `Q5_K` and the 1- to
3-bit types (`Q2_K`, `Q3_K`, `IQ1_*`, `IQ2_*`, `IQ3_S`), and `GET_ROWS` from
the requantized 8-bit layouts cannot match the CPU bit for bit.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 1 | F16/F32/BF16 weights, Llama-family dense graphs without flash attention, static shapes with compile caching | Done |
| 2 | `Q8_0` and `Q4_0` weights repacked in place into the `MatMulNBits` layout (same byte size) when uploaded; quantized `GET_ROWS` through `GatherBlockQuantized` | Done |
| 3 | Mixed-bit GGUF: every ggml quantization with a dequantizer, through `get_alloc_size` repacking; `FLASH_ATTN_EXT` and `SOFT_MAX` with ALiBi, softcap and sinks; persistent JIT object cache | Done |
| 4 | Symbolic `n_tokens` / `n_kv` dimensions so decode does not recompile as the cache grows; quantized KV caches | Planned |
| 5 | Performance: segments replayed as HIP graphs on the backend stream; routing from a llama.cpp ROCm build | Done |
| 6 | Performance: one shared JIT runtime; a native fused attention kernel; residual add fused into the norm; online `MatMulNBits` tuning; an fp16 GEMV for decode steps of f16 weights | Done |
| 7 | Performance: matrix-core (WMMA) prefill attention, fewer segments by sinking KV writes, KV writes inside the compiled graph, a 6-bit layout for `Q6_K` | Planned |

## Limits

- Shapes are static per compiled module. llama.cpp pads the KV length to 256,
  so decode recompiles only when the padded length grows. Each ubatch of a
  prompt sees a longer KV cache, so a long prompt builds a new plan of about
  five modules per ubatch.
- The native attention kernel computes on the vector ALUs, not the matrix
  cores, so long prompts, where attention dominates, prefill at about 40% of
  the llama.cpp ROCm backend's rate.
- The decomposed attention of the forms the native kernel does not cover
  materializes the f32 scores of a ubatch against the whole KV cache for every
  head. With 512-token ubatches that is about 13 GiB at a KV length of 16k;
  lower `-ub` for long contexts with those forms.
- `MatMulNBits` shapes are tuned on the device the first time a process sees
  them; the tuning is not persisted.
- `Q6_K` weights are requantized to 8 bits, so a model that holds them (the
  `Q4_K_M` output matrix, `Q6_K` files) streams more bytes per decode step
  than the llama.cpp ROCm backend does.
- Quantized KV caches (`-ctk` / `-ctv` other than f16, bf16 or f32) and
  `FLASH_ATTN_EXT` over K/V rows or with an indexed bias run on the CPU
  backend.
- hipBLASLt GEMM algorithms (f16/f32 weight matmuls of more than 4 rows) are
  chosen by timing a few runs of each candidate, so prefill can pick a
  different algorithm in each process, and greedy output can differ when two
  tokens are nearly tied.
- Unsupported ops report `false` from `supports_op` and run on the CPU backend
  through `ggml_backend_sched`. Unsupported quantized weights stay in their
  ggml layout and are copied to the CPU for those ops.
- Weight matmuls cast activations to the weight type and round the result to
  it before casting back to f32.
