##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# hipep_gguf (docs/design/gguf-runtime.md): a GGUF model loaded into device
# memory and run on the custom kernels with a runtime of its own - no compiler,
# no graph, no llama.cpp. Its own kernels build with it; the K-quant, Q8_1 and
# token-major GQA kernels come from custom_kernels_<arch>.

include("${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/cmake/hip_utils.cmake")

list(GET HIP_ARCHITECTURES 0 HIPEP_GGUF_ARCH)
list(LENGTH HIP_ARCHITECTURES _hipep_gguf_arch_count)
if(_hipep_gguf_arch_count GREATER 1)
  message(STATUS "[hipep-gguf] building for ${HIPEP_GGUF_ARCH}, the first of HIP_ARCHITECTURES")
endif()
if(NOT TARGET custom_kernels_${HIPEP_GGUF_ARCH})
  message(FATAL_ERROR "[hipep-gguf] needs custom_kernels_${HIPEP_GGUF_ARCH}")
endif()
set(HIPEP_GGUF_ARCH ${HIPEP_GGUF_ARCH} PARENT_SCOPE)

hip_add_library(hipep_gguf STATIC
  GgufFile.cpp
  DevicePool.cpp
  KvPages.cpp
  Qwen4Model.cpp
  Dflash2Model.cpp
  Qwen4Engine.cpp
  Qwen4Sequence.cpp
  Qwen4Draft.cpp
  Qwen4Dflash2.cpp
  Ops.cpp
  Dense.hip
  Dflash2.hip
  Draft.hip
  Gdn.hip
  HeadPick.hip
  Kernels.hip
  Moe.hip
  Qsa.hip
  Step.hip
  StepGdn.hip
  StepMoe.hip
  INCLUDE_DIRECTORIES
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/include"
    "${PROJECT_SOURCE_DIR}/include"
  COMPILE_OPTIONS -std=c++17 -D_CRT_SECURE_NO_WARNINGS
  LINK_LIBRARIES custom_kernels_${HIPEP_GGUF_ARCH}
  OFFLOAD_ARCHS ${HIPEP_GGUF_ARCH})
