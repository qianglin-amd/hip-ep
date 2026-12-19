##
# ** Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# ** Licensed under the MIT License.
##

# hipep-gguf: runs a GGUF model on hipep_gguf (lib/GgufRuntime).

include("${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/cmake/hip_utils.cmake")

hip_add_executable(hipep-gguf main.cpp
  INCLUDE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/lib/GgufRuntime"
    "${PROJECT_SOURCE_DIR}/lib/Runtime/Kernels/include"
    "${PROJECT_SOURCE_DIR}/include"
  COMPILE_OPTIONS -std=c++17 -D_CRT_SECURE_NO_WARNINGS
  LINK_LIBRARIES hipep_gguf custom_kernels_${HIPEP_GGUF_ARCH}
  OFFLOAD_ARCHS ${HIPEP_GGUF_ARCH})

install(TARGETS hipep-gguf RUNTIME DESTINATION bin)
