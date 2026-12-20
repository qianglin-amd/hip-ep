/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIPEP_GGUF_HIPCHECK_H
#define HIPEP_GGUF_HIPCHECK_H

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace hipep::gguf {

[[noreturn]] inline void hipFail(const char *what, const char *file, int line,
                                 const std::string &detail) {
  throw std::runtime_error(std::string(what) + " failed at " + file + ":" +
                           std::to_string(line) + ": " + detail);
}

} // namespace hipep::gguf

// A HIP runtime call that must succeed.
#define HIPEP_HIP(call)                                                        \
  do {                                                                         \
    hipError_t hipep_err_ = (call);                                            \
    if (hipep_err_ != hipSuccess)                                              \
      ::hipep::gguf::hipFail(#call, __FILE__, __LINE__,                        \
                             hipGetErrorString(hipep_err_));                   \
  } while (0)

// A custom-kernel launcher that returns 0 on success.
#define HIPEP_KERNEL(call)                                                     \
  do {                                                                         \
    int hipep_status_ = static_cast<int>(call);                                \
    if (hipep_status_ != 0)                                                    \
      ::hipep::gguf::hipFail(#call, __FILE__, __LINE__,                        \
                             "status " + std::to_string(hipep_status_));       \
  } while (0)

#endif // HIPEP_GGUF_HIPCHECK_H
