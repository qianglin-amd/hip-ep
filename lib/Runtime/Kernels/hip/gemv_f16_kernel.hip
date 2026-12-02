/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>

#include "hip_custom_kernels.h"

// fp16 GEMV out[N] = a[K] . B[K, N], B row-major (N contiguous), for the
// narrow MatMuls of a decode step (an MoE router: K=2880, N=128).
//
// Each workgroup owns LANES_N * kVec columns over all of K: LANES_N lanes each
// load one 16-byte vector (8 columns) of a row, kThreads / LANES_N row groups
// stride over K, and the row groups reduce through LDS. Every workgroup reads
// the same rows, so a row's 2*N bytes are fetched from DRAM once and served to
// the rest from L2. Wider outputs take more lanes per row so the workgroup
// count, and with it the number of busy CUs, grows more slowly than N.
static constexpr int kVec = 8;
static constexpr int kThreads = 256;

template <int LANES_N>
__global__ void __launch_bounds__(kThreads)
gemv_f16_kn_kernel(const __half* __restrict__ a, const __half* __restrict__ B,
                   __half* __restrict__ out, int K, int N) {
  constexpr int kRows = kThreads / LANES_N;
  constexpr int kCols = kVec * LANES_N;
  const int ln = threadIdx.x % LANES_N;
  const int rg = threadIdx.x / LANES_N;
  const int col = (blockIdx.x * LANES_N + ln) * kVec;

  float acc[kVec];
#pragma unroll
  for (int v = 0; v < kVec; v++) acc[v] = 0.0f;
  if (col < N) {
#pragma unroll 4
    for (int k = rg; k < K; k += kRows) {
      const float av = __half2float(a[k]);
      const uint4 w =
          *reinterpret_cast<const uint4*>(B + static_cast<size_t>(k) * N + col);
      const __half2* h = reinterpret_cast<const __half2*>(&w);
#pragma unroll
      for (int v = 0; v < kVec / 2; v++) {
        const float2 f = __half22float2(h[v]);
        acc[2 * v] += av * f.x;
        acc[2 * v + 1] += av * f.y;
      }
    }
  }

  __shared__ float red[kRows][kCols + 1];
#pragma unroll
  for (int v = 0; v < kVec; v++) red[rg][ln * kVec + v] = acc[v];
  __syncthreads();
  for (int i = threadIdx.x; i < kCols; i += blockDim.x) {
    float s = 0.0f;
    for (int r = 0; r < kRows; r++) s += red[r][i];
    const int c = blockIdx.x * kCols + i;
    if (c < N) out[c] = __float2half(s);
  }
}

template <int LANES_N>
static void launch_gemv_f16_kn(hipStream_t s, const __half* a, const __half* B,
                               __half* out, int64_t K, int64_t N) {
  constexpr int kCols = kVec * LANES_N;
  const unsigned grid = static_cast<unsigned>((N + kCols - 1) / kCols);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_kn_kernel<LANES_N>), dim3(grid),
                     dim3(kThreads), 0, s, a, B, out, static_cast<int>(K),
                     static_cast<int>(N));
}

// fp16 out[M, N] = a[M, K] . B[N, K]^T with B row-major (K contiguous), the
// layout of a Linear weight, for M <= kNkMaxM rows: a decode step. One wave
// per output column reads that column's K weights as 16-byte vectors, four in
// flight per lane, and reduces through shuffles; the weight is read once
// however many rows there are.
static constexpr int kNkMaxM = 4;
static constexpr int kNkWaves = kThreads / 32;

template <int M>
__global__ void __launch_bounds__(kThreads)
gemv_f16_nk_kernel(const __half* __restrict__ a, const __half* __restrict__ B,
                   __half* __restrict__ out, int K, int N) {
  const int lane = threadIdx.x % 32;
  const int n = blockIdx.x * kNkWaves + threadIdx.x / 32;
  if (n >= N)
    return;
  const uint4* brow =
      reinterpret_cast<const uint4*>(B + static_cast<size_t>(n) * K);
  const int vecs = K / kVec;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0.0f;
#pragma unroll 4
  for (int v = lane; v < vecs; v += 32) {
    const uint4 w = brow[v];
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
#pragma unroll
    for (int m = 0; m < M; m++) {
      const uint4 x = reinterpret_cast<const uint4*>(
          a + static_cast<size_t>(m) * K)[v];
      const __half2* xh = reinterpret_cast<const __half2*>(&x);
#pragma unroll
      for (int i = 0; i < kVec / 2; i++) {
        const float2 wf = __half22float2(wh[i]);
        const float2 xf = __half22float2(xh[i]);
        acc[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[m]));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    float s = acc[m];
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_xor(s, off, 32);
    if (lane == 0)
      out[static_cast<size_t>(m) * N + n] = __float2half(s);
  }
}

extern "C" int hip_gemv_f16_nk(void* stream, const void* a, const void* B,
                               void* out, int64_t M, int64_t K, int64_t N) {
  if (M <= 0 || M > kNkMaxM || K <= 0 || N <= 0 || K > INT32_MAX ||
      N > INT32_MAX || (K % kVec) != 0 ||
      ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(B)) %
       16) != 0) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_nk: unsupported M=%lld "
                    "K=%lld N=%lld (M <= %d, K a multiple of %d, a and B "
                    "16-byte aligned)\n",
            (long long)M, (long long)K, (long long)N, kNkMaxM, kVec);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto* pa = static_cast<const __half*>(a);
  const auto* pB = static_cast<const __half*>(B);
  auto* po = static_cast<__half*>(out);
  const dim3 grid(static_cast<unsigned>((N + kNkWaves - 1) / kNkWaves));
  (void)hipGetLastError();
  switch (M) {
  case 1:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_nk_kernel<1>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K),
                       static_cast<int>(N));
    break;
  case 2:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_nk_kernel<2>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K),
                       static_cast<int>(N));
    break;
  case 3:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_nk_kernel<3>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K),
                       static_cast<int>(N));
    break;
  default:
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_nk_kernel<4>), grid,
                       dim3(kThreads), 0, s, pa, pB, po, static_cast<int>(K),
                       static_cast<int>(N));
    break;
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_nk failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}

extern "C" int hip_gemv_f16_kn(void* stream, const void* a, const void* B,
                               void* out, int64_t K, int64_t N) {
  if (K <= 0 || N <= 0 || K > INT32_MAX || N > INT32_MAX || (N % kVec) != 0 ||
      (reinterpret_cast<uintptr_t>(B) % 16) != 0) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_kn: unsupported K=%lld "
                    "N=%lld (N must be a multiple of %d, B 16-byte aligned)\n",
            (long long)K, (long long)N, kVec);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto* pa = static_cast<const __half*>(a);
  const auto* pB = static_cast<const __half*>(B);
  auto* po = static_cast<__half*>(out);
  (void)hipGetLastError();
  if (N <= 32)
    launch_gemv_f16_kn<1>(s, pa, pB, po, K, N);
  else if (N <= 128)
    launch_gemv_f16_kn<2>(s, pa, pB, po, K, N);
  else if (N <= 256)
    launch_gemv_f16_kn<4>(s, pa, pB, po, K, N);
  else
    launch_gemv_f16_kn<8>(s, pa, pB, po, K, N);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_kn failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}
