#pragma once

void gemm_naive(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
);

void gemm_reorder(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
);

void gemm_blocked(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

void gemm_packed(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

void gemm_simd(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

void gemm_simd_6x16(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

struct GemmPackedTimings {
    double pack_A = 0.0;
    double pack_B = 0.0;
    double compute = 0.0;
};

void gemm_packed_profiled(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    int BM, int BN, int BK,
    GemmPackedTimings* timings
);

void gemm_packed_omp(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

void gemm_simd_4x16(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    int BM, int BN, int BK
);

void gemm_packed_simd_omp(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int BM,
    int BN,
    int BK
);

void gemm_shared_packed_omp(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    int BM, int BN, int BK
);