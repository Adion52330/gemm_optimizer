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