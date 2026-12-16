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