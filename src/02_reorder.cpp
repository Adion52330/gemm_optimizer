
#include "gemm/kernels.hpp"

void gemm_reorder(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    for (int i = 0; i < M * N; i++) {
        C[i] = 0.0f;
    }

    for (int i = 0; i < M; i++) {

        for (int k = 0; k < K; k++) {

            float aik = A[i * K + k];

            for (int j = 0; j < N; j++) {

                C[i * N + j] += aik * B[k * N + j];

            }
        }
    }
}
