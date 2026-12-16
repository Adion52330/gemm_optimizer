
#include "gemm/kernels.hpp"

#include <algorithm>
#include <stdexcept>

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
) {
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::invalid_argument("Tile dimensions must be positive");
    }

    // Initialize output matrix
    std::fill(C, C + M * N, 0.0f);

    // Iterate over output tiles
    for (int ii = 0; ii < M; ii += BM) {

        for (int jj = 0; jj < N; jj += BN) {

            // Iterate over reduction tiles
            for (int kk = 0; kk < K; kk += BK) {

                int i_end = std::min(ii + BM, M);
                int j_end = std::min(jj + BN, N);
                int k_end = std::min(kk + BK, K);

                // Compute one output tile
                for (int i = ii; i < i_end; i++) {

                    for (int k = kk; k < k_end; k++) {

                        float aik = A[i * K + k];

                        for (int j = jj; j < j_end; j++) {

                            C[i * N + j] +=
                                aik * B[k * N + j];

                        }
                    }
                }
            }
        }
    }
}
