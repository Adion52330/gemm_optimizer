
#include "gemm/kernels.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>
#include <omp.h>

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
) {
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::invalid_argument("Invalid tile dimensions");
    }

    // Initialize output before parallel execution.
    std::fill(C, C + M * N, 0.0f);

    // Each thread owns a different row tile of C.
    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < M; ii += BM) {

        int cur_BM = std::min(BM, M - ii);

        // Private buffers: every thread gets its own.
        std::vector<float> packed_A(BM * BK);
        std::vector<float> packed_B(BK * BN);

        for (int kk = 0; kk < K; kk += BK) {

            int cur_BK = std::min(BK, K - kk);

            // Pack A panel
            for (int i = 0; i < cur_BM; i++) {
                for (int k = 0; k < cur_BK; k++) {
                    packed_A[i * BK + k] =
                        A[(ii + i) * K + (kk + k)];
                }
            }

            for (int jj = 0; jj < N; jj += BN) {

                int cur_BN = std::min(BN, N - jj);

                // Pack B panel
                for (int k = 0; k < cur_BK; k++) {
                    for (int j = 0; j < cur_BN; j++) {
                        packed_B[k * BN + j] =
                            B[(kk + k) * N + (jj + j)];
                    }
                }

                // Compute
                for (int i = 0; i < cur_BM; i++) {
                    for (int k = 0; k < cur_BK; k++) {

                        float aik = packed_A[i * BK + k];

                        for (int j = 0; j < cur_BN; j++) {
                            C[(ii + i) * N + (jj + j)] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }
            }
        }
    }
}
