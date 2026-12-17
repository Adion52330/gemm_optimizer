
#include "gemm/kernels.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>
#include <omp.h>

void gemm_shared_packed_omp(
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
    if (BM <= 0 || BN <= 0 || BK <= 0)
        throw std::invalid_argument("Invalid tile dimensions");

    std::fill(C, C + M * N, 0.0f);

    // Shared B buffer: one packed K-panel for all N columns.
    std::vector<float> packed_B(BK * N);

    for (int kk = 0; kk < K; kk += BK) {

        int cur_BK = std::min(BK, K - kk);

        // Pack B only once for this K-panel.
        for (int k = 0; k < cur_BK; ++k) {
            for (int j = 0; j < N; ++j) {
                packed_B[k * N + j] =
                    B[(kk + k) * N + j];
            }
        }

        // Parallelize independent output row tiles.
        #pragma omp parallel for schedule(static)
        for (int ii = 0; ii < M; ii += BM) {

            int cur_BM = std::min(BM, M - ii);

            // Each iteration owns its A packing buffer.
            std::vector<float> packed_A(BM * BK);

            for (int i = 0; i < cur_BM; ++i) {
                for (int k = 0; k < cur_BK; ++k) {
                    packed_A[i * BK + k] =
                        A[(ii + i) * K + kk + k];
                }
            }

            // Compute using shared packed B.
            for (int i = 0; i < cur_BM; ++i) {

                for (int k = 0; k < cur_BK; ++k) {

                    float aik = packed_A[i * BK + k];

                    for (int jj = 0; jj < N; jj += BN) {

                        int cur_BN = std::min(BN, N - jj);

                        for (int j = 0; j < cur_BN; ++j) {

                            C[(ii + i) * N + jj + j] +=
                                aik * packed_B[k * N + jj + j];
                        }
                    }
                }
            }
        }
    }
}
