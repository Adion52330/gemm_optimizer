
#include "gemm/kernels.hpp"

#include <immintrin.h>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <omp.h>

static inline void microkernel_4x16(
    const float* A,
    const float* B,
    float* C,
    int N,
    int BK,
    int BN,
    int cur_BK
) {
    // Eight AVX2 accumulators: 4 rows x 16 columns.
    __m256 c00 = _mm256_loadu_ps(C);
    __m256 c01 = _mm256_loadu_ps(C + 8);

    __m256 c10 = _mm256_loadu_ps(C + N);
    __m256 c11 = _mm256_loadu_ps(C + N + 8);

    __m256 c20 = _mm256_loadu_ps(C + 2 * N);
    __m256 c21 = _mm256_loadu_ps(C + 2 * N + 8);

    __m256 c30 = _mm256_loadu_ps(C + 3 * N);
    __m256 c31 = _mm256_loadu_ps(C + 3 * N + 8);

    for (int k = 0; k < cur_BK; ++k) {

        const float* bp = B + k * BN;

        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);

        __m256 a0 = _mm256_set1_ps(A[k]);
        __m256 a1 = _mm256_set1_ps(A[BK + k]);
        __m256 a2 = _mm256_set1_ps(A[2 * BK + k]);
        __m256 a3 = _mm256_set1_ps(A[3 * BK + k]);

        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);
    }

    _mm256_storeu_ps(C, c00);
    _mm256_storeu_ps(C + 8, c01);

    _mm256_storeu_ps(C + N, c10);
    _mm256_storeu_ps(C + N + 8, c11);

    _mm256_storeu_ps(C + 2 * N, c20);
    _mm256_storeu_ps(C + 2 * N + 8, c21);

    _mm256_storeu_ps(C + 3 * N, c30);
    _mm256_storeu_ps(C + 3 * N + 8, c31);
}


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
) {
    if (BM <= 0 || BN <= 0 || BK <= 0)
        throw std::invalid_argument("Invalid tile dimensions");

    constexpr int MR = 4;
    constexpr int NR = 16;

    std::fill(C, C + M * N, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int ii = 0; ii < M; ii += BM) {

        int cur_BM = std::min(BM, M - ii);

        // Private packing buffers for each thread.
        std::vector<float> packed_A(BM * BK);
        std::vector<float> packed_B(BK * BN);

        for (int kk = 0; kk < K; kk += BK) {

            int cur_BK = std::min(BK, K - kk);

            // Pack A.
            for (int i = 0; i < cur_BM; ++i) {
                for (int k = 0; k < cur_BK; ++k) {
                    packed_A[i * BK + k] =
                        A[(ii + i) * K + kk + k];
                }
            }

            for (int jj = 0; jj < N; jj += BN) {

                int cur_BN = std::min(BN, N - jj);

                // Pack B.
                for (int k = 0; k < cur_BK; ++k) {
                    for (int j = 0; j < cur_BN; ++j) {
                        packed_B[k * BN + j] =
                            B[(kk + k) * N + jj + j];
                    }
                }

                int full_rows = (cur_BM / MR) * MR;
                int full_cols = (cur_BN / NR) * NR;

                // SIMD computation: 4 rows x 16 columns.
                for (int i = 0; i < full_rows; i += MR) {
                    for (int j = 0; j < full_cols; j += NR) {

                        float* cp =
                            C + (ii + i) * N + jj + j;

                        const float* ap =
                            packed_A.data() + i * BK;

                        const float* bp =
                            packed_B.data() + j;

                        microkernel_4x16(
                            ap, bp, cp,
                            N, BK, BN, cur_BK
                        );
                    }
                }

                // Scalar remainder: rows not covered by a complete 4-row SIMD tile.
                // These rows need all columns, including the columns covered by SIMD
                // for the preceding rows.
                for (int i = full_rows; i < cur_BM; ++i) {
                    for (int k = 0; k < cur_BK; ++k) {
                        const float aik = packed_A[i * BK + k];
                        for (int j = 0; j < cur_BN; ++j) {
                            C[(ii + i) * N + jj + j] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }

                // Scalar remainder: columns not covered by a complete 16-column
                // SIMD tile, but only for rows already handled by the SIMD kernel.
                for (int i = 0; i < full_rows; ++i) {
                    for (int k = 0; k < cur_BK; ++k) {
                        const float aik = packed_A[i * BK + k];
                        for (int j = full_cols; j < cur_BN; ++j) {
                            C[(ii + i) * N + jj + j] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }
            }
        }
    }
}
