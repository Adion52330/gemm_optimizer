
#include "gemm/kernels.hpp"

#include <immintrin.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

void gemm_simd_4x16(
    const float* A,
    const float* B,
    float* C,
    int M, int N, int K,
    int BM, int BN, int BK
) {
    if (BM <= 0 || BN <= 0 || BK <= 0)
        throw std::invalid_argument("Invalid tile dimensions");

    constexpr int MR = 4;
    constexpr int NR = 16;

    std::fill(C, C + M * N, 0.0f);

    std::vector<float> packed_A(BM * BK);
    std::vector<float> packed_B(BK * BN);

    for (int ii = 0; ii < M; ii += BM) {
        int cur_BM = std::min(BM, M - ii);

        for (int kk = 0; kk < K; kk += BK) {
            int cur_BK = std::min(BK, K - kk);

            // Pack A
            for (int i = 0; i < cur_BM; ++i) {
                for (int k = 0; k < cur_BK; ++k) {
                    packed_A[i * BK + k] =
                        A[(ii + i) * K + kk + k];
                }
            }

            for (int jj = 0; jj < N; jj += BN) {
                int cur_BN = std::min(BN, N - jj);

                // Pack B
                for (int k = 0; k < cur_BK; ++k) {
                    for (int j = 0; j < cur_BN; ++j) {
                        packed_B[k * BN + j] =
                            B[(kk + k) * N + jj + j];
                    }
                }

                int full_rows = (cur_BM / MR) * MR;
                int full_cols = (cur_BN / NR) * NR;

                // 4 x 16 microkernel
                for (int i = 0; i < full_rows; i += MR) {
                for (int j = 0; j < full_cols; j += NR) {

                    float* cp = C + (ii + i) * N + jj + j;

                    __m256 c00 = _mm256_loadu_ps(cp);
                    __m256 c01 = _mm256_loadu_ps(cp + 8);

                    cp += N;
                    __m256 c10 = _mm256_loadu_ps(cp);
                    __m256 c11 = _mm256_loadu_ps(cp + 8);

                    cp += N;
                    __m256 c20 = _mm256_loadu_ps(cp);
                    __m256 c21 = _mm256_loadu_ps(cp + 8);

                    cp += N;
                    __m256 c30 = _mm256_loadu_ps(cp);
                    __m256 c31 = _mm256_loadu_ps(cp + 8);

                    for (int k = 0; k < cur_BK; ++k) {

                        const float* bp =
                            packed_B.data() + k * BN + j;

                        __m256 b0 = _mm256_loadu_ps(bp);
                        __m256 b1 = _mm256_loadu_ps(bp + 8);

                        const float* ap =
                            packed_A.data() + i * BK + k;

                        __m256 a0 = _mm256_set1_ps(ap[0 * BK]);
                        __m256 a1 = _mm256_set1_ps(ap[1 * BK]);
                        __m256 a2 = _mm256_set1_ps(ap[2 * BK]);
                        __m256 a3 = _mm256_set1_ps(ap[3 * BK]);

                        c00 = _mm256_fmadd_ps(a0, b0, c00);
                        c01 = _mm256_fmadd_ps(a0, b1, c01);

                        c10 = _mm256_fmadd_ps(a1, b0, c10);
                        c11 = _mm256_fmadd_ps(a1, b1, c11);

                        c20 = _mm256_fmadd_ps(a2, b0, c20);
                        c21 = _mm256_fmadd_ps(a2, b1, c21);

                        c30 = _mm256_fmadd_ps(a3, b0, c30);
                        c31 = _mm256_fmadd_ps(a3, b1, c31);
                    }

                    cp = C + (ii + i) * N + jj + j;

                    _mm256_storeu_ps(cp, c00);
                    _mm256_storeu_ps(cp + 8, c01);

                    cp += N;
                    _mm256_storeu_ps(cp, c10);
                    _mm256_storeu_ps(cp + 8, c11);

                    cp += N;
                    _mm256_storeu_ps(cp, c20);
                    _mm256_storeu_ps(cp + 8, c21);

                    cp += N;
                    _mm256_storeu_ps(cp, c30);
                    _mm256_storeu_ps(cp + 8, c31);
                }
            }

                // Scalar fallback for incomplete tiles
                for (int i = 0; i < cur_BM; ++i) {
                    for (int k = 0; k < cur_BK; ++k) {
                        float aik = packed_A[i * BK + k];

                        for (int j = 0; j < cur_BN; ++j) {
                            if (i < full_rows && j < full_cols)
                                continue;

                            C[(ii + i) * N + jj + j] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }
            }
        }
    }
}
