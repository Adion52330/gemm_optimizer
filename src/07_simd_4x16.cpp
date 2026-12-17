
#include "gemm/kernels.hpp"

#include <immintrin.h>
#include <algorithm>
#include <stdexcept>
#include <vector>


static inline void microkernel_2x16(
    const float* A,
    const float* B,
    float* C,
    int N,
    int BK,
    int BN,
    int K
) {
    // Two rows, sixteen columns.
    // Two independent accumulation chains.

    __m256 c00e = _mm256_loadu_ps(C);
    __m256 c01e = _mm256_loadu_ps(C + 8);

    __m256 c10e = _mm256_loadu_ps(C + N);
    __m256 c11e = _mm256_loadu_ps(C + N + 8);

    __m256 c00o = _mm256_setzero_ps();
    __m256 c01o = _mm256_setzero_ps();
    __m256 c10o = _mm256_setzero_ps();
    __m256 c11o = _mm256_setzero_ps();

    int k = 0;

    // Process two K values per iteration.
    for (; k + 1 < K; k += 2) {

        const float* bp0 = B + k * BN;
        const float* bp1 = B + (k + 1) * BN;

        __m256 b00 = _mm256_loadu_ps(bp0);
        __m256 b01 = _mm256_loadu_ps(bp0 + 8);

        __m256 b10 = _mm256_loadu_ps(bp1);
        __m256 b11 = _mm256_loadu_ps(bp1 + 8);

        __m256 a00 = _mm256_set1_ps(A[k]);
        __m256 a10 = _mm256_set1_ps(A[BK + k]);

        __m256 a01 = _mm256_set1_ps(A[k + 1]);
        __m256 a11 = _mm256_set1_ps(A[BK + k + 1]);

        // Even accumulation chain.
        c00e = _mm256_fmadd_ps(a00, b00, c00e);
        c01e = _mm256_fmadd_ps(a00, b01, c01e);

        c10e = _mm256_fmadd_ps(a10, b00, c10e);
        c11e = _mm256_fmadd_ps(a10, b01, c11e);

        // Odd accumulation chain.
        c00o = _mm256_fmadd_ps(a01, b10, c00o);
        c01o = _mm256_fmadd_ps(a01, b11, c01o);

        c10o = _mm256_fmadd_ps(a11, b10, c10o);
        c11o = _mm256_fmadd_ps(a11, b11, c11o);
    }

    // Handle an odd remaining K value.
    if (k < K) {
        const float* bp = B + k * BN;

        __m256 b0 = _mm256_loadu_ps(bp);
        __m256 b1 = _mm256_loadu_ps(bp + 8);

        __m256 a0 = _mm256_set1_ps(A[k]);
        __m256 a1 = _mm256_set1_ps(A[BK + k]);

        c00e = _mm256_fmadd_ps(a0, b0, c00e);
        c01e = _mm256_fmadd_ps(a0, b1, c01e);

        c10e = _mm256_fmadd_ps(a1, b0, c10e);
        c11e = _mm256_fmadd_ps(a1, b1, c11e);
    }

    // Combine the two independent accumulation chains.
    c00e = _mm256_add_ps(c00e, c00o);
    c01e = _mm256_add_ps(c01e, c01o);

    c10e = _mm256_add_ps(c10e, c10o);
    c11e = _mm256_add_ps(c11e, c11o);

    _mm256_storeu_ps(C, c00e);
    _mm256_storeu_ps(C + 8, c01e);

    _mm256_storeu_ps(C + N, c10e);
    _mm256_storeu_ps(C + N + 8, c11e);
}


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
                
                for (int i = 0; i < full_rows; i += 4) {

                    for (int j = 0; j < full_cols; j += 16) {

                        float* cp = C + (ii + i) * N + jj + j;

                        const float* ap = packed_A.data() + i * BK;
                        const float* bp = packed_B.data() + j;

                        // First two rows.
                        microkernel_2x16(
                            ap,
                            bp,
                            cp,
                            N, BK, BN, cur_BK
                        );

                        // Next two rows.
                        microkernel_2x16(
                            ap + 2 * BK,
                            bp,
                            cp + 2 * N,
                            N, BK, BN, cur_BK
                        );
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
