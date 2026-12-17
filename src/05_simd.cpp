
#include "gemm/kernels.hpp"

#include <immintrin.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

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
) {
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::invalid_argument("Invalid tile dimensions");
    }

    constexpr int MR = 4;
    constexpr int NR = 8;

    std::fill(C, C + M * N, 0.0f);

    std::vector<float> packed_A(BM * BK);
    std::vector<float> packed_B(BK * BN);

    for (int ii = 0; ii < M; ii += BM) {

        int cur_BM = std::min(BM, M - ii);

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

                // Register-blocked 4 x 8 micro-kernel
                for (int i = 0; i + MR <= cur_BM; i += MR) {

                    for (int j = 0; j + NR <= cur_BN; j += NR) {

                        __m256 c0 = _mm256_loadu_ps(
                            C + (ii + i + 0) * N + jj + j
                        );

                        __m256 c1 = _mm256_loadu_ps(
                            C + (ii + i + 1) * N + jj + j
                        );

                        __m256 c2 = _mm256_loadu_ps(
                            C + (ii + i + 2) * N + jj + j
                        );

                        __m256 c3 = _mm256_loadu_ps(
                            C + (ii + i + 3) * N + jj + j
                        );

                        for (int k = 0; k < cur_BK; k++) {

                            __m256 b = _mm256_loadu_ps(
                                packed_B.data() + k * BN + j
                            );

                            __m256 a0 = _mm256_set1_ps(
                                packed_A[(i + 0) * BK + k]
                            );

                            __m256 a1 = _mm256_set1_ps(
                                packed_A[(i + 1) * BK + k]
                            );

                            __m256 a2 = _mm256_set1_ps(
                                packed_A[(i + 2) * BK + k]
                            );

                            __m256 a3 = _mm256_set1_ps(
                                packed_A[(i + 3) * BK + k]
                            );

                            c0 = _mm256_fmadd_ps(a0, b, c0);
                            c1 = _mm256_fmadd_ps(a1, b, c1);
                            c2 = _mm256_fmadd_ps(a2, b, c2);
                            c3 = _mm256_fmadd_ps(a3, b, c3);
                        }

                        _mm256_storeu_ps(
                            C + (ii + i + 0) * N + jj + j, c0
                        );

                        _mm256_storeu_ps(
                            C + (ii + i + 1) * N + jj + j, c1
                        );

                        _mm256_storeu_ps(
                            C + (ii + i + 2) * N + jj + j, c2
                        );

                        _mm256_storeu_ps(
                            C + (ii + i + 3) * N + jj + j, c3
                        );
                    }
                }

                // Scalar fallback for incomplete micro-tiles
                for (int i = 0; i < cur_BM; i++) {
                    for (int k = 0; k < cur_BK; k++) {

                        float aik = packed_A[i * BK + k];

                        for (int j = 0; j < cur_BN; j++) {

                            if (i < (cur_BM / MR) * MR &&
                                j < (cur_BN / NR) * NR) {
                                continue;
                            }

                            C[(ii + i) * N + (jj + j)] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }
            }
        }
    }
}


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
) {
    if (BM <= 0 || BN <= 0 || BK <= 0) {
        throw std::invalid_argument("Invalid tile dimensions");
    }

    constexpr int MR = 6;
    constexpr int NR = 16;

    std::fill(C, C + M * N, 0.0f);

    std::vector<float> packed_A(BM * BK);
    std::vector<float> packed_B(BK * BN);

    for (int ii = 0; ii < M; ii += BM) {

        int cur_BM = std::min(BM, M - ii);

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

                // 6 x 16 micro-kernel
                for (int i = 0; i + MR <= cur_BM; i += MR) {

                    for (int j = 0; j + NR <= cur_BN; j += NR) {

                        // 12 vector accumulators
                        __m256 c00 = _mm256_loadu_ps(C + (ii+i+0)*N + jj+j);
                        __m256 c01 = _mm256_loadu_ps(C + (ii+i+0)*N + jj+j+8);

                        __m256 c10 = _mm256_loadu_ps(C + (ii+i+1)*N + jj+j);
                        __m256 c11 = _mm256_loadu_ps(C + (ii+i+1)*N + jj+j+8);

                        __m256 c20 = _mm256_loadu_ps(C + (ii+i+2)*N + jj+j);
                        __m256 c21 = _mm256_loadu_ps(C + (ii+i+2)*N + jj+j+8);

                        __m256 c30 = _mm256_loadu_ps(C + (ii+i+3)*N + jj+j);
                        __m256 c31 = _mm256_loadu_ps(C + (ii+i+3)*N + jj+j+8);

                        __m256 c40 = _mm256_loadu_ps(C + (ii+i+4)*N + jj+j);
                        __m256 c41 = _mm256_loadu_ps(C + (ii+i+4)*N + jj+j+8);

                        __m256 c50 = _mm256_loadu_ps(C + (ii+i+5)*N + jj+j);
                        __m256 c51 = _mm256_loadu_ps(C + (ii+i+5)*N + jj+j+8);

                        for (int k = 0; k < cur_BK; k++) {

                            // Load 16 B values
                            const float* bp =
                                packed_B.data() + k * BN + j;

                            __m256 b0 = _mm256_loadu_ps(bp);
                            __m256 b1 = _mm256_loadu_ps(bp + 8);

                            // Broadcast 6 A values
                            const float* ap =
                                packed_A.data() + k;

                            __m256 a;

                            a = _mm256_set1_ps(ap[(i+0)*BK]);
                            c00 = _mm256_fmadd_ps(a, b0, c00);
                            c01 = _mm256_fmadd_ps(a, b1, c01);

                            a = _mm256_set1_ps(ap[(i+1)*BK]);
                            c10 = _mm256_fmadd_ps(a, b0, c10);
                            c11 = _mm256_fmadd_ps(a, b1, c11);

                            a = _mm256_set1_ps(ap[(i+2)*BK]);
                            c20 = _mm256_fmadd_ps(a, b0, c20);
                            c21 = _mm256_fmadd_ps(a, b1, c21);

                            a = _mm256_set1_ps(ap[(i+3)*BK]);
                            c30 = _mm256_fmadd_ps(a, b0, c30);
                            c31 = _mm256_fmadd_ps(a, b1, c31);

                            a = _mm256_set1_ps(ap[(i+4)*BK]);
                            c40 = _mm256_fmadd_ps(a, b0, c40);
                            c41 = _mm256_fmadd_ps(a, b1, c41);

                            a = _mm256_set1_ps(ap[(i+5)*BK]);
                            c50 = _mm256_fmadd_ps(a, b0, c50);
                            c51 = _mm256_fmadd_ps(a, b1, c51);
                        }

                        // Store output tile
                        float* cp = C + (ii+i)*N + jj+j;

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

                        cp += N;
                        _mm256_storeu_ps(cp, c40);
                        _mm256_storeu_ps(cp + 8, c41);

                        cp += N;
                        _mm256_storeu_ps(cp, c50);
                        _mm256_storeu_ps(cp + 8, c51);
                    }
                }

                // Scalar fallback for incomplete micro-tiles
                const int full_rows = (cur_BM / MR) * MR;
                const int full_cols = (cur_BN / NR) * NR;

                for (int i = 0; i < cur_BM; i++) {
                    for (int k = 0; k < cur_BK; k++) {

                        float aik = packed_A[i * BK + k];

                        for (int j = 0; j < cur_BN; j++) {

                            if (i < full_rows && j < full_cols) {
                                continue;
                            }

                            C[(ii+i)*N + jj+j] +=
                                aik * packed_B[k * BN + j];
                        }
                    }
                }
            }
        }
    }
}
