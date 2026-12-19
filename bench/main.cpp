
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <string>

#include <cblas.h>

#include "gemm/matrix.hpp"
#include "gemm/kernels.hpp"

using Clock = std::chrono::steady_clock;

constexpr float TOLERANCE = 1e-3f;

void fill_random(gemm::Matrix& A, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (std::size_t i = 0; i < A.rows() * A.cols(); i++) {
        A.data()[i] = dist(rng);
    }
}

float max_error(const gemm::Matrix& A, const gemm::Matrix& B) {
    float error = 0.0f;

    for (std::size_t i = 0; i < A.rows(); i++) {
        for (std::size_t j = 0; j < A.cols(); j++) {
            error = std::max(
                error,
                std::abs(A(i, j) - B(i, j))
            );
        }
    }

    return error;
}

bool verify(
    const gemm::Matrix& actual,
    const gemm::Matrix& reference
) {
    for (std::size_t i = 0; i < actual.rows(); i++) {
        for (std::size_t j = 0; j < actual.cols(); j++) {

            float diff = std::abs(
                actual(i, j) - reference(i, j)
            );

            if (diff > TOLERANCE) {
                return false;
            }
        }
    }

    return true;
}

double benchmark(
    auto&& kernel,
    int warmups = 1,
    int repetitions = 5
) {
    // Warmup
    for (int i = 0; i < warmups; i++) {
        kernel();
    }

    std::vector<double> times;

    for (int i = 0; i < repetitions; i++) {

        auto start = Clock::now();

        kernel();

        auto end = Clock::now();

        double seconds =
            std::chrono::duration<double>(end - start).count();

        times.push_back(seconds);
    }

    std::sort(times.begin(), times.end());

    return times[times.size() / 2];
}

double calculate_gflops(
    int M,
    int N,
    int K,
    double seconds
) {
    double operations = 2.0 * M * N * K;

    return operations / (seconds * 1e9);
}

int main(int argc, char* argv[]) {

    std::vector<int> sizes = {256, 512, 1024, 2048};

    if (argc > 1) {
        sizes.clear();

        for (int i = 1; i < argc; i++) {
            sizes.push_back(std::stoi(argv[i]));
        }
    }

    // Deterministic random generator
    std::mt19937 rng(12345);

    std::ofstream csv("results/benchmark.csv");

    csv << "kernel,size,seconds,gflops\n";

    std::cout << std::fixed << std::setprecision(9);

    for (int N : sizes) {

        std::cout << "\nMatrix size: "
                  << N << " x " << N << "\n";

        gemm::Matrix A(N, N);
        gemm::Matrix B(N, N);
        gemm::Matrix C_blocked(N, N);
        gemm::Matrix C_packed(N, N);
        gemm::Matrix C_simd(N, N);
        gemm::Matrix C_simd_6x16(N, N);
        gemm::Matrix C_packed_omp(N, N);
        gemm::Matrix C_simd_4x16(N, N);
        gemm::Matrix C_new(N, N);
        gemm::Matrix C_shared_omp(N, N);

        gemm::Matrix C_naive(N, N);
        gemm::Matrix C_reorder(N, N);
        gemm::Matrix C_blas(N, N);

        fill_random(A, rng);
        fill_random(B, rng);

        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            N, N, N,
            1.0f,
            A.data(), N,
            B.data(), N,
            0.0f,
            C_blas.data(), N
        );

        // New packed SIMD OpenMP implementation
        gemm_packed_simd_omp(
            A.data(),
            B.data(),
            C_new.data(),
            N, N, N,
            128, 128, 128
        );

        float new_error = max_error(C_new, C_blas);
        bool new_ok = verify(C_new, C_blas);

        std::cout << "Packed SIMD OpenMP correctness: "
                << (new_ok ? "PASS" : "FAIL")
                << " | Error: " << new_error << '\n';

        if (!new_ok) {
            std::cerr << "Packed SIMD OpenMP failed!\n";
            return 1;
        }

        gemm_naive(
            A.data(), B.data(), C_naive.data(),
            N, N, N
        );

        gemm_reorder(
            A.data(), B.data(), C_reorder.data(),
            N, N, N
        );

        gemm_blocked(
            A.data(),
            B.data(),
            C_blocked.data(),
            N, N, N,
            64, 64, 64
        );

        gemm_packed(
            A.data(),
            B.data(),
            C_packed.data(),
            N, N, N,
            128, 128, 128
        );

        gemm_shared_packed_omp(
            A.data(), B.data(), C_shared_omp.data(),
            N, N, N,
            128, 128, 128
        );

        std::cout << "Shared packed OpenMP correctness: "
                << (verify(C_shared_omp, C_blas) ? "PASS" : "FAIL")
                << '\n';

        float naive_error = max_error(C_naive, C_blas);
        float reorder_error = max_error(C_reorder, C_blas);
        float blocked_error = max_error(C_blocked, C_blas);
        float packed_error = max_error(C_packed, C_blas);
        gemm_simd_4x16(
            A.data(),
            B.data(),
            C_simd_4x16.data(),
            N, N, N,
            128, 128, 128
        );

        float simd_4x16_error = max_error(C_simd_4x16, C_blas);

        bool simd_4x16_ok = verify(C_simd_4x16, C_blas);

        std::cout << "SIMD 4x16 correctness: "
                << (simd_4x16_ok ? "PASS" : "FAIL")
                << " | Error: " << simd_4x16_error << '\n';

        if (!simd_4x16_ok) {
            std::cerr << "SIMD 4x16 correctness failure!\n";
            return 1;
        }
        double packed_omp_time = benchmark([&]() {
        gemm_packed_omp(
            A.data(),
            B.data(),
            C_packed_omp.data(),
            N, N, N,
            128, 128, 128
        );
    });

    double packed_omp_gflops =
        calculate_gflops(N, N, N, packed_omp_time);

    std::cout << "Packed OpenMP: "
            << packed_omp_time << " seconds | "
            << packed_omp_gflops << " GFLOP/s\n";

    bool omp_ok = verify(C_packed_omp, C_blas);

    std::cout << "Packed OpenMP correctness: "
            << (omp_ok ? "PASS" : "FAIL") << '\n';
        gemm_simd_6x16(
            A.data(),
            B.data(),
            C_simd_6x16.data(),
            N, N, N,
            128, 128, 128
        );

        float error = max_error(C_simd_6x16, C_blas);

        bool ok = verify(C_simd_6x16, C_blas);

        std::cout << "SIMD 6x16 correctness: "
                << (ok ? "PASS" : "FAIL")
                << " | Error: " << error << '\n';
        gemm_simd(
            A.data(),
            B.data(),
            C_simd.data(),
            N, N, N,
            128, 128, 128
        );

        bool simd_ok = verify(C_simd, C_blas);

        float simd_error = max_error(C_simd, C_blas);

        std::cout << "SIMD correctness: "
                << (simd_ok ? "PASS" : "FAIL")
                << " | Error: " << simd_error << '\n';

        if (!simd_ok) {
            std::cerr << "SIMD correctness failure!\n";
            return 1;
        }

        bool packed_ok = verify(C_packed, C_blas);

        std::cout << "Packed correctness: "
                << (packed_ok ? "PASS" : "FAIL")
                << " | Error: " << packed_error << '\n';

        bool blocked_ok = verify(C_blocked, C_blas);

        std::cout << "Blocked correctness: "
                << (blocked_ok ? "PASS" : "FAIL")
                << " | max error: " << blocked_error << '\n';

        if (!blocked_ok) {
            std::cerr << "Blocked GEMM failed!\n";
            return 1;
        }                                                                               

        bool naive_ok = verify(C_naive, C_blas);
        bool reorder_ok = verify(C_reorder, C_blas);

        std::cout << "Naive correctness: "
                  << (naive_ok ? "PASS" : "FAIL")
                  << " | max error: " << naive_error << '\n';

        std::cout << "Reorder correctness: "
                  << (reorder_ok ? "PASS" : "FAIL")
                  << " | max error: " << reorder_error << '\n';

        if (!naive_ok || !reorder_ok) {
            std::cerr << "Correctness failure. Skipping benchmark.\n";
            return 1;
        }

        double naive_time = benchmark([&]() {
            gemm_naive(
                A.data(), B.data(), C_naive.data(),
                N, N, N
            );
        });

        // Benchmark reordered kernel
        double reorder_time = benchmark([&]() {
            gemm_reorder(
                A.data(), B.data(), C_reorder.data(),
                N, N, N
            );
        });

        double packed_time = benchmark([&]() {
            gemm_packed(
                A.data(),
                B.data(),
                C_packed.data(),
                N, N, N,
                128, 128, 128
            );
        });

        GemmPackedTimings timings;

        gemm_packed_profiled(
            A.data(),
            B.data(),
            C_packed.data(),
            N, N, N,
            128, 128, 128,
            &timings
        );

        double simd_4x16_time = benchmark([&]() {
            gemm_simd_4x16(
                A.data(),
                B.data(),
                C_simd_4x16.data(),
                N, N, N,
                128, 128, N
            );
        });

        double new_kernel_time = benchmark([&]() {
            gemm_packed_simd_omp(
                A.data(),
                B.data(),
                C_new.data(),
                N, N, N,
                128, 128, 128
            );
        });

        // Benchmark shared packed OpenMP
        double shared_omp_time = benchmark([&]() {
            gemm_shared_packed_omp(
                A.data(),
                B.data(),
                C_shared_omp.data(),
                N, N, N,
                128, 128, 128
            );
        });

        double blas_time = benchmark([&]() {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasNoTrans,
                N, N, N,
                1.0f,
                A.data(), N,
                B.data(), N,
                0.0f,
                C_blas.data(), N
            );
        });

        double blas_gflops =
            calculate_gflops(N, N, N, blas_time);

        std::cout << "CBLAS: "
                << blas_time << " seconds | "
                << blas_gflops << " GFLOP/s\n";

        double shared_omp_gflops =
            calculate_gflops(N, N, N, shared_omp_time);

        std::cout << "Shared Packed OpenMP: "
                << shared_omp_time << " seconds | "
                << shared_omp_gflops << " GFLOP/s\n";

        double new_kernel_gflops =
            calculate_gflops(N, N, N, new_kernel_time);

        std::cout << "Packed SIMD OpenMP: "
                << new_kernel_time << " seconds | "
                << new_kernel_gflops << " GFLOP/s\n";

        std::cout << "\nPacked GEMM breakdown:\n";

        std::cout << "A packing: "
                << timings.pack_A << " seconds\n";

        std::cout << "B packing: "
                << timings.pack_B << " seconds\n";

        std::cout << "Computation: "
                << timings.compute << " seconds\n";

        std::cout << "Total measured phases: "
                << timings.pack_A + timings.pack_B + timings.compute
                << " seconds\n";

        double simd_time = benchmark([&]() {
            gemm_simd(
                A.data(),
                B.data(),
                C_simd.data(),
                N, N, N,
                128, 128, 128
            );
        });

        double simd_6x16_time = benchmark([&]() {
            gemm_simd_6x16(
                A.data(),
                B.data(),
                C_simd_6x16.data(),
                N, N, N,
                128, 128, 128
            );
        });

        double simd_6x16_gflops =
            calculate_gflops(N, N, N, simd_6x16_time);

        std::cout << "SIMD 6x16: "
                << simd_6x16_time << " seconds | "
                << simd_6x16_gflops << " GFLOP/s\n";

        double simd_gflops =
            calculate_gflops(N, N, N, simd_time);

        double simd_4x16_gflops =
            calculate_gflops(N, N, N, simd_4x16_time);

            std::cout << "SIMD 4x16: "
          << simd_4x16_time << " seconds | "
          << simd_4x16_gflops << " GFLOP/s\n";

        std::cout << "SIMD: "
                << simd_time << " seconds | "
                << simd_gflops << " GFLOP/s\n";

        double packed_gflops =
            calculate_gflops(N, N, N, packed_time);

        std::cout << "Packed: "
                << packed_time << " seconds | "
                << packed_gflops << " GFLOP/s\n";         

        double naive_gflops =
            calculate_gflops(N, N, N, naive_time);

        double reorder_gflops =
            calculate_gflops(N, N, N, reorder_time);

                
        const int tile_sizes[] = {16, 32, 64, 128};

        for (int tile : tile_sizes) {

            double blocked_time = benchmark([&]() {
                gemm_blocked(
                    A.data(),
                    B.data(),
                    C_blocked.data(),
                    N, N, N,
                    tile, tile, tile
                );
            });

            double blocked_gflops =
                calculate_gflops(N, N, N, blocked_time);

            float error = max_error(C_blocked, C_blas);

            std::cout << "\nBlocked tile: "
                    << tile << " x "
                    << tile << " x "
                    << tile << '\n';

            std::cout << "Time: "
                    << blocked_time << " seconds\n";

            std::cout << "GFLOP/s: "
                    << blocked_gflops << '\n';

            std::cout << "Correctness: "
                    << (verify(C_blocked, C_blas) ? "PASS" : "FAIL")
                    << " | Error: " << error << '\n';

            csv << "blocked_" << tile << ","
                << N << ","
                << blocked_time << ","
                << blocked_gflops << "\n";
        }
    


        std::cout << "\nPerformance:\n";

        std::cout << "Naive: "
                  << naive_time << " seconds | "
                  << naive_gflops << " GFLOP/s\n";

        std::cout << "Reorder: "
                  << reorder_time << " seconds | "
                  << reorder_gflops << " GFLOP/s\n";

        std::cout << "Speedup: "
                  << naive_time / reorder_time
                  << "x\n";

        csv << "naive," << N << ","
            << naive_time << "," << naive_gflops << "\n";

        csv << "reorder," << N << ","
            << reorder_time << "," << reorder_gflops << "\n";
        
        csv << "simd_4x8," << N << ","
            << simd_time << ","
            << simd_gflops << "\n";

        csv << "simd_4x16," << N << ","
    << simd_4x16_time << ","
    << simd_4x16_gflops << "\n";
        
    }

    std::cout << "\nResults saved to results/benchmark.csv\n";

    return 0;
}
