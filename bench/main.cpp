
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

    std::cout << std::fixed << std::setprecision(4);

    for (int N : sizes) {

        std::cout << "\nMatrix size: "
                  << N << " x " << N << "\n";

        gemm::Matrix A(N, N);
        gemm::Matrix B(N, N);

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

        gemm_naive(
            A.data(), B.data(), C_naive.data(),
            N, N, N
        );

        gemm_reorder(
            A.data(), B.data(), C_reorder.data(),
            N, N, N
        );

        float naive_error = max_error(C_naive, C_blas);
        float reorder_error = max_error(C_reorder, C_blas);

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

        double naive_gflops =
            calculate_gflops(N, N, N, naive_time);

        double reorder_gflops =
            calculate_gflops(N, N, N, reorder_time);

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
    }

    std::cout << "\nResults saved to results/benchmark.csv\n";

    return 0;
}
