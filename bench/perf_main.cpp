
#include <iostream>
#include <random>
#include <string>
#include <stdexcept>

#include "gemm/matrix.hpp"
#include "gemm/kernels.hpp"

int main(int argc, char* argv[]) {

    if (argc != 3) {
        std::cerr
            << "Usage: gemm_perf <naive|reorder|packed|simd4x16> <size>\n";
        return 1;
    }

    std::string kernel = argv[1];
    int N = std::stoi(argv[2]);

    if (N <= 0) {
        std::cerr << "Invalid matrix size\n";
        return 1;
    }

    gemm::Matrix A(N, N);
    gemm::Matrix B(N, N);
    gemm::Matrix C(N, N);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int i = 0; i < N * N; i++) {
        A.data()[i] = dist(rng);
        B.data()[i] = dist(rng);
    }

    auto run = [&]() {

        if (kernel == "naive") {
            gemm_naive(A.data(), B.data(), C.data(), N, N, N);
        }
        else if (kernel == "reorder") {
            gemm_reorder(A.data(), B.data(), C.data(), N, N, N);
        }
        else if (kernel == "packed") {
            gemm_packed(
                A.data(), B.data(), C.data(),
                N, N, N,
                128, 128, 128
            );
        }
        else if (kernel == "simd4x16") {
            gemm_simd_4x16(
                A.data(), B.data(), C.data(),
                N, N, N,
                128, 128, N
            );
        }
        else {
            throw std::runtime_error("Unknown kernel");
        }
    };

    // Warmup
    run();

    // Five measured executions
    for (int i = 0; i < 5; i++) {
        run();
    }

    double checksum = 0.0;

    for (int i = 0; i < N * N; i++) {
        checksum += C.data()[i];
    }

    std::cout << "Kernel: " << kernel << '\n';
    std::cout << "Size: " << N << '\n';
    std::cout << "Checksum: " << checksum << '\n';

    return 0;
}
