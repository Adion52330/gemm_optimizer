
#include <iostream>
#include <vector>
#include <chrono>
#include <omp.h>

int main() {
    const int N = 1024;

    std::vector<float> A(N * N, 1.0f);
    std::vector<float> B(N * N, 2.0f);
    std::vector<float> C(N * N, 0.0f);

    auto start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) {
        for (int k = 0; k < N; k++) {
            float aik = A[i * N + k];

            for (int j = 0; j < N; j++) {
                C[i * N + j] += aik * B[k * N + j];
            }
        }
    }

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = end - start;

    std::cout << "Threads: " << omp_get_max_threads() << '\n';
    std::cout << "Time: " << elapsed.count() << " seconds\n";
    std::cout << "C[0]: " << C[0] << '\n';
}
