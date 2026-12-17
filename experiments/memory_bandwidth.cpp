
#include <iostream>
#include <vector>
#include <chrono>
#include <cstdint>

int main() {
    constexpr size_t N = 256ULL * 1024 * 1024;

    std::vector<uint64_t> data(N, 1);

    auto start = std::chrono::steady_clock::now();

    uint64_t sum = 0;
    for (size_t i = 0; i < N; ++i) {
        sum += data[i];
    }

    auto end = std::chrono::steady_clock::now();

    double seconds =
        std::chrono::duration<double>(end - start).count();

    double bytes = static_cast<double>(N) * sizeof(uint64_t);
    double bandwidth = bytes / seconds / 1e9;

    std::cout << "Sum: " << sum << '\n';
    std::cout << "Time: " << seconds << " seconds\n";
    std::cout << "Read bandwidth: "
              << bandwidth << " GB/s\n";
}
