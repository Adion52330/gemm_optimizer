
#include <iostream>
#include <thread>
#include <chrono>
#include <cstdint>
#include <new>

constexpr long long ITERATIONS = 100'000'000;

// Version 1: counters may share a cache line.
struct Unpadded {
    uint64_t a = 0;
    uint64_t b = 0;
};

// Version 2: counters occupy separate cache lines.
struct Padded {
    alignas(64) uint64_t a = 0;
    alignas(64) uint64_t b = 0;
};

template <typename T>
double benchmark() {
    T counters;

    auto start = std::chrono::steady_clock::now();

    std::thread t1([&]() {
        for (long long i = 0; i < ITERATIONS; ++i)
            counters.a++;
    });

    std::thread t2([&]() {
        for (long long i = 0; i < ITERATIONS; ++i)
            counters.b++;
    });

    t1.join();
    t2.join();

    auto end = std::chrono::steady_clock::now();

    if (counters.a != ITERATIONS ||
        counters.b != ITERATIONS) {
        std::cerr << "Incorrect result!\n";
    }

    return std::chrono::duration<double>(end - start).count();
}

int main() {
    std::cout << "Unpadded size: "
              << sizeof(Unpadded) << " bytes\n";

    std::cout << "Padded size: "
              << sizeof(Padded) << " bytes\n";

    for (int i = 0; i < 3; ++i) {
        double unpadded = benchmark<Unpadded>();
        double padded = benchmark<Padded>();

        std::cout << "\nRun " << i + 1 << '\n';
        std::cout << "Unpadded: " << unpadded << " s\n";
        std::cout << "Padded:   " << padded << " s\n";
        std::cout << "Speedup:  "
                  << unpadded / padded << "x\n";
    }
}

