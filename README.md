# C++ GEMM Optimizer - Systems Project

## Day 1 - Baseline GEMM and Memory Optimization

Implemented two single-threaded FP32 General Matrix Multiplication (GEMM) kernels in C++20:

- **Naive GEMM:** Conventional `i-j-k` loop ordering.
- **Loop-reordered GEMM:** `i-k-j` ordering to improve spatial locality and reduce redundant memory accesses.

### Engineering decisions

- Implemented contiguous row-major matrix storage.
- Used 64-byte aligned memory allocation.
- Built a CMake-based project.
- Verified numerical correctness against OpenBLAS using floating-point tolerance.
- Developed a reproducible benchmarking harness using deterministic random inputs, warmup iterations and repeated measurements.
- Measured throughput in GFLOP/s.
- Used Linux `perf stat` to investigate CPU cycles, instructions and cache behavior.

### Initial findings

Loop reordering significantly improved performance compared with naive matrix multiplication.

At 2048 × 2048, the reordered kernel achieved approximately **12.12× speedup** in the initial benchmark.

Hardware-counter profiling at 1024 × 1024 showed:

- L1 data-cache load misses decreased from approximately 5.67 billion to 313.72 million.
- L1 data-cache load miss rate decreased from approximately 69.95% to 9.39%.

These results demonstrate the importance of memory access patterns and spatial locality in numerical computing.