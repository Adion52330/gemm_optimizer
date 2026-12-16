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

## Day 2 — Cache Blocking and Matrix Packing

Implemented cache-blocked and packed GEMM kernels to improve data reuse and memory access efficiency.

### Engineering decisions

- Implemented three-dimensional cache tiling using \(B_M\), \(B_N\), and \(B_K\).
- Handled incomplete edge tiles using boundary-aware iteration.
- Experimented with tile configurations of 16×16×16, 32×32×32, 64×64×64, and 128×128×128.
- Implemented matrix packing by copying A and B sub-panels into contiguous memory buffers.
- Reused packed A panels across multiple output-column tiles.
- Verified numerical correctness against OpenBLAS using floating-point tolerance.

### Initial findings

- Larger tile configurations performed better than smaller configurations in the tested workload.
- The 128×128×128 blocked kernel achieved approximately 14.62 GFLOP/s at 2048×2048.
- Matrix packing improved data access efficiency and outperformed the loop-reordered implementation.

At 2048×2048, the packed kernel achieved:

- **22.06 GFLOP/s** throughput.
- **2.16× speedup** over loop-reordered GEMM.
- Maximum absolute numerical error of approximately \(2\times10^{-4}\) against OpenBLAS.

These experiments demonstrated the importance of data layout, panel reuse, and memory movement in high-performance matrix multiplication.