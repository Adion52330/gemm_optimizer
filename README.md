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

## Day 2 - Cache Blocking and Matrix Packing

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

## Day 3 - SIMD Optimization and Register Blocking

### Objectives
- Understand SIMD (Single Instruction, Multiple Data).
- Learn how AVX2 and FMA instructions accelerate matrix multiplication.
- Understand register blocking and microkernels.
- Compare compiler auto-vectorization with hand-written SIMD intrinsics.
- Inspect performance using benchmarking and Linux `perf`.

### Concepts Learned

**1. SIMD**
- SIMD allows a single instruction to operate on multiple data elements simultaneously.
- AVX2 provides 256-bit vector registers (`__m256`), allowing operations on 8 single-precision floats at once.
- FMA (Fused Multiply-Add) performs multiplication and addition in one instruction.

**2. Register Blocking**
- Keeps intermediate results in CPU registers instead of repeatedly accessing memory.
- Uses multiple accumulators to increase instruction-level parallelism.
- Reduces unnecessary memory traffic.

**3. Microkernels**
- Implemented a 4×8 SIMD microkernel.
- Experimented with a 6×16 microkernel using 12 YMM accumulators.
- Used scalar fallbacks for incomplete microtiles.

**4. Compiler Auto-vectorization**
- Learned that compiler-generated SIMD instructions can outperform manually written intrinsics.
- Hand-written SIMD is not automatically faster; memory access patterns, register pressure, instruction scheduling, and packing overhead also matter.

### Implementations
- `src/05_simd.cpp`
  - AVX2-based GEMM.
  - 4×8 microkernel.
  - 6×16 microkernel.
  - Packed matrix panels.

### Benchmarking

Tested matrix sizes:
- 64 × 64
- 128 × 128
- 256 × 256
- 512 × 512
- 1024 × 1024

Selected results from the 1024 × 1024 benchmark:

| Implementation | Execution Time (s) | GFLOP/s |
|---|---:|---:|
| Naive | 2.2525 | 0.9534 |
| Reordered | 0.0744 | 28.8446 |
| Blocked (128) | 0.0862 | 24.8991 |
| Packed | 0.0669 | 32.1219 |
| SIMD | 0.4005 | 5.3614 |
| SIMD 6×16 | 0.4984 | 4.3085 |

*Note: Performance varies between benchmark runs and depends on system load.*

### Key Observations
- Memory access patterns have a major impact on GEMM performance.
- Packing improves data reuse and makes memory access more predictable.
- Larger tiles can improve cache reuse, but the optimal tile size depends on the cache hierarchy and workload.
- AVX2 instructions alone do not guarantee better performance.
- Compiler optimization and auto-vectorization can produce highly efficient code.

### Tools Used
- C++20
- CMake
- AVX2 and FMA intrinsics
- Linux `perf`
- GCC compiler optimization flags (`-O3 -mavx2 -mfma -march=native`)

### Day 3 Outcome
Completed SIMD experimentation, implemented register-blocked microkernels, compared manual SIMD against compiler-generated vectorization, and analyzed GEMM performance using benchmarks.

**Next: Day 4 — OpenMP and Multithreaded GEMM.**