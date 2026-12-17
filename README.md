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

## Day 4 - Multithreading with OpenMP

Extended the packed GEMM implementation with shared-memory parallelism using OpenMP.

### Concepts Learned

**1. OpenMP parallel regions**
- Used `#pragma omp parallel` to create a team of worker threads.
- Inspected thread IDs and team size with `omp_get_thread_num()` and `omp_get_num_threads()`.
- Controlled the number of threads using the `OMP_NUM_THREADS` environment variable.

**2. Safe loop parallelization**
- Parallelized the outer output-row-tile loop (`ii`) using `#pragma omp parallel for schedule(static)`.
- Assigned distinct output-row tiles to different threads, so threads do not write to the same elements of C.
- Kept the reduction dimension (`kk`) sequential within each assigned output tile. Parallelizing it directly would require a reduction strategy or separate partial outputs.

**3. Thread-private packing buffers**
- Kept each thread's packed A and B buffers private to its work.
- Initialized the output matrix before entering the parallel region.
- Avoided shared mutable scratch buffers and unnecessary synchronization in the compute loop.

### Implementation

- `src/06_packed_omp.cpp`
  - OpenMP-parallel packed GEMM.
  - Static scheduling over output-row tiles.
  - Thread-local packing buffers.

### Benchmarking

Measured a 1024 × 1024 FP32 matrix multiplication with different OpenMP thread counts. The benchmark used `OPENBLAS_NUM_THREADS=1` to avoid OpenBLAS competing with the OpenMP kernel.

| OpenMP threads | Execution time (s) | GFLOP/s | Speedup vs. 1 thread |
|---:|---:|---:|---:|
| 1 | 0.07057 | 30.43 | 1.00× |
| 2 | 0.04145 | 51.81 | 1.70× |
| 4 | 0.03256 | 65.96 | 2.17× |
| 6 | 0.03461 | 62.05 | 2.04× |
| 8 | 0.01918 | 111.94 | 3.68× |
| 12 | 0.01833 | 117.17 | 3.85× |

All reported OpenMP runs passed the numerical correctness check against OpenBLAS.

*Note: These are individual observed runs, not a controlled statistical study. The unusually large change between 6 and 8 threads should be re-tested with repeated measurements before drawing conclusions about CPU scaling.*

### Key Observations

- Parallelizing independent output tiles avoids write races without atomics.
- Thread-private packing buffers are necessary when multiple threads pack data concurrently.
- Throughput improved from 30.43 GFLOP/s with one thread to 117.17 GFLOP/s with twelve threads in the observed runs.
- Scaling is not perfectly monotonic: the six-thread run was slower than the four-thread run.
- The current row-tile decomposition limits available parallel work to the number of output-row tiles. More threads cannot help once there are fewer tasks than threads.
- Packing B independently for separate row tiles can duplicate work; this is a possible optimization target.

### Day 4 Outcome

Implemented and benchmarked a parallel packed GEMM kernel with OpenMP. Learned how to distribute independent output work safely, manage thread-private scratch memory, and interpret speedup and parallel efficiency. Further repeated benchmarking and investigation of CPU topology, thread affinity, cache contention, and memory bandwidth remain for the next stage.