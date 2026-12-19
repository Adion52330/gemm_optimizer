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

## Day 5 - CPU Topology, False Sharing, and Memory Performance

Investigated how CPU organization, thread placement, cache coherence, and memory bandwidth influence parallel performance.

### 1. CPU topology

Inspected the Linux CPU topology using:

```bash
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
```

The reported topology contained:
- 18 online logical CPUs.
- 14 distinct physical core identifiers.
- Four physical cores with two logical CPUs each, and ten cores with one logical CPU each.

This demonstrated that logical CPU count is not necessarily equal to physical core count. Logical CPUs sharing a physical core may also share execution resources, so they should not automatically be treated as independent full-performance cores.

### 2. CPU affinity

Used `taskset` to restrict the CPUs on which a process can run:

```bash
taskset -cp $$
```

Compared the packed OpenMP GEMM using two CPU sets, with four OpenMP threads:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
taskset -c 8-11 ./build/gemm_bench 1024

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 \
taskset -c 0-3 ./build/gemm_bench 1024
```

Observed results:

| Allowed CPUs | Packed OpenMP time | Throughput |
|---|---:|---:|
| 8-11 | 0.03321 s | 64.66 GFLOP/s |
| 0-3 | 0.03149 s | 68.20 GFLOP/s |

Both runs passed correctness. The difference was small and the full benchmark showed substantial run-to-run variation. These two measurements are not enough to conclude that one CPU placement is inherently better. Repeated controlled measurements are needed.

### 3. False sharing

Created a multithreaded counter experiment in `experiments/false_sharing.cpp`.

- The unpadded structure stored two adjacent 64-bit counters.
- The padded structure used `alignas(64)` on each counter to place them on separate 64-byte boundaries.
- Two threads independently incremented the two counters.

Observed structure sizes:

| Structure | Size |
|---|---:|
| Unpadded | 16 bytes |
| Padded | 128 bytes |

Observed timings:

| Run | Unpadded | Padded | Observed speedup |
|---|---:|---:|---:|
| 1 | 0.000192535 s | 0.000157774 s | 1.22× |
| 2 | 0.000162854 s | 0.000073316 s | 2.22× |
| 3 | 0.000106970 s | 0.000091230 s | 1.17× |

Padding was faster in all three observed runs, although the benchmark was extremely short and timings varied. The results are illustrative rather than a reliable estimate of the benefit on larger workloads.

**Concept learned:** False sharing occurs when independent variables modified by different threads occupy the same cache line. Cache-coherence traffic can then cause unnecessary contention even though the threads are not accessing the same variable. Padding can help separate frequently modified data, at the cost of additional memory usage.

### 4. Memory bandwidth

Implemented a sequential array-read benchmark in `experiments/memory_bandwidth.cpp`.

- Allocated an array of 268,435,456 64-bit integers (2 GiB).
- Read every element sequentially and accumulated a checksum.
- Measured elapsed time and calculated bytes read per second.

Observed result:

| Data read | Time | Read bandwidth |
|---:|---:|---:|
| 2 GiB | 0.165594 s | 12.9683 GB/s |

This is a single-thread sequential-read measurement, not the maximum memory bandwidth of the system. The result depends on the access pattern, cache state, memory configuration, and system load.

### 5. Arithmetic intensity and bottlenecks

Learned that arithmetic intensity measures the amount of computation performed per byte transferred:

\[
AI = \frac{\text{Floating-point operations}}{\text{Bytes transferred}}
\]

A compute-bound workload is limited primarily by arithmetic throughput, while a memory-bound workload is limited by data movement.

GEMM optimizations such as cache blocking and packing improve data reuse. They aim to perform more arithmetic on data already brought into faster levels of the memory hierarchy, increasing arithmetic intensity and reducing avoidable memory traffic.

### 6. Amdahl's law

Studied the theoretical limit on parallel speedup:

\[
S(N) = \frac{1}{f + \frac{1-f}{N}}
\]

where:
- \(S(N)\) is the speedup with \(N\) processors.
- \(f\) is the sequential fraction of execution.
- \(1-f\) is the parallelizable fraction.

Amdahl's law explains why adding more threads eventually provides diminishing returns: the sequential portion cannot be accelerated simply by adding processors.

It also reinforces the importance of optimizing the actual bottleneck. If computation becomes much faster but memory-transfer time remains unchanged, total program speedup is limited by the time spent moving data.

### Day 5 Outcome

Explored CPU topology and affinity, demonstrated the potential impact of false sharing, measured sequential memory-read bandwidth, and studied arithmetic intensity and Amdahl's law. These experiments connected low-level hardware behavior to the performance limits observed in multithreaded GEMM.


## Day 6 - Advanced GEMM Optimization (In Progress)

Investigated CPU-specific optimizations, AVX2/FMA instructions, register blocking, and assembly generated by the compiler.

### 1. CPU Architecture Investigation

Inspected the CPU using `lscpu` and GCC target options.

Hardware:
- CPU: Intel Core Ultra 5 125H
- Logical CPUs: 18
- Physical cores: 14
- L1 Data Cache: 448 KiB (12 instances)
- L1 Instruction Cache: 768 KiB (12 instances)
- L2 Cache: 14 MiB (7 instances)
- L3 Cache: 18 MiB
- AVX2: Enabled
- FMA: Enabled
- AVX-512: Disabled

The CPU uses a hybrid architecture with Performance cores and Efficient cores.

### 2. AVX2 and FMA

Studied AVX2 vector instructions and fused multiply-add operations.

Important instructions:
- `vaddps`: Packed single-precision floating-point addition.
- `vmulps`: Packed single-precision floating-point multiplication.
- `vfmadd...ps`: Fused multiply-add on packed single-precision values.
- `vmovups`: Unaligned vector load/store.
- `vbroadcastss`: Broadcasts a scalar float into a vector register.

An AVX2 YMM register holds eight single-precision floats.

### 3. Register Blocking and Microkernels

Studied how small output tiles improve data reuse by keeping partial sums in CPU registers.

Experimented with:
- 4x8 SIMD microkernel.
- 6x16 SIMD microkernel.
- 4x16 SIMD microkernel.

Implemented a new experimental 4x16 AVX2 microkernel in:

`src/07_simd_4x16.cpp`

The implementation uses:
- Eight YMM accumulator registers.
- Two vector registers for B values.
- Four broadcast registers for A values.
- AVX2 FMA instructions.

Initially encountered incorrect A-panel addressing and accumulator initialization across K blocks. Fixed both issues and verified the implementation against OpenBLAS.

### 4. Benchmark Results

1024 x 1024 matrix multiplication:

| Implementation | Time (seconds) | GFLOP/s |
|---|---:|---:|
| Packed OpenMP (1 thread) | 0.06181 | 34.74 |
| Packed | 0.07252 | 29.61 |
| SIMD 4x8 | 0.41476 | 5.18 |
| SIMD 4x16 | 0.47981 | 4.48 |
| SIMD 6x16 | 0.49823 | 4.31 |

All implementations passed correctness checks.

The handwritten SIMD kernels were slower than the packed implementation. This demonstrated that using SIMD intrinsics alone does not guarantee better performance. Data layout, register allocation, memory access patterns, packing overhead, and instruction scheduling also matter.

### 5. Assembly Inspection

Generated assembly using GCC and inspected the executable with `objdump`.

Commands:

```bash
objdump -d -C -Mintel build/gemm_bench > build/full.asm
nm -C build/gemm_bench | grep gemm_simd_4x16
```

Identified eight vector FMA instructions in the 4x16 microkernel.

Observed register allocation in the hot computation loop:

- `ymm6` through `ymm13`: Eight output accumulators.
- `ymm0` and `ymm1`: B vectors.
- `ymm2` through `ymm5`: Broadcast A values.

The inspected inner loop showed the accumulators remaining in registers, with no obvious accumulator spills.

### 6. Remaining Work

- Optimize register accumulation across multiple K panels.
- Eliminate intermediate C loads and stores between K blocks.
- Investigate instruction scheduling and packing overhead.
- Benchmark the improved microkernel.
- Combine the optimized microkernel with OpenMP.
- Compare the final implementation against OpenBLAS.

### Day 6 Progress

Studied AVX2/FMA, register blocking, microkernel design, and assembly inspection. Implemented and validated an experimental 4x16 microkernel.

The next objective is to retain output accumulators in registers across multiple K panels and measure whether this improves performance.

## Final Conclusions

This project explored the performance characteristics of CPU-based General Matrix Multiplication (GEMM) through progressively more advanced optimization techniques.

The experiments led to several important observations:

1. **Memory locality is critical:** Loop reordering, cache blocking, and matrix packing significantly improved performance by reducing inefficient memory access patterns.

2. **Data movement matters:** Optimizing how data is stored and accessed can produce substantial performance improvements without changing the underlying mathematical operation.

3. **SIMD is not automatically faster:** Handwritten AVX2/FMA implementations did not outperform the packed implementation in the tested configurations. Efficient SIMD optimization requires careful consideration of register utilization, memory access patterns, instruction scheduling, and compiler behavior.

4. **Parallelism has diminishing returns:** OpenMP improved throughput, but scaling was not perfectly linear. CPU topology, thread placement, scheduling, and shared hardware resources influence parallel performance.

5. **Hardware awareness matters:** Understanding cache hierarchies, cache coherence, CPU topology, memory bandwidth, and assembly provides valuable insight into application performance.

6. **Measurement is essential:** Performance optimization should be guided by reproducible benchmarks and profiling rather than assumptions about which implementation should be faster.

### Limitations and Future Work

The experiments were conducted on a single CPU platform with a limited set of matrix sizes and configurations. Benchmark results may vary with CPU architecture, compiler, system load, and memory configuration.

Potential future improvements include more extensive microkernel optimization, improved parallel packing strategies, CPU-specific kernel dispatch, and comparisons against highly optimized BLAS implementations.

### Final Takeaway

The central lesson of this project is that high-performance computing is not simply about executing more instructions per second. It is about minimizing unnecessary data movement, exploiting hardware efficiently, and understanding the interaction between algorithms, compilers, and processor architecture.

## Final Benchmark Results

### 1024×1024 Matrix Multiplication

| Implementation         | Time (seconds) | GFLOP/s |
|------------------------|---------------:|--------:|
| Naive                  |        2.36712 |   0.907 |
| Loop Reordered         |        0.07728 |   27.79 |
| Blocked (128)          |        0.09420 |   22.80 |
| Packed                 |        0.05836 |   36.80 |
| SIMD 6×16              |        0.49692 |    4.32 |
| SIMD 4×16              |        0.48886 |    4.39 |
| SIMD                   |        0.40052 |    5.36 |
| Shared Packed OpenMP   |        0.02932 |   73.23 |
| **Packed SIMD OpenMP** |    **0.00658** | **326.35** |

*Results are from an individual benchmark run and should be interpreted as observed measurements, not guaranteed performance. Execution times can vary with system load, thread configuration, compiler settings, and CPU operating conditions.*

### Performance Improvement

The final Packed SIMD OpenMP implementation achieved approximately:

- **4.46× throughput** compared with Shared Packed OpenMP.
- **8.87× throughput** compared with the standalone Packed implementation.
- **360× throughput** compared with naive GEMM.

The final implementation achieved approximately **326.35 GFLOP/s** for the tested 1024×1024 workload.

### Numerical Correctness

Implementations were validated against OpenBLAS using floating-point error tolerances.

The final benchmark reported successful correctness checks for:

- Naive GEMM.
- Loop-reordered GEMM.
- Blocked GEMM.
- Packed GEMM.
- SIMD kernels.
- Packed OpenMP.
- Packed SIMD OpenMP.

Floating-point implementations can produce slightly different results because of differences in operation ordering and fused multiply-add behavior.

The Packed SIMD OpenMP is somehow is faster than openblas's benchmark 
![alt text](image.png)

One of the reasons I can think of is that my program was using more threads than cblas!