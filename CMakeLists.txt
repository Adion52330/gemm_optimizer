cmake_minimum_required(VERSION 3.20)

project(cpp_gemm_optimizer
    VERSION 1.0
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(gemm_bench
    bench/main.cpp
    src/01_naive.cpp
    src/02_reorder.cpp
    src/03_blocked.cpp
    src/04_packed.cpp
    src/05_simd.cpp
    src/06_packed_omp.cpp
    src/07_simd_4x16.cpp
    src/08_packed_simd_omp.cpp
    src/09_shared_packed_omp.cpp
)

target_include_directories(gemm_bench
    PRIVATE include
)

find_package(OpenMP REQUIRED)

target_link_libraries(gemm_bench PRIVATE
    ${OPENBLAS_LIBRARY}
    OpenMP::OpenMP_CXX
)

target_compile_options(gemm_bench PRIVATE
    -Wall
    -Wextra
    -Wpedantic
    -O3
    -mavx2
    -mfma
)


if(CMAKE_BUILD_TYPE STREQUAL "Release")
target_compile_options(gemm_bench PRIVATE
-O3
-DNDEBUG
)
endif()

find_path(OPENBLAS_INCLUDE_DIR
NAMES cblas.h
PATH_SUFFIXES openblas
)

find_library(OPENBLAS_LIBRARY
NAMES openblas
)

if(NOT OPENBLAS_INCLUDE_DIR OR NOT OPENBLAS_LIBRARY)
message(FATAL_ERROR "OpenBLAS not found")
endif()

target_include_directories(gemm_bench PRIVATE
${OPENBLAS_INCLUDE_DIR}
)

target_link_libraries(gemm_bench PRIVATE
${OPENBLAS_LIBRARY}
)

add_executable(gemm_perf
bench/perf_main.cpp
src/01_naive.cpp
src/02_reorder.cpp
src/03_blocked.cpp
src/04_packed.cpp
src/05_simd.cpp
src/06_packed_omp.cpp
src/07_simd_4x16.cpp
src/08_packed_simd_omp.cpp
src/09_shared_packed_omp.cpp
)

target_include_directories(gemm_perf PRIVATE include)

target_compile_options(gemm_perf PRIVATE
-Wall
-Wextra
-Wpedantic
-O3
-mavx2
-mfma
)

target_link_libraries(gemm_perf PRIVATE
    OpenMP::OpenMP_CXX
)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(gemm_perf PRIVATE -O3 -DNDEBUG)
endif()