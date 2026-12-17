
#include <immintrin.h>

void vector_add(float* a, float* b, float* c) {
    for (int i = 0; i < 8; i++) {
        c[i] = a[i] + b[i];
    }
}

void vector_fma(float* a, float* b, float* c) {
    __m256 va = _mm256_loadu_ps(a);
    __m256 vb = _mm256_loadu_ps(b);
    __m256 vc = _mm256_loadu_ps(c);

    vc = _mm256_fmadd_ps(va, vb, vc);

    _mm256_storeu_ps(c, vc);
}
