#pragma once

#include <cstdint>
#include <cmath>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define SGV_AVX2 1
#endif

namespace sgv {

inline bool has_avx2() {
#ifdef SGV_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#ifdef SGV_AVX2
__attribute__((target("avx2")))
inline int64_t weighted_avx2(const int32_t* dest, const double* quality,
                              const double* abundance, double* out, int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i ids = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dest + i));
        const __m256d a = _mm256_i32gather_pd(abundance, ids, 8);
        const __m256d q = _mm256_loadu_pd(quality + i);
        _mm256_storeu_pd(out + i, _mm256_mul_pd(a, q));
    }
    return i;
}
#endif

inline void weighted(const int32_t* dest, const double* quality, const double* abundance,
                     double* out, int64_t n, bool use_simd) {
    int64_t i = 0;
#ifdef SGV_AVX2
    if (use_simd && has_avx2()) i = weighted_avx2(dest, quality, abundance, out, n);
#endif
    for (; i < n; ++i) out[i] = abundance[dest[i]] * quality[i];
}

// Sum each row in the same order as the Python dictionary implementation.
inline bool normalize(const int64_t* unique_offsets, const int64_t* unique_indices,
                      const double* weights, double* probabilities, int64_t rows, double epsilon) {
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t begin = unique_offsets[row], end = unique_offsets[row + 1];
        double denom = 0.0, retained = 0.0;
        for (int64_t j = begin; j < end; ++j) denom += weights[unique_indices[j]];
        if (begin != end && denom == 0.0) return false;
        for (int64_t j = begin; j < end; ++j) {
            const double w = weights[unique_indices[j]];
            probabilities[j] = w / denom >= epsilon ? w : 0.0;
            retained += probabilities[j];
        }
        for (int64_t j = begin; j < end; ++j)
            if (probabilities[j] != 0.0) probabilities[j] /= retained;
    }
    return true;
}

inline double python_mod(double x, double y) {
    double r = std::fmod(x, y);
    if (r != 0.0 && ((r < 0.0) != (y < 0.0))) r += y;
    return r;
}

inline void add_end(double* cov, int64_t n, int64_t pos, int64_t read_len,
                    double weight, double flank, double binlength) {
    const int64_t end = pos + read_len;
    int64_t a = static_cast<int64_t>(pos / binlength - flank / binlength + 1.0);
    int64_t b = static_cast<int64_t>(end / binlength - flank / binlength + 1.0);
    if (a < 0) a = 0;
    if (a >= n) a = n - 1;
    if (b >= n) b = n - 1;
    if (a < b) {
        if (a > 0 && a < n - 1)
            cov[a] += weight * ((binlength - python_mod(pos - flank, binlength)) / read_len);
        if (b < n - 1)
            cov[b] += weight * (python_mod(end - flank, binlength) / read_len);
        for (int64_t j = a + 1; j < b; ++j) cov[j] += weight * binlength / read_len;
    } else {
        cov[a] += weight;
    }
}

inline void accumulate(const int64_t* indices, const double* probabilities, int64_t n,
                       const int32_t* dest, const int64_t* pos1, const int64_t* pos2,
                       const int64_t* starts, const int64_t* bins, const double* flanks,
                       const double* binlengths, int64_t read_len, double* coverage) {
    for (int64_t j = 0; j < n; ++j) {
        double w = probabilities[j];
        if (w == 0.0) continue;
        const int64_t i = indices[j];
        const int32_t d = dest[i];
        double* cov = coverage + starts[d];
        if (pos2[i] > -1) {
            w /= 2.0;
            add_end(cov, bins[d], pos2[i], read_len, w, flanks[d], binlengths[d]);
        }
        add_end(cov, bins[d], pos1[i], read_len, w, flanks[d], binlengths[d]);
    }
}

} // namespace sgv
