// route.hpp - the router's decision on the CPU: scores = sqrt(softplus(logit)), the six largest of score + bias, weights normalized to 1.5.
#pragma once
#include "common.hpp"
#include <cmath>
#include <immintrin.h>
namespace octo {
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.33654f)), _mm256_set1_ps(88.3762626647949f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x); r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f)); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f)); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f)); p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f)); p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
inline __m256 log8(__m256 x) {   // x > 0, normal
    const __m256i i = _mm256_castps_si256(x); __m256 e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(i, 23), _mm256_set1_epi32(126)));
    __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(i, _mm256_set1_epi32(0x007fffff)), _mm256_set1_epi32(0x3f000000)));
    const __m256 k = _mm256_cmp_ps(m, _mm256_set1_ps(0.707106781186547524f), _CMP_LT_OQ); e = _mm256_sub_ps(e, _mm256_and_ps(k, _mm256_set1_ps(1.f))); m = _mm256_sub_ps(_mm256_add_ps(m, _mm256_and_ps(k, m)), _mm256_set1_ps(1.f));
    __m256 p = _mm256_set1_ps(7.0376836292e-2f); for (float c : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}) p = _mm256_fmadd_ps(p, m, _mm256_set1_ps(c));
    const __m256 z = _mm256_mul_ps(m, m); p = _mm256_mul_ps(_mm256_mul_ps(p, m), z); p = _mm256_fmadd_ps(e, _mm256_set1_ps(-2.12194440e-4f), p); p = _mm256_fnmadd_ps(z, _mm256_set1_ps(0.5f), p);
    return _mm256_fmadd_ps(e, _mm256_set1_ps(0.693359375f), _mm256_add_ps(m, p));
}
inline __m256 root_softplus8(__m256 x) {   // sqrt(log(1 + e^x)), accurate for very negative x too
    const __m256 one = _mm256_set1_ps(1.f), ax = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x), y = exp8(_mm256_xor_ps(ax, _mm256_set1_ps(-0.f)));   // e^-|x|
    const __m256 u = _mm256_add_ps(one, y), d = _mm256_sub_ps(u, one), same = _mm256_cmp_ps(d, _mm256_setzero_ps(), _CMP_EQ_OQ);
    __m256 l = _mm256_mul_ps(log8(u), _mm256_div_ps(y, _mm256_blendv_ps(d, one, same))); l = _mm256_blendv_ps(l, y, same);                      // log1p(e^-|x|)
    return _mm256_sqrt_ps(_mm256_add_ps(l, _mm256_max_ps(x, _mm256_setzero_ps())));
}
struct Pick { int n; int e[NP]; float w[NP]; };
// logits [NE] (scaled), bias [NE] -> the picks; `more` further experts by rank after them into extra (guesses fetch a few beyond the top six)
inline Pick route(const float* logits, const float* bias, int ne, int np, int more = 0, int* extra = nullptr) {
    alignas(32) float s[NE], k[NE]; Pick r; r.n = np;
    for (int i = 0; i < ne; i += 8) { const __m256 v = root_softplus8(_mm256_loadu_ps(logits + i)); _mm256_store_ps(s + i, v); _mm256_store_ps(k + i, _mm256_add_ps(v, _mm256_loadu_ps(bias + i))); }
    float sum = 0;
    for (int n = 0; n < np + more; ++n) {
        __m256 m = _mm256_load_ps(k), mi = _mm256_castsi256_ps(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)); __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); const __m256i eight = _mm256_set1_epi32(8);
        for (int i = 8; i < ne; i += 8) { idx = _mm256_add_epi32(idx, eight); const __m256 v = _mm256_load_ps(k + i), g = _mm256_cmp_ps(v, m, _CMP_GT_OQ); m = _mm256_blendv_ps(m, v, g); mi = _mm256_blendv_ps(mi, _mm256_castsi256_ps(idx), g); }
        alignas(32) float mv[8]; alignas(32) int32_t iv[8]; _mm256_store_ps(mv, m); _mm256_store_si256((__m256i*) iv, _mm256_castps_si256(mi)); int b = 0; for (int j = 1; j < 8; ++j) if (mv[j] > mv[b]) b = j;
        const int e = iv[b]; k[e] = -1e30f; if (n < np) { r.e[n] = e; r.w[n] = s[e]; sum += s[e]; } else extra[n - np] = e;
    }
    for (int i = 0; i < np; ++i) r.w[i] = r.w[i] / (sum + 1e-20f) * 1.5f;
    return r;
}
}  // namespace octo
