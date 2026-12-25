// crew_test.cpp - the CPU's products against plain arithmetic, and how long they take.
#include "../src/crew.hpp"
#include "../src/slices.hpp"
#include "../src/tc.cuh"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <random>
#include <sys/mman.h>
using namespace octo;
static void* big(size_t n) { void* p = mmap(nullptr, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); p = (void*) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1)); madvise(p, n, MADV_HUGEPAGE); std::memset(p, 0, n); return p; }
int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 11, many = argc > 2 ? std::atoi(argv[2]) : 200; std::mt19937 r(1); Crew crew(threads); crew.rest(false);
    // ggml MXFP4 blocks: a scale byte, then 32 codes, the first sixteen in the low halves
    auto mat = [&](int R, int C) { std::vector<uint8_t> m((size_t) R * (C / 32) * 17); for (size_t i = 0; i < m.size(); i += 17) { m[i] = (uint8_t) (118 + r() % 4); for (int k = 1; k < 17; ++k) m[i + k] = (uint8_t) r(); } return m; };
    const auto w1 = mat(FF, D), w2 = mat(D, FF), w3 = mat(FF, D); static const float V[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6}; auto val = [&](const std::vector<uint8_t>& m, int C, int i, int j) { const uint8_t* b = &m[((size_t) i * (C / 32) + j / 32) * 17]; const int k = j % 32, c = k < 16 ? b[1 + k] & 15 : b[1 + k - 16] >> 4; return (c & 8 ? -1.f : 1.f) * V[c & 7] * std::ldexp(1.f, b[0] - 127); };
    const size_t sb = slice_bytes(RT); uint8_t* pool = (uint8_t*) big(sb * NT * many); uint8_t* o[NG] = {}; for (int g = 0; g < NT; ++g) o[g] = pool + sb * g; slice_expert(w1.data(), w2.data(), w3.data(), o); for (int i = 1; i < many; ++i) std::memcpy(pool + sb * NT * i, pool, sb * NT);
    const int W = 3; const float kf = 0.25f; std::vector<float> x((size_t) W * D); std::normal_distribution<float> nd; for (float& v : x) v = nd(r) * 3; uint32_t* xu[NT]; float* out[NT]; for (int t = 0; t < NT; ++t) { xu[t] = (uint32_t*) big((size_t) S / 32 * kW * 64); out[t] = (float*) big((size_t) kW * S * 4); }
    float rs[kW] = {}; for (int w = 0; w < W; ++w) { double s = 0; for (int i = 0; i < D; ++i) { uint16_t* h = (uint16_t*) (xu[i / S] + (size_t) (i % S / 32) * 16 * kW + w * 16) + unit_place(i % 32); *h = _cvtss_sh(x[(size_t) w * D + i] * kf, 0); x[(size_t) w * D + i] = _cvtsh_ss(*h) / kf; s += x[(size_t) w * D + i] * x[(size_t) w * D + i]; } rs[w] = (float) (1 / std::sqrt(s / D)); }
    Crew::Expert e[2]; for (int k = 0; k < 2; ++k) for (int t = 0; t < NT; ++t) e[k].part[t] = pool + sb * (NT * k + t); e[0].mask = 5; e[1].mask = 6; for (int k = 0; k < 2; ++k) for (int w = 0; w < kW; ++w) e[k].g[w] = 0.2f + 0.1f * w + 0.05f * k;
    crew.start(e, 2, W, xu, kf, rs, out); crew.wait(); double d = 0, q = 0, mx = 0;
    for (int w = 0; w < W; ++w) { std::vector<double> y(D, 0); for (int k = 0; k < 2; ++k) if (e[k].mask >> w & 1) { std::vector<double> a(NT * RT); for (int i = 0; i < NT * RT; ++i) { double g = 0, u = 0; for (int j = 0; j < D; ++j) { g += (double) val(w1, D, i, j) * x[(size_t) w * D + j]; u += (double) val(w3, D, i, j) * x[(size_t) w * D + j]; } g = std::min(g * rs[w], 10.); u = std::clamp(u * rs[w], -10., 10.); a[i] = g / (1 + std::exp(-g)) * u * e[k].g[w]; } for (int i = 0; i < D; ++i) for (int j = 0; j < NT * RT; ++j) y[i] += val(w2, FF, i, j) * a[j]; }
        for (int i = 0; i < D; ++i) { const double z = out[i / S][(size_t) w * S + i % S]; d += (z - y[i]) * (z - y[i]); q += y[i] * y[i]; mx = std::max(mx, std::fabs(z - y[i])); } }
    std::printf("against plain arithmetic: relative error %.1e, largest %.1e of rms %.1e\n", std::sqrt(d / q), mx, std::sqrt(q / W / D));
    for (int n : {1, 2, 4}) for (int T : {1, 2, 4}) { double best = 1e30, all = 0; const int reps = many / n - 1; for (int i = 0; i < reps; ++i) { Crew::Expert f[4]; for (int k = 0; k < n; ++k) { f[k] = e[0]; f[k].mask = (1u << T) - 1; for (int t = 0; t < NT; ++t) f[k].part[t] = pool + sb * (NT * ((size_t) (i * n + k)) + t); } const double t = now_us(); crew.start(f, n, T, xu, kf, rs, out); crew.wait(); const double u = now_us() - t; best = std::min(best, u); all += u; } std::printf("%d experts, %d tokens each: %.0f us (best %.0f), %.0f us an expert, weights at %.0f GB/s\n", n, T, all / reps, best, all / reps / n, n * NT * (double) sb / (all / reps) / 1e3); }
}
