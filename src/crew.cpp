// crew.cpp - see crew.hpp.  The weights lie in tiles made for the tensor cores (tc.cuh): 64 bytes hold the 64 columns of rows g and g + 8, four codes in every
// sixteen bits.  Products are whole numbers: twice the FP4 values (0 .. 12) times inputs of fifteen bits and a scale for every 32.
#include "crew.hpp"
#include "route.hpp"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <algorithm>
namespace octo {
constexpr int kRows = RT, kT = D / 64;                                                       // rows of a slice; tiles of 64 columns of an input
struct Input { alignas(32) int16_t v[4][16]; float z[8]; };                                 // 64 values as the codes lie: words 0 .. 7 and 8 .. 15 of a tile's 64 bytes, columns 0 .. 7 and 8 .. 15 of each sixteen; the scales as the words want them
struct Crew::Buffers { Input x[kW][kT]; alignas(64) float a[kMost][NT][kRows][kW]; Input ai[kMost][NT][kW][kRows / 64]; };
constexpr int kAhead = 8;      // tiles
// sixteen rows (one tile row) of K tiles times T inputs; out[t][row].  then: what is read after them.  Eight tiles, a page of memory, at a time: rows after rows would jump over the pages, which
// the memory's own reading ahead does not follow; the lines to come are asked for by hand
template <int T> static void product(const uint8_t* c, const uint8_t* z, int K, const Input* const* x, float (*out)[16], const uint8_t* then) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0), one = _mm256_set1_epi16(1), low = _mm256_set1_epi16(7);
    __m256 acc[8][T][2]; for (auto& a : acc) for (auto& t : a) t[0] = t[1] = _mm256_setzero_ps();
    for (int k0 = 0; k0 < K; k0 += 8) {
        const int k1 = std::min(K, k0 + 8); const uint8_t* ahead = k0 + kAhead < K ? c + (size_t) (k0 + kAhead) * 512 : then + (size_t) (k0 + kAhead - K) * 512;      // (a line for every line used)
        for (int g = 0; g < 8; ++g) {
            __m256 s[T][2]; for (int t = 0; t < T; ++t) { s[t][0] = acc[g][t][0]; s[t][1] = acc[g][t][1]; }
            for (int k = k0; k < k1; ++k) {
                const uint8_t* p = c + (size_t) k * 512 + g * 64; __m256i w[2][4]; _mm_prefetch((const char*) ahead + (g * 8 + (k - k0)) * 64, _MM_HINT_T0);      // [half of the words][row g: columns 0 .. 7 of sixteen; row g + 8: the same; g: 8 .. 15; g + 8: 8 .. 15]
                for (int h = 0; h < 2; ++h) {
                    const __m256i v = _mm256_load_si256((const __m256i*) (p + 32 * h)); auto mag = [&](__m256i i) { return _mm256_shuffle_epi8(lut, _mm256_and_si256(i, low)); };
                    w[h][0] = _mm256_sign_epi16(mag(_mm256_srli_epi16(v, 9)), _mm256_or_si256(v, one));
                    w[h][1] = _mm256_sign_epi16(mag(_mm256_srli_epi16(v, 12)), _mm256_or_si256(_mm256_slli_epi16(_mm256_shufflehi_epi16(_mm256_shufflelo_epi16(v, 0xB1), 0xB1), 13), one));
                    w[h][2] = _mm256_sign_epi16(mag(_mm256_srli_epi16(v, 6)), _mm256_or_si256(_mm256_slli_epi16(v, 15), one));
                    w[h][3] = _mm256_sign_epi16(mag(_mm256_srli_epi16(v, 3)), _mm256_or_si256(_mm256_slli_epi16(_mm256_srli_epi16(v, 1), 15), one));
                }
                int32_t zi; std::memcpy(&zi, z + (size_t) k * 32 + g * 4, 4); const __m128 zs = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(zi)), 23)); const __m256 zz = _mm256_set_m128(zs, zs), z0 = _mm256_shuffle_ps(zz, zz, _MM_SHUFFLE(2, 2, 0, 0)), z1 = _mm256_shuffle_ps(zz, zz, _MM_SHUFFLE(3, 3, 1, 1));
                for (int t = 0; t < T; ++t) {
                    const Input& y = x[t][k]; const __m256i a0 = _mm256_load_si256((const __m256i*) y.v[0]), b0 = _mm256_load_si256((const __m256i*) y.v[1]), a1 = _mm256_load_si256((const __m256i*) y.v[2]), b1 = _mm256_load_si256((const __m256i*) y.v[3]); const __m256 f = _mm256_loadu_ps(y.z);
                    const __m256i s0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(w[0][0], a0), _mm256_madd_epi16(w[0][2], b0)), _mm256_add_epi32(_mm256_madd_epi16(w[1][0], a1), _mm256_madd_epi16(w[1][2], b1)));
                    const __m256i s1 = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(w[0][1], a0), _mm256_madd_epi16(w[0][3], b0)), _mm256_add_epi32(_mm256_madd_epi16(w[1][1], a1), _mm256_madd_epi16(w[1][3], b1)));
                    s[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(f, z0), s[t][0]); s[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(f, z1), s[t][1]);
                }
            }
            for (int t = 0; t < T; ++t) { acc[g][t][0] = s[t][0]; acc[g][t][1] = s[t][1]; }
        }
    }
    for (int g = 0; g < 8; ++g) for (int t = 0; t < T; ++t) for (int r = 0; r < 2; ++r) { const __m128 q = _mm_add_ps(_mm256_castps256_ps128(acc[g][t][r]), _mm256_extractf128_ps(acc[g][t][r], 1)), h = _mm_hadd_ps(q, q); out[t][g + 8 * r] = _mm_cvtss_f32(_mm_hadd_ps(h, h)); }
}
static void product(int T, const uint8_t* c, const uint8_t* z, int K, const Input* const* x, float (*out)[16], const uint8_t* then) { switch (T) { case 1: return product<1>(c, z, K, x, out, then); case 2: return product<2>(c, z, K, x, out, then); case 3: return product<3>(c, z, K, x, out, then); case 4: return product<4>(c, z, K, x, out, then); case 5: return product<5>(c, z, K, x, out, then); case 6: return product<6>(c, z, K, x, out, then); case 7: return product<7>(c, z, K, x, out, then); default: return product<8>(c, z, K, x, out, then); } }
// 64 values, in the order of their columns, to the codes' order.  Column c = 16 b + 2 j + h (+ 8): word j of the first or second half (j / 2), place (j % 2) * 4 + b, half h
static void arrange(const float* v, float f, Input& o) {
    for (int u = 0; u < 2; ++u) {
        float mx = 0; for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(v[u * 32 + i])); const float s = mx > 0 ? mx / 32767.f : 1.f, r = 1.f / s; for (int i : {0, 1, 4, 5}) o.z[u * 2 + i] = s * f * 0.5f;      // (half: the codes are twice their values)
        alignas(32) int32_t q[32]; for (int i = 0; i < 32; i += 8) _mm256_store_si256((__m256i*) (q + i), _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + u * 32 + i), _mm256_set1_ps(r))));
        for (int b = 0; b < 2; ++b) for (int j = 0; j < 4; ++j) for (int h = 0; h < 2; ++h) { const int c = 16 * b + 2 * j + h, at = ((j & 1) * 4 + u * 2 + b) * 2 + h; o.v[(j >> 1) * 2][at] = (int16_t) q[c]; o.v[(j >> 1) * 2 + 1][at] = (int16_t) q[c + 8]; }
    }
}
constexpr int unit_at(int i) { return ((i >> 1) & 3) * 8 + (i >> 3) * 2 + (i & 1); }      // (tc.cuh's unit_place)
void Crew::take_input(int k) {      // tile k % kT of token k / kT: two units from the owner's part, FP16
    const int t = k / kT, c = k % kT, own = c / (S / 64); const uint32_t* p = x_[own] + (size_t) (c % (S / 64)) * 2 * 16 * kW + t * 16; float v[64];
    for (int u = 0; u < 2; ++u, p += 16 * kW) {
        alignas(32) uint32_t w[16]; uint64_t spins = 0; for (;;) { for (int i = 0; i < 2; ++i) _mm256_store_si256((__m256i*) w + i, _mm256_load_si256((const __m256i*) p + i)); bool miss = false; for (uint32_t x : w) miss = miss || x == kEmpty; if (!miss) break; _mm_pause(); if (++spins > 400000000) die("the CPU waits for the experts' input in vain"); std::atomic_signal_fence(std::memory_order_seq_cst); }
        alignas(32) float f[32]; for (int i = 0; i < 4; ++i) _mm256_store_ps(f + 8 * i, _mm256_cvtph_ps(_mm_load_si128((const __m128i*) w + i))); for (int i = 0; i < 32; ++i) v[u * 32 + i] = f[unit_at(i)];
    }
    arrange(v, rs_[t] / kf_, b_->x[t][c]);
}
void Crew::rows(int k) {      // one tile row of gate and of up: sixteen activations a token
    const int e = k / (NT * kRows / 16), q = k % (NT * kRows / 16), s = q / (kRows / 16), r = q % (kRows / 16), T = T_[e]; const uint8_t *c = e_[e].part[s], *z = c + (size_t) kRows * 5120; const Input* x[kW] = {}; for (int i = 0; i < T; ++i) x[i] = b_->x[tok_[e][i]]; alignas(32) float g[kW][16], u[kW][16];
    const size_t up = (size_t) (kRows / 16 + r) * kT, at = (size_t) r * kT; product(T, c + at * 512, z + at * 32, kT, x, g, c + up * 512); product(T, c + up * 512, z + up * 32, kT, x, u, c + (at + kT) * 512);
    for (int i = 0; i < T; ++i) { const __m256 w = _mm256_set1_ps(e_[e].g[tok_[e][i]]), ten = _mm256_set1_ps(10.f); alignas(32) float a[16]; for (int j = 0; j < 16; j += 8) { const __m256 p = _mm256_min_ps(_mm256_load_ps(g[i] + j), ten), v = _mm256_max_ps(_mm256_min_ps(_mm256_load_ps(u[i] + j), ten), _mm256_set1_ps(-10.f)); _mm256_store_ps(a + j, _mm256_mul_ps(_mm256_mul_ps(_mm256_div_ps(p, _mm256_add_ps(_mm256_set1_ps(1.f), exp8(_mm256_xor_ps(p, _mm256_set1_ps(-0.f))))), v), w)); } for (int j = 0; j < 16; ++j) b_->a[e][s][r * 16 + j][i] = a[j]; }
}
void Crew::pack(int k) { const int e = k / NT, s = k % NT; for (int i = 0; i < T_[e]; ++i) for (int c = 0; c < kRows / 64; ++c) { float v[64]; for (int j = 0; j < 64; ++j) v[j] = b_->a[e][s][c * 64 + j][i]; arrange(v, 1.f, b_->ai[e][s][i][c]); } }
void Crew::down(int r) {      // one tile row of the outputs, over all experts
    alignas(32) float sum[kW][16] = {}, o[kW][16];
    for (int e = 0; e < n_; ++e) for (int s = 0; s < NT; ++s) { const uint8_t *c = e_[e].part[s] + (size_t) kRows * 5440, *z = c + (size_t) kRows * 2560; const Input* x[kW] = {}; for (int i = 0; i < T_[e]; ++i) x[i] = b_->ai[e][s][i]; product(T_[e], c + (size_t) r * (kRows / 64) * 512, z + (size_t) r * (kRows / 64) * 32, kRows / 64, x, o, c + (size_t) (r + 1) * (kRows / 64) * 512); for (int i = 0; i < T_[e]; ++i) for (int j = 0; j < 16; j += 8) { float* q = sum[tok_[e][i]] + j; _mm256_store_ps(q, _mm256_add_ps(_mm256_load_ps(q), _mm256_load_ps(o[i] + j))); } }
    for (int w = 0; w < W_; ++w) { float* p = out_[r / (S / 16)] + (size_t) w * S + r % (S / 16) * 16; for (int j = 0; j < 16; j += 8) _mm256_store_ps(p + j, _mm256_load_ps(sum[w] + j)); }
}
// every thread goes through the four steps with the others, each with the same neighbouring pieces of a step every time: long runs of memory, known ahead
void Crew::run(int id) {
    const int N = (int) th_.size(); auto from = [&](int s, int i) { return (int) ((int64_t) size_[s] * i / N); };
    for (int s = 0; s < 4; ++s) {
        for (int k = from(s, id); k < from(s, id + 1); ++k) if (s == 0) take_input(k); else if (s == 1) rows(k); else if (s == 2) pack(k); else down(k);
        if (s == 1) for (int e = 0; e < n_; ++e) for (int q = 0; q < NT; ++q) for (int i = 0; i < 32; ++i) _mm_prefetch((const char*) e_[e].part[q] + (size_t) kRows * 5440 + (size_t) from(3, id) * (kRows / 64) * 512 + i * 64, _MM_HINT_T1);      // (what the last step begins with)
        done_[s].fetch_add(1, std::memory_order_acq_rel); while (done_[s].load(std::memory_order_acquire) < N) _mm_pause();
    }
}
void Crew::work(int id) { uint64_t seen = 0; int idle = 0; while (!stop_) { const uint64_t r = round_.load(std::memory_order_acquire); if (r == seen) { if (rest_ && ++idle > 20000) std::this_thread::sleep_for(std::chrono::microseconds(50)); else _mm_pause(); continue; } idle = 0; seen = r; run(id); if (in_.fetch_sub(1, std::memory_order_acq_rel) == 1) busy_us += now_us() - t0_; } }
Crew::Crew(int threads) { void* p = mmap(nullptr, (sizeof(Buffers) + 4095) & ~(size_t) 4095, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) die("no RAM for the crew"); std::memset(p, 0, sizeof(Buffers)); b_ = (Buffers*) p; for (auto& d : done_) d = 0; 
    // a core each, from the second on; everything else in this process keeps to the first core and to the other halves of these (numbered after all the first halves)
    const int cpus = (int) std::thread::hardware_concurrency(); cpu_set_t rest; CPU_ZERO(&rest); for (int c = 0; c < cpus; ++c) if (c == 0 || c > threads) CPU_SET(c, &rest); const bool fits = threads < cpus / 2; if (fits) sched_setaffinity(0, sizeof rest, &rest);
    for (int i = 0; i < threads; ++i) { th_.emplace_back([this, i] { while (!go_) _mm_pause(); work(i); }); if (fits) { cpu_set_t one; CPU_ZERO(&one); CPU_SET(i + 1, &one); pthread_setaffinity_np(th_.back().native_handle(), sizeof one, &one); } } go_ = true;
}
Crew::~Crew() { stop_ = true; for (auto& t : th_) t.join(); munmap(b_, (sizeof(Buffers) + 4095) & ~(size_t) 4095); }
void Crew::wait() { while (in_.load(std::memory_order_acquire) > 0) _mm_pause(); }
void Crew::start(const Expert* e, int n, int W, const uint32_t* const x[NT], float kf, const float* rs, float* const out[NT]) {
    wait(); if (n > kMost) die("%d experts for the CPU", n); n_ = n; W_ = W; kf_ = kf; t0_ = now_us(); for (int t = 0; t < NT; ++t) { x_[t] = x[t]; out_[t] = out[t]; } for (int w = 0; w < W; ++w) rs_[w] = rs[w];
    for (int i = 0; i < n; ++i) { e_[i] = e[i]; T_[i] = 0; for (int w = 0; w < W; ++w) if (e[i].mask >> w & 1u) tok_[i][T_[i]++] = w; }
    size_[0] = W * kT; size_[1] = n * NT * kRows / 16; size_[2] = n * NT; size_[3] = D / 16; for (auto& d : done_) d.store(0, std::memory_order_relaxed);
    ++jobs; experts += n; in_ = (int) th_.size(); round_.fetch_add(1, std::memory_order_release);
}
}  // namespace octo
