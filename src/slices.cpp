// slices.cpp - see slices.hpp.
#include "slices.hpp"
#include "tc.cuh"
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <immintrin.h>
#include <sstream>
#include <unistd.h>
namespace octo {
void Pack::open(const std::string& d) {
    dir = d; std::string line;
    { std::ifstream f(d + "/ds4.txt"); if (!f) die("cannot read %s/ds4.txt", d.c_str()); while (std::getline(f, line)) if (line.rfind("model_dir ", 0) == 0) root = line.substr(10); }
    std::ifstream f(d + "/tensors.txt"); if (!f) die("cannot read %s/tensors.txt", d.c_str());
    while (std::getline(f, line)) {
        std::istringstream s(line); std::string k; s >> k;
        if (k == "file") { size_t i; std::string p; s >> i >> p; if (files.size() <= i) files.resize(i + 1); files[i] = root + "/" + p; }
        else if (k == "t") { std::string n; Tensor x; s >> n >> x.dtype >> x.file >> x.off >> x.bytes; int64_t v; while (s >> v) x.shape.push_back(v); t.emplace(std::move(n), std::move(x)); }
    }
    for (const auto& p : files) { const int a = ::open(p.c_str(), O_RDONLY | O_DIRECT), b = ::open(p.c_str(), O_RDONLY); if (a < 0 || b < 0) die("cannot open %s", p.c_str()); dfd_.push_back(a); bfd_.push_back(b); }
}
void Pack::read_at(int file, uint64_t off, uint64_t bytes, void* dst) const {
    constexpr uint64_t A = 4096; const uint64_t lo = off & ~(A - 1), hi = (off + bytes + A - 1) & ~(A - 1);
    struct Buf { void* p = nullptr; size_t n = 0; ~Buf() { std::free(p); } }; thread_local Buf b;
    if (b.n < hi - lo) { std::free(b.p); b.n = hi - lo; if (posix_memalign(&b.p, A, b.n)) die("out of memory"); }
    uint64_t got = 0; const uint64_t want = off + bytes - lo;
    while (got < want) { const ssize_t r = pread(dfd_[(size_t) file], (char*) b.p + got, hi - lo - got, (off_t) (lo + got)); if (r <= 0) die("reading %s at %llu failed", files[(size_t) file].c_str(), (unsigned long long) off); got += (uint64_t) r; if (r % (ssize_t) A) break; }
    if (got < want) die("%s is shorter than the pack says", files[(size_t) file].c_str());
    std::memcpy(dst, (char*) b.p + (off - lo), bytes);
}
std::vector<float> Pack::f32(const std::string& n) const {
    const Tensor& x = at(n); const auto raw = read(n); std::vector<float> v;
    if (x.dtype == "F32") { v.resize(raw.size() / 4); std::memcpy(v.data(), raw.data(), raw.size()); }
    else if (x.dtype == "BF16") { v.resize(raw.size() / 2); const uint16_t* p = (const uint16_t*) raw.data(); for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_value(p[i]); }
    else die("%s is %s", n.c_str(), x.dtype.c_str());
    return v;
}
// ---- tiles of 16 rows by 64 columns of FP4 codes (tc.cuh, pack_fp4), from ggml MXFP4 rows: blocks of a scale byte and 16 bytes, byte i = value i | value i + 16 << 4
// one tile: rows at p + r * stride, c0 blocks in; codes to out [512], scales to sc [32]
static inline void tile_fp4(const uint8_t* p, size_t stride, uint8_t* out, uint8_t* sc) {
    const __m128i lo4 = _mm_set1_epi8(15), m7 = _mm_set1_epi16(7), m8 = _mm_set1_epi16(8);
    for (int g = 0; g < 8; ++g) {
        const uint8_t *a = p + (size_t) g * stride, *b = p + (size_t) (g + 8) * stride; __m128i w[4];
        sc[g * 4] = a[0]; sc[g * 4 + 1] = b[0]; sc[g * 4 + 2] = a[17]; sc[g * 4 + 3] = b[17];
        for (int q = 0; q < 4; ++q) {      // sixteen columns: the low or the high nibbles of a block
            __m128i r = _mm_loadu_si128((const __m128i*) (a + (q >> 1) * 17 + 1)), s = _mm_loadu_si128((const __m128i*) (b + (q >> 1) * 17 + 1)); if (q & 1) { r = _mm_srli_epi16(r, 4); s = _mm_srli_epi16(s, 4); } r = _mm_and_si128(r, lo4); s = _mm_and_si128(s, lo4);
            const __m128i x0 = _mm_cvtepu8_epi16(r), x1 = _mm_cvtepu8_epi16(s), x2 = _mm_cvtepu8_epi16(_mm_srli_si128(r, 8)), x3 = _mm_cvtepu8_epi16(_mm_srli_si128(s, 8));
            __m128i v = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(x0, m8), 12), _mm_slli_epi16(_mm_and_si128(x0, m7), 9));
            const __m128i s1 = _mm_srli_epi16(_mm_and_si128(x1, m8), 1);      // the second row's sign goes to bit 2 of the word's other half
            v = _mm_or_si128(v, _mm_or_si128(_mm_slli_epi16(_mm_and_si128(x1, m7), 12), _mm_or_si128(_mm_slli_epi32(s1, 16), _mm_srli_epi32(s1, 16))));
            v = _mm_or_si128(v, _mm_or_si128(_mm_slli_epi16(_mm_and_si128(x2, m7), 6), _mm_srli_epi16(x2, 3)));
            w[q] = _mm_or_si128(v, _mm_or_si128(_mm_slli_epi16(_mm_and_si128(x3, m7), 3), _mm_slli_epi16(_mm_srli_epi16(x3, 3), 1)));
        }
        const __m128i t0 = _mm_unpacklo_epi32(w[0], w[1]), t1 = _mm_unpackhi_epi32(w[0], w[1]), t2 = _mm_unpacklo_epi32(w[2], w[3]), t3 = _mm_unpackhi_epi32(w[2], w[3]); __m128i* o = (__m128i*) (out + g * 64);
        _mm_storeu_si128(o, _mm_unpacklo_epi64(t0, t2)); _mm_storeu_si128(o + 1, _mm_unpackhi_epi64(t0, t2)); _mm_storeu_si128(o + 2, _mm_unpacklo_epi64(t1, t3)); _mm_storeu_si128(o + 3, _mm_unpackhi_epi64(t1, t3));
    }
}
void slice_expert(const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, uint8_t* const out[NG]) {
    constexpr size_t B = 17, row = D / 32 * B, drow = FF / 32 * B;      // bytes of a block, of a gate or up row, of a down row
    for (int g = 0; g < NG; ++g) {
        if (!out[g]) continue; const int R = rows_of(g), r0 = row0_of(g), per = R / 64; uint8_t *o = out[g], *z = o + (size_t) R * 5120, *dc = o + (size_t) R * 5440, *dz = dc + (size_t) R * 2560;
        for (int q = 0; q < 2; ++q) for (int t = 0; t < R / 16; ++t) for (int c = 0; c < D / 64; ++c) { const size_t at = (size_t) (q * (R / 16) + t) * (D / 64) + c; tile_fp4((q ? w3 : w1) + (size_t) (r0 + t * 16) * row + (size_t) c * 2 * B, row, o + at * 512, z + at * 32); }
        for (int t = 0; t < D / 16; ++t) for (int c = 0; c < per; ++c) { const size_t at = (size_t) t * per + c; tile_fp4(w2 + (size_t) t * 16 * drow + (size_t) (r0 / 32 + c * 2) * B, drow, dc + at * 512, dz + at * 32); }
    }
}
void tiles_fp8(const uint8_t* w, int64_t rows, int64_t cols, std::vector<uint8_t>& out) {
    out.resize((size_t) (rows * cols)); const int64_t nc = cols / 32;
    for (int64_t t = 0; t < rows / 16; ++t) for (int64_t c = 0; c < nc; ++c) pack_fp8([&](int r, int k) { return (uint32_t) w[(size_t) ((t * 16 + r) * cols + c * 32 + k)]; }, &out[(size_t) ((t * nc + c) * 512)]);
}
float tiles_fp16(const float* w, int64_t rows, int64_t cols, std::vector<uint8_t>& out) {
    float mx = 0; for (int64_t i = 0; i < rows * cols; ++i) mx = std::max(mx, std::fabs(w[i])); int e = 0; std::frexp(mx > 0 ? mx : 1.f, &e); const float k = std::ldexp(1.f, 15 - e); const int64_t nc = cols / 16;     // the largest value lands below 2^15
    const size_t at = out.size(); out.resize(at + (size_t) (rows * cols * 2));
    for (int64_t t = 0; t < rows / 16; ++t) for (int64_t c = 0; c < nc; ++c) pack_fp16([&](int r, int q) { return (uint32_t) _cvtss_sh(w[(size_t) ((t * 16 + r) * cols + c * 16 + q)] * k, 0); }, &out[at + (size_t) ((t * nc + c) * 512)]);
    return 1.f / k;
}
float e4m3_value(uint8_t c) { const int e = (c >> 3) & 15, m = c & 7; const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(8.f + (float) m, e - 10); return c & 128 ? -v : v; }
bool to_fp8(const uint16_t* w, int64_t rows, int64_t cols, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales) {
    const int64_t br = (rows + 31) / 32, bc = (cols + 31) / 32; codes.assign((size_t) (rows * cols), 0); scales.assign((size_t) (br * bc), 0); bool ok = true;
    for (int64_t b = 0; b < br; ++b) for (int64_t c = 0; c < bc; ++c) {
        const int64_t r1 = std::min(rows, b * 32 + 32), c1 = std::min(cols, c * 32 + 32); uint32_t mx = 0;
        for (int64_t r = b * 32; r < r1; ++r) for (int64_t k = c * 32; k < c1; ++k) mx = std::max<uint32_t>(mx, w[r * cols + k] & 0x7fff);
        // the smallest scale 2^k whose largest code (448 = 1.75 x 2^8) reaches the block's largest value: the codes below it keep the most room
        int k = -100;
        if (mx) { const float f = bf16_value((uint16_t) mx); int e; const float m = std::frexp(f, &e); k = e - 9 + (m > 0.875f ? 1 : 0); }
        scales[(size_t) (b * bc + c)] = (uint8_t) std::clamp(k + 127, 1, 254); k = (int) scales[(size_t) (b * bc + c)] - 127;
        for (int64_t r = b * 32; r < r1; ++r) for (int64_t q = c * 32; q < c1; ++q) {
            const uint16_t v = w[r * cols + q]; const float a = std::ldexp(bf16_value((uint16_t) (v & 0x7fff)), -k); uint8_t code = 0;
            if (a > 0) { int e; const float m = std::frexp(a, &e); e -= 1; if (e < -6) code = (uint8_t) std::lround(std::ldexp(a, 9)); else code = (uint8_t) (((e + 7) << 3) | (std::lround(m * 16.f) - 8)); }
            if (e4m3_value(code) != a) ok = false;
            codes[(size_t) (r * cols + q)] = (uint8_t) (code | (v >> 15 << 7));
        }
    }
    return ok;
}
}  // namespace octo
