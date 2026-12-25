// tc.cuh - tensor-core products: exact FP4 / FP8 / FP16 weights times up to eight tokens' FP16 inputs, FP32 sums.
//
// Everything is cut into tiles of 16 outputs by 32 inputs.  A warp's 128-bit load brings 512 bytes: one FP8 tile, two FP4 tiles, or half an FP16
// tile, stored so that a lane's 16 bytes are its own fragments of the products, with the code bits placed so that they become FP16 values in one to
// four logic operations.  An E2M1 code reads as its value x 2^-14, an E4M3 code as its value x 2^-8 (their subnormals are FP16 subnormals).
// Inputs come in units of 32 values: [token][lane & 3][4 words], a word two FP16 values, and one FP32 scale a unit and token.
#pragma once
#include <cstdint>
namespace octo {
constexpr float kFp4 = 16384.f, kFp8 = 256.f;    // undo the codes' shift of exponent
struct Frag { uint32_t a0, a1, a2, a3; };
// the bits of a pair of E2M1 codes (columns 2 j, 2 j + 1) in fragment f of an FP4 word
#if defined(__CUDACC__)
__host__ __device__
#endif
inline uint32_t fp4_bits(int f, uint32_t c0, uint32_t c1) {
    const uint32_t m = (c0 & 7u) | (c1 & 7u) << 16, s = (c0 >> 3) | (c1 >> 3) << 16; return f == 0 ? m << 9 | s << 15 : f == 1 ? m << 12 | (c0 >> 3) << 18 | (c1 >> 3) << 2 : f == 2 ? m << 6 | s : m << 3 | s << 1;
}
#if defined(__CUDACC__)
#define TC __device__ __forceinline__
// lane: g = lane / 4 is the output row (and g + 8), j = lane % 4 the column pair 2 j, 2 j + 1 (and + 8).  c: (g, 2 j), (g, 2 j + 1), (g + 8, 2 j), (g + 8, 2 j + 1)
TC void mma(float (&c)[4], const Frag& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.a0), "r"(a.a1), "r"(a.a2), "r"(a.a3), "r"(b0), "r"(b1));
}
TC Frag fp4_frag(uint32_t w) {      // one word: 16 columns
    return {w & 0x8E008E00u, ((w >> 3) | (w << 29)) & 0x8E008E00u, ((w << 3) & 0x0E000E00u) | ((w << 15) & 0x80008000u), ((w << 6) & 0x0E000E00u) | ((w << 14) & 0x80008000u)};
}
TC Frag fp8_frag(uint32_t w, uint32_t v) {      // two words: 16 columns
    return {w & 0xBF80BF80u, ((w << 7) & 0x3F803F80u) | ((w << 1) & 0x80008000u), v & 0xBF80BF80u, ((v << 7) & 0x3F803F80u) | ((v << 1) & 0x80008000u)};
}
#endif
// ---- the same layouts, written on the host.  codes: value of (row r < 16, column c < 32 or 64); out: 512 bytes
template <class F> inline void pack_fp4(F&& code, uint8_t* out) {       // code(r, c): s e e m; 64 columns
    uint32_t* o = (uint32_t*) out;
    for (int lane = 0; lane < 32; ++lane) for (int b = 0; b < 4; ++b) {
        const int g = lane >> 2, j = lane & 3; uint32_t w = 0;
        for (int h = 0; h < 2; ++h) {
            const uint32_t x0 = code(g, b * 16 + 2 * j + h), x1 = code(g + 8, b * 16 + 2 * j + h), x2 = code(g, b * 16 + 2 * j + 8 + h), x3 = code(g + 8, b * 16 + 2 * j + 8 + h); const int s = 16 * h;
            w |= (x0 >> 3) << (15 + s) | (x0 & 7) << (9 + s); w |= (x1 & 7) << (12 + s) | (x1 >> 3) << (h ? 2 : 18); w |= (x2 & 7) << (6 + s) | (x2 >> 3) << s; w |= (x3 & 7) << (3 + s) | (x3 >> 3) << (1 + s);
        }
        o[lane * 4 + b] = w;
    }
}
template <class F> inline void pack_fp8(F&& code, uint8_t* out) {       // code(r, c): an E4M3 byte; 32 columns
    uint32_t* o = (uint32_t*) out;
    for (int lane = 0; lane < 32; ++lane) for (int b = 0; b < 4; ++b) {      // word b: columns 8 b + 2 j ..
        const int g = lane >> 2, j = lane & 3; uint32_t w = 0;
        for (int h = 0; h < 2; ++h) { const uint32_t p = code(g, b * 8 + 2 * j + h), q = code(g + 8, b * 8 + 2 * j + h); const int s = 16 * h; w |= (p >> 7) << (15 + s) | (p & 127) << (7 + s) | (q >> 7) << (14 + s) | (q & 127) << s; }
        o[lane * 4 + b] = w;
    }
}
template <class F> inline void pack_fp16(F&& value, uint8_t* out) {     // value(r, c): FP16 bits; 16 columns
    uint32_t* o = (uint32_t*) out;
    for (int lane = 0; lane < 32; ++lane) { const int g = lane >> 2, j = lane & 3; for (int b = 0; b < 4; ++b) { const int r = b & 1 ? g + 8 : g, c = 2 * j + (b >> 1) * 8; o[lane * 4 + b] = (uint32_t) value(r, c) | (uint32_t) value(r, c + 1) << 16; } }
}
// where value i of a unit of 32 lies: half-word index within the token's 32
constexpr int unit_place(int i) { return ((i >> 1) & 3) * 8 + (i >> 3) * 2 + (i & 1); }
}  // namespace octo
