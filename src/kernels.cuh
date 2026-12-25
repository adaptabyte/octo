// kernels.cuh - device-side building blocks: polled mailboxes, small number formats, tile products on the tensor cores.
#pragma once
#include "device.hpp"
#include "tc.cuh"
namespace octo {
#define DEV __device__ __forceinline__
constexpr int kN = 512;                       // worker threads of a block: sixteen warps
// ---- small formats, exact in FP32
DEV float ue8m0(uint32_t e) { return __uint_as_float(e << 23); }
DEV float ue8m0_at(uint32_t w, int i) { return __uint_as_float((i == 0 ? w << 23 : i == 1 ? w << 15 : i == 2 ? w << 7 : w >> 1) & 0x7F800000u); }     // byte i of a word
DEV float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEV float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
DEV float to_bf16(float v) { const uint32_t u = __float_as_uint(v); return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u); }
DEV uint32_t half2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// nearest E4M3 code of v in [-448, 448], ties to even
DEV uint32_t e4m3_code(float v) {
    const uint32_t u = __float_as_uint(v), s = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu;
    if (a < 0x3C800000u) return s | (uint32_t) __float2uint_rn(__uint_as_float(a) * 512.f);     // below 2^-6: steps of 2^-9
    const uint32_t r = a + 0x0007FFFFu + ((a >> 20) & 1u); return s | min((r >> 20) - (120u << 3), 0x7Eu);
}
DEV float e4m3_val(uint32_t c) { return __uint_as_float(((c & 0x80u) << 24) | ((c & 0x7Fu) << 20)) * 1.329227995784916e36f; }   // 2^120
DEV float e2m1_val(uint32_t c) { return __uint_as_float(((c & 8u) << 28) | ((c & 7u) << 22)) * 8.507059173023462e37f; }    // 2^126
// nearest E2M1 code of v in [-6, 6], ties to even
DEV uint32_t e2m1_code(float v) {
    const float a = fabsf(v); const uint32_t s = v < 0.f || (v == 0.f && signbit(v)) ? 8u : 0u;
    uint32_t c; if (a < 2.f) c = __float2uint_rn(a * 2.f); else if (a < 4.f) c = 2u + __float2uint_rn(a); else c = 4u + __float2uint_rn(a * 0.5f);
    return s | min(c, 7u);
}
DEV float pow2_ceil(float v) { const uint32_t u = __float_as_uint(v); return __uint_as_float((((u >> 23) & 0xFFu) + ((u & 0x7FFFFFu) ? 1u : 0u)) << 23); }   // 2^ceil(log2 v)

// ---- loads and stores
DEV float4 ldv4(const float* p) { float4 v; asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v; }
DEV float ldv1(const float* p) { float v; asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
DEV uint4 ldv4u(const void* p) { uint4 v; asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
DEV uint32_t ldv1u(const uint32_t* p) { uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// Weights pass through the L2 once a window: they are marked to be thrown out first, so that they push out one another and not the mailboxes, the key
// rows and the kernel's own code.  Never through L1 (cg): a copy engine replaces expert slices while the kernel runs, and L1 would not notice.
DEV uint64_t pol_first() { uint64_t c; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(c)); return c; }
DEV uint4 ldw(const void* p) { uint4 v; asm("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol_first())); return v; }
DEV uint32_t ldw1(const void* p) { uint32_t v; asm("ld.global.cg.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol_first())); return v; }
DEV uint32_t ldwb(const void* p) { uint32_t v; asm("ld.global.cg.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol_first())); return v; }
DEV float ldwf(const float* p) { return __uint_as_float(ldw1(p)); }
DEV uint4 ldg(const void* p) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v; }
DEV uint32_t ldg1(const void* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEV void prefetch(const void* p) { asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p)); }
DEV void st4(float* p, float4 v) { asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
DEV void st1(float* p, float v) { asm volatile("st.global.wt.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV void st4u(void* p, uint4 v) { asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
DEV void st1u(void* p, uint32_t v) { asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEV float none() { return __uint_as_float(kEmpty); }
DEV float4 none4() { const float e = none(); return make_float4(e, e, e, e); }
DEV bool empty(float v) { return __float_as_uint(v) == kEmpty; }
DEV bool empty(uint4 v) { return v.x == kEmpty || v.y == kEmpty || v.z == kEmpty || v.w == kEmpty; }
DEV bool empty(float4 v) { return empty(v.x) || empty(v.y) || empty(v.z) || empty(v.w); }
DEV float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DEV float& at(float4& v, int i) { return (&v.x)[i]; }

// ---- waiting: polls the words themselves.  When the host has waited too long it raises the abort word; every wait on every card then ends.
constexpr uint32_t kEager = 40;
struct Env { uint32_t* abort_; uint32_t* fail; bool dead; uint32_t who = 0; };      // who: the card and block, for the report after a hang
// (A wait that is not over soon is one for an expert still on the bus: from then on the thread sleeps between looks, or the copy engine starves.)
DEV bool stuck(Env& e, uint32_t& n, uint32_t what) {
    if (++n > kEager) __nanosleep(n > 4 * kEager ? 1000 : 250);
    if ((n & 1023u) != 0) return false;
    if (ldv1u(e.abort_) != 0) { st1u(e.fail + 1 + e.who, what); e.dead = true; return true; }
    return false;
}
DEV uint4 wait4u(Env& e, const void* p, uint32_t what) { uint4 v = ldv4u(p); uint32_t n = 0; while (empty(v)) { if (e.dead || stuck(e, n, what)) return make_uint4(0, 0, 0, 0); v = ldv4u(p); } return v; }
DEV float4 wait4(Env& e, const float* p, uint32_t what) { const uint4 v = wait4u(e, p, what); return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)); }
DEV float wait1(Env& e, const float* p, uint32_t what) { float v = ldv1(p); uint32_t n = 0; while (empty(v)) { if (e.dead || stuck(e, n, what)) return 0; v = ldv1(p); } return v; }
DEV uint32_t wait1u(Env& e, const uint32_t* p, uint32_t what) { uint32_t v = ldv1u(p), n = 0; while (v == kEmpty) { if (e.dead || stuck(e, n, what)) return 0; v = ldv1u(p); } return v; }
DEV uint4 wait_plan(Env& e, const void* p, uint32_t tag, uint32_t what) { uint4 v = ldv4u(p); uint32_t n = 0; while (v.x != tag || v.w != plan_check(v.x, v.y, v.z)) { if (e.dead || stuck(e, n, what)) return make_uint4(0, 0, 0, 0); v = ldv4u(p); } return v; }
DEV uint64_t gns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// tracing: eight round trips with the CPU, whose times the host needs to put every card's clock on its own
DEV void set_clocks(uint64_t* ev, uint32_t* ping, uint32_t tag) { for (uint32_t i = 0; i < 8; ++i) { const uint64_t a = gns(); st1u(ping, tag * 16 + i); while (ldv1u(ping + 16) != tag * 16 + i) {} ev[NL * kEv + 2 * i] = a; ev[NL * kEv + 2 * i + 1] = gns(); } }
// tracing: one lane goes on measuring round trips through RAM and the CPU: [count, then (time, ns) pairs] behind the events
constexpr int kEchoes = 6000;
DEV void echoes(uint64_t* ev, uint32_t* ping, uint32_t tag, uint32_t us) { uint64_t* o = ev + (NL + 1) * kEv; uint32_t n = 0; const uint64_t t0 = gns(); while (ldv1u(ping + 16) != tag * 16 + 7) { if (gns() - t0 > 2000000ull) return; } for (; n < kEchoes; ++n) { const uint64_t a = gns(); if (a - t0 > us * 1000ull) break; const uint32_t v = 0x80000000u | n; st1u(ping, v); while (ldv1u(ping + 16) != v) if (gns() - t0 > 50000000ull) return; o[1 + 2 * n] = a; o[2 + 2 * n] = gns() - a; } o[0] = n; }
DEV void wsync() { __syncthreads(); }
DEV int lo(int n, int b, int nb) { return (int) ((int64_t) n * b / nb); }     // block b's first of n

DEV float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
DEV uint32_t wsum(uint32_t v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
DEV float wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); return v; }
// sums of eight values over the warp in nine exchanges: value (lane >> 4) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1) ends in the lane
DEV float wsum8(const float (&v)[8], int lane) {
    float a[4], b[2]; for (int k = 0; k < 4; ++k) { const float mine = lane & 16 ? v[4 + k] : v[k], other = lane & 16 ? v[k] : v[4 + k]; a[k] = mine + __shfl_xor_sync(0xffffffffu, other, 16); }
    for (int k = 0; k < 2; ++k) { const float mine = lane & 8 ? a[2 + k] : a[k], other = lane & 8 ? a[k] : a[2 + k]; b[k] = mine + __shfl_xor_sync(0xffffffffu, other, 8); }
    float c = (lane & 4 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, lane & 4 ? b[0] : b[1], 4); c += __shfl_xor_sync(0xffffffffu, c, 2); c += __shfl_xor_sync(0xffffffffu, c, 1); return c;
}
// the experts' input from RAM, where each owner leaves its 40 units, to this card's mailbox: every block fetches a part (not the units of `own`, already there)
DEV void relay_units(Env& env, uint32_t* box, const uint32_t* const (&ram)[NT], int own, int W, int b, int nb, uint32_t what) {
    constexpr int n = kUS * kW * 4; for (int i = lo(NT * n, b, nb) + (int) threadIdx.x; i < lo(NT * n, b + 1, nb); i += kN) if (((i >> 2) & (kW - 1)) < W && i / n != own) st4u(box + 4 * i, wait4u(env, ram[i / n] + 4 * (i % n), what));
}
DEV float silu(float x) { return x / (1.f + expf(-x)); }
DEV float sigm(float x) { return 1.f / (1.f + expf(-x)); }
// hyper-connection coefficients from the 24 mixes: pre [4], post [4], comb [4][4] made doubly stochastic by 20 Sinkhorn rounds
DEV void hc_coef(const float* m, const float* sc, const float* base, float* out) {
    constexpr float eps = 1e-6f; float c[4][4];
    for (int i = 0; i < 4; ++i) { out[i] = sigm(m[i] * sc[0] + base[i]) + eps; out[4 + i] = 2.f * sigm(m[4 + i] * sc[1] + base[4 + i]); }
    for (int j = 0; j < 4; ++j) { float mx = -1e38f, su = 0; for (int k = 0; k < 4; ++k) { c[j][k] = m[8 + 4 * j + k] * sc[2] + base[8 + 4 * j + k]; mx = fmaxf(mx, c[j][k]); }
        for (int k = 0; k < 4; ++k) { c[j][k] = expf(c[j][k] - mx); su += c[j][k]; } for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / su + eps; }
    for (int it = 0; it < 20; ++it) {
        if (it) for (int j = 0; j < 4; ++j) { const float r = 1.f / (c[j][0] + c[j][1] + c[j][2] + c[j][3] + eps); for (int k = 0; k < 4; ++k) c[j][k] *= r; }
        for (int k = 0; k < 4; ++k) { const float r = 1.f / (c[0][k] + c[1][k] + c[2][k] + c[3][k] + eps); for (int j = 0; j < 4; ++j) c[j][k] *= r; }
    }
    for (int j = 0; j < 4; ++j) for (int k = 0; k < 4; ++k) out[8 + 4 * j + k] = c[j][k];
}

// ---- tile products.  A warp holds its inputs x as units of 32 (tc.cuh); acc gathers (row g, token 2 j), (g, 2 j + 1), (g + 8, 2 j), (g + 8, 2 j + 1)
// with g = lane / 4, j = lane % 4, short of the codes' factor (kFp4, kFp8 or the matrix's own).
// U units (an even number) of an FP4 tile row: c its tiles of 64 columns, z their scales, 32 bytes a tile
template <int U> DEV void part_fp4(const uint8_t* c, const uint8_t* z, const uint4 (&x)[U], float (&acc)[4], int lane) {
    uint4 q[U / 2]; uint32_t k[U / 2]; for (int i = 0; i < U / 2; ++i) { q[i] = ldw(c + i * 512 + lane * 16); k[i] = ldw1(z + i * 32 + (lane >> 2) * 4); }
    for (int i = 0; i < U / 2; ++i) for (int h = 0; h < 2; ++h) {
        const uint4& f = x[2 * i + h]; float m[4] = {0, 0, 0, 0}; mma(m, fp4_frag(h ? q[i].z : q[i].x), f.x, f.y); mma(m, fp4_frag(h ? q[i].w : q[i].y), f.z, f.w);
        const float z0 = ue8m0_at(k[i], 2 * h), z1 = ue8m0_at(k[i], 2 * h + 1); acc[0] = fmaf(m[0], z0, acc[0]); acc[1] = fmaf(m[1], z0, acc[1]); acc[2] = fmaf(m[2], z1, acc[2]); acc[3] = fmaf(m[3], z1, acc[3]);
    }
}
enum Fmt { F8, F16 };
// rows r0 .. r1 (in tiles of 16) of a dense matrix times the inputs the block's warps hold.  A team of T warps shares a tile row, U units a warp, N tile
// rows a team are in flight, loaded B units at a time.  Row 16 r0 + i for token w ends in y[w * ys + i]: shared memory, as is part [16 * N][128].
template <Fmt Fm, int T, int U, int N, int B> DEV void rows(const uint8_t* A, const uint8_t* Z, int r0, int r1, const uint4 (&x)[U], int W, float f, float* part, float* y, int ys) {
    constexpr int K = 16 / T, P = Fm == F16 ? 2 : 1; const int t = threadIdx.x, lane = t & 31, warp = t >> 5, me = warp % T, team = warp / T;
    for (int r = r0; r < r1; r += K * N) {
        float acc[N][4]; for (int n = 0; n < N; ++n) for (int i = 0; i < 4; ++i) acc[n][i] = 0;
        for (int u0 = 0; u0 < U; u0 += B) {
            uint4 q[N][B * P]; uint32_t k[N][B];
            for (int n = 0; n < N; ++n) { const int rr = r + n * K + team; if (rr < r1) for (int u = 0; u < B; ++u) { const size_t at = ((size_t) rr * T + me) * U + u0 + u; for (int p = 0; p < P; ++p) q[n][u * P + p] = ldw(A + (at * P + p) * 512 + lane * 16); if (Fm == F8) k[n][u] = ldwb(Z + ((size_t) (rr >> 1) * T + me) * U + u0 + u); } }
            for (int n = 0; n < N; ++n) if (r + n * K + team < r1) for (int u = 0; u < B; ++u) {
                const uint4& v = x[u0 + u];
                if constexpr (Fm == F8) { const uint4& w = q[n][u]; float m[4] = {0, 0, 0, 0}; mma(m, fp8_frag(w.x, w.y), v.x, v.y); mma(m, fp8_frag(w.z, w.w), v.z, v.w); const float z = ue8m0(k[n][u]); for (int i = 0; i < 4; ++i) acc[n][i] = fmaf(m[i], z, acc[n][i]); }
                else { const uint4 &a = q[n][2 * u], &b = q[n][2 * u + 1]; mma(acc[n], {a.x, a.y, a.z, a.w}, v.x, v.y); mma(acc[n], {b.x, b.y, b.z, b.w}, v.z, v.w); }
            }
        }
        for (int n = 0; n < N; ++n) *reinterpret_cast<float4*>(part + ((n * K + team) * T + me) * 128 + lane * 4) = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
        wsync();
        { const int i = t >> 7, row = t & 15, w = (t >> 4) & 7; if (i < K * N && r + i < r1 && w < W) { const float* p = part + i * T * 128 + ((row & 7) * 4 + (w >> 1)) * 4 + (row >> 3) * 2 + (w & 1); float s = 0; for (int e = 0; e < T; ++e) s += p[e * 128]; y[w * ys + (r + i - r0) * 16 + row] = s * f; } }
        wsync();
    }
}
}  // namespace octo
