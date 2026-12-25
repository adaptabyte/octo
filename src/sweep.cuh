// sweep.cuh - products over many tokens, for the prompt reader.  A warp keeps its outputs in registers - some tile rows of 16 by some groups of eight tokens -
// and goes once through all columns; the inputs of the next few units pass through shared memory, where all sixteen warps take them.
#pragma once
#include "batch.hpp"
#include "kernels.cuh"
namespace octo {
enum Form { W4, W8, W16 };
DEV float half_at(const uint8_t* p, size_t i) { const unsigned short h = reinterpret_cast<const uint16_t*>(p)[i]; float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
// a lane's value of a packed unit
DEV float packed_at(const uint8_t* p, int n, int units, int tok, int u, int i) { const size_t k = (size_t) tok * units + u; return half_at(p, k * 32 + i) * reinterpret_cast<const float*>(p + (size_t) n * units * 64)[k]; }
HD_ constexpr int sweep_words(int SU) { return 2 * SU * 8 * 32; }      // of sixteen bytes
// acc[r][q] += rows of tile row r (c[r]: its first tile, z[r]: its scales) times token group q0 + q of the block's eight.  U: units; in(u, group): the lane's
// sixteen bytes of an input.  SU units at a time; the loads of the next ones are on their way while these are used
template <Form F, int NR, int NQ, int SU, class In>
DEV void sweep(const uint8_t* const (&c)[NR], const uint8_t* const (&z)[NR], int rows, In&& in, int U, uint4* sx, float (&acc)[NR][NQ][4], int q0) {
    constexpr int Q = F == W8 ? SU : F == W4 ? SU / 2 : 2 * SU, XI = SU * 8 / 16; const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5; const uint4 zero = make_uint4(0, 0, 0, 0);
    uint4 nx[XI], nw[NR][Q]; uint32_t nk[NR][Q];
    auto fetch = [&](int u0) {
        for (int i = 0; i < XI; ++i) { const int it = warp + 16 * i, u = u0 + (it >> 3); nx[i] = u < U ? in(u, it & 7) : zero; }
        for (int r = 0; r < NR; ++r) for (int q = 0; q < Q; ++q) {
            const int u = F == W8 ? u0 + q : F == W4 ? u0 + 2 * q : u0 + (q >> 1), i = F == W8 ? u : F == W4 ? u >> 1 : 2 * u0 + q; const bool on = r < rows && u < U;
            nw[r][q] = on ? *reinterpret_cast<const uint4*>(c[r] + (size_t) i * 512 + lane * 16) : zero; if (F == W8) nk[r][q] = on ? z[r][i] : 0u; if (F == W4) nk[r][q] = on ? *reinterpret_cast<const uint32_t*>(z[r] + (size_t) i * 32 + (lane >> 2) * 4) : 0u; }
    };
    fetch(0);
    for (int u0 = 0, s = 0; u0 < U; u0 += SU, s ^= 1) {
        uint4* x = sx + s * SU * 256; for (int i = 0; i < XI; ++i) x[(warp + 16 * i) * 32 + lane] = nx[i];
        uint4 w[NR][Q]; uint32_t k[NR][Q]; for (int r = 0; r < NR; ++r) for (int q = 0; q < Q; ++q) { w[r][q] = nw[r][q]; k[r][q] = nk[r][q]; }
        wsync(); if (u0 + SU < U) fetch(u0 + SU);
        for (int u = 0; u < SU && u0 + u < U; ++u) for (int r = 0; r < NR; ++r) {
            Frag a, b; float z0 = 1, z1 = 1;
            if (F == W8) { const uint4& v = w[r][u]; a = fp8_frag(v.x, v.y); b = fp8_frag(v.z, v.w); z0 = z1 = ue8m0(k[r][u]); }
            else if (F == W4) { const uint4& v = w[r][u >> 1]; const int h = u & 1; a = fp4_frag(h ? v.z : v.x); b = fp4_frag(h ? v.w : v.y); z0 = ue8m0_at(k[r][u >> 1], 2 * h); z1 = ue8m0_at(k[r][u >> 1], 2 * h + 1); }
            else { const uint4 &v = w[r][2 * u], &y = w[r][(2 * u + 1) % Q]; a = {v.x, v.y, v.z, v.w}; b = {y.x, y.y, y.z, y.w}; }
            for (int q = 0; q < NQ; ++q) {
                const uint4 v = x[(u * 8 + q0 + q) * 32 + lane];
                if (F == W16) { mma(acc[r][q], a, v.x, v.y); mma(acc[r][q], b, v.z, v.w); }
                else { float m[4] = {0, 0, 0, 0}; mma(m, a, v.x, v.y); mma(m, b, v.z, v.w); acc[r][q][0] = fmaf(m[0], z0, acc[r][q][0]); acc[r][q][1] = fmaf(m[1], z0, acc[r][q][1]); acc[r][q][2] = fmaf(m[2], z1, acc[r][q][2]); acc[r][q][3] = fmaf(m[3], z1, acc[r][q][3]); }
            }
        }
    }
    wsync();
}
DEV int word_of(int v) { return ((v >> 1) & 3) * 4 + (v >> 3); }      // of value v of a unit, v even

template <int> __global__ void pack_kernel(const __grid_constant__ BPack a) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, all = a.parts * a.n * a.units, per = a.n * a.units;
    for (int i = blockIdx.x * 16 + warp; i < all; i += gridDim.x * 16) {
        const int p = i / per, k = i % per, tok = k / a.units, u = k % a.units; const float v = a.y[(size_t) tok * a.ys + (size_t) (p * a.units + u) * 32 + lane]; const float sc = pow2_ceil(fmaxf(wmax(fabsf(v)), 1e-30f)) * (1.f / 32768.f), r = v / sc;
        uint8_t* o = a.o + (size_t) p * packed(a.n, a.units); const uint32_t h = half2(r, __shfl_xor_sync(0xffffffffu, r, 1)); if (!(lane & 1)) reinterpret_cast<uint32_t*>(o)[(size_t) k * 16 + (lane >> 1)] = h; if (lane == 0) reinterpret_cast<float*>(o + (size_t) per * 64)[k] = sc;
    }
}

// ---- experts: a block takes one job, up to 64 tokens of one slice: gate and up together, the activations in shared memory, then all 5120 outputs, added to the tokens' rows
template <Form F, int R> struct Slice {
    static constexpr int SU = F == W8 ? 2 : 4, T = R / 16, UA = R / 32, kAct = UA * 8 * 32, kWords = sweep_words(SU) + kAct + 64 * 4 / 4;      // of sixteen bytes
    DEV static void run(const BExperts& a, const Job& j, uint4* sh) {
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, jj = lane & 3, cnt = j.count, wide = cnt > 32; uint4 *sx = sh, *act = sx + sweep_words(SU), *pr = act + kAct;
        if (t < cnt) pr[t] = *reinterpret_cast<const uint4*>(a.pairs + j.first + t);
        wsync(); const Pair* P = reinterpret_cast<const Pair*>(pr);
        const uint8_t *gu = F == W8 ? a.sgu : j.w, *gz = F == W8 ? a.sgu_s : j.w + (size_t) R * 5120, *dc = F == W8 ? a.sd : j.w + (size_t) R * 5440, *dz = F == W8 ? a.sd_s : dc + (size_t) R * 2560;
        auto in = [&](int u, int q) { const int i = q * 8 + g; if (i >= cnt) return make_uint4(0, 0, 0, 0); const int tok = P[i].tok; return *reinterpret_cast<const uint4*>(a.x + (size_t) (u / kUS) * a.part + ((size_t) (tok >> 3) * kUS + u % kUS) * kUnitWords + (tok & 7) * 16 + jj * 4); };
        const float f = (F == W8 ? kFp8 : kFp4) / a.k;
        for (int r0 = 0; r0 < T && !(a.dbg & 2); r0 += wide ? 8 : 16) {
            const int r = r0 + (wide ? warp & 7 : warp), q0 = wide ? (warp >> 3) * 4 : 0; const bool on = r < T; float acc[2][4][4]; for (auto& x : acc) for (auto& y : x) for (float& v : y) v = 0;
            constexpr size_t tile = F == W8 ? kUD * 512 : kUD * 256; const uint8_t* const c[2] = {gu + (size_t) r * tile, gu + (size_t) (T + r) * tile};
            const uint8_t* const z[2] = {F == W8 ? gz + (size_t) (r >> 1) * kUD : gz + (size_t) r * kUD * 16, F == W8 ? gz + (size_t) ((T + r) >> 1) * kUD : gz + (size_t) (T + r) * kUD * 16};
            sweep<F, 2, 4, SU>(c, z, on ? 2 : 0, in, kUD, sx, acc, q0);
            if (on) for (int q = 0; q < 4; ++q) for (int e = 0; e < 4; ++e) {
                const int i = (q0 + q) * 8 + 2 * jj + (e & 1), v = (r & 1) * 16 + (e >> 1) * 8 + g; float y = 0; if (i < cnt) { const float s = f * P[i].rs; y = silu(fminf(acc[0][q][e] * s, 10.f)) * fmaxf(fminf(acc[1][q][e] * s, 10.f), -10.f) * P[i].g; }
                const float y1 = __shfl_xor_sync(0xffffffffu, y, 4); if (!(g & 1)) reinterpret_cast<uint32_t*>(act)[((size_t) (r >> 1) * 8 + (i >> 3)) * kUnitWords + (i & 7) * 16 + word_of(v)] = half2(y, y1);
            }
            wsync();
        }
        // the outputs, a tile row of sixteen a warp; the weights of the next few tiles are on their way while these are used
        constexpr int Q = F == W8 ? UA : UA / 2, B = F == W8 ? 4 : Q, K = (Q + B - 1) / B; const int ng = (cnt + 7) >> 3; uint4 nw[B]; uint32_t nk[B]; float acc[8][4]; for (auto& x : acc) for (float& v : x) v = 0;
        auto fetch = [&](int s) { const int r = warp + 16 * (s / K); for (int q = 0; q < B; ++q) { const int k = min(s % K * B + q, Q - 1); const size_t i = (size_t) r * Q + k; nw[q] = ldw(dc + i * 512 + lane * 16); nk[q] = F == W8 ? ldwb(dz + (size_t) (r >> 1) * Q + k) : ldw1(dz + i * 32 + g * 4); } };
        fetch(0); const int steps = a.dbg & 1 ? 0 : D / 256 * K;
        for (int s = 0; s < steps; ++s) {
            uint4 w[B]; uint32_t k[B]; for (int q = 0; q < B; ++q) { w[q] = nw[q]; k[q] = nk[q]; } if (s + 1 < steps) fetch(s + 1); const int q0 = s % K * B;
            for (int q = 0; q < B; ++q) if (q0 + q < Q) for (int h = 0; h < (F == W8 ? 1 : 2); ++h) {
                const Frag x = F == W8 ? fp8_frag(w[q].x, w[q].y) : fp4_frag(h ? w[q].z : w[q].x), y = F == W8 ? fp8_frag(w[q].z, w[q].w) : fp4_frag(h ? w[q].w : w[q].y); const float z0 = F == W8 ? ue8m0(k[q]) : ue8m0_at(k[q], 2 * h), z1 = F == W8 ? z0 : ue8m0_at(k[q], 2 * h + 1); const int u = F == W8 ? q0 + q : 2 * (q0 + q) + h;
                for (int n = 0; n < 8; ++n) if (n < ng) { const uint4 v = act[(u * 8 + n) * 32 + lane]; float m[4] = {0, 0, 0, 0}; mma(m, x, v.x, v.y); mma(m, y, v.z, v.w); acc[n][0] = fmaf(m[0], z0, acc[n][0]); acc[n][1] = fmaf(m[1], z0, acc[n][1]); acc[n][2] = fmaf(m[2], z1, acc[n][2]); acc[n][3] = fmaf(m[3], z1, acc[n][3]); }
            }
            if (s % K == K - 1) { const int r = warp + 16 * (s / K); for (int n = 0; n < 8; ++n) for (int e = 0; e < 4; ++e) { const int i = n * 8 + 2 * jj + (e & 1); if (i < cnt) if (!(a.dbg & 4) || acc[n][e] == 12345.f) atomicAdd(a.y + (size_t) P[i].tok * D + r * 16 + (e >> 1) * 8 + g, acc[n][e] * (F == W8 ? kFp8 : kFp4)); acc[n][e] = 0; } }
        }
    }
};
template <int R0, int R1, int F0> __global__ void __launch_bounds__(kN, 1) experts_kernel(const __grid_constant__ BExperts a) {
    extern __shared__ __align__(16) uint4 sh[]; const Job j = a.jobs[blockIdx.x];
    if (j.kind == 0) Slice<W4, R0>::run(a, j, sh); else if (j.kind == 2) Slice<W8, F0>::run(a, j, sh); else if constexpr (R1 > 0) Slice<W4, R1>::run(a, j, sh);
}
template <int R0, int R1, int F0> constexpr size_t experts_bytes() { int m = Slice<W4, R0>::kWords; if (Slice<W8, F0>::kWords > m) m = Slice<W8, F0>::kWords; if constexpr (R1 > 0) if (Slice<W4, R1>::kWords > m) m = Slice<W4, R1>::kWords; return (size_t) m * 16; }
}  // namespace octo
