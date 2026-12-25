// experts.cuh - a card's rows of a layer's experts: R of each routed one (FP4), F of the shared one (FP8).  The same code runs on both kinds of card.
//
// The input stays in the warps' registers, 320 columns a warp, for every row the block reads.  A block takes 16 rows of an expert at a time, gate then up;
// the activations go through VRAM to the blocks that own the outputs.
#pragma once
#include "kernels.cuh"
namespace octo {
// Weights the block will read next, asked for while it waits: the L2 takes them from memory in the pauses, and the stages that need them find them there.
// One warp asks for 4 KB at a time and no faster than memory delivers: what goes beyond the L2's queue is dropped.
struct Ahead { const uint8_t* p[3]; uint32_t n[3]; int k = 0; uint32_t at = 0, due = 0; };
struct ExpertIO {
    uint32_t* x; uint32_t *ar, *ar_old, *as_, *as_old, *planv; const PlanRec* plan;     // input units; activations of pairs [6 kW][R / 32][16 words] and of the shared rows [F / 32 units]; the plan's copy in VRAM and the plan in RAM
    const uint8_t *sgu, *sgu_s, *sd, *sd_s, *pool; const uint32_t* ready; size_t slot; uint32_t tag; float k; uint64_t* ev;      // k: the input's scale
};
template <int R, int F> struct Experts {
    static constexpr int kTiles = R / 16, kPer = R / 64;          // tile rows of gate or up; FP4 tiles of an output row
    const ExpertIO& io; Env& env; const int b, nb, t, lane, warp, W; PlanRec* pr; float* sh; uint4 x[kUD / 16];
    DEV Experts(const ExpertIO& io_, Env& e, int nb_, int W_, PlanRec* pr_, float* sh_) : io(io_), env(e), b(blockIdx.x), nb(nb_), t(threadIdx.x), lane(threadIdx.x & 31), warp(threadIdx.x >> 5), W(W_), pr(pr_), sh(sh_) {}
    DEV void relay(const uint32_t* const (&ram)[NT], int own, uint32_t what) { relay_units(env, io.x, ram, own, W, b, nb, what); }
    DEV void input(uint32_t what) { for (int u = 0; u < kUD / 16; ++u) x[u] = (lane >> 2) < W ? wait4u(env, io.x + (size_t) (warp * (kUD / 16) + u) * kUnitWords + lane * 4, what) : make_uint4(0, 0, 0, 0); }
    // the plan: every block passes a part of it from RAM to VRAM, all read it from there
    DEV void plan(uint32_t what) {
        const int n = plan_len(W), free = nb - F / 16 >= 4 ? 4 : 1, me = nb - 1 - b;      // (by the last blocks, which have none of the shared rows)
        if (me < free) for (int r = me + t * free; r < n; r += kN * free) { st4u(io.planv + r * 4, wait_plan(env, io.plan + r, io.tag, what)); if (io.ev && r == 0) io.ev[0] = gns(); }
        if (ah && warp == 15) { const uint4* h = reinterpret_cast<const uint4*>(io.planv); uint32_t k = 0; for (;;) { const uint4 v = ldv4u(h); if (__shfl_sync(0xffffffffu, (int) (v.x == io.tag && v.w == plan_check(v.x, v.y, v.z)), 0)) break; if ((++k & 1023u) == 0 && __shfl_sync(0xffffffffu, (int) ldv1u(env.abort_), 0)) { env.dead = true; break; } ask(); } }
        if (t < n) *reinterpret_cast<uint4*>(pr + t) = wait_plan(env, io.planv + t * 4, io.tag, what);
        wsync();
    }
    Ahead* ah = nullptr; static constexpr uint32_t kPace = 850;
    DEV void ask() {      // one step, by the lanes of the last warp
        if (!ah || ah->k >= 3) return; const uint32_t now = (uint32_t) clock64(); if ((int32_t) (now - ah->due) < 0) return; ah->due = now + kPace;
        const uint32_t o = ah->at + lane * 128; if (o < ah->n[ah->k]) prefetch(ah->p[ah->k] + o); ah->at += 4096; if (ah->at >= ah->n[ah->k]) { ++ah->k; ah->at = 0; }
    }
    static constexpr bool kTrunk = R == RT;      // (the CPU may take the trunk cards' part of an expert that is not here yet: then only the helpers have it in their list)
    DEV int experts() const { return (int) (kTrunk ? pr[0].a >> 8 & 255u : pr[0].a & 255u); }
    DEV int pairs() const { return (int) (kTrunk ? pr[0].b >> 8 & 255u : pr[0].b & 255u); }
    DEV const uint8_t* expert(int i) const { return io.pool + (size_t) (pr[1 + i].a & 0x7fffu) * io.slot; }
    DEV bool late(int i) const { return pr[1 + i].a >> 15 & 1u; }
    // an expert still on its way: one thread of a block looks for the mark now and then (a core full of threads asking for one word starves the copy engine).
    // stage 1: gate and up have landed, 2: all of it
    DEV void arrive(int i, uint32_t stage) { if (late(i)) { const uint32_t a = pr[1 + i].a; uint32_t n = 0; while ((int16_t) (uint16_t) (ldv1u(io.ready + (a & 0x7fffu)) - ((a >> 16) + stage)) < 0) { if (env.dead || stuck(env, n, 0x450 + stage)) break; __nanosleep(400); } } }
    DEV void await(int i, uint32_t stage) {
        if (!ah) { if (t == 0) arrive(i, stage); wsync(); return; }
        if (warp == 15) { const uint32_t a = pr[1 + i].a; uint32_t n = 0; for (;;) { if (__shfl_sync(0xffffffffu, (int) ((int16_t) (uint16_t) (ldv1u(io.ready + (a & 0x7fffu)) - ((a >> 16) + stage)) >= 0), 0)) break; if ((++n & 1023u) == 0 && __shfl_sync(0xffffffffu, (int) ldv1u(env.abort_), 0)) { st1u(env.fail + 1 + env.who, 0x450 + stage); env.dead = true; break; } if (ah->k >= 3) __nanosleep(400); else ask(); } }
        wsync();
    }
    DEV int pair_of(int i, int w) const { const uint32_t c = pr[1 + i].b, k = c & 255u; return k >> w & 1u ? (int) (c >> 8) + __popc(k & ((1u << w) - 1u)) : -1; }
    DEV float rs(int w) const { return reinterpret_cast<const float*>(pr + 1 + 9 * W)[w / 2 * 4 + 1 + w % 2]; }       // 1 / rms of token w's input
    DEV float weight(int p) const { return reinterpret_cast<const float*>(pr + 1 + 6 * W)[p / 2 * 4 + 1 + p % 2]; }
    // sums of a tile row over the warps -> activations of its 16 rows, for the tokens that use the expert (i < 0: the shared one)
    DEV void activations(int i, int r, float f) {
        float* part = sh; const int row = t & 15, w = (t >> 4) & 7; float a = 0;
        const int p = t < 128 && w < W ? (i < 0 ? w : pair_of(i, w)) : -1;
        if (p >= 0) { const float* q = part + ((row & 7) * 4 + (w >> 1)) * 4 + (row >> 3) * 2 + (w & 1); float g = 0, u = 0; for (int e = 0; e < 16; ++e) { g += q[e * 128]; u += q[2048 + e * 128]; } const float s = f * rs(w); g = fminf(g * s, 10.f); u = fmaxf(fminf(u * s, 10.f), -10.f); a = silu(g) * u * (i < 0 ? 1.f : weight(p)); }
        if (t < 128) { const float a1 = __shfl_xor_sync(0xffffffffu, a, 1); if (p >= 0 && (t & 1) == 0) { const int v = (r & 1) * 16 + row, at = ((v >> 1) & 3) * 4 + (v >> 3); st1u((i < 0 ? io.as_ + (size_t) (r >> 1) * kUnitWords + w * 16 : io.ar + ((size_t) p * (R / 32) + (r >> 1)) * 16) + at, half2(a, a1)); } }
    }
    DEV void keep(int half, const float (&acc)[4]) { *reinterpret_cast<float4*>(sh + half * 2048 + warp * 128 + lane * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]); }
    // the shared expert's rows, at most sixteen of gate and of up a block: the products while the plan is on its way, their activations once it is there
    static_assert(F / 16 <= 28);
    DEV void shared_sums() {
        if (b < F / 16) for (int q = 0; q < 2; ++q) {
            const int rr = q * (F / 16) + b; const uint8_t *c = io.sgu + ((size_t) rr * kUD + warp * 10) * 512 + lane * 16, *z = io.sgu_s + (size_t) (rr >> 1) * kUD + warp * 10; float acc[4] = {0, 0, 0, 0};
            for (int u0 = 0; u0 < 10; u0 += 5) {
                uint4 v[5]; uint32_t k[5]; for (int u = 0; u < 5; ++u) { v[u] = ldw(c + (u0 + u) * 512); k[u] = ldwb(z + u0 + u); }
                for (int u = 0; u < 5; ++u) { const uint4& e = x[u0 + u]; float m[4] = {0, 0, 0, 0}; mma(m, fp8_frag(v[u].x, v[u].y), e.x, e.y); mma(m, fp8_frag(v[u].z, v[u].w), e.z, e.w); const float f = ue8m0(k[u]); for (int i = 0; i < 4; ++i) acc[i] = fmaf(m[i], f, acc[i]); }
            }
            keep(q, acc);
        }
        wsync();
    }
    DEV void shared_acts() { if (b < F / 16) activations(-1, b, kFp8 / io.k); wsync(); }
    DEV void gate() {
        const int n = experts() * kTiles;
        for (int i = b; i < n; i += nb) {
            const int e = i / kTiles, r = i % kTiles; const uint8_t* c = expert(e); if (late(e)) await(e, 1);
            for (int q = 0; q < 2; ++q) { float acc[4] = {0, 0, 0, 0}; const size_t at = (size_t) (q * kTiles + r) * (kUD / 2) + warp * 5; part_fp4<10>(c + at * 512, c + (size_t) R * 5120 + at * 32, x, acc, lane); keep(q, acc); }
            wsync(); activations(e, r, kFp4 / io.k); wsync();
        }
    }
    // the outputs: tile rows of 16 dimensions, three at a time, over all activations.  out(first dimension of four, token, sums)
    template <class Out> DEV void down(Out&& out, uint32_t what) {
        const int ne = experts(), np = pairs(), r0 = lo(D / 16, b, nb), r1 = lo(D / 16, b + 1, nb), g = lane >> 2, j = lane & 3; constexpr int kA = R / 32 * 16, ys = 256;
        float *part = sh, *y = sh + 6144; uint32_t *sa = reinterpret_cast<uint32_t*>(y + kW * ys), *ss = sa + 6 * kW * kA;
        for (int i = t; i < np * kA / 4; i += kN) *reinterpret_cast<uint4*>(sa + 4 * i) = wait4u(env, io.ar + 4 * i, what);
        if constexpr (F > 0) for (int i = t; i < F / 32 * kW * 4; i += kN) { const int w = (i >> 2) & (kW - 1); *reinterpret_cast<uint4*>(ss + 4 * i) = w < W ? wait4u(env, io.as_ + 4 * i, what) : make_uint4(0, 0, 0, 0); }
        for (int e = 0; e < ne; ++e) if (late(e)) await(e, 2);
        wsync();
        for (int r = r0; r < r1; r += 3) {
            float acc[3][4]; for (int n = 0; n < 3; ++n) for (int i = 0; i < 4; ++i) acc[n][i] = 0;
            // items (FP4 tile k of 64 activations, tile row n) go round the warps; sixteen and three share no divisor, so a warp's come from the rows in turn
            const int n4 = 3 * ne * kPer;
            for (int i0 = warp; i0 < n4; i0 += 96) {
                uint4 q[6]; uint32_t k[6]; int cnt = 0;
                for (int s = 0; s < 6; ++s) { const int i = i0 + 16 * s; if (i >= n4) break; const int it = i / 3, rr = r + i % 3, e = it / kPer, c = it % kPer; cnt = s + 1; if (rr >= r1) continue;
                    const uint8_t* p = expert(e) + (size_t) R * 5440; const size_t at = (size_t) rr * kPer + c; q[s] = ldw(p + at * 512 + lane * 16); k[s] = ldw1(p + (size_t) R * 2560 + at * 32 + g * 4); }
                for (int s = 0; s < cnt; ++s) { const int i = i0 + 16 * s; if (r + i % 3 >= r1) continue; float (&a)[4] = acc[s % 3];
                    const int it = i / 3, pa = pair_of(it / kPer, g); const uint4* v = reinterpret_cast<const uint4*>(sa) + ((size_t) pa * (R / 32) + 2 * (it % kPer)) * 4 + j;
                    for (int h = 0; h < 2; ++h) { const uint4 f = pa >= 0 ? v[4 * h] : make_uint4(0, 0, 0, 0); float m[4] = {0, 0, 0, 0}; mma(m, fp4_frag(h ? q[s].z : q[s].x), f.x, f.y); mma(m, fp4_frag(h ? q[s].w : q[s].y), f.z, f.w); const float z0 = ue8m0_at(k[s], 2 * h), z1 = ue8m0_at(k[s], 2 * h + 1); a[0] = fmaf(m[0], z0, a[0]); a[1] = fmaf(m[1], z0, a[1]); a[2] = fmaf(m[2], z1, a[2]); a[3] = fmaf(m[3], z1, a[3]); } }
            }
            if constexpr (F > 0) for (int i0 = warp; i0 < 3 * (F / 32); i0 += 96) {
                uint4 q[6]; uint32_t k[6]; for (int s = 0; s < 6; ++s) { const int i = i0 + 16 * s, rr = r + i % 3; if (i < 3 * (F / 32) && rr < r1) { q[s] = ldw(io.sd + ((size_t) rr * (F / 32) + i / 3) * 512 + lane * 16); k[s] = ldwb(io.sd_s + (size_t) (rr >> 1) * (F / 32) + i / 3); } }
                for (int s = 0; s < 6; ++s) { const int i = i0 + 16 * s; if (i < 3 * (F / 32) && r + i % 3 < r1) { const uint4 v = reinterpret_cast<const uint4*>(ss)[(size_t) (i / 3) * kW * 4 + lane]; float m[4] = {0, 0, 0, 0}; mma(m, fp8_frag(q[s].x, q[s].y), v.x, v.y); mma(m, fp8_frag(q[s].z, q[s].w), v.z, v.w); const float f = ue8m0(k[s]) * (kFp8 / kFp4); for (int c = 0; c < 4; ++c) acc[s % 3][c] = fmaf(m[c], f, acc[s % 3][c]); } }
            }
            for (int s = 0; s < 3; ++s) *reinterpret_cast<float4*>(part + ((warp + s) % 3 * 16 + warp) * 128 + lane * 4) = make_float4(acc[s][0], acc[s][1], acc[s][2], acc[s][3]);
            wsync();
            { const int n = t >> 7, row = t & 15, w = (t >> 4) & 7; if (n < 3 && r + n < r1 && w < W) { const float* p = part + n * 2048 + ((row & 7) * 4 + (w >> 1)) * 4 + (row >> 3) * 2 + (w & 1); float v = 0; for (int e = 0; e < 16; ++e) v += p[e * 128]; y[w * ys + (r + n - r0) * 16 + row] = v * kFp4; } }
            wsync();
        }
        { const int w = t >> 6, i = (t & 63) * 4; if (w < W && i < (r1 - r0) * 16) out(r0 * 16 + i, w, *reinterpret_cast<const float4*>(y + w * ys + i)); }
    }
    // empties what the layer before last left: activations of `w` tokens
    DEV void clear(int w) {
        const uint4 e = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty); const int n = 6 * w * (R / 32) * 4, m = F / 32 * kW * 4;
        for (int i = lo(n, b, nb) + t; i < lo(n, b + 1, nb); i += kN) st4u(io.ar_old + 4 * i, e);
        for (int i = lo(m, b, nb) + t; i < lo(m, b + 1, nb); i += kN) st4u(io.as_old + 4 * i, e);
    }
    static constexpr size_t words(int) { return 6144 + kW * 256 + 6 * kW * (R / 32) * 16 + F / 32 * kUnitWords; }     // of shared memory
};
}  // namespace octo
