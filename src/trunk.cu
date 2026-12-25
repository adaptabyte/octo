// trunk.cu - a decode window on a trunk card: one kernel, one block a core, runs every layer.  Its stages are chained by data: each reads its
// inputs from mailboxes that hold kEmpty until the words arrive, whether another block, another card or the CPU writes them.
//
// A block's sixteen warps move through the stages together; every product runs on the tensor cores for all tokens of the window at once (tc.cuh).
// The last block has no part in them: its warps run the small side jobs (mixing coefficients, the new key row, sums), each as soon as its data are there.
//
// A layer l:   merge     partial expert outputs of layer l - 1 -> residual streams of my 1280 dimensions -> attention input, mixing sums
//              small     my columns of the query, key and compressor projections (partial sums to every trunk card)
//              query     my heads' queries
//              score     queries against the window's and the chosen compressed key rows;   blend   the rows' weighted sums
//              outa outb the grouped output projection and the full one (partial outputs to their owners)
//              merge2    residual streams between the sublayers -> the experts' input
//              routes    routing sums to the CPU
//              gate      shared and routed experts, gate and up;   down   their down projection (partial outputs to their owners)
#include "experts.cuh"
#include "rows.cuh"
namespace octo {
struct Common {
    const Window& a; const TrunkMem& m; float* sh; Env env; const int W, b, nb, t, lane, warp;
    DEV Common(const Window& a_, float* sh_) : a(a_), m(a_.m), sh(sh_), env{a_.abort_, a_.fail, false, (uint32_t) a_.me * 40 + blockIdx.x}, W(a_.W), b(blockIdx.x), nb(gridDim.x - 1), t(threadIdx.x), lane(threadIdx.x & 31), warp(threadIdx.x >> 5) {}
    // waits for the four cards' values of one kind, all loads in flight together
    DEV float wait_sum1(const float* p, size_t stride, uint32_t what) { float v[NT]; uint32_t n = 0; for (;;) { for (int i = 0; i < NT; ++i) v[i] = ldv1(p + i * stride); if (!(empty(v[0]) || empty(v[1]) || empty(v[2]) || empty(v[3]))) break; if (env.dead || stuck(env, n, what)) return 0; } return (v[0] + v[1]) + (v[2] + v[3]); }
    DEV float4 wait_sum4(const float* p, size_t stride, uint32_t what) { float4 v[NT]; uint32_t n = 0; for (;;) { for (int i = 0; i < NT; ++i) v[i] = ldv4(p + i * stride); if (!(empty(v[0]) || empty(v[1]) || empty(v[2]) || empty(v[3]))) break; if (env.dead || stuck(env, n, what)) return make_float4(0, 0, 0, 0); } return add4(add4(v[0], v[1]), add4(v[2], v[3])); }
    DEV float units_total(const float* agg, int w, uint32_t what) {   // a lane's sum over the slice's units
        float v[kUS]; uint32_t n = 0;
        for (;;) { bool miss = false; for (int u = 0; u < kUS; ++u) v[u] = ldv1(agg + (w * kUS + u) * 32 + lane); for (int u = 0; u < kUS; ++u) miss = miss || empty(v[u]); if (!miss) break; if (env.dead || stuck(env, n, what)) return 0; }
        float s = 0; for (int u = 0; u < kUS; ++u) s += v[u]; return s;
    }
    DEV int par_of(int l) const { return (l + a.flip) & 1; }
    DEV int copy_of(int l) const { return (int) (a.copy >> l & 1); }
    DEV int wide(int l) const { return l < a.l0 + 2 ? max(a.W, a.Wp) : a.W; }      // rows to empty: the window before may have left more
};

// ============================================================================================================================ the side jobs
struct Service : Common {
    DEV Service(const Window& a_, float* sh_) : Common(a_, sh_) {}
    enum { jTailA, jRow, jCompress, jCoefA, jTailC, jCoefF, kJobs };
    DEV void job(int j, int l, int w) {
        const int par = par_of(l); const LayerT& L = a.L[l]; const size_t sA = (size_t) kW * MA;
        switch (j) {
        case jTailA: { const float v = lane < 26 ? units_total(m.agg1[par], w, 0x310 + l) : 0.f; if (lane < 28) for (int p = 0; p < NT; ++p) st1(m.toA[par][p] + (size_t) w * MA + A_MIX + lane, v); break; }
        case jRow: window_row(l, w); break;
        case jCompress: if (L.src) compress(l, w); break;
        case jCoefA: coef(m.boxA[par] + (size_t) w * MA, sA, A_MIX, A_SSH, L.sc_a, L.base_a, m.cA[par], m.cA[par ^ 1], w, 0x350 + l); break;
        case jTailC: { const float v = lane < 26 ? units_total(m.agg2[par], w, 0x430 + l) : 0.f; if (lane < 26) for (int p = 0; p < NT; ++p) st1(m.toT[par][p] + w * MT + lane, v); break; }
        case jCoefF: coef(m.boxT[par] + w * MT, (size_t) kW * MT, 0, T_SSH, L.sc_f, L.base_f, m.cF[par], m.cF[par ^ 1], w, 0x480 + l); break;
        }
    }
    DEV void coef(const float* box, size_t stride, int mix, int ssh, const float* sc, const float* base, float* out, float* old, int w, uint32_t what) {
        float mx[NMIX], cf[NMIX]; const float r = rsqrtf(wait_sum1(box + ssh, stride, what) / (4 * D) + 1e-20f);
        for (int k = 0; k < NMIX; k += 4) { const float4 v = wait_sum4(box + mix + k, stride, what); mx[k] = v.x * r; mx[k + 1] = v.y * r; mx[k + 2] = v.z * r; mx[k + 3] = v.w * r; }
        hc_coef(mx, sc, base, cf);
        for (int k = 0; k < NMIX; k += 4) if (lane == k / 4) { st4(out + w * 32 + k, make_float4(cf[k], cf[k + 1], cf[k + 2], cf[k + 3])); st4(old + w * 32 + k, none4()); }
    }
    // a key row from its partial sums
    DEV void make_row(const float* p, size_t stride, const float* norm, const float (*cs)[2], uint8_t* to, uint32_t what) {
        float v[16]; p += lane * 16;
        { float4 q[4]; for (int i = 0; i < 4; ++i) q[i] = wait_sum4(p + 4 * i, stride, what); for (int i = 0; i < 4; ++i) { v[4 * i] = q[i].x; v[4 * i + 1] = q[i].y; v[4 * i + 2] = q[i].z; v[4 * i + 3] = q[i].w; } }
        window_row_of(v, norm, cs, to, lane); __threadfence(); __syncwarp();
    }
    DEV void window_row(int l, int w) {
        const int par = par_of(l); const LayerT& L = a.L[l]; make_row(m.boxA[par] + (size_t) w * MA + A_KV, (size_t) kW * MA, L.kv_norm, a.rope[L.ratio ? 1 : 0][w], L.ring + (size_t) ((a.pos + w) & (kRing - 1)) * kRow, 0x320 + l);
        if (lane == 0) { st1(m.rdy[par] + w, 1.f); st1(m.rdy[par ^ 1] + w, none()); st1(m.rdy[par ^ 1] + kW + w, none()); }   // (the layer after a source layer empties its marks)
    }
    DEV void context_row(int k, int w) { make_row(m.boxK + (size_t) w * ND * HDIM + k * HDIM, (size_t) kW * ND * HDIM, a.L[NL + k].kv_norm, a.rope_ctx[w], a.L[NL + k].ring + (size_t) ((a.pos - a.nctx + w) & (kRing - 1)) * kRow, 0x730); if (lane == 0) st1(m.rdyK + k * kW + w, 1.f); }
    DEV void compress(int l, int w) {        // a source layer's compressed row and index key for the group this token completes
        const int par = par_of(l); const LayerT& L = a.L[l]; const int si = l == 2 ? 0 : l == 8 ? 1 : l == 14 ? 2 : 3; const int64_t p = a.pos + w; const float* box = m.boxA[par] + (size_t) w * MA; const size_t st = (size_t) kW * MA;
        const float rs = rsqrtf(wait_sum1(box + A_SSX, st, 0x330 + l) / D + 1e-20f); float k1[16], g1[16];
        for (int i = 0; i < 16; i += 4) { float4 q = wait_sum4(box + A_CKV + lane * 16 + i, st, 0x330 + l); for (int j = 0; j < 4; ++j) k1[i + j] = at(q, j) * rs; }
        if (L.ratio > 1) for (int i = 0; i < 16; i += 4) { float4 q = wait_sum4(box + A_CGATE + lane * 16 + i, st, 0x330 + l); for (int j = 0; j < 4; ++j) g1[i + j] = at(q, j) * rs; }
        float* own = m.cst + ((size_t) si * 16 + (p & 15)) * 2 * HDIM + lane * 16;
        if (L.ratio > 1) for (int i = 0; i < 16; ++i) { own[i] = k1[i]; own[HDIM + i] = g1[i]; }
        int64_t g = p;
        if (L.ratio > 1) {
            if ((p & 1) == 0) { if (lane == 0) { st1(m.rdy[par] + kW + w, 1.f); } return; }
            g = p >> 1; float k0[16], g0[16];
            if (w > 0) { const float* bp = box - MA; const float r0 = rsqrtf(wait_sum1(bp + A_SSX, st, 0x330 + l) / D + 1e-20f);
                for (int i = 0; i < 16; i += 4) { float4 q = wait_sum4(bp + A_CKV + lane * 16 + i, st, 0x330 + l), z = wait_sum4(bp + A_CGATE + lane * 16 + i, st, 0x330 + l); for (int j = 0; j < 4; ++j) { k0[i + j] = at(q, j) * r0; g0[i + j] = at(z, j) * r0; } } }
            else { const float* q = m.cst + ((size_t) si * 16 + ((p - 1) & 15)) * 2 * HDIM + lane * 16; for (int i = 0; i < 16; ++i) { k0[i] = ldv1(q + i); g0[i] = ldv1(q + HDIM + i); } }
            pool_rows(k0, g0, k1, g1);
        }
        compressed_row_of(k1, L, L.ratio > 1 ? a.rope_src[w] : a.rope[1][w], g, lane);
        __threadfence(); __syncwarp(); if (lane == 0) st1(m.rdy[par] + kW + w, 1.f);
    }
    // token w has two warps, one for the even jobs and one for the odd ones.  A layer's last jobs need words that every block writes after it has emptied
    // the next layer's mailboxes, so no job can take the words of two layers before for its own.
    DEV void run() {
        for (int i = warp; i < ND * a.nctx; i += 16) context_row(i % ND, i / ND);
        const int w = warp >> 1; if (a.ev && !(a.dbg & 8u) && warp == 15 && lane == 0) echoes(a.ev, a.ping, a.tag, 11000); if (w >= W) return;
        for (int l = a.l0; l < a.l1; ++l) for (int j = warp & 1; j < kJobs; j += 2) { job(j, l, w); __syncwarp(); }      // (lanes without a sum to wait for must not run ahead into the next layer's jobs)
    }
};

// ============================================================================================================================ the workers
struct Trunk : Common {
    PlanRec* pr; uint32_t c0 = 0; float hk[4], xk; const int g, j; const bool on;      // g, j: the lane's output row and column pair; on: its input token exists
    DEV Trunk(const Window& a_, float* sh_, PlanRec* pr_) : Common(a_, sh_), pr(pr_), g(lane >> 2), j(lane & 3), on((lane >> 2) < a_.W) {}
    DEV void event(int l, int i) { if (a.ev && b == 0 && t == 0) a.ev[l * kEv + i] = gns(); }
    DEV void mark(int i) { if (a.prof && t == 0) { const uint32_t c = (uint32_t) clock64(); if (i >= 0) a.prof[(size_t) b * kProf + i] += c - c0; c0 = c; } }
    DEV void clear(void* p, int words) { const int n = words / 4; for (int i = lo(n, b, nb) + t, e = lo(n, b + 1, nb); i < e; i += kN) st4u((uint32_t*) p + 4 * i, make_uint4(kEmpty, kEmpty, kEmpty, kEmpty)); }
    DEV void clear_rows(float* p, int parts, int rows, int stride, int words) { for (int s = 0; s < parts; ++s) for (int w = 0; w < rows; ++w) clear(p + ((size_t) s * kW + w) * stride, words); }
    DEV uint4 unit(const uint32_t* box, int u, uint32_t what) { return unit_of(box, u, on, what); }
    DEV uint4 unit_of(const uint32_t* box, int u, bool on, uint32_t what) { return on ? wait4u(env, box + (size_t) u * kUnitWords + lane * 4, what) : make_uint4(0, 0, 0, 0); }
    // eight values of a unit, by place, as the lane's fragment
    template <class V> DEV uint4 frag(V&& v) { return make_uint4(half2(v(2 * j), v(2 * j + 1)), half2(v(2 * j + 8), v(2 * j + 9)), half2(v(2 * j + 16), v(2 * j + 17)), half2(v(2 * j + 24), v(2 * j + 25))); }
    DEV static int word_of(int v) { return ((v >> 1) & 3) * 4 + (v >> 3); }      // of value v of a unit, v even
    // a warp's 32 consecutive values -> a token's unit in every destination
    template <int N> DEV void put_unit(uint32_t* const (&to)[N], int u, int w, float v) { v = fminf(fmaxf(v, -65504.f), 65504.f); const uint32_t h = half2(v, __shfl_xor_sync(0xffffffffu, v, 1)); uint4 q;      // (sixteen bytes a lane, in order: the bus takes scattered words one by one)
        q.x = __shfl_sync(0xffffffffu, h, 2 * j); q.y = __shfl_sync(0xffffffffu, h, 2 * j + 8); q.z = __shfl_sync(0xffffffffu, h, 2 * j + 16); q.w = __shfl_sync(0xffffffffu, h, 2 * j + 24); if (lane < 4) for (int p = 0; p < N; ++p) st4u(to[p] + (size_t) u * kUnitWords + w * 16 + lane * 4, q); }

    // ---- the residual streams: a warp takes 32 dimensions of a token
    DEV void sums(const float* fn, const float (&h)[4], float x, int d, float* agg) {      // over my dimensions: 24 mixes, |h|^2, |x|^2
        for (int q0 = 0; q0 < NMIX; q0 += 8) {
            float f[8][4]; for (int q = 0; q < 8; ++q) for (int c = 0; c < 4; ++c) f[q][c] = ldwf(fn + (size_t) ((q0 + q) * 4 + c) * S + d);
            float v[8]; for (int q = 0; q < 8; ++q) v[q] = f[q][0] * h[0] + f[q][1] * h[1] + f[q][2] * h[2] + f[q][3] * h[3];
            const float s = wsum8(v, lane); if ((lane & 3) == 0) st1(agg + q0 + (lane >> 4) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1), s);
        }
        const float s = wsum(h[0] * h[0] + h[1] * h[1] + h[2] * h[2] + h[3] * h[3]), z = wsum(x * x); if (lane == 0) { st1(agg + 24, s); st1(agg + 25, z); }
    }
    DEV void mix(const float* cp, float y, const float* r, float (&h)[4], float (&pre)[4], uint32_t what) {     // the streams after a sublayer with output y
        float cf[24]; for (int k = 0; k < 24; k += 4) { const float4 q = wait4(env, cp + k, what); cf[k] = q.x; cf[k + 1] = q.y; cf[k + 2] = q.z; cf[k + 3] = q.w; }
        for (int c = 0; c < 4; ++c) pre[c] = cf[c];
        float o[4]; for (int c = 0; c < 4; ++c) o[c] = r[(size_t) c * S];
        for (int k = 0; k < 4; ++k) { float q = cf[4 + k] * y; for (int i = 0; i < 4; ++i) q = fmaf(cf[8 + 4 * i + k], o[i], q); h[k] = q; }
    }
    DEV void engram_rows(int l) {      // the n-gram memory: its rows from RAM, my dimensions' keys and values
        const LayerT& L = a.L[l]; const int e = L.eng;
        for (int i = lo(192 * kW * 4, b, nb) + t; i < lo(192 * kW * 4, b + 1, nb); i += kN) if (((i >> 2) & (kW - 1)) < W) st4u(m.egr[e] + 4 * i, wait4u(env, a.ramG[e] + 4 * i, 0x200 + l));
        uint4 x[12]; for (int u = 0; u < 12; ++u) x[u] = unit(m.egr[e], warp * 12 + u, 0x210 + l);
        const int r0 = lo(400, b, nb), r1 = lo(400, b + 1, nb); float *part = sh, *y = sh + 2048; rows<F8, 16, 12, 1, 6>(L.eg, L.eg_s, r0, r1, x, W, kFp8 * a.eg_f, part, y, 256);
        const int w = t >> 6, i = (t & 63) * 4; if (w < W && i < (r1 - r0) * 16) st4(m.egk + (size_t) w * 5 * S + r0 * 16 + i, *reinterpret_cast<const float4*>(y + w * 256 + i));
        wsync();
    }
    DEV void engram_gate(int l, int u, int w, int d, float (&h)[4]) {
        const LayerT& L = a.L[l]; const int par = par_of(l); float key[4], val;
        for (int c = 0; c < 4; ++c) { float* p = m.egk + ((size_t) w * 5 + c) * S + d; key[c] = wait1(env, p, 0x220 + l); st1(p, none()); }
        { float* p = m.egk + ((size_t) w * 5 + 4) * S + d; val = wait1(env, p, 0x220 + l); st1(p, none()); }
        float mine = 0; for (int c = 0; c < 4; ++c) { const float d0 = wsum(h[c] * (L.egw[(size_t) c * S + d] * key[c])), d1 = wsum(h[c] * h[c]), d2 = wsum(key[c] * key[c]); if (lane == c) mine = d0; if (lane == 4 + c) mine = d1; if (lane == 8 + c) mine = d2; }
        if (lane < 12) st1(m.aggG[par] + (w * kUS + u) * 32 + lane, mine);
        if (u == 0) { const float v = lane < 12 ? units_total(m.aggG[par], w, 0x230 + l) : 0; if (lane < 12) for (int p = 0; p < NT; ++p) st1(m.toG[par][p] + w * MGT + lane, v); }
        for (int c = 0; c < 4; ++c) {
            const float* q = m.boxG[par] + w * MGT; const float dt = wait_sum1(q + c, kW * MGT, 0x240 + l), hh = wait_sum1(q + 4 + c, kW * MGT, 0x240 + l), kk = wait_sum1(q + 8 + c, kW * MGT, 0x240 + l);
            const float x = dt * rsqrtf(hh / D + 1e-20f) * rsqrtf(kk / D + 1e-20f) * 0.013975424859373685f;   // 5120^-0.5
            h[c] += sigm(copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x)) * val;
        }
    }
    DEV void leftovers() {     // what the window before left behind where no stage of this one's first layers empties it
        const int p = par_of(a.l0), q = p ^ 1; clear(m.boxC[p], kUD * kUnitWords); clear(m.boxT[p], NT * kW * MT);
        if (a.Wl) { clear(m.boxD[q], NT * kW * S); clear(m.ramD[q], (NX + 1) * kW * S); }   // a window without logits leaves its last experts' sums
        clear(m.boxG[0], NT * kW * MGT); clear(m.boxG[1], NT * kW * MGT); clear(m.egr[0], 192 * kUnitWords); clear(m.egr[1], 192 * kUnitWords); clear(m.aggG[0], kW * kUS * 32); clear(m.aggG[1], kW * kUS * 32);
        clear(m.cA[q], kW * 32); clear(m.cF[q], kW * 32); clear(m.rdy[q], 2 * kW);      // (the first layer empties them for its own tokens only)
        if (a.ctx_left) { clear(m.tx, 3 * kUS * kUnitWords); clear(m.cx, kUS * kUnitWords); clear(m.boxK, NT * kW * ND * HDIM); clear(m.rdyK, ND * kW); }
        wsync();
    }
    // ---- the drafter's context: key rows for its three layers from the streams that entered layers 37 to 39, for the tokens just accepted
    static constexpr float kTap = 1.f, kCtx = 1.f;      // scales of the features and of the projected context
    DEV void context() {
        const int nc = a.nctx, p0 = par_of(a.l0); const bool in = g < nc; const LayerT& L = a.L[NL]; float *part = sh, *y = sh + 4096;
        for (int it = b + warp * nb; it < 3 * kUS * nc; it += 16 * nb) { const int u = it % (3 * kUS), w = it / (3 * kUS); uint32_t* const to[1] = {m.tx}; put_unit(to, u, w, m.tap[((size_t) (u / kUS) * kW + w) * S + u % kUS * 32 + lane] * kTap); }
        { uint4 x[15]; for (int u = 0; u < 15; ++u) x[u] = unit_of(m.tx, (warp & 7) * 15 + u, in, 0x731); const int r0 = lo(D / 16, b, nb), r1 = lo(D / 16, b + 1, nb), w = t >> 6, i = (t & 63) * 4; rows<F8, 8, 15, 1, 5>(L.mp, L.mp_s, r0, r1, x, nc, kFp8 / kTap, part, y, 256);
          if (w < nc && i < (r1 - r0) * 16) { const int o = r0 * 16 + i; st4(m.toB[p0][o / S] + (size_t) w * S + o % S, *reinterpret_cast<const float4*>(y + w * 256 + i)); } }
        for (int it = b + warp * nb; it < kUS * nc; it += 16 * nb) { const int u = it % kUS, w = it / kUS, d = u * 32 + lane; float* pb = m.boxB[p0] + (size_t) w * S + d; const float v = wait_sum1(pb, (size_t) kW * S, 0x732); for (int k = 0; k < NT; ++k) st1(pb + (size_t) k * kW * S, none()); uint32_t* const to[1] = {m.cx}; put_unit(to, u, w, v * L.mn[d] * kCtx); }
        wsync();
        { uint4 x[5]; for (int u = 0; u < 5; ++u) x[u] = unit_of(m.cx, (warp & 7) * 5 + u, in, 0x733); const int r0 = lo(ND * HDIM / 16, b, nb), r1 = lo(ND * HDIM / 16, b + 1, nb), w = t >> 6, i = (t & 63) * 4; rows<F8, 8, 5, 2, 5>(L.cr, L.cr_s, r0, r1, x, nc, kFp8 / kCtx, part, y, 256);
          if (w < nc && i < (r1 - r0) * 16) for (int p = 0; p < NT; ++p) st4(m.toK[p] + (size_t) w * ND * HDIM + r0 * 16 + i, *reinterpret_cast<const float4*>(y + w * 256 + i)); }
        wsync();
    }
    DEV void merge(int l) {
        const int it = b + warp * nb, par = par_of(l), pl = par ^ 1; if (it >= kUS * W) return;
        const int u = it % kUS, w = it / kUS, d = u * 32 + lane; const LayerT& L = a.L[l < a.l1 ? l : a.l0]; const size_t hs = (size_t) w * 4 * S + d; float h[4], pre[4] = {1, 0, 0, 0};
        if (l == a.l0) { const float e = wait1(env, a.ramE + (size_t) w * D + a.me * S + d, 0x100); for (int c = 0; c < 4; ++c) h[c] = e; }
        else {
            const bool cpu = pr[0].a >> 16 & 1u; float v[8], c = 0; float *pv = m.boxD[pl] + (size_t) w * S + d, *px = m.ramD[pl] + (size_t) w * S + d; uint32_t n = 0;      // (the plan of the layer before still lies in shared memory)
            for (;;) { bool miss = false; for (int k = 0; k < 4; ++k) { v[k] = ldv1(pv + (size_t) k * kW * S); v[4 + k] = ldv1(px + (size_t) k * kW * S); } if (cpu) c = ldv1(px + (size_t) NX * kW * S); for (int k = 0; k < 8; ++k) miss = miss || empty(v[k]); if (!(miss || empty(c))) break; if (env.dead || stuck(env, n, 0x120 + l)) { for (int k = 0; k < 8; ++k) v[k] = 0; c = 0; break; } }
            for (int k = 0; k < 4; ++k) { st1(pv + (size_t) k * kW * S, none()); st1(px + (size_t) k * kW * S, none()); } if (cpu) st1(px + (size_t) NX * kW * S, none());
            mix(m.cF[pl] + w * 32, ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])) + c, m.hm + hs, h, pre, 0x110 + l);
        }
        if (l < a.l1 && L.eng >= 0) engram_gate(l, u, w, d, h);
        const float x = pre[0] * h[0] + pre[1] * h[1] + pre[2] * h[2] + pre[3] * h[3];
        if (l == a.l1) {   // the head's input
            uint32_t* const to[2] = {m.boxC[par] + (size_t) a.me * kUS * kUnitWords, m.ramC[par]}; put_unit(to, u, w, x * a.onorm[d] * a.kh); const float s = wsum(x * x); if (lane == 0) st1(m.aggG[0] + (w * kUS + u) * 32 + 25, s);     // (the n-gram gate uses lanes 0 to 11 of these)
            if (a.conf) { const float c = wsum(x * a.conf[d]); if (lane == 0) st1(m.ramQ + w * kUS + u, c); }
            if (u == 0 && lane == 25) { const float z = units_total(m.aggG[0], w, 0x130); for (int p = 0; p < NT; ++p) st1(m.toT[par][p] + w * MT + T_SSX, z); }
            return;
        }
        uint32_t* const to[1] = {m.x1[par]}; put_unit(to, u, w, x * L.attn_norm[d] * L.ka);
        for (int c = 0; c < 4; ++c) m.h[hs + (size_t) c * S] = hk[c] = h[c]; xk = x;
        if (l >= NL - 3 && l < NL) m.tap[((size_t) (l - 37) * kW + w) * S + d] = 0.25f * (h[0] + h[1] + h[2] + h[3]);
    }
    // what the mixing coefficients need of the streams just merged: later, once what the next stage waits for is on its way
    DEV void merge_sums(int l, const float* fn, float* agg) { const int it = b + warp * nb; if (it < kUS * W) sums(fn, hk, xk, it % kUS * 32 + lane, agg + it * 32); }
    DEV void empty_ram(int l) { const int it = b + warp * nb; if (it < kUS * W && lane < 4) st4u(m.ramC[par_of(l) ^ 1] + (size_t) (it % kUS) * kUnitWords + it / kUS * 16 + lane * 4, make_uint4(kEmpty, kEmpty, kEmpty, kEmpty)); }

    // ---- small: my columns of the projections of the attention input, to all four cards
    DEV void small(int l) {
        const int par = par_of(l); const LayerT& L = a.L[l]; float *part = sh, *y = sh + 4096; uint4 x[5]; for (int u = 0; u < 5; ++u) x[u] = unit(m.x1[par], (warp & 7) * 5 + u, 0x300 + l);
        mark(1);
        { const int r0 = lo(112, b, nb), r1 = lo(112, b + 1, nb), w = t >> 6, i = (t & 63) * 4; rows<F8, 8, 5, 2, 5>(L.qk, L.qk_s, r0, r1, x, W, kFp8 / L.ka, part, y, 256);
          if (w < W && i < (r1 - r0) * 16) for (int p = 0; p < NT; ++p) st4(m.toA[par][p] + (size_t) w * MA + r0 * 16 + i, *reinterpret_cast<const float4*>(y + w * 256 + i)); }
        if (L.src || L.ix) {
            wsync(); const int n0 = L.src ? 32 : 0, n1 = L.src && L.ratio > 1 ? 32 : 0, n = n0 + n1 + (L.ix ? 2 : 0), r0 = lo(n, b, nb), r1 = lo(n, b + 1, nb), w = t >> 6, i = (t & 63) * 4; rows<F16, 8, 5, 1, 5>(L.comp, nullptr, r0, r1, x, W, L.comp_f / L.ka, part, y, 256);
            if (w < W && i < (r1 - r0) * 16) { const int r = r0 * 16 + i, o = r < n0 * 16 ? A_CKV + r : r < (n0 + n1) * 16 ? A_CGATE + r - n0 * 16 : A_PROJ + r - (n0 + n1) * 16; for (int p = 0; p < NT; ++p) st4(m.toA[par][p] + (size_t) w * MA + o, *reinterpret_cast<const float4*>(y + w * 256 + i)); }
        }
        wsync(); clear(m.agg1[par ^ 1], kW * kUS * 32); clear(m.x1[par ^ 1], kUS * kUnitWords);
    }

    // ---- query: my heads' queries
    DEV void query(int l) {
        const int par = par_of(l); const LayerT& L = a.L[l]; const float* box = m.boxA[par]; float *xq = sh, *red = sh + kW * QL;
        for (int w = 0; w < W; ++w) { float s = 0; if (t < QL / 4) { const float4 v = wait_sum4(box + (size_t) w * MA + t * 4, (size_t) kW * MA, 0x340 + l); *reinterpret_cast<float4*>(xq + (size_t) w * QL + t * 4) = v; s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; } if (warp < 10) { s = wsum(s); if (lane == 0) red[w * 16 + warp] = s; } }
        wsync(); mark(3);
        uint4 x[5]; { float s = 0; if (on) { for (int i = 0; i < 10; ++i) s += red[g * 16 + i]; s = rsqrtf(s / QL + 1e-20f); } for (int u = 0; u < 5; ++u) { const int c = ((warp & 7) * 5 + u) * 32; x[u] = on ? frag([&](int v) { return xq[g * QL + c + v] * s * L.q_norm[c + v]; }) : make_uint4(0, 0, 0, 0); } }
        wsync();
        const int r0 = lo(HT * HDIM / 16, b, nb), r1 = lo(HT * HDIM / 16, b + 1, nb), np = (r1 - r0) * 8; float *part = sh, *y = sh + 4096; rows<F8, 8, 5, 2, 5>(L.qb, L.qb_s, r0, r1, x, W, kFp8, part, y, 256);
        for (int i = t; i < W * np; i += kN) {      // pairs of values, rotated, as fragments for the scores: [token][16 columns][lane: head & 7, column pair][word]
            const int w = i / np, r = r0 * 16 + (i % np) * 2, hd = r / HDIM, d = r & (HDIM - 1); float v0 = y[w * 256 + (i % np) * 2], v1 = y[w * 256 + (i % np) * 2 + 1];
            if (d >= HDIM - RDIM) { const float* cs = a.rope[L.ratio ? 1 : 0][w][(d - (HDIM - RDIM)) >> 1]; const float q = v0 * cs[0] - v1 * cs[1]; v1 = v0 * cs[1] + v1 * cs[0]; v0 = q; }
            const size_t at = (((size_t) w * 32 + (d >> 4)) * 32 + (hd & 7) * 4 + ((d >> 1) & 3)) * 4 + ((d >> 3) & 1) * 2 + (hd >> 3); st1u(m.q[par] + at, half2(v0, v1));
        }
        wsync(); if (choosing(l) && b < IXH) index_queries(l, x);
        for (int w = 0; w < wide(l); ++w) clear(m.q[par ^ 1] + (size_t) w * 4096, 4096); clear_rows(m.boxA[par ^ 1], NT, wide(l), MA, MA);
    }

    // ---- choosing compressed rows, at layers that choose, once a token could see more than TOPK of them.  Every card scores a quarter of the positions against all
    // index heads, and the cards find the best ones together: two rounds of histograms over the scores' leading twenty bits give the threshold, and each card's
    // chosen positions go into every card's list behind those of the cards before it.  The reference narrows long texts to the best 2048 groups of eight at layer 20
    static constexpr int kPick = 2048, kPickLayer = 20;
    DEV int64_t seen(int l, int w) const { return (a.pos + w + 1) / a.L[l].ratio; }
    DEV bool choosing(int l) const { return a.L[l].ix && seen(l, W - 1) > TOPK; }
    DEV void index_queries(int l, const uint4 (&x)[5]) {       // my eight index heads' queries as FP4 values: a block takes 32 dimensions of a head
        const LayerT& L = a.L[l]; const int o = copy_of(l), d0 = (b & 3) * 32, d = d0 + lane; float *part = sh, *y = sh + 4096; rows<F8, 8, 5, 2, 5>(L.iqb, L.iqb_s, 2 * b, 2 * b + 2, x, W, kFp8, part, y, 256);
        if (warp < W) {
            float v = y[warp * 256 + lane]; if (d >= IXD - RDIM) { const float* cs = a.rope[1][warp][(d - (IXD - RDIM)) >> 1]; const float u = __shfl_xor_sync(0xffffffffu, v, 1); v = lane & 1 ? u * cs[1] + v * cs[0] : v * cs[0] - u * cs[1]; }
            v = to_bf16(v); const float sc = pow2_ceil(fmaxf(wmax(fabsf(v)), 7.0523e-38f) * (1.f / 6.f)); v = e2m1_val(e2m1_code(fminf(fmaxf(v / sc, -6.f), 6.f))) * sc; const uint32_t h = half2(v, __shfl_xor_sync(0xffffffffu, v, 1));
            uint4 q; q.x = __shfl_sync(0xffffffffu, h, (lane & 3) * 8); q.y = __shfl_sync(0xffffffffu, h, (lane & 3) * 8 + 2); q.z = __shfl_sync(0xffffffffu, h, (lane & 3) * 8 + 4); q.w = __shfl_sync(0xffffffffu, h, (lane & 3) * 8 + 6);
            if (lane < 4) for (int p = 0; p < NT; ++p) st4u(m.toI[o][p] + ((size_t) warp * IXH + a.me * (IXH / NT) + (b >> 2)) * 64 + d0 / 2 + lane * 4, q);
        }
        wsync();
    }
    DEV void all_here(int o, int id) {      // waits until every block has come by
        wsync(); if (t == 0) { __threadfence(); atomicAdd(m.here[o] + id, 1u); uint32_t n = 0; while (ldv1u(m.here[o] + id) < (uint32_t) nb) if (env.dead || stuck(env, n, 0x700 + id)) break; } wsync();
    }
    // the need[w]-th largest of all cards' keys, to twenty bits, in thr[w]; off[w]: how many of the cards before mine reach it.  keys [w][stride], mine from e0 to e1
    DEV void kth(int o, int use, const uint32_t* keys, size_t stride, int e0, int e1, const uint32_t* need, uint32_t* thr, uint32_t* off, uint32_t* above) {
        uint32_t* S1 = reinterpret_cast<uint32_t*>(sh); auto at = [&](int lv) { return ((size_t) use * 2 + lv) * NT * kW * 512; };
        for (int lv = 0; lv < 2; ++lv) {
            uint32_t* H = m.hist[o] + ((size_t) use * 2 + lv) * kW * 1024;
            for (int w = 0; w < W; ++w) if (need[w]) for (int e = e0 + t; e < e1; e += kN) { const uint32_t k = ldg1(keys + w * stride + e); if (k && (lv == 0 || k >> 22 == thr[w])) atomicAdd(H + w * 1024 + (lv ? k >> 12 & 1023u : k >> 22), 1u); }
            all_here(o, use * 3 + lv);
            for (int i = lo(W * 128, b, nb) + t; i < lo(W * 128, b + 1, nb); i += kN) {      // my card's counts to all cards, sixteen bits each
                const uint4 p = ldv4u(H + i * 8), q = ldv4u(H + i * 8 + 4); auto two = [](uint32_t x, uint32_t y) { return min(x, 65000u) | min(y, 65000u) << 16; }; const uint4 v = make_uint4(two(p.x, p.y), two(p.z, p.w), two(q.x, q.y), two(q.z, q.w));
                for (int c = 0; c < NT; ++c) st4u(m.toH[o][c] + at(lv) + (size_t) a.me * kW * 512 + i * 4, v); }
            for (int i = t; i < W * 128; i += kN) {
                uint32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0}; for (int c = 0; c < NT; ++c) { const uint4 v = wait4u(env, m.boxH[o] + at(lv) + (size_t) c * kW * 512 + i * 4, 0x710 + lv); s[0] += v.x & 0xffffu; s[1] += v.x >> 16; s[2] += v.y & 0xffffu; s[3] += v.y >> 16; s[4] += v.z & 0xffffu; s[5] += v.z >> 16; s[6] += v.w & 0xffffu; s[7] += v.w >> 16; }
                for (int k = 0; k < 8; ++k) S1[i * 8 + k] = s[k]; }
            wsync();
            if (warp < W && need[warp]) {      // from the top until enough are counted
                uint32_t cum = lv ? above[warp] : 0u, c = 0; int base = 992; bool hit = false; for (; base >= 0; base -= 32) { c = S1[warp * 1024 + base + lane]; const uint32_t s = wsum(c); if (cum + s >= need[warp]) { hit = true; break; } cum += s; }
                uint32_t bin = 0; if (hit) { uint32_t r = c; for (int k = 1; k < 32; k <<= 1) { const uint32_t v = __shfl_down_sync(0xffffffffu, r, k); if (lane + k < 32) r += v; } const uint32_t f = 31 - __clz(__ballot_sync(0xffffffffu, cum + r >= need[warp])); bin = base + f; cum += __shfl_sync(0xffffffffu, r - c, f); }
                if (lane == 0) { thr[warp] = lv ? thr[warp] << 10 | bin : bin; above[warp] = cum; }
            }
            wsync();
        }
        if (warp < W && need[warp]) { uint32_t s = 0; for (int c = 0; c < a.me; ++c) for (int lv = 0; lv < 2; ++lv) for (int i = lane; i < 128; i += 32) { const uint4 v = ldv4u(m.boxH[o] + at(lv) + ((size_t) c * kW * 128 + warp * 128 + i) * 4); const uint32_t q[4] = {v.x, v.y, v.z, v.w}; for (int k = 0; k < 8; ++k) { const uint32_t bin = i * 8 + k; if (lv ? bin >= (thr[warp] & 1023u) : bin > thr[warp] >> 10) s += k & 1 ? q[k >> 1] >> 16 : q[k >> 1] & 0xffffu; } } s = wsum(s); if (lane == 0) off[warp] = s; }
        wsync();
    }
    DEV void choose(int l) {
        const LayerT& L = a.L[l]; const int o = copy_of(l), par = par_of(l), G = (int) ((seen(l, W - 1) + 7) / 8), g0 = lo(G, a.me, NT), n = lo(G, a.me + 1, NT) - g0, e0 = lo(n, b, nb), e1 = lo(n, b + 1, nb); const bool narrow = l >= kPickLayer && G > kPick;
        // the last choice's leavings
        for (int i = lo(8192, b, nb) + t; i < lo(8192, b + 1, nb); i += kN) st4u(m.hist[o ^ 1] + 4 * i, make_uint4(0, 0, 0, 0)); if (b == 0 && t < 16) { st1u(m.here[o ^ 1] + t, 0u); st1u(m.cnt[o ^ 1] + t, 0u); }
        clear(m.boxH[o ^ 1], 4 * NT * kW * 512); clear(m.boxI[o ^ 1], kW * IXH * 64); clear(m.sel[o ^ 1], kW * TOPK);
        uint4* qf = reinterpret_cast<uint4*>(sh); float* wt = sh + 16384;      // queries as fragments [token][16 heads][16 dimensions][lane]; the heads' weights
        for (int i = t; i < W * 512; i += kN) { const int w = i >> 9, hd = (i >> 8 & 1) * 16 + (i >> 2 & 7), k = (i >> 5 & 7) * 8 + (i & 3); const uint32_t* p = m.boxI[o] + ((size_t) w * IXH + hd) * 64 + k; qf[i] = make_uint4(wait1u(env, p, 0x720), wait1u(env, p + 512, 0x720), wait1u(env, p + 4, 0x720), wait1u(env, p + 516, 0x720)); }
        for (int i = t; i < W * IXH; i += kN) wt[i] = wait_sum1(m.boxA[par] + (size_t) (i / IXH) * MA + A_PROJ + i % IXH, (size_t) kW * MA, 0x721);       // (their scale is the token's, which no order depends on)
        if (L.src && t < W) wait1(env, m.rdy[par] + kW + t, 0x722);
        wsync();
        for (int e = e0 + warp; e < e1; e += 16) {      // eight positions: the lane's is g, its products are for 2 j and 2 j + 1
            const size_t p0 = (size_t) (g0 + e) * 8; const uint4 c = ldg(L.ik + (p0 + g) * 64 + j * 16); const uint32_t z0 = ldg1(L.iks + p0 + 2 * j), z1 = ldg1(L.iks + p0 + 2 * j + 1); const Frag f[4] = {fp4_frag(c.x), fp4_frag(c.y), fp4_frag(c.z), fp4_frag(c.w)};
            for (int w = 0; w < W; ++w) {
                float v0 = 0, v1 = 0;
                for (int hg = 0; hg < 2; ++hg) {
                    float s[4] = {0, 0, 0, 0}; const uint4* q = qf + (w * 2 + hg) * 256 + lane;
                    for (int u = 0; u < 4; ++u) { float r[4] = {0, 0, 0, 0}; const uint4 A = q[u * 64], C = q[u * 64 + 32]; mma(r, {A.x, A.y, A.z, A.w}, f[u].a0, f[u].a1); mma(r, {C.x, C.y, C.z, C.w}, f[u].a2, f[u].a3); const float y0 = ue8m0_at(z0, u), y1 = ue8m0_at(z1, u); s[0] = fmaf(r[0], y0, s[0]); s[1] = fmaf(r[1], y1, s[1]); s[2] = fmaf(r[2], y0, s[2]); s[3] = fmaf(r[3], y1, s[3]); }
                    const float a0 = wt[w * IXH + hg * 16 + g], a1 = wt[w * IXH + hg * 16 + g + 8]; v0 += fmaxf(s[0], 0.f) * a0 + fmaxf(s[2], 0.f) * a1; v1 += fmaxf(s[1], 0.f) * a0 + fmaxf(s[3], 0.f) * a1;
                }
                for (int k = 4; k < 32; k <<= 1) { v0 += __shfl_xor_sync(0xffffffffu, v0, k); v1 += __shfl_xor_sync(0xffffffffu, v1, k); }
                const int64_t end = seen(l, w); const bool in = !(narrow && l > kPickLayer) || (end + 7) / 8 <= kPick || m.cmask[(size_t) w * (m.capl / 8) + e]; auto key = [&](float v, int64_t p) { const uint32_t u = __float_as_uint(v); return in && p < end ? max(u >> 31 ? ~u : u | 0x80000000u, 1u) : 0u; };      // sortable, 0: not to be had
                const uint32_t k0 = key(v0, p0 + 2 * j), k1 = key(v1, p0 + 2 * j + 1); if (lane < 4) { st1u(m.ixkey + (size_t) w * m.capl + e * 8 + 2 * j, k0); st1u(m.ixkey + (size_t) w * m.capl + e * 8 + 2 * j + 1, k1); }
                if (narrow && l == kPickLayer) { uint32_t k = max(k0, k1); k = max(k, __shfl_xor_sync(0xffffffffu, k, 1)); k = max(k, __shfl_xor_sync(0xffffffffu, k, 2)); if (lane == 0) st1u(m.gkey + (size_t) w * (m.capl / 8) + e, (int64_t) (g0 + e) == (end - 1) / 8 ? 0xfffffffeu : k); }      // (the newest group always counts)
            }
        }
        uint32_t *need = reinterpret_cast<uint32_t*>(wt), *thr = need + kW, *off = thr + kW, *above = off + kW; wsync(); if (t < W) need[t] = seen(l, t) > TOPK ? TOPK : 0u; wsync();
        kth(o, 0, m.ixkey, m.capl, e0 * 8, e1 * 8, need, thr, off, above);
        for (int w = 0; w < W; ++w) if (need[w]) for (int e = e0 * 8 + t; e < e1 * 8; e += kN) { const uint32_t k = ldg1(m.ixkey + (size_t) w * m.capl + e); if (k && k >> 12 >= thr[w]) { const uint32_t s = atomicAdd(m.cnt[o] + w, 1u); if (s < TOPK) st1u(m.list + (size_t) w * TOPK + s, (uint32_t) (g0 * 8 + e)); } }
        all_here(o, 2);
        for (int w = 0; w < W; ++w) if (need[w]) { const uint32_t c = ldv1u(m.cnt[o] + w); for (int i = lo(TOPK, b, nb) + t; i < lo(TOPK, b + 1, nb); i += kN) if (i < (int) c && off[w] + i < TOPK) { const uint32_t v = ldv1u(m.list + (size_t) w * TOPK + i); for (int p = 0; p < NT; ++p) st1u(m.toSel[o][p] + (size_t) w * TOPK + off[w] + i, v); } }
        if (narrow && l == kPickLayer) {
            wsync(); if (t < W) need[t] = (seen(l, t) + 7) / 8 > kPick ? kPick : 0u; wsync(); kth(o, 1, m.gkey, m.capl / 8, e0, e1, need, thr, off, above);
            for (int w = 0; w < W; ++w) for (int e = e0 + t; e < e1; e += kN) { const uint32_t k = ldg1(m.gkey + (size_t) w * (m.capl / 8) + e); m.cmask[(size_t) w * (m.capl / 8) + e] = !need[w] || (k && k >> 12 >= thr[w]); }
        }
        wsync();
    }

    // ---- attention.  A token's key rows: its window, then the compressed rows chosen for it
    struct Keys { int nw, n; bool all; int64_t first; int copy; };
    DEV Keys keys(int l, int w) const { const LayerT& L = a.L[l]; const int64_t p = a.pos + w; if (L.draft) { const int c = (int) min(a.pos, (int64_t) WIN); return {c + W, c + W, true, a.pos - c, 0}; } const int nw = (int) min(p + 1, (int64_t) WIN), nc = L.ratio ? (int) min((p + 1) / L.ratio, (int64_t) TOPK) : 0; return {nw, nw + nc, L.ratio == 0 || (p + 1) / L.ratio <= TOPK, p - nw + 1, copy_of(l)}; }
    DEV const uint8_t* key_row(const LayerT& L, const Keys& K, int w, int i) { return i < K.nw ? L.ring + (size_t) ((K.first + i) & (kRing - 1)) * kRow : L.ck + (size_t) (K.all ? i - K.nw : (int) wait1u(env, m.sel[K.copy] + (size_t) w * TOPK + i - K.nw, 0x724)) * kRow; }
    // a token's rows are scored by nq blocks against all sixteen heads, eight rows a warp;  the same blocks then add up 16 / nq units of the values each
    HD_ static int blocks_of(int W) { return W <= 2 ? 16 : W <= 4 ? 8 : 4; }
    DEV void score(int l) {
        const int par = par_of(l), nq = blocks_of(W), w = b / nq, q = b % nq; const LayerT& L = a.L[l];
        if (w < W) {
            uint4* qf = reinterpret_cast<uint4*>(sh); for (int i = t; i < 1024; i += kN) qf[i] = wait4u(env, m.q[par] + ((size_t) w * 1024 + i) * 4, 0x380 + l);
            if (lane == 0) { for (int k = 0; k <= (L.draft ? W - 1 : w); ++k) { wait1(env, m.rdy[par] + k, 0x360 + l); if (L.src) wait1(env, m.rdy[par] + kW + k, 0x370 + l); } if (L.draft) for (int k = 0; k < a.nctx; ++k) wait1(env, m.rdyK + (l - NL) * kW + k, 0x734); }
            wsync(); const Keys K = keys(l, w); const int G = (K.n + 7) / 8;
            for (int e = lo(G, q, nq) + warp; e < lo(G, q + 1, nq); e += 16) {
                const int i = e * 8 + g; const uint8_t* p = i < K.n ? key_row(L, K, w, i) + j * 16 : nullptr; float s[4] = {0, 0, 0, 0};
                for (int u0 = 0; u0 < 16; u0 += 8) { uint4 v[8]; for (int u = 0; u < 8; ++u) v[u] = p ? ldg(p + (u0 + u) * 64) : make_uint4(0, 0, 0, 0);
                    for (int u = 0; u < 8; ++u) { const uint4 f = qf[(u0 + u) * 64 + lane], h = qf[(u0 + u) * 64 + 32 + lane]; mma(s, {f.x, f.y, f.z, f.w}, v[u].x, v[u].y); mma(s, {h.x, h.y, h.z, h.w}, v[u].z, v[u].w); } }
                constexpr float c = 0.04419417382415922f;    // 512^-0.5
                const bool y0 = e * 8 + 2 * j < K.n, y1 = e * 8 + 2 * j + 1 < K.n; st4(m.sc[par] + (((size_t) w * kGroups + e) * 32 + lane) * 4, make_float4(y0 ? s[0] * c : -1e30f, y1 ? s[1] * c : -1e30f, y0 ? s[2] * c : -1e30f, y1 ? s[3] * c : -1e30f));
            }
        }
        wsync();
    }
    DEV void blend(int l) {
        const int par = par_of(l), nq = blocks_of(W), w = b / nq, q = b % nq; const LayerT& L = a.L[l]; mark(5);
        if (w < W) {
            const Keys K = keys(l, w); const int G = (K.n + 7) / 8, KG = (G + 1) / 2; const float* sc = m.sc[par] + (size_t) w * kGroups * 128;
            uint4* pf = reinterpret_cast<uint4*>(sh); float *red = sh + 40 * 128, *part = red + 1024; float4 s[3][2]; float mx0 = -1e30f, mx1 = -1e30f;
            for (int i = 0; i < 3; ++i) { const int e = 2 * (warp + 16 * i); for (int h = 0; h < 2; ++h) { s[i][h] = e + h < G ? wait4(env, sc + (size_t) (e + h) * 128 + lane * 4, 0x388 + l) : make_float4(-1e30f, -1e30f, -1e30f, -1e30f); mx0 = fmaxf(mx0, fmaxf(s[i][h].x, s[i][h].y)); mx1 = fmaxf(mx1, fmaxf(s[i][h].z, s[i][h].w)); } }
            mark(22);
            for (int o = 1; o < 4; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
            if (j == 0) { red[warp * 16 + g] = mx0; red[warp * 16 + g + 8] = mx1; }
            wsync(); mx0 = mx1 = -1e30f; for (int e = 0; e < 16; ++e) { mx0 = fmaxf(mx0, red[e * 16 + g]); mx1 = fmaxf(mx1, red[e * 16 + g + 8]); }
            float t0 = 0, t1 = 0;
            for (int i = 0; i < 3; ++i) { const int e = warp + 16 * i; if (e >= KG) break; float4 r[2]; for (int h = 0; h < 2; ++h) { r[h] = make_float4(expf(s[i][h].x - mx0), expf(s[i][h].y - mx0), expf(s[i][h].z - mx1), expf(s[i][h].w - mx1)); t0 += r[h].x + r[h].y; t1 += r[h].z + r[h].w; } pf[e * 32 + lane] = make_uint4(half2(r[0].x, r[0].y), half2(r[0].z, r[0].w), half2(r[1].x, r[1].y), half2(r[1].z, r[1].w)); }
            for (int o = 1; o < 4; o <<= 1) { t0 += __shfl_xor_sync(0xffffffffu, t0, o); t1 += __shfl_xor_sync(0xffffffffu, t1, o); }
            if (j == 0) { red[256 + warp * 16 + g] = t0; red[256 + warp * 16 + g + 8] = t1; }
            wsync(); t0 = expf(L.sink[g] - mx0); t1 = expf(L.sink[g + 8] - mx1); for (int e = 0; e < 16; ++e) { t0 += red[256 + e * 16 + g]; t1 += red[256 + e * 16 + g + 8]; } t0 = 1.f / t0; t1 = 1.f / t1;
            // products: weights [16 heads][16 rows] by values [16 rows][8 dimensions]; the lane has dimension g of four groups of eight, rows 2 j, 2 j + 1, 2 j + 8, 2 j + 9.
            // nq warps share a unit of 32 dimensions, each with every nq-th group of rows
            const int un = 16 / nq, uu = q * un + warp / nq, qq = warp % nq; const uint32_t pick = g & 1 ? 0x7632u : 0x5410u; const size_t at = (size_t) uu * 64 + (g >> 1) * 16; float acc[4][4]; for (int e = 0; e < 4; ++e) for (int i = 0; i < 4; ++i) acc[e][i] = 0;
            for (int e0 = qq; e0 < KG; e0 += 3 * nq) { uint4 v[3][4]; for (int e = 0; e < 3; ++e) for (int k = 0; k < 4; ++k) { const int i = (e0 + nq * e) * 16 + 2 * j + (k & 1) + (k >> 1) * 8; v[e][k] = i < K.n ? ldg(key_row(L, K, w, i) + at) : make_uint4(0, 0, 0, 0); }
                for (int e = 0; e < 3; ++e) if (e0 + nq * e < KG) { const uint4 f = pf[(e0 + nq * e) * 32 + lane]; const Frag A{f.x, f.y, f.z, f.w}; const uint4* z = v[e];
                    mma(acc[0], A, __byte_perm(z[0].x, z[1].x, pick), __byte_perm(z[2].x, z[3].x, pick)); mma(acc[1], A, __byte_perm(z[0].y, z[1].y, pick), __byte_perm(z[2].y, z[3].y, pick));
                    mma(acc[2], A, __byte_perm(z[0].z, z[1].z, pick), __byte_perm(z[2].z, z[3].z, pick)); mma(acc[3], A, __byte_perm(z[0].w, z[1].w, pick), __byte_perm(z[2].w, z[3].w, pick)); } }
            for (int e = 0; e < 4; ++e) *reinterpret_cast<float4*>(part + ((size_t) warp * 32 + lane) * 16 + e * 4) = make_float4(acc[e][0], acc[e][1], acc[e][2], acc[e][3]);
            wsync();
            if (qq < 4) {   // a unit's first four warps, a group of eight dimensions each: the sums over its warps, scaled, rotated back, as units of the output projection's input
                float v[4] = {0, 0, 0, 0}; for (int e = 0; e < nq; ++e) { const float4 f = *reinterpret_cast<const float4*>(part + ((size_t) (warp - qq + e) * 32 + lane) * 16 + qq * 4); v[0] += f.x; v[1] += f.y; v[2] += f.z; v[3] += f.w; }
                v[0] *= t0; v[1] *= t0; v[2] *= t1; v[3] *= t1; const int d = uu * 32 + qq * 8 + 2 * j;
                if (d >= HDIM - RDIM) { const float* cs = a.rope[L.ratio ? 1 : 0][w][(d - (HDIM - RDIM)) >> 1]; for (int i = 0; i < 4; i += 2) { const float x0 = v[i] * cs[0] + v[i + 1] * cs[1]; v[i + 1] = v[i + 1] * cs[0] - v[i] * cs[1]; v[i] = x0; } }
                uint32_t* o = m.xo[par] + (size_t) (g * 16 + uu) * kUnitWords + w * 16 + j * 4 + qq; st1u(o, half2(v[0], v[1])); st1u(o + 128 * kUnitWords, half2(v[2], v[3]));
            }
        }
        wsync();
    }

    // ---- the output projection: rows of 4096 columns for my two groups of heads, then the full matrix' 2048 columns that are mine
    DEV void outa(int l) {
        const int par = par_of(l), h2 = nb / 2, gr = b < h2 ? 0 : 1, bb = gr ? b - h2 : b, n2 = gr ? nb - h2 : h2; const LayerT& L = a.L[l]; uint4 x[8]; for (int u = 0; u < 8; ++u) x[u] = unit(m.xo[par] + (size_t) gr * 128 * kUnitWords, warp * 8 + u, 0x3a0 + l);
        mark(6);
        const int r0 = gr * 64 + lo(64, bb, n2), r1 = gr * 64 + lo(64, bb + 1, n2), w = t >> 6, i = (t & 63) * 2; float *part = sh, *y = sh + 2048; rows<F8, 16, 8, 1, 8>(L.oa, L.oa_s, r0, r1, x, W, kFp8, part, y, 256);
        if (w < W && i < (r1 - r0) * 16) { const int c = r0 * 16 + i; st1u(m.z[par] + (size_t) (c >> 5) * kUnitWords + w * 16 + word_of(c & 31), half2(y[w * 256 + i], y[w * 256 + i + 1])); }
        wsync(); clear(m.z[par ^ 1], 64 * kUnitWords); clear(m.xo[par ^ 1], 2 * 128 * kUnitWords); for (int k = 0; k < wide(l); ++k) clear(m.sc[par ^ 1] + (size_t) k * kGroups * 128, kGroups * 128);
    }
    DEV void outb(int l) {
        const int par = par_of(l); const LayerT& L = a.L[l]; uint4 x[4]; for (int u = 0; u < 4; ++u) x[u] = unit(m.z[par], warp * 4 + u, 0x3b0 + l);
        mark(8);
        const int r0 = lo(D / 16, b, nb), r1 = lo(D / 16, b + 1, nb), w = t >> 6, i = (t & 63) * 4; float *part = sh, *y = sh + 6144; rows<F8, 16, 4, 3, 4>(L.ob, L.ob_s, r0, r1, x, W, kFp8, part, y, 256);
        if (w < W && i < (r1 - r0) * 16) { const int o = r0 * 16 + i; st4(m.toB[par][o / S] + (size_t) w * S + o % S, *reinterpret_cast<const float4*>(y + w * 256 + i)); }
    }

    // ---- merge2: residual streams between the sublayers, my slice of the experts' input
    DEV void merge2(int l) {
        const int it = b + warp * nb, par = par_of(l); if (it >= kUS * W) return;
        const int u = it % kUS, w = it / kUS, d = u * 32 + lane; const LayerT& L = a.L[l]; const size_t hs = (size_t) w * 4 * S + d; float h[4], pre[4];
        float* pb = m.boxB[par] + (size_t) w * S + d; const float y = wait_sum1(pb, (size_t) kW * S, 0x410 + l); for (int k = 0; k < NT; ++k) st1(pb + (size_t) k * kW * S, none());
        mix(m.cA[par] + w * 32, y, m.h + hs, h, pre, 0x400 + l); const float x = pre[0] * h[0] + pre[1] * h[1] + pre[2] * h[2] + pre[3] * h[3];
        uint32_t* const to[2] = {m.boxC[par] + (size_t) a.me * kUS * kUnitWords, m.ramC[par]}; put_unit(to, u, w, x * L.ffn_norm[d] * L.kf);      // (the other trunk cards take it from RAM like the helpers: small writes from card to card hold up the bus)
        const float s = wsum(x * x); if (lane == 0) st1(m.ramR[par] + (size_t) w * MR + R_SSX + u, s);     // the CPU adds these up itself: nothing waits for a sum over the slice
        for (int c = 0; c < 4; ++c) m.hm[hs + (size_t) c * S] = hk[c] = h[c]; xk = x;
    }
    DEV void routes(int l) {      // partial router sums for the CPU: this layer's and, on the same input, the next layer's as a guess
        const int par = par_of(l); const LayerT& L = a.L[l]; uint4 x[5]; for (int u = 0; u < 5; ++u) x[u] = unit(m.boxC[par], a.me * kUS + (warp & 7) * 5 + u, 0x420 + l);
        mark(11);
        const int n = L.rt + L.rn, r0 = lo(n, b, nb), r1 = lo(n, b + 1, nb), w = t >> 6, i = (t & 63) * 4; float *part = sh, *y = sh + 2048; rows<F16, 8, 5, 1, 5>(L.gate, nullptr, r0, r1, x, W, L.gate_f / L.kf, part, y, 256);
        if (w < W && i < (r1 - r0) * 16) { const int r = r0 * 16 + i; st4(m.ramR[par] + (size_t) w * MR + (r < L.rt * 16 ? r : R_NEXT + r - L.rt * 16), *reinterpret_cast<const float4*>(y + w * 256 + i)); }
        wsync(); clear(m.agg2[par ^ 1], kW * kUS * 32);
    }
    DEV void rms(int par, float* rs, uint32_t what) { if (t < W) rs[t] = rsqrtf(wait_sum1(m.boxT[par] + t * MT + T_SSX, (size_t) kW * MT, what) / D + 1e-20f); wsync(); }
    DEV void experts(int l) {
        const int par = par_of(l); const LayerT& L = a.L[l];
        const ExpertIO io{m.boxC[par], m.ar[par], m.ar[par ^ 1], m.as_[par], m.as_[par ^ 1], m.planv[par], a.plan + (size_t) l * kPlan, L.sgu, L.sgu_s, L.sd, L.sd_s, a.pool, a.ready, a.slot, a.tag + l, L.kf, a.ev ? a.ev + l * kEv + 8 : nullptr}; Experts<RT, FT> E(io, env, nb, W, pr, sh);
        E.relay(a.ramC[par], a.me, 0x468 + l);
        Ahead ah; if (l + 1 < a.l1 && !(a.dbg & 16u)) {      // what this block reads first in the next layer: its queries' rows, then the output projection's
            const LayerT& M = a.L[l + 1]; const int r0 = lo(HT * HDIM / 16, b, nb), r1 = lo(HT * HDIM / 16, b + 1, nb), h2 = nb / 2, gr = b < h2 ? 0 : 1, bb = gr ? b - h2 : b, n2 = gr ? nb - h2 : h2, o0 = gr * 64 + lo(64, bb, n2), o1 = gr * 64 + lo(64, bb + 1, n2);
            ah.p[0] = M.qb + (size_t) r0 * 40 * 512; ah.n[0] = (uint32_t) (r1 - r0) * 40 * 512; ah.p[1] = M.oa + (size_t) o0 * 128 * 512; ah.n[1] = (uint32_t) (o1 - o0) * 128 * 512; ah.p[2] = nullptr; ah.n[2] = 0; E.ah = &ah; }
        E.input(0x470 + l); mark(13); if (FT) E.shared_sums(); mark(14); E.plan(0x440 + l); mark(15); event(l, 9); if (FT) E.shared_acts(); E.gate(); mark(16); event(l, 10); clear(m.boxC[par ^ 1], kUD * kUnitWords); clear(m.boxT[par ^ 1], NT * kW * MT);
        E.down([&](int o, int w, float4 v) { st4(m.toD[par][o / S] + (size_t) w * S + o % S, v); }, 0x4a0 + l); E.clear(wide(l)); wsync(); mark(18);
    }

    // ---- logits of my quarter of the vocabulary
    DEV void head() {
        constexpr int V = VOCAB / NT, R = V / 16; float *rs = sh, *part = sh + kW, *y = part + 2048; const int hp = par_of(a.l1); relay_units(env, m.boxC[hp], a.ramC[hp], a.me, W, b, nb, 0x508); uint4 x[10]; for (int u = 0; u < 10; ++u) x[u] = unit(m.boxC[hp], warp * 10 + u, 0x510);
        rms(hp, rs, 0x500);
        for (int r = b; r < R; r += nb) { rows<F16, 16, 10, 1, 5>(a.head, nullptr, r, r + 1, x, W, a.head_f / a.kh, part, y, 256); const int w = (t >> 4) & 7, i = t & 15; if (t < 128 && w < W) st1(a.ramL + (size_t) w * VOCAB + a.me * V + r * 16 + i, y[w * 256 + i] * rs[w]); }
    }
    DEV void run() {
        leftovers(); if (a.nctx) context();
        for (int l = a.l0; l < a.l1; ++l) {
            mark(-1); if (a.L[l].eng >= 0) { engram_rows(l); mark(21); }
            if (l == a.l0 && a.ev && b == 0 && t == 0) set_clocks(a.ev, a.ping, a.tag);
            merge(l); wsync(); mark(0); event(l, 0); small(l); const bool now = a.L[l].src, idle = b >= blocks_of(W) * W; if (now) merge_sums(l, a.L[l].fn_a, m.agg1[par_of(l)]); mark(2); event(l, 1); query(l); if (choosing(l)) choose(l); mark(4); event(l, 2);
            if (!now && idle) merge_sums(l, a.L[l].fn_a, m.agg1[par_of(l)]); score(l); blend(l); if (!now && !idle) merge_sums(l, a.L[l].fn_a, m.agg1[par_of(l)]);      // (a source layer's compressor needs |x|^2 at once)
            wsync(); mark(23); event(l, 3); outa(l); mark(7); wsync(); event(l, 4); outb(l); mark(9); event(l, 5);
            wsync(); merge2(l); wsync(); mark(10); event(l, 6); routes(l); event(l, 7); empty_ram(l); merge_sums(l, a.L[l].fn_f, m.agg2[par_of(l)]); mark(12); wsync(); experts(l); event(l, 11);
        }
        if (a.want & 1u) { mark(-1); merge(a.l1); wsync(); mark(19); head(); mark(20); }
    }
};
__global__ void __launch_bounds__(kN, 1) trunk_kernel(const __grid_constant__ Window a) {
    extern __shared__ __align__(16) float sh[];        // [the layer's plan | the stages' scratch]
    if (blockIdx.x + 1 == gridDim.x) { Service x(a, sh); x.run(); return; }
    Trunk x(a, sh + kPlan * 4, reinterpret_cast<PlanRec*>(sh)); x.run();
}
void launch_trunk(const Window& a, int blocks, cudaStream_t st) {
    constexpr size_t words = Experts<RT, FT>::words(0) + kW; static_assert(words >= 40 * 128 + 1024 + 8192 && words >= 6144 + 2048 && words >= kW * QL + 128);
    constexpr size_t bytes = (kPlan * 4 + words) * 4; static bool set[NG] = {}; if (!set[a.me]) { CK(cudaFuncSetAttribute(trunk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes)); set[a.me] = true; }
    if (kUS * a.W > (blocks - 1) * 16 || Trunk::blocks_of(a.W) * a.W > blocks - 1) die("%d cores are too few for a window of %d", blocks, a.W);
    trunk_kernel<<<blocks, kN, bytes, st>>>(a); CK(cudaGetLastError());
}
}  // namespace octo
