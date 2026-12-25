// batch_t.cu - the prompt reader's kernels on a trunk card: what trunk.cu does for a window, a stage at a time for a chunk of the prompt.
#include "rows.cuh"
#include "sweep.cuh"
namespace octo {
#define ME const int t = threadIdx.x, lane = t & 31, warp = t >> 5, b = blockIdx.x; (void) t; (void) lane; (void) warp; (void) b
// a block's part: 256 outputs (sixteen tile rows, one a warp) for 64 tokens
template <Form F, int Out> __global__ void __launch_bounds__(kN, 1) product_kernel(const __grid_constant__ BProduct a) {
    extern __shared__ __align__(16) uint4 sx[]; ME; constexpr int SU = F == W16 ? 2 : 4; const int gb = (a.n + 63) / 64, r0 = b / gb * 16, g0 = b % gb * 8, r = r0 + warp, G = (a.n + 7) / 8, g = lane >> 2, j = lane & 3; const bool on = r < a.R;
    const uint4* x = reinterpret_cast<const uint4*>(a.x + (a.split ? r0 / a.split * a.part : 0)); const uint8_t* const c[1] = {a.A + (size_t) r * a.U * (F == W16 ? 1024 : 512)}; const uint8_t* const z[1] = {a.Z + (size_t) (r >> 1) * a.U};
    float acc[1][8][4]; for (auto& y : acc[0]) for (float& v : y) v = 0;
    sweep<F, 1, 8, SU>(c, z, on ? 1 : 0, [&](int u, int q) { return g0 + q < G ? x[((size_t) (g0 + q) * a.U + u) * 32 + lane] : make_uint4(0, 0, 0, 0); }, a.U, sx, acc, 0);
    if (!on) return;
    for (int q = 0; q < 8; ++q) for (int e = 0; e < 4; ++e) {
        const int tok = (g0 + q) * 8 + 2 * j + (e & 1), row = r * 16 + (e >> 1) * 8 + g; const float v = acc[0][q][e] * a.f;
        if (Out == kToSums) { if (tok < a.n) a.y[(size_t) tok * a.ys + row] = v; continue; }
        float v1 = __shfl_xor_sync(0xffffffffu, v, 4), v0 = v; if (tok >= a.n || (g & 1)) continue;      // (the partner has the next row of the same token)
        if (Out == kToQueries) {
            const int hd = row / HDIM, d = row & (HDIM - 1); if (d >= HDIM - RDIM) { const float* cs = a.rope + (size_t) tok * RDIM + (d - (HDIM - RDIM)); const float p = v0 * cs[0] - v1 * cs[1]; v1 = v0 * cs[1] + v1 * cs[0]; v0 = p; }
            a.o[(((size_t) tok * 32 + (d >> 4)) * 32 + (hd & 7) * 4 + ((d >> 1) & 3)) * 4 + ((d >> 3) & 1) * 2 + (hd >> 3)] = half2(v0, v1);
        } else a.o[((size_t) (tok >> 3) * (a.R / 2) + (row >> 5)) * kUnitWords + (tok & 7) * 16 + word_of(row & 31)] = half2(v0, v1);
    }
}
void b_product(const BProduct& a, int fmt, Out out, cudaStream_t st) {
    const int blocks = (a.R + 15) / 16 * ((a.n + 63) / 64); constexpr int by8 = sweep_words(4) * 16, by16 = sweep_words(2) * 16;
    if (fmt == 16) product_kernel<W16, kToSums><<<blocks, kN, by16, st>>>(a); else if (out == kToSums) product_kernel<W8, kToSums><<<blocks, kN, by8, st>>>(a); else if (out == kToQueries) product_kernel<W8, kToQueries><<<blocks, kN, by8, st>>>(a); else product_kernel<W8, kToUnits><<<blocks, kN, by8, st>>>(a);
    CK(cudaGetLastError());
}

// eight values of a warp's 32, by place, as a token's unit
DEV void put_unit(uint32_t* to, float v) { const int lane = threadIdx.x & 31, j = lane & 3; v = fminf(fmaxf(v, -65504.f), 65504.f); const uint32_t h = half2(v, __shfl_xor_sync(0xffffffffu, v, 1)); uint4 q;
    q.x = __shfl_sync(0xffffffffu, h, 2 * j); q.y = __shfl_sync(0xffffffffu, h, 2 * j + 8); q.z = __shfl_sync(0xffffffffu, h, 2 * j + 16); q.w = __shfl_sync(0xffffffffu, h, 2 * j + 24); if (lane < 4) *reinterpret_cast<uint4*>(to + lane * 4) = q; }
// a block has 32 dimensions of up to 256 tokens
__global__ void __launch_bounds__(kN, 1) merge_kernel(const __grid_constant__ BMerge a) {
    ME; __shared__ float F[4 * NMIX][32]; const int u = b % kUS, d = u * 32 + lane, w = a.what;
    if (w & BMerge::kOut) for (int i = t; i < 4 * NMIX * 32; i += kN) F[i >> 5][i & 31] = a.fn[(size_t) (i >> 5) * S + u * 32 + (i & 31)];
    wsync();
    for (int tok = b / kUS * 256 + warp; tok < min(a.n, b / kUS * 256 + 256); tok += 16) {
        float* hp = a.h + (size_t) tok * 4 * S + d; float h[4], cf[24]; for (int k = 0; k < 24; k += 4) { const float4 q = *reinterpret_cast<const float4*>(a.cf + (size_t) tok * 24 + k); cf[k] = q.x; cf[k + 1] = q.y; cf[k + 2] = q.z; cf[k + 3] = q.w; }
        if (w & BMerge::kEmbed) { const float e = bf16_lo(a.emb[(size_t) tok * S + d]); for (float& v : h) v = e; } else for (int c = 0; c < 4; ++c) h[c] = hp[(size_t) c * S];
        if (w & BMerge::kUpdate) {
            float y = a.own[(size_t) tok * D + d]; for (int p = 0; p < a.parts; ++p) y += packed_at(a.part[p], a.n, kUS, tok, u, lane);
            float o[4]; for (int c = 0; c < 4; ++c) o[c] = h[c]; for (int k = 0; k < 4; ++k) { float q = cf[4 + k] * y; for (int i = 0; i < 4; ++i) q = fmaf(cf[8 + 4 * i + k], o[i], q); h[k] = q; }
        }
        if (w & BMerge::kGateIn) {
            for (int c = 0; c < 4; ++c) { const float key = a.key[(size_t) tok * D + c * S + d], g0 = wsum(h[c] * (a.egw[(size_t) c * S + d] * key)), g1 = wsum(h[c] * h[c]), g2 = wsum(key * key); if (lane < 3) atomicAdd(a.gate_sums + (size_t) tok * kGateSums + lane * 4 + c, lane == 0 ? g0 : lane == 1 ? g1 : g2); }
        }
        if (w & BMerge::kGate) {
            const float val = a.val[(size_t) tok * S + d]; for (int c = 0; c < 4; ++c) { float s[3]; for (int k = 0; k < 3; ++k) { const size_t i = (size_t) tok * kGateSums + k * 4 + c; s[k] = (a.gate[0][i] + a.gate[1][i]) + (a.gate[2][i] + a.gate[3][i]); }
                const float x = s[0] * rsqrtf(s[1] / D + 1e-20f) * rsqrtf(s[2] / D + 1e-20f) * 0.013975424859373685f; h[c] += sigm(copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x)) * val; }      // 5120^-0.5
        }
        if (w & (BMerge::kEmbed | BMerge::kUpdate | BMerge::kGate)) for (int c = 0; c < 4; ++c) hp[(size_t) c * S] = h[c];
        if (w & BMerge::kTap && tok >= a.tap0) a.tap[(size_t) (tok - a.tap0) * S + d] = 0.25f * (h[0] + h[1] + h[2] + h[3]);
        if (w & BMerge::kOut) {
            const float x = w & BMerge::kEmbed ? h[0] : cf[0] * h[0] + cf[1] * h[1] + cf[2] * h[2] + cf[3] * h[3]; put_unit(a.x + ((size_t) (tok >> 3) * kUS + u) * kUnitWords + (tok & 7) * 16, x * a.norm[d] * a.k);
            float* o = a.sums + (size_t) tok * kSums;
            for (int q0 = 0; q0 < NMIX; q0 += 8) { float v[8]; for (int q = 0; q < 8; ++q) v[q] = F[(q0 + q) * 4][lane] * h[0] + F[(q0 + q) * 4 + 1][lane] * h[1] + F[(q0 + q) * 4 + 2][lane] * h[2] + F[(q0 + q) * 4 + 3][lane] * h[3]; const float s = wsum8(v, lane); if ((lane & 3) == 0) atomicAdd(o + q0 + (lane >> 4) * 4 + (lane >> 3 & 1) * 2 + (lane >> 2 & 1), s); }
            const float s = wsum(h[0] * h[0] + h[1] * h[1] + h[2] * h[2] + h[3] * h[3]), z = wsum(x * x); if (lane == 0) { atomicAdd(o + NMIX, s); atomicAdd(o + NMIX + 1, z); }
        }
    }
}
void b_merge(const BMerge& a, cudaStream_t st) { merge_kernel<<<kUS * ((a.n + 255) / 256), kN, 0, st>>>(a); CK(cudaGetLastError()); }
__global__ void coef_kernel(const __grid_constant__ BCoef a) {      // a token a thread
    const int tok = blockIdx.x * blockDim.x + threadIdx.x; if (tok >= a.n) return; float s[NMIX + 1], cf[NMIX]; for (int k = 0; k <= NMIX; ++k) { const size_t i = (size_t) tok * kSums + k; s[k] = (a.sums[0][i] + a.sums[1][i]) + (a.sums[2][i] + a.sums[3][i]); }
    const float r = rsqrtf(s[NMIX] / (4 * D) + 1e-20f); for (int k = 0; k < NMIX; ++k) s[k] *= r; hc_coef(s, a.sc, a.base, cf); for (int k = 0; k < NMIX; ++k) a.cf[(size_t) tok * NMIX + k] = cf[k];
}
void b_coef(const BCoef& a, cudaStream_t st) { coef_kernel<<<(a.n + 255) / 256, 256, 0, st>>>(a); CK(cudaGetLastError()); }
void b_pack(const BPack& a, bool, cudaStream_t st) { pack_kernel<0><<<std::min(144, (a.parts * a.n * a.units + 15) / 16), kN, 0, st>>>(a); CK(cudaGetLastError()); }

// a token's sums of sixteen values a lane, from the four cards' packed parts
DEV void take16(const uint8_t* const (&part)[NT], int n, int units, int tok, int u0, float (&v)[16]) {
    const int lane = threadIdx.x & 31, u = u0 + (lane >> 1), i0 = (lane & 1) * 16; const size_t k = (size_t) tok * units + u; float q[NT][16];
    for (int p = 0; p < NT; ++p) { const float sc = reinterpret_cast<const float*>(part[p] + (size_t) n * units * 64)[k]; for (int i = 0; i < 16; ++i) q[p][i] = half_at(part[p], k * 32 + i0 + i) * sc; }
    for (int i = 0; i < 16; ++i) v[i] = (q[0][i] + q[1][i]) + (q[2][i] + q[3][i]);
}
constexpr int kKv = 40, kRaw = 56;      // the packed parts' units: 40 of the query projection, 16 of the key rows, then a source layer's raw rows and gates, last the index weights
__global__ void __launch_bounds__(kN, 1) rows_kernel(const __grid_constant__ BRows a) {      // a token a warp
    ME; const int w = b * 16 + warp; if (w >= a.n) return; const LayerT& L = *a.L; const float(*r0)[2] = reinterpret_cast<const float(*)[2]>(a.rope0), (*r1)[2] = reinterpret_cast<const float(*)[2]>(a.rope1); constexpr int R = RDIM / 2;
    { float v[16]; take16(a.part, a.n, a.units, w, kKv, v); window_row_of(v, L.kv_norm, L.ratio ? r1 + (size_t) (w + 1) * R : r0 + (size_t) w * R, a.wr + (size_t) w * kRow, lane); }
    if (!L.src) return;
    auto scale = [&](int tok) { const size_t i = (size_t) tok * kSums + NMIX + 1; return rsqrtf(((a.sums[0][i] + a.sums[1][i]) + (a.sums[2][i] + a.sums[3][i])) / D + 1e-20f); };
    const int64_t p = a.pos + w; float k1[16], g1[16]; const float s1 = scale(w); take16(a.part, a.n, a.units, w, kRaw, k1); for (float& v : k1) v *= s1;
    if (L.ratio == 1) { compressed_row_of(k1, L, r1 + (size_t) (w + 1) * R, p, lane); return; }
    take16(a.part, a.n, a.units, w, kRaw + 16, g1); for (float& v : g1) v *= s1;
    if (w >= a.n - 16) { float* o = a.cst_new + (size_t) (p & 15) * 2 * HDIM + lane * 16; for (int i = 0; i < 16; ++i) { o[i] = k1[i]; o[HDIM + i] = g1[i]; } }
    if ((p & 1) == 0) return;
    float k0[16], g0[16]; if (w > 0) { const float s0 = scale(w - 1); take16(a.part, a.n, a.units, w - 1, kRaw, k0); take16(a.part, a.n, a.units, w - 1, kRaw + 16, g0); for (int i = 0; i < 16; ++i) { k0[i] *= s0; g0[i] *= s0; } }
    else { const float* q = a.cst + (size_t) ((p - 1) & 15) * 2 * HDIM + lane * 16; for (int i = 0; i < 16; ++i) { k0[i] = q[i]; g0[i] = q[HDIM + i]; } }
    pool_rows(k0, g0, k1, g1); compressed_row_of(k1, L, r1 + (size_t) w * R, p >> 1, lane);
}
void b_rows(const BRows& a, cudaStream_t st) { rows_kernel<<<(a.n + 15) / 16, kN, 0, st>>>(a); CK(cudaGetLastError()); }
__global__ void __launch_bounds__(kN, 1) norm_kernel(const __grid_constant__ BNorm a) {      // the query projection's sums, normalized, as units
    ME; const int w = b * 16 + warp; if (w >= a.n) return; float v[QL / 32], s = 0;
    for (int u = 0; u < QL / 32; ++u) { float q[NT]; for (int p = 0; p < NT; ++p) q[p] = packed_at(a.part[p], a.n, a.units, w, u, lane); v[u] = (q[0] + q[1]) + (q[2] + q[3]); s += v[u] * v[u]; }
    s = rsqrtf(wsum(s) / QL + 1e-20f); for (int u = 0; u < QL / 32; ++u) put_unit(a.x + ((size_t) (w >> 3) * (QL / 32) + u) * kUnitWords + (w & 7) * 16, v[u] * s * a.norm[u * 32 + lane]);
}
void b_norm(const BNorm& a, cudaStream_t st) { norm_kernel<<<(a.n + 15) / 16, kN, 0, st>>>(a); CK(cudaGetLastError()); }

// a token's attention, one block: scores of its rows - the window's, then the compressed ones chosen for it - against all sixteen heads, and their weighted sums
__global__ void __launch_bounds__(kN, 1) attention_kernel(const __grid_constant__ BAttention a) {
    ME; extern __shared__ __align__(16) uint4 sh[]; const LayerT& L = *a.L; const int w = a.n0 + b, g = lane >> 2, j = lane & 3; const int64_t p = a.pos + w, seen = L.ratio ? (p + 1) / L.ratio : 0; const int nw = (int) min(p + 1, (int64_t) WIN), n = nw + (int) min(seen, (int64_t) TOPK), G = (n + 7) / 8, KG = (G + 1) / 2; const int64_t first = p - nw + 1; const uint32_t* sel = seen > TOPK ? a.sel + (size_t) w * TOPK : nullptr;
    auto row = [&](int i) { if (i < nw) { const int64_t q = first + i; return q < a.pos ? (const uint8_t*) L.ring + (size_t) (q & (kRing - 1)) * kRow : a.wr + (size_t) (q - a.pos) * kRow; } i -= nw; return (const uint8_t*) L.ck + (size_t) (sel ? sel[i] : (uint32_t) i) * kRow; };
    uint4 *qf = sh, *pf = sh + 1024; float* red = reinterpret_cast<float*>(pf + 40 * 32); const uint4* Q = reinterpret_cast<const uint4*>(a.q) + (size_t) b * 1024; for (int i = t; i < 1024; i += kN) qf[i] = Q[i];
    wsync();
    float s[5][4], mx0 = -1e30f, mx1 = -1e30f;
    for (int k = 0; k < 5; ++k) {
        const int e = warp + 16 * k; for (float& v : s[k]) v = 0; if (e >= G) { for (float& v : s[k]) v = -1e30f; continue; }
        const int i = e * 8 + g; const uint8_t* r = i < n ? row(i) + j * 16 : nullptr;
        for (int u0 = 0; u0 < 16; u0 += 8) { uint4 v[8]; for (int u = 0; u < 8; ++u) v[u] = r ? *reinterpret_cast<const uint4*>(r + (u0 + u) * 64) : make_uint4(0, 0, 0, 0);
            for (int u = 0; u < 8; ++u) { const uint4 f = qf[(u0 + u) * 64 + lane], h = qf[(u0 + u) * 64 + 32 + lane]; mma(s[k], {f.x, f.y, f.z, f.w}, v[u].x, v[u].y); mma(s[k], {h.x, h.y, h.z, h.w}, v[u].z, v[u].w); } }
        for (int c = 0; c < 4; ++c) s[k][c] = e * 8 + 2 * j + (c & 1) < n ? s[k][c] * 0.04419417382415922f : -1e30f;      // 512^-0.5
        mx0 = fmaxf(mx0, fmaxf(s[k][0], s[k][1])); mx1 = fmaxf(mx1, fmaxf(s[k][2], s[k][3]));
    }
    for (int o = 1; o < 4; o <<= 1) { mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o)); }
    if (j == 0) { red[warp * 16 + g] = mx0; red[warp * 16 + g + 8] = mx1; }
    wsync(); mx0 = mx1 = -1e30f; for (int e = 0; e < 16; ++e) { mx0 = fmaxf(mx0, red[e * 16 + g]); mx1 = fmaxf(mx1, red[e * 16 + g + 8]); }
    float t0 = 0, t1 = 0;
    for (int k = 0; k < 5; ++k) { const int e = warp + 16 * k; if (e >= 80) break; float q[4]; for (int c = 0; c < 4; ++c) q[c] = expf(s[k][c] - (c < 2 ? mx0 : mx1)); t0 += q[0] + q[1]; t1 += q[2] + q[3]; reinterpret_cast<uint2*>(pf + (e >> 1) * 32 + lane)[e & 1] = make_uint2(half2(q[0], q[1]), half2(q[2], q[3])); }
    for (int o = 1; o < 4; o <<= 1) { t0 += __shfl_xor_sync(0xffffffffu, t0, o); t1 += __shfl_xor_sync(0xffffffffu, t1, o); }
    if (j == 0) { red[256 + warp * 16 + g] = t0; red[256 + warp * 16 + g + 8] = t1; }
    wsync(); t0 = expf(L.sink[g] - mx0); t1 = expf(L.sink[g + 8] - mx1); for (int e = 0; e < 16; ++e) { t0 += red[256 + e * 16 + g]; t1 += red[256 + e * 16 + g + 8]; } t0 = 1.f / t0; t1 = 1.f / t1;
    // products: weights [16 heads][16 rows] by values [16 rows][8 dimensions]; a warp has a unit of 32 dimensions, a lane dimension g of its four groups of eight, rows 2 j, 2 j + 1, 2 j + 8, 2 j + 9
    const uint32_t pick = g & 1 ? 0x7632u : 0x5410u; const size_t at = (size_t) warp * 64 + (g >> 1) * 16; float acc[4][4]; for (auto& x : acc) for (float& v : x) v = 0;
    for (int e0 = 0; e0 < KG; e0 += 4) { uint4 v[4][4]; for (int e = 0; e < 4; ++e) for (int k = 0; k < 4; ++k) { const int i = (e0 + e) * 16 + 2 * j + (k & 1) + (k >> 1) * 8; v[e][k] = i < n ? *reinterpret_cast<const uint4*>(row(i) + at) : make_uint4(0, 0, 0, 0); }
        for (int e = 0; e < 4 && e0 + e < KG; ++e) { const uint4 f = pf[(e0 + e) * 32 + lane]; const Frag A{f.x, f.y, f.z, f.w}; const uint4* z = v[e];
            mma(acc[0], A, __byte_perm(z[0].x, z[1].x, pick), __byte_perm(z[2].x, z[3].x, pick)); mma(acc[1], A, __byte_perm(z[0].y, z[1].y, pick), __byte_perm(z[2].y, z[3].y, pick));
            mma(acc[2], A, __byte_perm(z[0].z, z[1].z, pick), __byte_perm(z[2].z, z[3].z, pick)); mma(acc[3], A, __byte_perm(z[0].w, z[1].w, pick), __byte_perm(z[2].w, z[3].w, pick)); } }
    const float* rp = (L.ratio ? a.rope1 + (size_t) (w + 1) * RDIM : a.rope0 + (size_t) w * RDIM);
    for (int e = 0; e < 4; ++e) {
        float v[4] = {acc[e][0] * t0, acc[e][1] * t0, acc[e][2] * t1, acc[e][3] * t1}; const int d = warp * 32 + e * 8 + 2 * j;
        if (d >= HDIM - RDIM) { const float* cs = rp + (d - (HDIM - RDIM)); for (int i = 0; i < 4; i += 2) { const float x0 = v[i] * cs[0] + v[i + 1] * cs[1]; v[i + 1] = v[i + 1] * cs[0] - v[i] * cs[1]; v[i] = x0; } }
        uint32_t* o = a.o + ((size_t) (b >> 3) * 128 + g * 16 + warp) * kUnitWords + (b & 7) * 16 + j * 4 + e; o[0] = half2(v[0], v[1]); o[(size_t) ((a.n + 7) / 8) * 128 * kUnitWords] = half2(v[2], v[3]);
    }
}
void b_attention(const BAttention& a, cudaStream_t st) {
    constexpr size_t bytes = (1024 + 40 * 32) * 16 + 512 * 4; attention_kernel<<<a.n, kN, bytes, st>>>(a); CK(cudaGetLastError());
}

// ---- choosing compressed rows.  All cards hold all index keys, so each takes a quarter of the tokens and scores every position for them
__global__ void index_kernel(const __grid_constant__ BIndex a) {      // a warp has 32 dimensions of one of my eight heads: rotated, rounded to FP4 with a power of two
    const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, tok = i / 32; if (tok >= a.n) return; const int hd = i >> 2 & 7, d = (i & 3) * 32 + lane; float v = a.y[(size_t) tok * (IXH / NT) * IXD + hd * IXD + d];
    if (d >= IXD - RDIM) { const float* cs = a.rope1 + (size_t) (tok + 1) * RDIM + ((d - (IXD - RDIM)) & ~1); const float u = __shfl_xor_sync(0xffffffffu, v, 1); v = lane & 1 ? u * cs[1] + v * cs[0] : v * cs[0] - u * cs[1]; }
    v = to_bf16(v); const float sc = pow2_ceil(fmaxf(wmax(fabsf(v)), 7.0523e-38f) * (1.f / 6.f)); v = e2m1_val(e2m1_code(fminf(fmaxf(v / sc, -6.f), 6.f))) * sc; a.o[((size_t) tok * (IXH / NT) + hd) * IXD + d] = (uint16_t) half2(v, 0.f);
}
void b_index(const BIndex& a, cudaStream_t st) { index_kernel<<<(a.n * 32 + 7) / 8, 256, 0, st>>>(a); CK(cudaGetLastError()); }
constexpr int kPick = 2048, kPickLayer = 20;      // the reference narrows long texts to the best 2048 groups of eight at layer 20
// the need-th largest of keys [e0, e1): how many are above it goes to `more`.  Three rounds over ten, ten and twelve bits, counts in shared memory
DEV uint32_t kth_of(const uint32_t* keys, int n, uint32_t need, uint32_t* cnt, uint32_t* out) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5; uint32_t pre = 0, above = 0;
    for (int lv = 0; lv < 3; ++lv) {
        const int sh = lv == 0 ? 22 : lv == 1 ? 12 : 0, bins = lv == 2 ? 4096 : 1024; for (int i = t; i < bins; i += kN) cnt[i] = 0; wsync();
        for (int i = t; i < n; i += kN) { const uint32_t k = keys[i]; if (k && (lv == 0 || k >> (sh + (lv == 2 ? 12 : 10)) == pre)) atomicAdd(cnt + (k >> sh & (uint32_t) (bins - 1)), 1u); } wsync();
        if (warp == 0) { uint32_t cum = above, c = 0; int base = bins - 32; for (; base >= 0; base -= 32) { c = cnt[base + lane]; const uint32_t s = wsum(c); if (cum + s >= need) break; cum += s; }
            uint32_t r = c; for (int k = 1; k < 32; k <<= 1) { const uint32_t v = __shfl_down_sync(0xffffffffu, r, k); if (lane + k < 32) r += v; } const uint32_t m = __ballot_sync(0xffffffffu, cum + r >= need), f = m ? 31 - __clz(m) : 0; cum += __shfl_sync(0xffffffffu, r - c, f); if (lane == 0) { out[0] = base < 0 ? 0u : (uint32_t) base + f; out[1] = cum; } }
        wsync(); pre = pre << (lv == 2 ? 12 : 10) | out[0]; above = out[1]; wsync();
    }
    return pre;
}
__global__ void __launch_bounds__(kN, 1) choose_kernel(const __grid_constant__ BChoose a) {      // a core takes token after token
    ME; extern __shared__ __align__(16) uint4 sh[]; const LayerT& L = *a.L; const int g = lane >> 2, j = lane & 3; uint4* qf = sh; float* wt = reinterpret_cast<float*>(sh + 512); uint32_t *cnt = reinterpret_cast<uint32_t*>(wt + IXH), *out = cnt + 4096, *run = out + 4; uint32_t* keys = a.keys + (size_t) b * (a.cap + a.cap / 8);
    for (int w = b; w < a.n; w += gridDim.x) {
        const int tok = a.n0 + w, N = (int) ((a.pos + tok + 1) / L.ratio); if (N <= TOPK) continue;
        // the queries as fragments [2 x 16 heads][8 x 16 dimensions][lane]; the heads' weights (their scale is the token's, which no order depends on)
        for (int i = t; i < 512; i += kN) { const int hd = (i >> 8 & 1) * 16 + (i >> 2 & 7), k = (i >> 5 & 7) * 16 + (i & 3) * 2; auto q = [&](int h, int d) { return *reinterpret_cast<const uint32_t*>(a.q[h >> 3] + ((size_t) w * (IXH / NT) + (h & 7)) * IXD + d); }; qf[i] = make_uint4(q(hd, k), q(hd + 8, k), q(hd, k + 8), q(hd + 8, k + 8)); }
        if (t < IXH) { float q[NT]; for (int p = 0; p < NT; ++p) q[p] = packed_at(a.part[p], a.chunk, a.units, tok, a.units - 1, t); wt[t] = (q[0] + q[1]) + (q[2] + q[3]); }
        wsync();
        const int G = (N + 7) / 8; const uint8_t* mask = a.mask + (size_t) w * (a.cap / 8); const bool narrow = a.l > kPickLayer && G > kPick;
        for (int e = warp; e < G; e += 16) {
            if (narrow && !mask[e]) { if (lane < 8) keys[e * 8 + lane] = 0; continue; }
            const uint4 c = *reinterpret_cast<const uint4*>(L.ik + ((size_t) e * 8 + g) * 64 + j * 16); const uint32_t z0 = L.iks[(size_t) e * 8 + 2 * j], z1 = L.iks[(size_t) e * 8 + 2 * j + 1]; const Frag f[4] = {fp4_frag(c.x), fp4_frag(c.y), fp4_frag(c.z), fp4_frag(c.w)}; float v0 = 0, v1 = 0;
            for (int hg = 0; hg < 2; ++hg) {
                float s[4] = {0, 0, 0, 0}; const uint4* q = qf + hg * 256 + lane;
                for (int u = 0; u < 4; ++u) { float r[4] = {0, 0, 0, 0}; const uint4 A = q[u * 64], C = q[u * 64 + 32]; mma(r, {A.x, A.y, A.z, A.w}, f[u].a0, f[u].a1); mma(r, {C.x, C.y, C.z, C.w}, f[u].a2, f[u].a3); const float y0 = ue8m0_at(z0, u), y1 = ue8m0_at(z1, u); s[0] = fmaf(r[0], y0, s[0]); s[1] = fmaf(r[1], y1, s[1]); s[2] = fmaf(r[2], y0, s[2]); s[3] = fmaf(r[3], y1, s[3]); }
                const float a0 = wt[hg * 16 + g], a1 = wt[hg * 16 + g + 8]; v0 += fmaxf(s[0], 0.f) * a0 + fmaxf(s[2], 0.f) * a1; v1 += fmaxf(s[1], 0.f) * a0 + fmaxf(s[3], 0.f) * a1;
            }
            for (int k = 4; k < 32; k <<= 1) { v0 += __shfl_xor_sync(0xffffffffu, v0, k); v1 += __shfl_xor_sync(0xffffffffu, v1, k); }
            auto key = [&](float v, int p) { const uint32_t u = __float_as_uint(v); return p < N ? max(u >> 31 ? ~u : u | 0x80000000u, 1u) : 0u; }; if (lane < 4) { keys[e * 8 + 2 * j] = key(v0, e * 8 + 2 * j); keys[e * 8 + 2 * j + 1] = key(v1, e * 8 + 2 * j + 1); }      // sortable, 0: not to be had
        }
        wsync(); const uint32_t thr = kth_of(keys, G * 8, TOPK, cnt, out); uint32_t* sel = a.sel + (size_t) tok * TOPK;
        // the chosen ones in the order of their positions: 512 positions a step, a warp's count to those after it
        uint32_t at = 0; for (int i0 = 0; i0 < G * 8; i0 += kN) { const int i = i0 + t; const uint32_t k = i < G * 8 ? keys[i] : 0u, m = __ballot_sync(0xffffffffu, k && k >= thr); if (lane == 0) run[warp] = __popc(m); wsync(); uint32_t o = at, all = 0; for (int q = 0; q < 16; ++q) { if (q < warp) o += run[q]; all += run[q]; } o += __popc(m & ((1u << lane) - 1u)); if (m >> lane & 1u && o < TOPK) sel[o] = (uint32_t) i; at += all; wsync(); }
        if (a.l == kPickLayer && G > kPick) {      // groups of eight by their best position; the newest always counts
            uint32_t* gk = keys + a.cap; for (int e = t; e < G; e += kN) { uint32_t k = 0; for (int i = 0; i < 8; ++i) k = max(k, keys[e * 8 + i]); gk[e] = e == (N - 1) / 8 ? 0xffffffffu : k; }
            wsync(); const uint32_t th = kth_of(gk, G, kPick, cnt, out); for (int e = t; e < G; e += kN) a.mask[(size_t) w * (a.cap / 8) + e] = gk[e] >= th; wsync();
        }
    }
}
void b_choose(const BChoose& a, int cores, cudaStream_t st) { constexpr size_t bytes = 512 * 16 + (IXH + 4096 + 4 + 16) * 4; choose_kernel<<<std::min(cores, a.n), kN, bytes, st>>>(a); CK(cudaGetLastError()); }
void b_experts(const BExperts& a, int jobs, bool, cudaStream_t st) {
    if (!jobs) return; constexpr size_t bytes = experts_bytes<RT, 0, FT>(); static bool set[64] = {}; int dev; CK(cudaGetDevice(&dev)); if (!set[dev]) { CK(cudaFuncSetAttribute(experts_kernel<RT, 0, FT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes)); set[dev] = true; }
    experts_kernel<RT, 0, FT><<<jobs, kN, bytes, st>>>(a); CK(cudaGetLastError());
}
}  // namespace octo
