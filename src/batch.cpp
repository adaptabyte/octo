// batch.cpp - see reader.hpp.
#include "reader.hpp"
#include "cache.hpp"
#include "engram.hpp"
#include "route.hpp"
#include "scales.hpp"
#include <algorithm>
#include <cmath>
namespace octo {
constexpr float kFp8Of = 256.f;      // what an FP8 tile's products lack (tc.cuh)
void* Reader::ram(size_t bytes) { void* p; CK(cudaHostAlloc(&p, (bytes + 4095) & ~(size_t) 4095, cudaHostAllocPortable | cudaHostAllocMapped)); return p; }
Reader::Reader(Engine& e, int tokens, int places) : e_(e), C_((tokens + 63) & ~63), places_(places / kGroup * kGroup), cap_((e.o_.ctx + 16 + 63) & ~(int64_t) 63) {
    const size_t C = (size_t) C_; xpart_ = C / 8 * kUS * kUnitWords; use(0);
    for (int t = 0; t < NT; ++t) { emb_[t] = (uint16_t*) ram(C * S * 2); ramA_[t] = (uint8_t*) ram(packed((int64_t) C, 89)); ramX_[t] = (uint32_t*) ram(C / 8 * kUS * kUnitWords * 4); for (int h = 0; h < 2; ++h) ramS_[h][t] = (float*) ram(C * kSums * 4); ramG_[t] = (float*) ram(C * kGateSums * 4); ramR_[t] = (float*) ram(C * NE * 4); ramQ_[t] = (uint16_t*) ram(C * (IXH / NT) * IXD * 2); }
    for (int r = 0; r < NG; ++r) { ramD_[r] = (uint8_t*) ram(NT * packed((int64_t) C, kUS)); jobs_[r] = (Job*) ram(sizeof(Job) * (3 * NE + 8 * C / 64 + 6 * C / 64 * 2 + 64)); }
    for (int k = 0; k < 2; ++k) { rope_[k] = (float*) ram((C + 1) * RDIM * 4); ramN_[k] = (uint32_t*) ram(C / 8 * 192 * kUnitWords * 4); } ramSel_ = (uint32_t*) ram(C * TOPK * 4); pairs_ = (Pair*) ram(sizeof(Pair) * (NP + 1) * C);
    for (int r = 0; r < NG; ++r) {
        Card& c = c_[r]; use(r); for (cudaStream_t* s : {&c.run, &c.in, &c.out, &c.up}) CK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking)); c.ev.resize(kEvents); for (auto& x : c.ev) CK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
        auto get = [&](size_t bytes) { return e_.vram(r, bytes); };
        c.x = (uint32_t*) get(NT * xpart_ * 4); c.y = (float*) get(C * D * 4); c.po = (uint8_t*) get(NT * packed((int64_t) C, kUS));
        if (r < NT) {
            c.h = (float*) get(C * 4 * S * 4); c.pi = (uint8_t*) get(std::max((NG - 1) * packed((int64_t) C, kUS), (NT - 1) * packed((int64_t) C, 89))); c.sums = (float*) get(C * kSums * 4); c.sums4 = (float*) get((NT - 1) * C * kSums * 4); c.gsum = (float*) get(NT * C * kGateSums * 4); c.cfA = (float*) get(C * NMIX * 4); c.cfF = (float*) get(C * NMIX * 4);
            c.rope0 = (float*) get(C * RDIM * 4); c.rope1 = (float*) get((C + 1) * RDIM * 4); c.tap = (float*) get((size_t) 3 * WIN * S * 4); c.wr = (uint8_t*) get(C * kRow); c.x1 = (uint32_t*) get(C / 8 * kUS * kUnitWords * 4); c.qx = (uint32_t*) get(C / 8 * kUS * kUnitWords * 4); c.sel = (uint32_t*) get(C * TOPK * 4); c.cst_new = (float*) get((size_t) 16 * 2 * HDIM * 4);
            c.mask = (uint8_t*) get((C / NT + 1) * (size_t) (cap_ / 8)); c.keys = (uint32_t*) get((size_t) e_.card_[r].blocks * (size_t) (cap_ + cap_ / 8) * 4); constexpr size_t B = kPart; c.q = (uint32_t*) get(B * 4096 * 4); c.xo = (uint32_t*) get(2 * B / 8 * 128 * kUnitWords * 4); c.z = (uint32_t*) get(B / 8 * 64 * kUnitWords * 4);
        } else { c.stage = (uint8_t*) get((size_t) places_ * (slice_bytes(RX) + slice_bytes(RT))); c.loaded.resize((size_t) (places_ / kGroup)); c.done.resize(c.loaded.size()); c.once.assign(c.loaded.size(), 0); for (auto* v : {&c.loaded, &c.done}) for (auto& x : *v) CK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming)); }
    }
    first_.resize(NE + 1); count_.resize(NE);
}
cudaEvent_t Reader::post(int r, void* to, const void* from, size_t bytes) { Card& c = c_[r]; await(c.out, mark(r, c.run)); CK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, c.out)); return mark(r, c.out); }
void Reader::fetch(int r, void* to, const void* from, size_t bytes, cudaEvent_t after) { Card& c = c_[r]; await(c.in, after); CK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, c.in)); }
void Reader::lap(const char* name) { if (!prof) return; for (int r = 0; r < NG; ++r) { use(r); CK(cudaStreamSynchronize(c_[r].in)); CK(cudaStreamSynchronize(c_[r].run)); CK(cudaStreamSynchronize(c_[r].out)); } const double t = now_us(); laps_[name] += t - lap0_; lap0_ = t; }
std::string Reader::profile_text() { std::string s; char b[128]; std::vector<std::pair<double, std::string>> v; for (auto& x : laps_) v.push_back({x.second, x.first}); std::sort(v.rbegin(), v.rend()); for (auto& x : v) { std::snprintf(b, sizeof b, "  %-18s %8.1f ms\n", x.second.c_str(), x.first / 1e3); s += b; } std::snprintf(b, sizeof b, "  %lld experts fetched, %lld of them for nothing; %lld tokens; routing on the CPU %.1f ms\n", (long long) fetched_, (long long) wasted_, (long long) read_, t_route_ / 1e3); s += b; laps_.clear(); fetched_ = wasted_ = read_ = 0; t_route_ = 0; return s; }
std::vector<float> Reader::streams(int t, int tok, int n) const { std::vector<float> v((size_t) n * 4 * S); CK(cudaSetDevice(e_.card_[t].dev)); CK(cudaMemcpy(v.data(), c_[t].h + (size_t) tok * 4 * S, v.size() * 4, cudaMemcpyDeviceToHost)); return v; }

// up to a layer's attention output: the streams that enter it, their projections, the key rows, the attention itself
void Reader::first_half(int l, int n, int64_t pos, bool stop) {
    const int G = (n + 7) / 8, tap0 = std::max(0, n - WIN); const LayerT& L0 = e_.card_[0].Lh[(size_t) l]; const int nc = L0.src ? (L0.ratio > 1 ? 64 : 32) : 0, nr = nc + (L0.ix ? 2 : 0), units = 56 + nr / 2; const bool ng = L0.eng >= 0; cudaEvent_t eG[NT];
    auto update = [&](int t, int what) {
        Card& c = c_[t]; const LayerT& L = e_.card_[t].Lh[(size_t) l]; BMerge m{}; m.n = n; m.what = what; m.me = t; m.h = c.h; m.own = c.y + t * S; m.cf = c.cfF; m.emb = (const uint16_t*) c.pi; m.key = c.y; m.val = (const float*) c.x; m.egw = L.egw; m.gate_sums = c.gsum; for (int p = 0; p < NT; ++p) m.gate[p] = c.gsum + (size_t) p * n * kGateSums;
        int k = 0; for (int p = 0; p < NG; ++p) if (p != t) m.part[k++] = c.parts[p]; m.parts = k; m.norm = L.attn_norm; m.k = L.ka; m.fn = L.fn_a; m.x = c.x1; m.sums = c.sums; m.tap = l >= NL - 3 ? c.tap + (size_t) (l - (NL - 3)) * WIN * S : nullptr; m.tap0 = tap0; b_merge(m, c.run);
    };
    const int out = BMerge::kOut | (l >= NL - 3 ? BMerge::kTap : 0);
    for (int t = 0; t < NT; ++t) {      // (the sublayer's sums from the other cards are in, or on their way)
        Card& c = c_[t]; use(t); CK(cudaMemsetAsync(c.sums, 0, (size_t) n * kSums * 4, c.run));
        if (l == 0) { CK(cudaMemcpyAsync(c.pi, emb_[t], (size_t) n * S * 2, cudaMemcpyHostToDevice, c.in)); arrived(t); update(t, BMerge::kEmbed | out); c.used_pi = mark(t, c.run); continue; }
        for (int p = 0, k = 0; p < NG; ++p) if (p != t) { uint8_t* to = c.pi + k++ * packed(n, kUS); c.parts[p] = to; if (k == 1) await(c.in, c.used_pi); fetch(t, to, ramD_[p] + (size_t) t * packed(n, kUS), packed(n, kUS), eD_[p][t]); }
        arrived(t); if (stop && !ng && l < NL) { update(t, BMerge::kUpdate); continue; }
        if (!ng) { update(t, BMerge::kUpdate | out); c.used_pi = mark(t, c.run); continue; }
        // the n-gram memory: its rows' keys and values, the gate's sums over all cards, then the rest
        update(t, BMerge::kUpdate); const LayerT& L = e_.card_[t].Lh[(size_t) l]; await(c.in, mark(t, c.run)); CK(cudaMemcpyAsync(c.pi, ramN_[L.eng], (size_t) G * 192 * kUnitWords * 4, cudaMemcpyHostToDevice, c.in)); arrived(t);
        BProduct a{}; a.A = L.eg; a.Z = L.eg_s; a.x = (const uint32_t*) c.pi; a.R = 320; a.U = 192; a.n = n; a.f = kFp8Of * std::ldexp(1.f, -kScaleG); a.y = c.y; a.ys = D; b_product(a, 8, kToSums, c.run);
        a.A += (size_t) 320 * 192 * 512; a.Z += 160 * 192; a.R = 80; a.y = (float*) c.x; a.ys = S; b_product(a, 8, kToSums, c.run); c.used_pi = mark(t, c.run);
        CK(cudaMemsetAsync(c.gsum + (size_t) t * n * kGateSums, 0, (size_t) n * kGateSums * 4, c.run));
        { BMerge m{}; m.n = n; m.what = BMerge::kGateIn; m.me = t; m.h = c.h; m.cf = c.cfF; m.key = c.y; m.val = (const float*) c.x; m.egw = L.egw; m.gate_sums = c.gsum + (size_t) t * n * kGateSums; b_merge(m, c.run); }
        eG[t] = post(t, ramG_[t], c.gsum + (size_t) t * n * kGateSums, (size_t) n * kGateSums * 4);
    }
    if (ng) for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); for (int p = 0; p < NT; ++p) if (p != t) fetch(t, c.gsum + (size_t) p * n * kGateSums, ramG_[p], (size_t) n * kGateSums * 4, eG[p]); arrived(t); update(t, BMerge::kGate | (stop ? 0 : out)); }
    lap("streams"); if (stop) return;
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; BProduct a{}; a.A = L.qk; a.Z = L.qk_s; a.x = c.x1; a.R = 112; a.U = kUS; a.n = n; a.f = kFp8Of / L.ka; a.y = c.y; a.ys = units * 32; b_product(a, 8, kToSums, c.run);
        if (nr) { a.A = L.comp; a.Z = nullptr; a.R = nr; a.f = L.comp_f / L.ka; a.y = c.y + 1792; b_product(a, 16, kToSums, c.run); }
        if (l) for (int q = 0; q < NT; ++q) if (q != t) await(c.run, eD_[t][q]);      // (its buffer may still be on its way out)
        b_pack({c.y, units * 32, n, units, 1, c.po}, true, c.run); eA_[t] = post(t, ramA_[t], c.po, packed(n, units)); eS_[t] = post(t, ramS_[0][t], c.sums, (size_t) n * kSums * 4);
    }
    lap("small");
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; await(c.in, c.used_pi);
        for (int p = 0, k = 0; p < NT; ++p) if (p == t) { c.parts[p] = c.po; c.sp[p] = c.sums; } else { uint8_t* to = c.pi + (size_t) k * packed(n, units); float* s = c.sums4 + (size_t) k * n * kSums; fetch(t, to, ramA_[p], packed(n, units), eA_[p]); fetch(t, s, ramS_[0][p], (size_t) n * kSums * 4, eS_[p]); c.parts[p] = to; c.sp[p] = s; ++k; }
        arrived(t); BCoef f{}; f.n = n; for (int p = 0; p < NT; ++p) f.sums[p] = c.sp[p]; for (int i = 0; i < 3; ++i) f.sc[i] = L.sc_a[i]; f.base = L.base_a; f.cf = c.cfA; b_coef(f, c.run);
        const int si = l == 2 ? 0 : l == 8 ? 1 : l == 14 ? 2 : 3; BRows r{}; r.n = n; r.units = units; r.si = si; r.pos = pos; r.L = e_.card_[t].L + l; r.rope0 = c.rope0; r.rope1 = c.rope1; r.wr = c.wr; r.cst = e_.card_[t].m.cst + (size_t) si * 16 * 2 * HDIM; r.cst_new = c.cst_new; for (int p = 0; p < NT; ++p) { r.part[p] = c.parts[p]; r.sums[p] = c.sp[p]; } b_rows(r, c.run);
        if (L.src && L.ratio > 1) CK(cudaMemcpyAsync(r.cst, c.cst_new, (size_t) 16 * 2 * HDIM * 4, cudaMemcpyDeviceToDevice, c.run));
        if (l == NL - 1) continue; BNorm q{}; q.n = n; q.units = units; for (int p = 0; p < NT; ++p) q.part[p] = c.parts[p]; q.norm = L.q_norm; q.x = c.qx; b_norm(q, c.run);
    }
    lap("rows"); if (l == NL - 1) { keep_rows(l, n, pos); return; }      // (of the last layer the caches need no more)
    if (L0.ix) choose(l, n, pos, units);
    for (int t = 0; t < NT; ++t) c_[t].used_pi = (use(t), mark(t, c_[t].run));
    attend(l, n, pos); keep_rows(l, n, pos);
    for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); await(c.run, eA_[t]); b_pack({c.y, D, n, kUS, NT, c.po}, true, c.run); for (int k = 1; k < NT; ++k) { const int q = (t + k) % NT; eD_[t][q] = post(t, ramD_[t] + (size_t) q * packed(n, kUS), c.po + (size_t) q * packed(n, kUS), packed(n, kUS)); } }
    lap("post outputs");
}
void Reader::keep_rows(int l, int n, int64_t pos) {      // the last rows of the chunk, for what comes after it, and those before each mark
    { Card& c = c_[0]; use(0); const uint8_t* ring = e_.card_[0].Lh[(size_t) l].ring; for (const Mark& m : marks) for (int64_t p = std::max<int64_t>(0, m.pos - WIN); p < m.pos;) { const int at = (int) (p & (kRing - 1)); int64_t k = std::min<int64_t>(kRing - at, m.pos - p); const uint8_t* from; if (p < pos) { k = std::min(k, pos - p); from = ring + (size_t) at * kRow; } else from = c.wr + (size_t) (p - pos) * kRow; CK(cudaMemcpyAsync(m.image + ((size_t) l * kRing + (size_t) at) * kRow, from, (size_t) k * kRow, cudaMemcpyDeviceToHost, c.run)); p += k; } }
    for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); uint8_t* ring = e_.card_[t].Lh[(size_t) l].ring; for (int w = std::max(0, n - kRing); w < n;) { const int at = (int) ((pos + w) & (kRing - 1)), m = std::min(kRing - at, n - w); CK(cudaMemcpyAsync(ring + (size_t) at * kRow, c.wr + (size_t) w * kRow, (size_t) m * kRow, cudaMemcpyDeviceToDevice, c.run)); w += m; } }
}
void Reader::choose(int l, int n, int64_t pos, int units) {
    const int ratio = e_.card_[0].Lh[(size_t) l].ratio; if ((pos + n) / ratio <= TOPK) return;
    w0_ = (int) std::max<int64_t>(0, (int64_t) (TOPK + 1) * ratio - 1 - pos); for (int q = 0; q <= NT; ++q) cut_[q] = w0_ + (int) ((int64_t) (n - w0_) * q / NT);      // each card's tokens
    constexpr size_t own = (size_t) (IXH / NT) * IXD; const size_t iq = (size_t) n * own;      // (y: the products, then my queries for all tokens, then the others' for mine)
    for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; BProduct a{}; a.A = L.iqb; a.Z = L.iqb_s; a.x = c.qx; a.R = 64; a.U = kUS; a.n = n; a.f = kFp8Of; a.y = c.y; a.ys = (int) own; b_product(a, 8, kToSums, c.run); b_index({n, c.y, c.rope1, (uint16_t*) (c.y + iq)}, c.run); eQ_[t] = post(t, ramQ_[t], c.y + iq, iq * 2); }
    lap("index queries");
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; use(t); const int a0 = cut_[t], m = cut_[t + 1] - a0; if (!m) continue; BChoose a{}; a.n0 = a0; a.n = m; a.units = units; a.chunk = n; a.l = l; a.pos = pos; a.L = e_.card_[t].L + l; a.sel = c.sel; a.keys = c.keys; a.mask = c.mask; a.cap = cap_;
        for (int p = 0, k = 0; p < NT; ++p) { a.part[p] = c.parts[p]; if (p == t) { a.q[p] = (uint16_t*) (c.y + iq) + (size_t) a0 * own; continue; } uint16_t* to = (uint16_t*) (c.y + iq) + iq + (size_t) k++ * m * own; fetch(t, to, ramQ_[p] + (size_t) a0 * own, (size_t) m * own * 2, eQ_[p]); a.q[p] = to; }
        arrived(t); b_choose(a, e_.card_[t].blocks, c.run); eQ_[t] = post(t, ramSel_ + (size_t) a0 * TOPK, c.sel + (size_t) a0 * TOPK, (size_t) m * TOPK * 4);
    }
    for (int t = 0; t < NT; ++t) { use(t); for (int p = 0; p < NT; ++p) if (p != t && cut_[p + 1] > cut_[p]) fetch(t, c_[t].sel + (size_t) cut_[p] * TOPK, ramSel_ + (size_t) cut_[p] * TOPK, (size_t) (cut_[p + 1] - cut_[p]) * TOPK * 4, eQ_[p]); arrived(t); }
    lap("choose");
}
void Reader::attend(int l, int n, int64_t pos) {
    for (int n0 = 0; n0 < n; n0 += kPart) {
        const int m = std::min(kPart, n - n0);
        for (int t = 0; t < NT; ++t) {
            Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; BProduct a{}; a.A = L.qb; a.Z = L.qb_s; a.x = c.qx + (size_t) (n0 / 8) * kUS * kUnitWords; a.R = HT * HDIM / 16; a.U = QL / 32; a.n = m; a.f = kFp8Of; a.o = c.q; a.rope = L.ratio ? c.rope1 + (size_t) (n0 + 1) * RDIM : c.rope0 + (size_t) n0 * RDIM; b_product(a, 8, kToQueries, c.run);
        }
        lap("queries");
        for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); b_attention({n0, m, pos, c.q, e_.card_[t].L + l, c.wr, c.sel, c.rope0, c.rope1, c.xo}, c.run); }
        lap("attention");
        for (int t = 0; t < NT; ++t) {
            Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; BProduct a{}; a.A = L.oa; a.Z = L.oa_s; a.x = c.xo; a.R = 128; a.U = 128; a.n = m; a.f = kFp8Of; a.split = 64; a.part = (size_t) ((m + 7) / 8) * 128 * kUnitWords; a.o = c.z; b_product(a, 8, kToUnits, c.run);
            a = {}; a.A = L.ob; a.Z = L.ob_s; a.x = c.z; a.R = D / 16; a.U = 64; a.n = m; a.f = kFp8Of; a.y = c.y + (size_t) n0 * D; a.ys = D; b_product(a, 8, kToSums, c.run);
        }
        lap("outputs");
    }
}
// the streams between the sublayers, the experts' input for all cards, the router's sums for the CPU
void Reader::second_half(int l, int n) {
    const int G = (n + 7) / 8; const size_t part = (size_t) G * kUS * kUnitWords * 4;
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; await(c.in, c.used_pi); BMerge m{}; for (int p = 0, k = 0; p < NT; ++p) if (p != t) { uint8_t* to = c.pi + (size_t) k * packed(n, kUS); fetch(t, to, ramD_[p] + (size_t) t * packed(n, kUS), packed(n, kUS), eD_[p][t]); m.part[k++] = to; } arrived(t);
        CK(cudaMemsetAsync(c.sums, 0, (size_t) n * kSums * 4, c.run)); m.n = n; m.what = BMerge::kUpdate | BMerge::kOut; m.me = t; m.parts = NT - 1; m.h = c.h; m.own = c.y + t * S; m.cf = c.cfA; m.norm = L.ffn_norm; m.k = L.kf; m.fn = L.fn_f; m.x = c.x + (size_t) t * xpart_; m.sums = c.sums; b_merge(m, c.run); c.used_pi = mark(t, c.run);
        eX_[t] = post(t, ramX_[t], m.x, part); eS_[t] = post(t, ramS_[1][t], c.sums, (size_t) n * kSums * 4);
        BProduct a{}; a.A = L.gate; a.x = m.x; a.R = L.rt; a.U = kUS; a.n = n; a.f = L.gate_f / L.kf; a.y = c.y; a.ys = NE; b_product(a, 16, kToSums, c.run); eR_[t] = post(t, ramR_[t], c.y, (size_t) n * NE * 4);
    }
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; use(t); const LayerT& L = e_.card_[t].Lh[(size_t) l]; BCoef f{}; f.n = n; f.sums[t] = c.sums; for (int p = 0, k = 0; p < NT; ++p) if (p != t) { float* s = c.sums4 + (size_t) k++ * n * kSums; fetch(t, s, ramS_[1][p], (size_t) n * kSums * 4, eS_[p]); f.sums[p] = s; fetch(t, c.x + (size_t) p * xpart_, ramX_[p], part, eX_[p]); }
        arrived(t); for (int i = 0; i < 3; ++i) f.sc[i] = L.sc_f[i]; f.base = L.base_f; f.cf = c.cfF; b_coef(f, c.run);
    }
    lap("second half");
}
void Reader::upload(int x, const Group& g) {
    Card& c = c_[x]; Cache& k = *e_.cache_; const size_t a = slice_bytes(RX), b = slice_bytes(RT), s = (size_t) g.slot; if (c.once[s]) await(c.up, c.done[s]); c.once[s] = 1;
    for (int i = 0; i < g.n; ++i) { uint8_t* d = c.stage + ((size_t) g.slot * kGroup + (size_t) i) * (a + b); if (k.vslot_[(size_t) g.id[i]] < 0) CK(cudaMemcpyAsync(d, k.ram(x, k.rslot_[1][(size_t) g.id[i]]), a, cudaMemcpyHostToDevice, c.up)); CK(cudaMemcpyAsync(d + a, k.ram(x - NT, k.rslot_[0][(size_t) g.id[i]]), b, cudaMemcpyHostToDevice, c.up)); }
    CK(cudaEventRecord(c.loaded[s], c.up));
}
// a helper's part of a layer: what lies in VRAM and its rows of the shared expert, then the others as they come in
void Reader::helper(int x, int l, int n) {
    Card& c = c_[x]; Engine::Card& C = e_.card_[x]; use(x); const size_t part = (size_t) ((n + 7) / 8) * kUS * kUnitWords * 4; const int base = l * NE; Job* J = jobs_[x]; int nj = 0;
    if (n > 0) for (int p = 0; p < NT; ++p) fetch(x, c.x + (size_t) p * xpart_, ramX_[p], part, eX_[p]);
    if (n > 0) { arrived(x); CK(cudaMemsetAsync(c.y, 0, (size_t) n * D * 4, c.run)); }
    const LayerX& L = C.Xh[(size_t) l]; BExperts a{}; a.pairs = pairs_; a.x = c.x; a.part = xpart_; a.k = std::ldexp(1.f, kScaleF[l]); a.y = c.y; a.sgu = L.sgu; a.sgu_s = L.sgu_s; a.sd = L.sd; a.sd_s = L.sd_s;
    auto add = [&](const uint8_t* w, int first, int cnt, int kind) { for (int i = 0; i < cnt; i += 64) J[nj++] = {w, first + i, std::min(64, cnt - i), kind, 0}; };
    auto go = [&](int from) { if (nj > from) { a.jobs = J + from; bx_experts(a, nj - from, c.run); } };
    if (n > 0) { add(nullptr, n * NP, n, 2); for (int e : hits_) add(C.pool + (size_t) e_.cache_->vslot_[(size_t) (base + e)] * slice_bytes(RX), first_[(size_t) e], count_[(size_t) e], 0); go(0); }
    auto run = [&](const Group& g) { await(c.run, c.loaded[(size_t) g.slot]); const int from = nj; for (int i = 0; i < g.n; ++i) { const int e = g.id[i] - base, cnt = count_[(size_t) e]; const uint8_t* d = c.stage + ((size_t) g.slot * kGroup + (size_t) i) * (slice_bytes(RX) + slice_bytes(RT)); const int s = e_.cache_->vslot_[(size_t) g.id[i]]; add(s < 0 ? d : C.pool + (size_t) s * slice_bytes(RX), first_[(size_t) e], cnt, 0);      // (of some only the trunk cards' part is missing)
            add(d + slice_bytes(RX), first_[(size_t) e], cnt, 1); } go(from); CK(cudaEventRecord(c.done[(size_t) g.slot], c.run)); };
    for (const Group& g : ready_) run(g);
    for (const Group& g : fresh_) { upload(x, g); run(g); }
    if (n > 0) { bx_pack({c.y, D, n, kUS, NT, c.po}, c.run); for (int k = 0; k < NT; ++k) { const int q = (x + k) % NT; eD_[x][q] = post(x, ramD_[x] + (size_t) q * packed(n, kUS), c.po + (size_t) q * packed(n, kUS), packed(n, kUS)); } }
    for (const Group& g : ahead_) upload(x, g);
}
void Reader::experts(int l, int n, bool ahead) {
    Cache& k = *e_.cache_; for (int t = 0; t < NT; ++t) for (cudaEvent_t ev : {eR_[t], eS_[t]}) { cudaError_t q; const double s = now_us(); while ((q = cudaEventQuery(ev)) == cudaErrorNotReady) { _mm_pause(); if (now_us() - s > 3e7) die("the prompt reader hangs at layer %d", l); } CK(q); }
    // the picks, then the tokens by expert
    const double t0 = now_us(); std::vector<Pick> p((size_t) n); std::vector<float> rs((size_t) n); constexpr int B = 32; const float* bias = e_.bias_[l].data();
    pool().run((n + B - 1) / B, [&](int b) { for (int w = b * B; w < std::min(n, b * B + B); ++w) { alignas(32) float lg[NE]; float ss = 0; const float* r[NT]; for (int t = 0; t < NT; ++t) { ss += ramS_[1][t][(size_t) w * kSums + NMIX + 1]; r[t] = ramR_[t] + (size_t) w * NE; } rs[(size_t) w] = 1.f / std::sqrt(ss / D + 1e-20f); const __m256 z = _mm256_set1_ps(rs[(size_t) w]);
        for (int i = 0; i < NE; i += 8) _mm256_store_ps(lg + i, _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(r[0] + i), _mm256_loadu_ps(r[1] + i)), _mm256_add_ps(_mm256_loadu_ps(r[2] + i), _mm256_loadu_ps(r[3] + i))), z)); p[(size_t) w] = route(lg, bias, NE, NP); } });
    std::fill(count_.begin(), count_.end(), 0); for (const Pick& q : p) for (int e : q.e) ++count_[(size_t) e]; first_[0] = 0; for (int e = 0; e < NE; ++e) first_[(size_t) e + 1] = first_[(size_t) e] + count_[(size_t) e]; std::vector<int> at(first_.begin(), first_.end() - 1);
    for (int w = 0; w < n; ++w) for (int i = 0; i < NP; ++i) pairs_[at[(size_t) p[(size_t) w].e[i]]++] = {w, p[(size_t) w].w[i], rs[(size_t) w], 0}; for (int w = 0; w < n; ++w) pairs_[(size_t) n * NP + w] = {w, 1.f, rs[(size_t) w], 0};
    // which experts lie in VRAM, which have been fetched ahead, which are still to come
    const int base = l * NE; hits_.clear(); fresh_.clear(); ready_.swap(ahead_); ahead_.clear(); std::vector<uint8_t> here(NE, 0); for (const Group& g : ready_) for (int i = 0; i < g.n; ++i) { here[(size_t) (g.id[i] - base)] = 1; wasted_ += count_[(size_t) (g.id[i] - base)] == 0; }
    const int slots = places_ / kGroup; std::vector<int> miss; for (int e = 0; e < NE; ++e) if (count_[(size_t) e]) { if (k.whole(base + e)) hits_.push_back(e); else if (!here[(size_t) e]) miss.push_back(e); }
    std::sort(hits_.begin(), hits_.end(), [&](int a, int b) { return count_[(size_t) a] > count_[(size_t) b]; });
    auto group = [&](std::vector<Group>& to, const std::vector<int>& ids) { for (size_t i = 0; i < ids.size(); i += kGroup) { Group g{next_, 0, {}}; next_ = (next_ + 1) % slots; for (size_t j = i; j < std::min(ids.size(), i + kGroup); ++j) { g.id[g.n++] = ids[j]; if (k.vslot_[(size_t) ids[j]] < 0) k.in_ram(ids[j]); ++fetched_; } to.push_back(g); } };
    for (int& e : miss) e += base; group(fresh_, miss);
    if (ahead && l + 1 < NL - 1) {      // the next layer's likely ones that are not in VRAM, as many as the ring holds
        std::vector<int> o; double all = 0; const size_t b = (size_t) (l + 1) * NE; for (int e = 0; e < NE; ++e) all += k.uses_[b + (size_t) e] + 0.5; for (int e = 0; e < NE; ++e) if (!k.whole((int) b + e) && (k.uses_[b + (size_t) e] + 0.5) * NP * n > 1.2 * all) o.push_back((int) b + e); std::sort(o.begin(), o.end(), [&](int x, int y) { return k.uses_[(size_t) x] > k.uses_[(size_t) y]; }); if ((int) o.size() > (slots - 1) * kGroup) o.resize((size_t) (slots - 1) * kGroup); group(ahead_, o);
    }
    t_route_ += now_us() - t0; lap("routing");
    for (int t = 0; t < NT; ++t) {
        Card& c = c_[t]; Engine::Card& C = e_.card_[t]; use(t); CK(cudaMemsetAsync(c.y, 0, (size_t) n * D * 4, c.run)); const LayerT& L = C.Lh[(size_t) l]; Job* J = jobs_[t]; int nj = 0; BExperts a{}; a.pairs = pairs_; a.x = c.x; a.part = xpart_; a.k = L.kf; a.y = c.y; a.sgu = L.sgu; a.sgu_s = L.sgu_s; a.sd = L.sd; a.sd_s = L.sd_s; a.jobs = J;
        for (int i = 0; i < n; i += 64) J[nj++] = {nullptr, n * NP + i, std::min(64, n - i), 2, 0}; for (int e : hits_) for (int i = 0; i < count_[(size_t) e]; i += 64) J[nj++] = {C.pool + (size_t) k.vslot_[(size_t) (base + e)] * slice_bytes(RT), first_[(size_t) e] + i, std::min(64, count_[(size_t) e] - i), 0, 0};
        b_experts(a, nj, true, c.run); b_pack({c.y, D, n, kUS, NT, c.po}, true, c.run); for (int q0 = 1; q0 < NT; ++q0) { const int q = (t + q0) % NT; eD_[t][q] = post(t, ramD_[t] + (size_t) q * packed(n, kUS), c.po + (size_t) q * packed(n, kUS), packed(n, kUS)); }
    }
    if (prof) { lap("trunk experts"); }
    pool().run(NX, [&](int x) { helper(NT + x, l, n); }); lap("helper experts");
}
void Reader::read(const int32_t* tok, int n, int64_t pos, int l1, bool half) {
    if (n < 16 || n > C_) die("a chunk of %d tokens", n); lap0_ = now_us(); read_ += n; Cache& k = *e_.cache_; k.settle();
    // what the host brings: embeddings, rotations, the n-gram rows
    pool().run((n + 63) / 64, [&](int b) { for (int w = b * 64; w < std::min(n, b * 64 + 64); ++w) for (int t = 0; t < NT; ++t) std::memcpy(emb_[t] + (size_t) w * S, &e_.embed_[(size_t) tok[w] * D + (size_t) t * S], S * 2);
        auto rope = [](float* o, const float* f, int64_t p) { for (int i = 0; i < 32; ++i) { const float g = (float) p * f[i]; o[2 * i] = (float) std::cos((double) g); o[2 * i + 1] = (float) std::sin((double) g); } }; for (int w = b * 64; w < std::min(n, b * 64 + 64); ++w) { rope(rope_[0] + (size_t) w * RDIM, e_.f_plain_, pos + w); rope(rope_[1] + (size_t) (w + 1) * RDIM, e_.f_comp_, pos + w); if (w == 0) rope(rope_[1], e_.f_comp_, std::max<int64_t>(0, pos - 1)); } });
    std::vector<int32_t>& H = e_.hist_; H.resize((size_t) pos); H.insert(H.end(), tok, tok + n); std::atomic<int> grams{0}; std::thread reader([&] { for (int g = 0; g < 2; ++g) { parallel((n + 7) / 8, 64, [&](int b) { e_.eng_->rows_of(H, pos + b * 8, std::min(8, n - b * 8), g, ramN_[g] + (size_t) b * 192 * kUnitWords); }); grams = g + 1; } });
    for (int t = 0; t < NT; ++t) { Card& c = c_[t]; use(t); CK(cudaMemcpyAsync(c.rope0, rope_[0], (size_t) n * RDIM * 4, cudaMemcpyHostToDevice, c.in)); CK(cudaMemcpyAsync(c.rope1, rope_[1], (size_t) (n + 1) * RDIM * 4, cudaMemcpyHostToDevice, c.in)); arrived(t); c.used_pi = mark(t, c.run); }
    lap("host input");
    for (int l = 0; l < NL; ++l) {
        if (const int g = engram_of(l); g >= 0) { while (grams <= g) std::this_thread::yield(); lap("n-gram rows"); }
        const bool stop = l == l1 && !half; first_half(l, n, pos, stop); if (stop || l == NL - 1) break; second_half(l, n); if (l == l1) break; experts(l, n, l + 1 < l1);
    }
    len_ = n; reader.join(); for (int r = 0; r < NG; ++r) { use(r); CK(cudaStreamSynchronize(c_[r].in)); CK(cudaStreamSynchronize(c_[r].run)); CK(cudaStreamSynchronize(c_[r].out)); CK(cudaStreamSynchronize(c_[r].up)); } ahead_.clear(); marks.clear(); lap("end");
}
void Reader::context(int n, int64_t end) {
    const int have = std::min(len_, WIN); n = std::min(n, have);
    for (int i = have - n; i < have;) { const int w = std::min(kW, have - i); for (int t = 0; t < NT; ++t) { use(t); for (int k = 0; k < 3; ++k) CK(cudaMemcpyAsync(e_.card_[t].m.tap + (size_t) k * kW * S, c_[t].tap + ((size_t) k * WIN + (size_t) i) * S, (size_t) w * S * 4, cudaMemcpyDeviceToDevice, e_.card_[t].run)); } i += w; e_.draft(-1, end - have + i, w, nullptr, nullptr); }
}
}  // namespace octo
