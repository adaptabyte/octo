// engine.cpp - see engine.hpp.
#include "engine.hpp"
#include "cache.hpp"
#include "engram.hpp"
#include "reader.hpp"
#include "route.hpp"
#include "scales.hpp"
#include "tc.cuh"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <sys/mman.h>
#include <thread>
namespace octo {
void parallel(int n, int threads, const std::function<void(int)>& f) { std::atomic<int> next{0}; std::vector<std::thread> t; for (int i = 0; i < std::min(n, threads); ++i) t.emplace_back([&] { for (int k; (k = next++) < n;) f(k); }); for (auto& x : t) x.join(); }
Pool::Pool(int n) { for (int i = 0; i < n; ++i) th_.emplace_back([this] { work(); }); }
Pool::~Pool() { stop_ = true; for (auto& t : th_) t.join(); }
// round_ is odd while a round is on; a thread takes numbers until none is left
void Pool::work() { uint64_t seen = 0; int idle = 0; while (!stop_) { const uint64_t r = round_.load(std::memory_order_acquire); if (r == seen || !(r & 1)) { if (++idle > 400000) std::this_thread::sleep_for(std::chrono::microseconds(100)); else _mm_pause(); continue; } idle = 0; seen = r; for (int k; (k = next_.fetch_add(1)) < n_;) { (*f_)(k); left_.fetch_sub(1, std::memory_order_release); } left_.fetch_sub(1, std::memory_order_release); } }
void Pool::run(int n, const std::function<void(int)>& f) { n_ = n; f_ = &f; next_ = 0; left_ = n + (int) th_.size(); round_.fetch_add(1, std::memory_order_release); for (int k; (k = next_.fetch_add(1)) < n;) { f(k); left_.fetch_sub(1); } while (left_.load(std::memory_order_acquire) > 0) _mm_pause(); round_.fetch_add(1, std::memory_order_release); }
Pool& pool() { static Pool p(5); return p; }
void* Engine::vram(int r, size_t bytes) { CK(cudaSetDevice(card_[r].dev)); void* p; CK(cudaMalloc(&p, (bytes + 255) & ~(size_t) 255)); card_[r].used += bytes; return p; }
static uint64_t sum_of(const uint8_t* p, size_t n) { uint64_t a = n, b = 1; for (; n >= 16; p += 16, n -= 16) { uint64_t x[2]; std::memcpy(x, p, 16); a = _mm_crc32_u64(a, x[0]); b = _mm_crc32_u64(b, x[1]); } for (; n; ++p, --n) a = _mm_crc32_u8((uint32_t) a, *p); return a << 32 ^ b; }
void* Engine::put(int r, const void* src, size_t bytes) { void* p = vram(r, bytes); CK(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice)); put_.push_back({r, p, bytes, sum_of((const uint8_t*) src, bytes)}); return p; }
int Engine::verify() {
    int bad = 0; uint64_t all = 0; for (const Put& x : put_) { std::vector<uint8_t> v(x.n); CK(cudaSetDevice(card_[x.r].dev)); CK(cudaMemcpy(v.data(), x.p, x.n, cudaMemcpyDeviceToHost)); all ^= x.sum * 0x9E3779B97F4A7C15ull + x.n; if (sum_of(v.data(), x.n) != x.sum) { ++bad; info("wrong: a block of %zu bytes on card %d, number %d", x.n, x.r, (int) (&x - put_.data())); } }
    all ^= sum_of((const uint8_t*) embed_.data(), embed_.size() * 2); for (const auto& b : bias_) all += sum_of((const uint8_t*) b.data(), b.size() * 4); info("%zu blocks of dense weights checked, %d wrong; their sum %016llx", put_.size(), bad, (unsigned long long) all); return bad + cache_->verify();
}

// a matrix's block [r0, r0 + nr) x [c0, c0 + nc) of codes, row major, and its scales
struct Fp8 { int64_t R = 0, C = 0; std::vector<uint8_t> w, s; };
static Fp8 fp8_of(const Pack& p, const std::string& n) { const Tensor& t = p.at(n); Fp8 m; m.R = t.shape[0]; m.C = t.shape[1]; const auto raw = p.read(n); if (t.dtype != "BF16" || !to_fp8((const uint16_t*) raw.data(), m.R, m.C, m.w, m.s)) die("%s does not hold FP8 values", n.c_str()); return m; }
static Fp8 cut(const Fp8& m, int64_t r0, int64_t nr, int64_t c0, int64_t nc) {
    Fp8 o; o.R = nr; o.C = nc; o.w.resize((size_t) (nr * nc)); o.s.resize((size_t) (nr / 32 * (nc / 32))); const int64_t bc = m.C / 32;
    for (int64_t r = 0; r < nr; ++r) std::memcpy(&o.w[(size_t) (r * nc)], &m.w[(size_t) ((r0 + r) * m.C + c0)], (size_t) nc);
    for (int64_t r = 0; r < nr / 32; ++r) std::memcpy(&o.s[(size_t) (r * (nc / 32))], &m.s[(size_t) ((r0 / 32 + r) * bc + c0 / 32)], (size_t) (nc / 32));
    return o;
}
void Engine::load_dense() {
    const double t0 = now_us(); std::mutex mu;
    for (int t = 0; t < NT; ++t) card_[t].Lh.assign(NLT, LayerT{}); for (int x = NT; x < NG; ++x) card_[x].Xh.assign(NLT, LayerX{});
    parallel(NLT, 10, [&](int l) {
        const std::string P = prefix(l), A = P + "attn.", F = P + "ffn.";
        const Fp8 qa = fp8_of(pack, A + "wq_a.weight"), kv = fp8_of(pack, A + "wkv.weight"), qb = fp8_of(pack, A + "wq_b.weight"), ob = fp8_of(pack, A + "wo_b.weight"), s1 = fp8_of(pack, F + "shared_experts.w1.weight"), s2 = fp8_of(pack, F + "shared_experts.w2.weight"), s3 = fp8_of(pack, F + "shared_experts.w3.weight");
        Fp8 oa[OGRP]; for (int g = 0; g < OGRP; ++g) oa[g] = fp8_of(pack, A + "wo_a.slice." + std::to_string(g) + ".weight");
        const auto an = pack.f32(P + "attn_norm.weight"), fn = pack.f32(P + "ffn_norm.weight"), qn = pack.f32(A + "q_norm.weight"), kn = pack.f32(A + "kv_norm.weight"), sk = pack.f32(A + "attn_sink"), fa = pack.f32(P + "hc_attn_fn"), ff = pack.f32(P + "hc_ffn_fn"), ba = pack.f32(P + "hc_attn_base"), bf = pack.f32(P + "hc_ffn_base"), za = pack.f32(P + "hc_attn_scale"), zf = pack.f32(P + "hc_ffn_scale");
        bias_[l] = pack.f32(F + "gate.bias"); if (l < NL) bias_vl_[l] = pack.f32(F + "gate.bias_vl");
        Fp8 iq, eg; std::vector<float> cn, ikn, egw; if (is_ix_src(l)) iq = fp8_of(pack, A + "indexer.wq_b.weight"); if (is_kv_src(l)) { cn = pack.f32(A + "compressor.norm.weight"); ikn = pack.f32(A + "indexer.k_norm.weight"); }
        if (engram_of(l) >= 0) { eg = fp8_of(pack, P + "engram.wkv.weight"); egw = pack.f32(P + "engram.gate.weight"); }
        Fp8 mp, cr[3]; std::vector<float> mn; if (l == NL) { mp = fp8_of(pack, P + "main_proj.weight"); mn = pack.f32(P + "main_norm.weight"); for (int k = 0; k < 3; ++k) cr[k] = fp8_of(pack, prefix(NL + k) + "attn.wkv.weight"); }
        // a card's weights of the layer go into one block in the order its stages read them
        struct Block { std::vector<uint8_t> v; std::vector<std::pair<const void**, size_t>> fix; void add(const void** at, const void* p, size_t n) { v.resize((v.size() + 255) & ~(size_t) 255); fix.push_back({at, v.size()}); v.insert(v.end(), (const uint8_t*) p, (const uint8_t*) p + n); } };
        const auto gt = pack.f32(F + "gate.weight"), gn = l + 1 < NL ? pack.f32("layers." + std::to_string(l + 1) + ".ffn.gate.weight") : std::vector<float>();
        for (int t = 0; t < NT; ++t) {
            LayerT& L = card_[t].Lh[(size_t) l]; Block B;
            auto u8 = [&](const uint8_t*& at, const std::vector<uint8_t>& v) { B.add((const void**) &at, v.data(), v.size()); }; auto f4 = [&](const float*& at, const float* p, size_t n) { B.add((const void**) &at, p, n * 4); }; auto h2 = [&](const uint16_t*& at, const std::vector<uint16_t>& v) { B.add((const void**) &at, v.data(), v.size() * 2); };
            auto fnc = [&](const std::vector<float>& f) { std::vector<float> v((size_t) NMIX * 4 * S); for (int i = 0; i < NMIX * 4; ++i) std::memcpy(&v[(size_t) i * S], &f[(size_t) i * D + t * S], S * 4); return v; };
            const Fp8 a = cut(qa, 0, QL, t * S, S), k = cut(kv, 0, HDIM, t * S, S), q = cut(qb, (int64_t) t * HT * HDIM, HT * HDIM, 0, QL), o = cut(ob, 0, D, (int64_t) t * 2 * OL, 2 * OL);
            auto f8 = [&](const uint8_t*& w, const uint8_t*& z, std::initializer_list<const Fp8*> parts) { std::vector<uint8_t> a8, v; for (const Fp8* m : parts) { tiles_fp8(m->w.data(), m->R, m->C, v); a8.insert(a8.end(), v.begin(), v.end()); } u8(w, a8); a8.clear(); for (const Fp8* m : parts) a8.insert(a8.end(), m->s.begin(), m->s.end()); u8(z, a8); };
            auto part = [&](const std::vector<float>& m, int64_t rows, std::vector<float>& to) { for (int64_t r = 0; r < rows; ++r) to.insert(to.end(), &m[(size_t) (r * D + t * S)], &m[(size_t) (r * D + t * S)] + S); };
            if (eg.R) { Fp8 x; x.R = 5 * S; x.C = EGIN; for (int c = 0; c < 5; ++c) { const Fp8 y = cut(eg, (int64_t) c * D + t * S, S, 0, EGIN); x.w.insert(x.w.end(), y.w.begin(), y.w.end()); x.s.insert(x.s.end(), y.s.begin(), y.s.end()); } std::vector<float> ew; for (int c = 0; c < 4; ++c) ew.insert(ew.end(), egw.begin() + c * D + t * S, egw.begin() + c * D + (t + 1) * S); f8(L.eg, L.eg_s, {&x}); f4(L.egw, ew.data(), ew.size()); }
            const auto fas = fnc(fa), ffs = fnc(ff); f4(L.fn_a, fas.data(), fas.size()); f4(L.attn_norm, &an[(size_t) t * S], S);
            f8(L.qk, L.qk_s, {&a, &k});
            if (is_ix_src(l)) { std::vector<float> c; if (is_kv_src(l)) { part(pack.f32(A + "compressor.wkv.weight"), HDIM, c); if (ratio_of(l) > 1) part(pack.f32(A + "compressor.wgate.weight"), HDIM, c); } part(pack.f32(A + "indexer.weights_proj.weight"), IXH, c); std::vector<uint8_t> v; L.comp_f = tiles_fp16(c.data(), (int64_t) c.size() / S, S, v); u8(L.comp, v); }
            f8(L.qb, L.qb_s, {&q}); f4(L.q_norm, qn.data(), QL); f4(L.kv_norm, kn.data(), HDIM); f4(L.base_a, ba.data(), 24);
            if (is_kv_src(l)) { std::vector<uint16_t> k2; const auto wk = pack.f32(A + "indexer.wk.weight"); for (float x : wk) { uint32_t u; std::memcpy(&u, &x, 4); k2.push_back((uint16_t) (u >> 16)); } h2(L.iwk, k2); f4(L.cnorm, cn.data(), HDIM); f4(L.iknorm, ikn.data(), IXD); }
            if (iq.R) { const Fp8 i8 = cut(iq, (int64_t) t * (IXH / NT) * IXD, IXH / NT * IXD, 0, QL); f8(L.iqb, L.iqb_s, {&i8}); }
            f8(L.oa, L.oa_s, {&oa[2 * t], &oa[2 * t + 1]}); f4(L.sink, &sk[(size_t) t * HT], HT);
            f8(L.ob, L.ob_s, {&o}); f4(L.fn_f, ffs.data(), ffs.size()); f4(L.ffn_norm, &fn[(size_t) t * S], S); f4(L.base_f, bf.data(), 24);
            { std::vector<float> g; part(gt, experts_of(l), g); if (!gn.empty()) part(gn, NE, g); L.rt = experts_of(l) / 16; L.rn = gn.empty() ? 0 : NE / 16; L.draft = l >= NL; std::vector<uint8_t> v; L.gate_f = tiles_fp16(g.data(), (int64_t) g.size() / S, S, v); u8(L.gate, v); }
            if (FT) { const Fp8 g = cut(s1, frow0_of(t), FT, 0, D), u = cut(s3, frow0_of(t), FT, 0, D), d = cut(s2, 0, D, frow0_of(t), FT); f8(L.sgu, L.sgu_s, {&g, &u}); f8(L.sd, L.sd_s, {&d}); }
            L.ka = std::ldexp(1.f, l < NL ? kScaleA[l] : kScaleD); L.kf = std::ldexp(1.f, l < NL ? kScaleF[l] : kScaleD);
            if (l == NL) {      // what the drafter makes its context rows with: my columns of the three layers' features, and all three key projections in one
                Fp8 m; m.R = D; m.C = 3 * S; for (int64_t r = 0; r < D; ++r) for (int c = 0; c < 3; ++c) m.w.insert(m.w.end(), &mp.w[(size_t) (r * 3 * D + c * D + t * S)], &mp.w[(size_t) (r * 3 * D + c * D + t * S)] + S); for (int64_t r = 0; r < D / 32; ++r) for (int c = 0; c < 3; ++c) m.s.insert(m.s.end(), &mp.s[(size_t) ((r * 3 * D + c * D + t * S) / 32)], &mp.s[(size_t) ((r * 3 * D + c * D + t * S) / 32)] + S / 32);
                const Fp8 k0 = cut(cr[0], 0, HDIM, t * S, S), k1 = cut(cr[1], 0, HDIM, t * S, S), k2 = cut(cr[2], 0, HDIM, t * S, S); f8(L.mp, L.mp_s, {&m}); f8(L.cr, L.cr_s, {&k0, &k1, &k2}); f4(L.mn, &mn[(size_t) t * S], S);
            }
            for (int i = 0; i < 3; ++i) { L.sc_a[i] = za[(size_t) i]; L.sc_f[i] = zf[(size_t) i]; } L.ratio = ratio_of(l); L.src = is_kv_src(l); L.ix = is_ix_src(l); L.eng = engram_of(l);
            std::lock_guard<std::mutex> lk(mu); const uint8_t* base = (const uint8_t*) put(t, B.v.data(), B.v.size()); for (auto& f : B.fix) *f.first = base + f.second;
        }
        if (FX) for (int x = NT; x < NG; ++x) {
            const Fp8 g = cut(s1, frow0_of(x), FX, 0, D), u = cut(s3, frow0_of(x), FX, 0, D), d = cut(s2, 0, D, frow0_of(x), FX); std::vector<uint8_t> gt8, ut8, dt; tiles_fp8(g.w.data(), FX, D, gt8); tiles_fp8(u.w.data(), FX, D, ut8); tiles_fp8(d.w.data(), D, FX, dt); gt8.insert(gt8.end(), ut8.begin(), ut8.end()); std::vector<uint8_t> gs = g.s; gs.insert(gs.end(), u.s.begin(), u.s.end());
            std::lock_guard<std::mutex> lk(mu); LayerX& X = card_[x].Xh[(size_t) l]; X.sgu = (const uint8_t*) put(x, gt8.data(), gt8.size()); X.sgu_s = (const uint8_t*) put(x, gs.data(), gs.size()); X.sd = (const uint8_t*) put(x, dt.data(), dt.size()); X.sd_s = (const uint8_t*) put(x, d.s.data(), d.s.size());
        }
    });
    embed_.resize((size_t) VOCAB * D); pack.read("embed.weight", embed_.data());
    {   // the head: FP16 half tiles, a quarter of the vocabulary's rows a card, one factor for all
        const auto raw = pack.read("head.weight"); const uint16_t* h = (const uint16_t*) raw.data(); const auto n = pack.f32("norm.weight"); constexpr int V = VOCAB / NT; uint16_t mx = 0; for (size_t i = 0; i < (size_t) VOCAB * D; ++i) mx = std::max<uint16_t>(mx, h[i] & 0x7fff);
        int e; std::frexp(bf16_value(mx), &e); const float k = std::ldexp(1.f, 15 - e); head_f_ = 1.f / k; std::vector<uint8_t> v((size_t) V * D * 2);
        for (int t = 0; t < NT; ++t) { parallel(V / 16, 12, [&](int r) { for (int c = 0; c < D / 16; ++c) pack_fp16([&](int i, int q) { return (uint32_t) _cvtss_sh(bf16_value(h[((size_t) t * V + r * 16 + i) * D + c * 16 + q]) * k, 0); }, &v[((size_t) r * (D / 16) + c) * 512]); }); card_[t].head = (const uint8_t*) put(t, v.data(), v.size()); card_[t].onorm = (const float*) put(t, &n[(size_t) t * S], S * 4); }
        const std::string Q = prefix(NLT - 1); const auto dn = pack.f32(Q + "norm.weight"), cf = pack.f32(Q + "confidence_head.proj.weight"); for (int t = 0; t < NT; ++t) { card_[t].dnorm = (const float*) put(t, &dn[(size_t) t * S], S * 4); card_[t].conf = (const float*) put(t, &cf[(size_t) t * S], S * 4); } conf_mk_.assign(cf.begin() + D, cf.end());
        mk_embed_.resize((size_t) VOCAB * 256); mk_head_.resize((size_t) VOCAB * 256); pack.read(Q + "markov_head.embed.weight", mk_embed_.data()); pack.read(Q + "markov_head.head.weight", mk_head_.data());
    }
    info("dense weights on the trunk cards: %.2f GB each, %.1f s", card_[0].used / 1e9, (now_us() - t0) / 1e6);
}
// page-locked RAM for the mailboxes, cut from one region of huge pages
template <class T> static T* ram(size_t bytes, int fill = 0xff) {
    static uint8_t* at = nullptr; static size_t left = 0; constexpr size_t H = 2u << 20; bytes = (bytes + 255) & ~(size_t) 255;
    if (bytes > left) { left = std::max<size_t>(16 * H, (bytes + H - 1) & ~(H - 1)); void* p = mmap(nullptr, left + H, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) die("no RAM for the mailboxes"); at = (uint8_t*) (((uintptr_t) p + H - 1) & ~(uintptr_t) (H - 1)); madvise(at, left, MADV_HUGEPAGE); std::memset(at, 0, left); CK(cudaHostRegister(at, left, cudaHostRegisterPortable | cudaHostRegisterMapped)); }
    void* p = at; at += bytes; left -= bytes; std::memset(p, fill, bytes); return (T*) p;
}
void Engine::mailboxes() {
    // what other cards write lies together in as few of a card's 2 MB pages as possible: a write that needs a new translation holds up everything behind it
    constexpr size_t kPeer = (size_t) 2 * (4 * kW * (MA + S + S + MGT + MT) + kUD * kUnitWords + kW * IXH * 64 + 4 * NT * kW * 512 + kW * TOPK + 2 * kW * ND * HDIM) * 4 + 65536; uint8_t* arena[NT]; size_t used[NT] = {};
    for (int t = 0; t < NT; ++t) { arena[t] = (uint8_t*) vram(t, kPeer + (2u << 20)); arena[t] = (uint8_t*) (((uintptr_t) arena[t] + (2u << 20) - 1) & ~(uintptr_t) ((2u << 20) - 1)); CK(cudaMemset(arena[t], 0xff, kPeer)); }
    auto peer = [&](int t, size_t words) { float* p = (float*) (arena[t] + used[t]); used[t] += (words * 4 + 255) & ~(size_t) 255; if (used[t] > kPeer) die("the mailbox page is too small"); return p; };
    auto box = [&](int r, size_t words) { float* p = (float*) vram(r, words * 4); CK(cudaMemset(p, 0xff, words * 4)); return p; }; auto ubox = [&](int r, size_t words) { return (uint32_t*) box(r, words); };
    for (int t = 0; t < NT; ++t) {
        Card& c = card_[t]; TrunkMem& m = c.m;
        for (int p = 0; p < 2; ++p) {
            m.boxA[p] = peer(t, (size_t) NT * kW * MA); m.boxB[p] = peer(t, (size_t) NT * kW * S); m.boxC[p] = (uint32_t*) peer(t, (size_t) kUD * kUnitWords); m.boxD[p] = peer(t, (size_t) NT * kW * S); m.boxG[p] = peer(t, (size_t) NT * kW * MGT); m.boxT[p] = peer(t, (size_t) NT * kW * MT);
            m.x1[p] = ubox(t, (size_t) kUS * kUnitWords); m.q[p] = ubox(t, (size_t) kW * HT * HDIM / 2); m.xo[p] = ubox(t, (size_t) 2 * 128 * kUnitWords); m.z[p] = ubox(t, (size_t) 64 * kUnitWords); m.ar[p] = ubox(t, (size_t) 6 * kW * (RT / 32) * 16); m.as_[p] = ubox(t, (size_t) (FT ? FT / 32 : 1) * kUnitWords); m.planv[p] = ubox(t, (size_t) kPlan * 4); CK(cudaMemset(m.planv[p], 0, (size_t) kPlan * 16));
            m.sc[p] = box(t, (size_t) kW * kGroups * 128); m.agg1[p] = box(t, (size_t) kW * kUS * 32); m.agg2[p] = box(t, (size_t) kW * kUS * 32); m.aggG[p] = box(t, (size_t) kW * kUS * 32); m.cA[p] = box(t, kW * 32); m.cF[p] = box(t, kW * 32); m.rdy[p] = box(t, 2 * kW); m.egr[p] = ubox(t, (size_t) 192 * kUnitWords);
            ramD_[p][t] = ram<float>((size_t) (NX + 1) * kW * S * 4); ramC_[p][t] = ram<uint32_t>((size_t) kUS * kUnitWords * 4); ramR_[p][t] = ram<float>((size_t) kW * MR * 4); m.ramD[p] = ramD_[p][t]; m.ramC[p] = ramC_[p][t]; m.ramR[p] = ramR_[p][t];
        }
        m.h = box(t, (size_t) kW * 4 * S); m.hm = box(t, (size_t) kW * 4 * S); m.egk = box(t, (size_t) kW * 5 * S); m.tap = box(t, (size_t) 3 * kW * S); m.cst = box(t, (size_t) 4 * 16 * 2 * HDIM);
        for (int p = 0; p < 2; ++p) { m.boxI[p] = (uint32_t*) peer(t, (size_t) kW * IXH * 64); m.boxH[p] = (uint32_t*) peer(t, (size_t) 4 * NT * kW * 512); m.sel[p] = (uint32_t*) peer(t, (size_t) kW * TOPK); m.hist[p] = ubox(t, 4 * kW * 1024); m.cnt[p] = ubox(t, 16); m.here[p] = ubox(t, 16); for (uint32_t* z : {m.hist[p], m.cnt[p], m.here[p]}) CK(cudaMemset(z, 0, z == m.hist[p] ? 4 * kW * 1024 * 4 : 64)); }
        m.boxK = peer(t, (size_t) NT * kW * ND * HDIM); m.rdyK = box(t, ND * kW); m.tx = ubox(t, (size_t) 3 * kUS * kUnitWords); m.cx = ubox(t, (size_t) kUS * kUnitWords); ramQ_[t] = ram<float>((size_t) kW * kUS * 4); m.ramQ = ramQ_[t];
        m.capl = (int) ((o_.ctx / NT + 64) & ~(int64_t) 7); m.ixkey = ubox(t, (size_t) kW * m.capl); m.gkey = ubox(t, (size_t) kW * m.capl / 8); m.list = ubox(t, (size_t) kW * TOPK); m.cmask = (uint8_t*) ubox(t, (size_t) kW * m.capl / 32);
        uint8_t *ck[4], *ik[4]; uint32_t* iks[4]; for (int s = 0; s < 4; ++s) { const int64_t cap = o_.ctx / (s < 3 ? 2 : 1) + 16; ck[s] = (uint8_t*) vram(t, (size_t) cap * kRow); ik[s] = (uint8_t*) vram(t, (size_t) cap * 64); iks[s] = ubox(t, (size_t) cap); CK(cudaMemset(ck[s], 0, (size_t) cap * kRow)); CK(cudaMemset(ik[s], 0, (size_t) cap * 64)); }
        for (int l = 0; l < NLT; ++l) { LayerT& L = c.Lh[(size_t) l]; L.ring = (uint8_t*) vram(t, (size_t) kRing * kRow); const int s = kv_src_of(l); if (s >= 0) { const int i = s == 2 ? 0 : s == 8 ? 1 : s == 14 ? 2 : 3; L.ck = ck[i]; L.ik = ik[i]; L.iks = iks[i]; } }
        c.L = (LayerT*) put(t, c.Lh.data(), sizeof(LayerT) * NLT);
    }
    for (int t = 0; t < NT; ++t) for (int q = 0; q < NT; ++q) for (int p = 0; p < 2; ++p) { TrunkMem &m = card_[t].m, &o = card_[q].m; m.toA[p][q] = o.boxA[p] + (size_t) t * kW * MA; m.toB[p][q] = o.boxB[p] + (size_t) t * kW * S; m.toD[p][q] = o.boxD[p] + (size_t) t * kW * S; m.toG[p][q] = o.boxG[p] + (size_t) t * kW * MGT; m.toT[p][q] = o.boxT[p] + (size_t) t * kW * MT; m.toI[p][q] = o.boxI[p]; m.toH[p][q] = o.boxH[p]; m.toSel[p][q] = o.sel[p]; m.toK[q] = o.boxK + (size_t) t * kW * ND * HDIM; }
    for (int x = NT; x < NG; ++x) for (int p = 0; p < 2; ++p) { Card& c = card_[x]; c.hx[p] = ubox(x, (size_t) kUD * kUnitWords); c.ha[p] = ubox(x, (size_t) 6 * kW * (RX / 32) * 16); c.hs[p] = ubox(x, (size_t) (FX ? FX / 32 : 1) * kUnitWords); c.hp[p] = ubox(x, (size_t) kPlan * 4); CK(cudaMemset(c.hp[p], 0, (size_t) kPlan * 16)); }
    for (int x = NT; x < NG; ++x) { card_[x].X = (LayerX*) put(x, card_[x].Xh.data(), sizeof(LayerX) * NLT); float k[NLT]; for (int l = 0; l < NLT; ++l) k[l] = std::ldexp(1.f, l < NL ? kScaleF[l] : kScaleD); card_[x].kf = (float*) put(x, k, sizeof k); }
    ramE_ = ram<float>((size_t) kW * D * 4); for (int e = 0; e < 2; ++e) ramG_[e] = ram<uint32_t>((size_t) 192 * kUnitWords * 4); ramL_ = ram<float>((size_t) kW * VOCAB * 4, 0); plan_ = ram<PlanRec>((size_t) NLT * kPlan * sizeof(PlanRec), 0); abort_ = ram<uint32_t>(4096, 0); fail_ = abort_ + 512;
}
Engine::Engine(const Options& o) : o_(o) {
    pack.open(o.pack);
    for (int r = 0; r < NG; ++r) { Card& c = card_[r]; c.dev = o.gpus[r]; CK(cudaSetDevice(c.dev)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, c.dev)); if (r < NT ? p.major < 12 : p.major < 8) die("GPU %d (%s) cannot take rank %d", c.dev, p.name, r); c.blocks = p.multiProcessorCount; CK(cudaStreamCreateWithFlags(&c.run, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&c.up, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&c.down, cudaStreamNonBlocking)); }
    for (int a = 0; a < NT; ++a) for (int b = 0; b < NT; ++b) if (a != b) { CK(cudaSetDevice(card_[a].dev)); CK(cudaDeviceEnablePeerAccess(card_[b].dev, 0)); }
    load_dense(); mailboxes(); if (o.chunk) reader_ = std::make_unique<Reader>(*this, o.chunk, o.places);
    int n = o.slots ? o.slots : 1 << 30;
    if (!o.slots) for (int r = 0; r < NG; ++r) { CK(cudaSetDevice(card_[r].dev)); size_t f, t; CK(cudaMemGetInfo(&f, &t)); n = std::min(n, (int) ((f - ((size_t) o.reserve_mib << 20)) / (slice_bytes(rows_of(r)) + 4))); }
    slots_ = n; for (int r = 0; r < NG; ++r) { card_[r].pool = (uint8_t*) vram(r, slice_bytes(rows_of(r)) * (size_t) n); card_[r].ready = (uint32_t*) vram(r, (size_t) n * 4); CK(cudaMemset(card_[r].ready, 0, (size_t) n * 4)); }
    for (int r = 0; r < NG; ++r) { CK(cudaSetDevice(card_[r].dev)); size_t f, t; CK(cudaMemGetInfo(&f, &t)); info("GPU %d: rank %d, %.2f GB of its own, %d expert slots (%.2f GB), %.0f MiB free", card_[r].dev, r, card_[r].used / 1e9 - slice_bytes(rows_of(r)) * (double) n / 1e9, n, slice_bytes(rows_of(r)) * (double) n / 1e9, f / 1048576.0); }
    // rotary frequencies as the reference computes them, in FP32
    for (int i = 0; i < 32; ++i) { f_plain_[i] = 1.0f / std::pow(10000.0f, (float) (2 * i) / 64.0f); const float f = 1.0f / std::pow(160000.0f, (float) (2 * i) / 64.0f);
        auto cd = [](double r) { return 64 * std::log(65536 / (r * 2 * M_PI)) / (2 * std::log(160000.0)); }; const double lo = std::max(std::floor(cd(32)), 0.0), hi = std::min(std::ceil(cd(1)), 63.0); const float ramp = std::clamp(((float) i - (float) lo) / (float) std::max(hi - lo, 1e-3), 0.f, 1.f), sm = 1 - ramp; f_comp_[i] = f / 16 * (1 - sm) + f * sm; }
    if (o.remember_gib > 0) { keep_bytes = (size_t) (o.remember_gib * 1073741824.0); void* p; CK(cudaHostAlloc(&p, keep_bytes, cudaHostAllocPortable)); keep = (uint8_t*) p; }      // (before the experts fill the RAM: page-locking then takes minutes)
    eng_ = std::make_unique<Engram>(pack); if (o.crew > 0) crew_ = std::make_unique<Crew>(o.crew); cache_ = std::make_unique<Cache>(*this, o);
}
Engine::~Engine() { crew_.reset(); cache_.reset(); }
std::vector<float> Engine::peek(int r, const float* p, size_t n) { std::vector<float> v(n); CK(cudaSetDevice(card_[r].dev)); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }

void Engine::profile(bool on) {
    prof_ = on; for (int r = 0; r < NG; ++r) { Card& c = card_[r]; CK(cudaSetDevice(c.dev)); if (!c.prof) c.prof = (uint32_t*) vram(r, (size_t) c.blocks * kProf * 4); CK(cudaMemset(c.prof, 0, (size_t) c.blocks * kProf * 4)); }
}
std::string Engine::profile_text(int windows) {
    static const char* T[] = {"merge", "small: input", "small", "query: input", "query", "score", "outa: input", "outa", "outb: input", "outb", "merge2", "routes: input", "routes", "gate: input", "gate: shared", "gate: plan", "gate: routed", "", "down", "head merge", "head", "n-gram", "blend: input", "blend"}; static const char* H[] = {"input", "plan", "", "gate", "", "down", "shared"};
    std::string o; char b[256];
    for (int r : {0, NT}) { Card& c = card_[r]; const int nb = r < NT ? c.blocks - 1 : c.blocks; std::vector<uint32_t> v((size_t) c.blocks * kProf); CK(cudaSetDevice(c.dev)); CK(cudaMemcpy(v.data(), c.prof, v.size() * 4, cudaMemcpyDeviceToHost)); const double mhz = r < NT ? 2750 : 1850; double tot = 0; std::snprintf(b, sizeof b, "  GPU %d, us a layer, mean [least-most] of the cores:", c.dev); o += b;
        for (int i = 0; i < (r < NT ? 24 : 7); ++i) { const char* n = r < NT ? T[i] : H[i]; if (!*n) continue; const bool once = r < NT && (i == 19 || i == 20); double s = 0, lo = 1e30, hi = 0; for (int k = 0; k < nb; ++k) { const double x = v[(size_t) k * kProf + i] / mhz / windows / (once ? 1 : NL); s += x / nb; lo = std::min(lo, x); hi = std::max(hi, x); } if (!once) tot += s; std::snprintf(b, sizeof b, " %s %.1f [%.0f-%.0f],", n, s, lo, hi); o += b; } std::snprintf(b, sizeof b, " a layer %.1f\n", tot); o += b; }
    return o;
}
// twenty seconds without a word: ends every wait on the cards, so that they can be used again, and says where they stood
void Engine::give_up(const char* where, int l) {
    if (l > 0) cache_->report(plan_ + (size_t) (l - 1) * kPlan);
    for (int t = 0; t < NT && l < NL; ++t) { const TrunkMem& m = card_[t].m; const int W = std::max(1, prevW_), par = l & 1; auto miss = [&](const void* p, size_t words, size_t stride, int n) { std::vector<uint32_t> v(words); std::string s; CK(cudaSetDevice(card_[t].dev)); for (int i = 0; i < n; ++i) { CK(cudaMemcpyAsync(v.data(), (const uint32_t*) p + (size_t) i * stride, words * 4, cudaMemcpyDeviceToHost, card_[t].down)); CK(cudaStreamSynchronize(card_[t].down)); size_t c = 0; for (uint32_t x : v) c += x == kEmpty; s += " " + std::to_string(c); } return s; }; (void) W;
        for (int p : {par, par ^ 1}) info("rank %d, mailboxes %d, empty words by source and token: A%s | B%s | D%s | x1%s | q%s | sc%s | xo%s | z%s | cA%s cF%s rdy%s | C%s", t, p, miss(m.boxA[p], 1820, MA, 32).c_str(), miss(m.boxB[p], S, S, 32).c_str(), miss(m.boxD[p], S, S, 32).c_str(), miss(m.x1[p], (size_t) kUS * kUnitWords, 0, 1).c_str(), miss(m.q[p], 4096, 4096, 8).c_str(), miss(m.sc[p], (size_t) kGroups * 128, (size_t) kGroups * 128, 8).c_str(), miss(m.xo[p], (size_t) 256 * kUnitWords, 0, 1).c_str(), miss(m.z[p], (size_t) 64 * kUnitWords, 0, 1).c_str(), miss(m.cA[p], 24, 32, 8).c_str(), miss(m.cF[p], 24, 32, 8).c_str(), miss(m.rdy[p], 1, 1, 16).c_str(), miss(m.boxC[p], (size_t) kUD * kUnitWords, 0, 1).c_str()); }
    if (l > 0) for (int r = 0; r < NG; ++r) {      // the last layer's activations: empty words of every pair, and of the shared expert's units
        Card& c = card_[r]; const int p = (l - 1) & 1, u = (r < NT ? RT : RX) / 32; const uint32_t *ar = r < NT ? c.m.ar[p] : c.ha[p], *as = r < NT ? c.m.as_[p] : c.hs[p]; std::string s; std::vector<uint32_t> v((size_t) 6 * kW * u * 16); CK(cudaSetDevice(c.dev)); CK(cudaMemcpyAsync(v.data(), ar, v.size() * 4, cudaMemcpyDeviceToHost, c.down)); CK(cudaStreamSynchronize(c.down));
        const PlanRec& q0 = plan_[(size_t) (l - 1) * kPlan]; const int np = (int) (r < NT ? q0.b >> 8 & 255u : q0.b & 255u); for (int k = 0; k < np; ++k) { int n = 0; std::string w; for (int i = 0; i < u * 16; ++i) if (v[(size_t) (k * u * 16 + i)] == kEmpty) { ++n; if (n < 6) w += "," + std::to_string(i); } s += " " + std::to_string(n) + (n ? "(" + w.substr(1) + ")" : ""); }
        const int f = (r < NT ? FT : FX) / 32; v.resize((size_t) f * kUnitWords); if (f) { CK(cudaMemcpyAsync(v.data(), as, v.size() * 4, cudaMemcpyDeviceToHost, c.down)); CK(cudaStreamSynchronize(c.down)); s += " | shared:"; for (int k = 0; k < f; ++k) for (int w = 0; w < 2; ++w) { int n = 0; for (int i = 0; i < 16; ++i) n += v[(size_t) (k * kUnitWords + w * 16 + i)] == kEmpty; s += (w ? "/" : " ") + std::to_string(n); } } info("rank %d, activations missing by pair:%s", r, s.c_str()); }
    *(volatile uint32_t*) abort_ = 1; std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (int r = 0; r < NG; ++r) { std::string o; for (int b = 0; b < 40; ++b) { char c[16]; std::snprintf(c, sizeof c, " %x", ((volatile uint32_t*) fail_)[1 + r * 40 + b]); o += c; } info("rank %d, stages by core:%s", r, o.c_str()); }
    die("no answer while waiting for %s of layer %d", where, l);
}
// tests: the CPU's part of a layer against plain arithmetic with the weights as they are on disk
template <class Ex, class Pair> static void check_part(const Pack& pack, int l, int W, const Ex* ex, int ne, const Pair* pr, const uint32_t* const x[NT], float* const o[NT], const float* rs, float kf) {
    static int told = 0; std::vector<std::vector<float>> in((size_t) W, std::vector<float>(D)), got((size_t) W, std::vector<float>(D)); for (int w = 0; w < W; ++w) for (int i = 0; i < D; ++i) { const uint16_t* h = (const uint16_t*) (x[i / S] + (size_t) (i % S / 32) * 16 * kW + w * 16); in[(size_t) w][(size_t) i] = _cvtsh_ss(h[unit_place(i % 32)]) / kf; got[(size_t) w][(size_t) i] = o[i / S][(size_t) w * S + i % S]; }
    std::vector<std::vector<double>> y((size_t) W, std::vector<double>(D, 0.)); static const float V[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; auto val = [&](const std::vector<uint8_t>& m, int C, int i, int j) { const uint8_t* q = &m[((size_t) i * (C / 32) + j / 32) * 17]; const int k = j % 32, c = k < 16 ? q[1 + k] & 15 : q[1 + k - 16] >> 4; return (c & 8 ? -1.f : 1.f) * V[c & 7] * std::ldexp(1.f, q[0] - 127); };
    for (int e = 0; e < ne; ++e) if (ex[e].p.cpu) { const std::string P = Engine::prefix(l) + "ffn.experts." + std::to_string(pr[ex[e].i0].e) + ".w"; std::vector<uint8_t> w1 = pack.read(P + "1.weight"), w2 = pack.read(P + "2.weight"), w3 = pack.read(P + "3.weight");
        for (int i = ex[e].i0; i < ex[e].i1; ++i) { const int w = pr[i].w; std::vector<double> a(NT * RT); parallel(NT * RT, 12, [&](int r) { double g = 0, u = 0; for (int j = 0; j < D; ++j) { g += (double) val(w1, D, r, j) * in[(size_t) w][(size_t) j]; u += (double) val(w3, D, r, j) * in[(size_t) w][(size_t) j]; } g = std::min(g * rs[w], 10.); u = std::clamp(u * rs[w], -10., 10.); a[(size_t) r] = g / (1 + std::exp(-g)) * u * pr[i].g; }); parallel(D, 12, [&](int d) { double s = 0; for (int r = 0; r < NT * RT; ++r) s += val(w2, FF, d, r) * a[(size_t) r]; y[(size_t) w][(size_t) d] += s; }); } }
    for (int w = 0; w < W; ++w) { double d = 0, q = 0; for (int i = 0; i < D; ++i) { d += (got[(size_t) w][(size_t) i] - y[(size_t) w][(size_t) i]) * (got[(size_t) w][(size_t) i] - y[(size_t) w][(size_t) i]); q += y[(size_t) w][(size_t) i] * y[(size_t) w][(size_t) i]; } if (++told < 400) std::printf("crew: layer %d token %d of %d: error %.1e of %.1e\n", l, w, W, std::sqrt(d), std::sqrt(q)); }
}
// one layer's routing: the four cards' partial sums, the picks, and the plan every card reads
void Engine::conduct(int l, int W, uint32_t tag, WindowStats& st) {
    const int par = (l + flip_) & 1, ne_ = experts_of(l), np_ = picks_of(l); const bool guess = l + 1 < NL; alignas(32) float lg[kW][NE], gs[kW][NE]; float rs[kW]; const __m256i none = _mm256_set1_epi32(-1); uint64_t spins = 0;
    double since = 0;
    auto check = [&] { if ((++spins & 0xffff) == 0) { const double t = now_us(); if (since == 0) since = t; else if (t - since > 2e7) give_up("the routing words", l); } _mm_pause(); };
    auto wait8 = [&](const float* p) { __m256i v; for (;;) { v = _mm256_load_si256((const __m256i*) p); if (_mm256_testz_si256(_mm256_cmpeq_epi32(v, none), _mm256_set1_epi32(-1))) return _mm256_castsi256_ps(v); check(); } };
    { volatile const uint32_t* u = (volatile const uint32_t*) ramR_[par][0]; while (*u == kEmpty) check(); } const double ta = now_us();
    for (int w = 0; w < W; ++w) {
        const float* r[NT]; for (int t = 0; t < NT; ++t) r[t] = ramR_[par][t] + (size_t) w * MR;
        float ss = 0; for (int t = 0; t < NT; ++t) for (int i = 0; i < S / 32; i += 8) { alignas(32) float q[8]; _mm256_store_ps(q, wait8(r[t] + R_SSX + i)); for (float x : q) ss += x; } rs[w] = 1.f / std::sqrt(ss / D + 1e-20f); const __m256 z = _mm256_set1_ps(rs[w]);
        for (int i = 0; i < ne_; i += 8) { const __m256 a = wait8(r[0] + i), b = wait8(r[1] + i), c = wait8(r[2] + i), d = wait8(r[3] + i); _mm256_store_ps(lg[w] + i, _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)), z)); }
        if (guess) for (int i = 0; i < NE; i += 8) { const __m256 a = wait8(r[0] + R_NEXT + i), b = wait8(r[1] + R_NEXT + i), c = wait8(r[2] + R_NEXT + i), d = wait8(r[3] + R_NEXT + i); _mm256_store_ps(gs[w] + i, _mm256_mul_ps(_mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d)), z)); }
        for (int t = 0; t < NT; ++t) for (int i = 0; i < (guess ? 2 * NE : ne_); i += 8) _mm256_store_si256((__m256i*) (ramR_[par][t] + (size_t) w * MR + i), none);
        for (int t = 0; t < NT; ++t) for (int i = 0; i < S / 32; i += 8) _mm256_store_si256((__m256i*) (ramR_[par][t] + (size_t) w * MR + R_SSX + i), none);
    }
    const double tb = now_us();
    struct Pair { int e, w; float g; } pr[kW * NP]; int n = 0;
    for (int w = 0; w < W; ++w) { const Pick p = route(lg[w], bias_[l].data(), ne_, np_); for (int i = 0; i < np_; ++i) pr[n++] = {p.e[i], w, p.w[i]}; }
    if (W > 1) std::sort(pr, pr + n, [](const Pair& a, const Pair& b) { return a.e != b.e ? a.e < b.e : a.w < b.w; });
    struct Ex { int i0, i1; Cache::Place p; } ex[kW * NP]; int ne = 0, nc = 0; for (int i = 0; i < n;) { int j = i + 1; while (j < n && pr[j].e == pr[i].e) ++j; ex[ne] = {i, j, cache_->want(l, pr[i].e, j - i, crew_ && nc < Crew::kMost && !(dbg_ & 64u))}; nc += ex[ne++].p.cpu; i = j; }
    cache_->flush(); PlanRec* out = plan_ + (size_t) l * kPlan; const uint32_t tg = tag + (uint32_t) l; int x = 0, k = 0; float wt[6 * kW];
    auto store = [&](int at, uint32_t a, uint32_t b) { _mm_store_si128((__m128i*) (out + at), _mm_setr_epi32((int) tg, (int) a, (int) b, (int) plan_check(tg, a, b))); }; auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    std::memset(wt, 0, sizeof wt); int k3 = 0; for (int late = 0; late < 3; ++late) for (int e = 0; e < ne; ++e) if ((ex[e].p.cpu ? 2 : ex[e].p.wait ? 1 : 0) == late) {      // those of the CPU last
        if (late < 2) k3 += ex[e].i1 - ex[e].i0;
        uint32_t mask = 0; const int first = k; for (int i = ex[e].i0; i < ex[e].i1; ++i, ++k) { mask |= 1u << pr[i].w; wt[k] = pr[i].g; } store(1 + x++, (uint32_t) ex[e].p.slot | (late ? 1u << 15 : 0u) | (2 * ex[e].p.gen) << 16, (uint32_t) first << 8 | mask); }
    for (; x < 6 * W; ++x) store(1 + x, 0, 0);
    for (int i = 0; i < 3 * W; ++i) store(1 + 6 * W + i, bits(wt[2 * i]), bits(wt[2 * i + 1]));
    for (int i = 0; i < W; i += 2) store(1 + 9 * W + i / 2, bits(rs[i]), bits(i + 1 < W ? rs[i + 1] : 0.f));
    store(0, (uint32_t) ne | (uint32_t) (ne - nc) << 8 | (nc ? 1u << 16 : 0u), (uint32_t) n | (uint32_t) k3 << 8);
    if (nc) {      // the CPU's part: the trunk cards' rows of the experts they have no time to fetch
        Crew::Expert c[Crew::kMost]; int q = 0; for (int e = 0; e < ne; ++e) if (ex[e].p.cpu) { Crew::Expert& y = c[q++]; y.mask = 0; for (int i = ex[e].i0; i < ex[e].i1; ++i) { y.mask |= 1u << pr[i].w; y.g[pr[i].w] = pr[i].g; } cache_->trunk_part(l * NE + pr[ex[e].i0].e, y.part); }
        const uint32_t* x[NT]; float* o[NT]; for (int t = 0; t < NT; ++t) { x[t] = ramC_[par][t]; o[t] = ramD_[par][t] + (size_t) NX * kW * S; } crew_->start(c, nc, W, x, std::ldexp(1.f, l < NL ? kScaleF[l] : kScaleD), rs, o); st.cpu += nc;
        if (dbg_ & 32u) { static float* hold[NT] = {}; for (float*& h : hold) if (!h) h = (float*) aligned_alloc(64, (size_t) kW * S * 4); static uint32_t* xs[NT] = {}; for (uint32_t*& h : xs) if (!h) h = (uint32_t*) aligned_alloc(64, (size_t) kUS * kUnitWords * 4); crew_->wait(); crew_->start(c, nc, W, x, std::ldexp(1.f, l < NL ? kScaleF[l] : kScaleD), rs, hold); for (int t = 0; t < NT; ++t) std::memcpy(xs[t], x[t], (size_t) kUS * kUnitWords * 4); crew_->wait(); check_part(pack, l, W, ex, ne, pr, xs, hold, rs, std::ldexp(1.f, l < NL ? kScaleF[l] : kScaleD)); }
    }
    st.at[l][0] = ta; st.at[l][1] = tb; st.at[l][2] = now_us(); st.t_in += tb - ta; st.t_plan += now_us() - tb;
    st.distinct += ne; for (int x = 0; x < ne; ++x) st.misses += ex[x].p.miss;
    if (guess) cache_->guess(l + 1, W, gs, bias_[l + 1].data()); else cache_->step();
}
WindowStats Engine::window(const int32_t* tok, int W, int64_t pos, const float** logits, int l0, int l1, int nctx) {
    WindowStats st; const double t0 = now_us(); const bool drafts = l0 >= NL; const int first = flip_, p0 = first & 1; flip_ = (p0 + l0) & 1;      // (flip_ holds the mailboxes the window's first layer uses, then what makes layer l use (l + flip_) & 1)
    if (prevW_ > W) for (int t = 0; t < NT; ++t) std::memset(ramC_[p0 ^ 1][t], 0xff, (size_t) kUS * kUnitWords * 4);     // (the first layer empties these for its own tokens only)
    tag_ += 64; cache_->begin(); if (!drafts) { hist_.resize((size_t) pos); hist_.insert(hist_.end(), tok, tok + W); }
    for (int w = 0; w < W; ++w) { float* o = ramE_ + (size_t) w * D; const uint16_t* e = embed_.data() + (size_t) tok[w] * D; for (int i = 0; i < D; i += 8) _mm256_store_ps(o + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (e + i))), 16))); }
    if (!drafts) eng_->issue(hist_, pos, W, ramG_);
    uint64_t copy = 0; for (int l = l0; l < std::min(l1, NL); ++l) { if (is_ix_src(l) && (pos + W) / ratio_of(l) > TOPK) chose_ ^= 1; copy |= (uint64_t) chose_ << l; }
    Window a{}; a.copy = copy; a.W = W; a.Wp = prevW_; a.Wl = prevL_; a.l0 = l0; a.l1 = l1; a.pos = pos; a.tag = tag_; a.want = logits && (l1 == NL || l1 == NLT) ? 1u : 0u; a.flip = flip_; a.nctx = nctx; a.ctx_left = ctx_left_; a.plan = plan_; for (int p = 0; p < 2; ++p) for (int t = 0; t < NT; ++t) a.ramC[p][t] = ramC_[p][t]; a.ramE = ramE_; a.ramG[0] = ramG_[0]; a.ramG[1] = ramG_[1]; a.ramL = ramL_; a.abort_ = abort_; a.fail = fail_; a.head_f = head_f_; a.dbg = dbg_; a.kh = std::ldexp(1.f, drafts ? kScaleDH : kScaleH); a.eg_f = std::ldexp(1.f, -kScaleG);
    auto rope = [](float (*o)[2], const float* f, int64_t p) { for (int i = 0; i < 32; ++i) { const float g = (float) p * f[i]; o[i][0] = (float) std::cos((double) g); o[i][1] = (float) std::sin((double) g); } };
    for (int w = 0; w < W; ++w) { const int64_t p = pos + w; rope(a.rope[0][w], f_plain_, p); rope(a.rope[1][w], f_comp_, p); rope(a.rope_src[w], f_comp_, p > 0 ? p - 1 : 0); } for (int w = 0; w < nctx; ++w) rope(a.rope_ctx[w], f_plain_, pos - nctx + w);
    const bool tr = !trace_.empty(); std::vector<double> seen[NG]; std::atomic<bool> over{false}; std::thread echo;
    if (tr) { for (int r = 0; r < NG; ++r) { Card& c = card_[r]; if (!c.ev) { c.ev = (uint64_t*) vram(r, ((NL + 1) * kEv + 1 + 2 * 6000) * 8); c.ping = ram<uint32_t>(256, 0); } c.ping[0] = 0; }
        echo = std::thread([&] { uint32_t last[NG] = {}; while (!over) for (int r = 0; r < NG; ++r) { const uint32_t v = card_[r].ping[0]; if (v != last[r]) { last[r] = v; if (!(v >> 31)) seen[r].push_back(now_us()); card_[r].ping[16] = v; } } }); }
    for (int t = 0; t < NT; ++t) { Card& c = card_[t]; a.ev = tr ? c.ev : nullptr; a.ping = (uint32_t*) c.ping; a.me = t; a.L = c.L; a.pool = c.pool; a.slot = slice_bytes(RT); a.ready = c.ready; a.head = c.head; a.onorm = drafts ? c.dnorm : c.onorm; a.conf = drafts ? c.conf : nullptr; a.m = c.m; a.prof = prof_ ? c.prof : nullptr; CK(cudaSetDevice(c.dev)); launch_trunk(a, c.blocks, c.run); }
    HelperWindow h{}; h.flip = flip_; h.W = W; h.Wp = prevW_; h.l0 = l0; h.l1 = l1; h.tag = tag_; h.plan = plan_; h.abort_ = abort_; h.fail = fail_; h.slot = slice_bytes(RX); 
    if (l1 > l0) for (int x = NT; x < NG; ++x) { Card& c = card_[x]; h.ev = tr ? c.ev : nullptr; h.ping = (uint32_t*) c.ping; h.me = x; h.pool = c.pool; h.ready = c.ready; for (int p = 0; p < 2; ++p) { for (int t = 0; t < NT; ++t) { h.ramC[p][t] = ramC_[p][t]; h.ramD[p][t] = ramD_[p][t] + (size_t) (x - NT) * kW * S; } h.x[p] = c.hx[p]; h.ar[p] = c.ha[p]; h.as_[p] = c.hs[p]; h.planv[p] = c.hp[p]; } h.L = c.X; h.kf = c.kf; h.dbg = dbg_; h.prof = prof_ ? c.prof : nullptr; CK(cudaSetDevice(c.dev)); launch_helper(h, c.blocks, c.run); }
    st.t_layer[0] = now_us() - t0;
    if (!drafts) cache_->quiet(false); if (crew_) crew_->rest(false);
    for (int l = l0; l < l1; ++l) { conduct(l, W, tag_, st); st.t_layer[l + 1] = now_us() - t0; }
    if (!drafts) cache_->quiet(true); if (crew_) crew_->wait();      // (its last part may be for nobody: a window without logits)
    for (int r = 0; r < NG; ++r) { CK(cudaSetDevice(card_[r].dev)); cudaError_t e; const double s = now_us(); while ((e = cudaStreamQuery(card_[r].run)) == cudaErrorNotReady) { _mm_pause(); if (now_us() - s > 2e7) give_up("the end", l1); } CK(e); }
    st.us = now_us() - t0;
    if (tr) {      // every event on the CPU's clock: the round trip with the least delay sets a card's offset
        over = true; echo.join(); std::FILE* f = std::fopen(trace_.c_str(), "w"); for (int l = l0; l < l1; ++l) std::fprintf(f, "cpu %d %.2f %.2f %.2f\n", l, st.at[l][0] - t0, st.at[l][1] - t0, st.at[l][2] - t0);
        for (int r = 0; r < NG; ++r) { std::vector<uint64_t> v((NL + 1) * kEv + 1 + 2 * 6000); CK(cudaSetDevice(card_[r].dev)); CK(cudaMemcpy(v.data(), card_[r].ev, v.size() * 8, cudaMemcpyDeviceToHost)); double best = 1e30, off = 0; for (int i = 0; i < 8 && i < (int) seen[r].size(); ++i) { const double a0 = v[NL * kEv + 2 * i] / 1e3, a1 = v[NL * kEv + 2 * i + 1] / 1e3; if (a1 - a0 < best) { best = a1 - a0; off = seen[r][(size_t) i] - (a0 + a1) / 2; } }
            std::fprintf(f, "clock %d %d round %.2f\n", r, card_[r].dev, best); for (int l = l0; l < l1; ++l) { std::fprintf(f, "gpu %d %d", r, l); for (int i = 0; i < 12; ++i) std::fprintf(f, " %.2f", v[(size_t) l * kEv + i] / 1e3 + off - t0); std::fprintf(f, "\n"); }
            if (r < NT) { const uint64_t* o = v.data() + (NL + 1) * kEv; for (uint64_t i = 0; i < o[0] && i < 6000; ++i) std::fprintf(f, "echo %d %.2f %.2f\n", r, o[1 + 2 * i] / 1e3 + off - t0, o[2 + 2 * i] / 1e3); } }
        cache_->loads_since(t0, f); std::fclose(f); trace_.clear();
    } std::memset(ramE_, 0xff, (size_t) W * D * 4); eng_->finish(); for (uint32_t* g : ramG_) std::memset(g, 0xff, (size_t) 192 * kUnitWords * 4);
    const int next = (l1 + flip_) & 1; if (a.want & 1u) for (int t = 0; t < NT; ++t) for (int u = 0; u < kUS; ++u) std::memset(ramC_[next][t] + (size_t) u * kUnitWords, 0xff, (size_t) W * 64);      // the head's input
    if (static bool told = false; !told) { told = true; for (int r : {0, NT}) { CK(cudaSetDevice(card_[r].dev)); size_t f, t; CK(cudaMemGetInfo(&f, &t)); info("GPU %d: %.0f MiB free after the first window", card_[r].dev, f / 1048576.0); } }
    if (l1 > l0) { prevW_ = W; prevL_ = a.want & 1u ? 0 : l1; } flip_ = next; ctx_left_ = nctx > 0; if (logits) *logits = ramL_; cache_->end(); return st;
}
void Engine::image(uint8_t* p, bool save) {
    for (int t = 0; t < (save ? 1 : NT); ++t) { CK(cudaSetDevice(card_[t].dev)); for (int l = 0; l < NLT; ++l) { uint8_t *r = card_[t].Lh[(size_t) l].ring, *h = p + (size_t) l * kRing * kRow; CK(save ? cudaMemcpyAsync(h, r, (size_t) kRing * kRow, cudaMemcpyDeviceToHost, card_[t].run) : cudaMemcpyAsync(r, h, (size_t) kRing * kRow, cudaMemcpyHostToDevice, card_[t].run)); } }
    for (int t = 0; t < (save ? 1 : NT); ++t) { CK(cudaSetDevice(card_[t].dev)); CK(cudaStreamSynchronize(card_[t].run)); }
}
void Engine::rows(int64_t n, const std::vector<uint8_t*>& slabs, size_t slab, bool save) {
    for (int t = 0; t < (save ? 1 : NT); ++t) {
        CK(cudaSetDevice(card_[t].dev)); size_t at = 0;
        for (int l : {2, 8, 14, 20}) { const LayerT& L = card_[t].Lh[(size_t) l]; const size_t m = (size_t) (n / ratio_of(l)); struct { uint8_t* p; size_t n; } parts[3] = {{L.ck, m * kRow}, {L.ik, m * 64}, {(uint8_t*) L.iks, m * 4}};
            for (auto& q : parts) for (size_t i = 0; i < q.n;) { const size_t k = std::min(q.n - i, slab - at % slab); uint8_t* h = slabs[at / slab] + at % slab; CK(save ? cudaMemcpyAsync(h, q.p + i, k, cudaMemcpyDeviceToHost, card_[t].run) : cudaMemcpyAsync(q.p + i, h, k, cudaMemcpyHostToDevice, card_[t].run)); i += k; at += k; } }
    }
    for (int t = 0; t < (save ? 1 : NT); ++t) { CK(cudaSetDevice(card_[t].dev)); CK(cudaStreamSynchronize(card_[t].run)); }
}
float largest(const float* v) { __m256 m[4]; for (auto& x : m) x = _mm256_set1_ps(-1e30f); for (int k = 0; k < VOCAB; k += 32) for (int j = 0; j < 4; ++j) m[j] = _mm256_max_ps(m[j], _mm256_loadu_ps(v + k + 8 * j)); alignas(32) float q[8]; _mm256_store_ps(q, _mm256_max_ps(_mm256_max_ps(m[0], m[1]), _mm256_max_ps(m[2], m[3]))); return *std::max_element(q, q + 8); }
// the drafter's block: `next`, then noise.  Its logits get the bigram head's bias one token after the other; only words within reach of the best are looked at
WindowStats Engine::draft(int32_t next, int64_t pos, int nctx, int32_t out[KD], float conf[KD], const float** logits) {
    const int32_t tok[KD] = {next < 0 ? 0 : next, 128799, 128799, 128799, 128799}; const float* lg = nullptr;
    if (next < 0) return window(tok, 1, pos, nullptr, NL, NL, nctx);      // the context alone, as while reading a prompt
    const WindowStats st = window(tok, KD, pos, &lg, NL, NLT, nctx); if (logits) *logits = lg;
    std::vector<int> cand[KD]; pool().run(KD, [&](int i) { const float* v = lg + (size_t) i * VOCAB; const __m256 lim = _mm256_set1_ps(largest(v) - 9.f); std::vector<int>& c = cand[i]; for (int k = 0; k < VOCAB && c.size() < 4096; k += 8) if (int b = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(v + k), lim, _CMP_GE_OQ))) for (; b; b &= b - 1) c.push_back(k + __builtin_ctz((unsigned) b)); });
    auto wide = [](const uint16_t* p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) p)), 16)); }; auto total = [](__m256 v) { alignas(32) float q[8]; _mm256_store_ps(q, v); return ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7])); };
    int32_t prev = next;
    for (int i = 0; i < KD; ++i) {
        const uint16_t* e = &mk_embed_[(size_t) prev * 256]; __m256 ev[32]; for (int k = 0; k < 32; ++k) ev[k] = wide(e + 8 * k);
        float c = 0; for (int t = 0; t < NT; ++t) for (int u = 0; u < kUS; ++u) { volatile float* q = ramQ_[t] + i * kUS + u; c += *q; uint32_t x = kEmpty; std::memcpy((void*) q, &x, 4); } { __m256 s = _mm256_setzero_ps(); for (int k = 0; k < 32; ++k) s = _mm256_fmadd_ps(ev[k], _mm256_loadu_ps(&conf_mk_[(size_t) k * 8]), s); c += total(s); } conf[i] = 1.f / (1.f + std::exp(-c));
        float best = -1e30f; int32_t arg = 0; for (int v : cand[i]) { const uint16_t* h = &mk_head_[(size_t) v * 256]; __m256 s = _mm256_setzero_ps(); for (int k = 0; k < 32; ++k) s = _mm256_fmadd_ps(ev[k], wide(h + 8 * k), s); const float x = lg[(size_t) i * VOCAB + v] + total(s); if (x > best) { best = x; arg = v; } } out[i] = prev = arg;
    }
    return st;
}
}  // namespace octo
