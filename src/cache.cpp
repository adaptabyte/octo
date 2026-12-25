// cache.cpp - see cache.hpp.
#include "cache.hpp"
#include "engine.hpp"
#include "route.hpp"
#include <algorithm>
#include <cuda.h>
#include <sys/mman.h>
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) octo::die("%s: driver error %d", #x, (int) r_); } while (0)
namespace octo {
void Cache::read_expert(int id, int rt, int rh) {      // a part without a place is left out
    thread_local std::vector<uint8_t> w[3]; const std::string P = Engine::prefix(id / NE) + "ffn.experts." + std::to_string(id % NE) + ".w"; uint8_t* o[NG]; for (int g = 0; g < NG; ++g) { const int r = kind(g) ? rh : rt; o[g] = r < 0 ? nullptr : ram(g, r); }
    for (int i = 0; i < 3; ++i) { const std::string n = P + std::to_string(i + 1) + ".weight"; w[i].resize(e_.pack.at(n).bytes); e_.pack.read(n, w[i].data()); }
    slice_expert(w[0].data(), w[1].data(), w[2].data(), o);
}
Cache::Cache(Engine& e, const Options& o) : e_(e), lazy_(o.lazy) {
    const size_t n = (size_t) e.slots(); vslot_.assign(kExperts, -1); for (auto& r : rslot_) r.assign(kExperts, -1); owner_.assign(n, -1); gen_.assign(n, 0); used_.assign(n, 0); seq_.assign(n, 0); guessed_.assign(n, 0); going_.assign(n, 0); half_.assign(n, 0); prev_.assign(n, -1); next_.assign(n, -1); in_.assign(n, 2); head_[0] = head_[1] = tail_[0] = tail_[1] = -1; for (size_t i = 0; i < n; ++i) link((int) i); uq_.resize(kQ); bq_.resize(kQ); sent_.assign(kQ, 0); land_.assign((size_t) kQ * NG, 0); uses_.assign(kExperts, 0);
    { void* p; CK(cudaHostAlloc(&p, 4096, cudaHostAllocPortable | cudaHostAllocMapped)); std::memset(p, 0, 4096); landed_ = (volatile uint32_t*) p; }
    // leave the rest of the machine 25 GiB: with less, page-locking brings it to a standstill
    double gib = o.ram_gib; if (std::FILE* f = std::fopen("/proc/meminfo", "r")) { char l[128]; double kb; while (std::fgets(l, sizeof l, f)) if (std::sscanf(l, "MemAvailable: %lf", &kb) == 1 && kb / 1048576 - gib < 25) { gib = std::max(1.0, kb / 1048576 - 25); info("only %.0f GiB of RAM are free: taking %.0f for the experts", kb / 1048576, gib); } std::fclose(f); }
    // the helpers' part needs places for what does not lie in VRAM and some to spare; the trunk cards' gets the rest
    const double bytes = gib * 1073741824.0, bt = NT * (double) slice_bytes(RT), bh = NX * (double) slice_bytes(RX); ram_slots_[1] = lazy_ ? std::min(kReal, (int) (bytes / (bt + bh))) : std::min(kReal, kReal - (int) n + 200); ram_slots_[0] = std::min(kReal, (int) ((bytes - ram_slots_[1] * bh) / bt));
    if (!lazy_ && ram_slots_[0] + (int) n < kReal + 300) die("%.0f GiB of RAM and %d slots do not hold all experts", gib, (int) n);
    const double t0 = now_us();
    parallel(NG, NG, [&](int g) {
        const size_t b = slice_bytes(rows_of(g)) * (size_t) ram_slots_[kind(g)]; void* p; CK(cudaSetDevice(e.card_[g].dev)); CK(cudaHostAlloc(&p, b, 0)); ram_[g] = (uint8_t*) p; });      // (the driver's own pages: the copy engines read registered user pages a quarter slower)
    info("page-locked RAM for the trunk cards' part of %d experts and the helpers' of %d (%.1f GiB), %.0f s", ram_slots_[0], ram_slots_[1], (ram_slots_[0] * bt + ram_slots_[1] * bh) / 1073741824.0, (now_us() - t0) / 1e6);
    for (int g = 0; g < NG; ++g) lanes_[g].th = std::thread([this, g] { lane(g); });
    for (int c = 0; c < 2; ++c) for (int r = ram_slots_[c]; r-- > 0;) rfree_[c].push_back(r);
    if (!lazy_) load_all();
}
Cache::~Cache() { watch(false); stop_ = true; for (auto& l : lanes_) if (l.th.joinable()) l.th.join(); }
// a card's copies.  Loads come first: a copy back at the same time makes them take half as long again, so a trunk card's
// go in small pieces and only in the quiet between two windows' routing
void Cache::lane(int g) {
    Engine::Card& c = e_.card_[g]; CK(cudaSetDevice(c.dev)); Lane& L = lanes_[g]; const int R = rows_of(g); const size_t head = slice_head(R), all = slice_bytes(R); const CUstream su = (CUstream) c.up, sb = (CUstream) c.down; uint64_t up = 0, back = 0; size_t piece = 0; int idle = 0;
    CUdeviceptr mu, mb; CU(cuMemHostGetDevicePointer(&mu, (void*) (landed_ + 16 * g), 0)); CU(cuMemHostGetDevicePointer(&mb, (void*) (landed_ + 16 * (NG + g)), 0));
    while (!stop_) {
        if (up < L.up.load(std::memory_order_acquire)) {
            idle = 0; const Copy u = uq_[up++ % kQ]; if (u.seq != up) die("card %d finds order %llu where %llu should be", g, (unsigned long long) u.seq, (unsigned long long) up); L.taken.store(up, std::memory_order_release); if (!(u.who >> kind(g) & 1)) { CU(cuStreamWriteValue32(su, mu, (uint32_t) u.seq, 0)); continue; } uint8_t* d = c.pool + (size_t) u.slot * all; if (g >= NT && u.save >= 0) CK(cudaMemcpyAsync(ram(g, u.save), d, all, cudaMemcpyDeviceToHost, c.up)); const uint8_t* s = ram(g, u.ram[kind(g)]); const CUdeviceptr rd = (CUdeviceptr) (c.ready + u.slot);
            CK(cudaMemcpyAsync(d, s, head, cudaMemcpyHostToDevice, c.up)); CU(cuStreamWriteValue32(su, rd, 2 * u.gen + 1, 0));
            CK(cudaMemcpyAsync(d + head, s + head, all - head, cudaMemcpyHostToDevice, c.up)); CU(cuStreamWriteValue32(su, rd, 2 * u.gen + 2, 0)); CU(cuStreamWriteValue32(su, mu, (uint32_t) u.seq, 0)); continue;
        }
        if (g < NT && quiet_.load(std::memory_order_relaxed) && back < L.back.load(std::memory_order_acquire) && (up == 0 || (int32_t) (landed_[16 * g] - (uint32_t) up) >= 0) && (piece == 0 || cudaStreamQuery(c.down) == cudaSuccess)) {
            idle = 0; const Copy& u = bq_[back % kQ]; constexpr size_t kPiece = 192 << 10; const size_t n = std::min(kPiece, all - piece); CK(cudaMemcpyAsync(ram(g, u.ram[0]) + piece, c.pool + (size_t) u.slot * all + piece, n, cudaMemcpyDeviceToHost, c.down)); piece += n;
            if (piece == all) { CU(cuStreamWriteValue32(sb, mb, (uint32_t) u.seq, 0)); piece = 0; ++back; } continue;
        }
        if (++idle > 200000) std::this_thread::sleep_for(std::chrono::microseconds(50)); else _mm_pause();
    }
}
// an order for the lanes, into a place of the round queue that all of them have read (one that was overtaken left zeros in place of hundreds of experts' rows, and nothing told)
void Cache::order(const Copy& c) {
    for (Lane& l : lanes_) if (l.taken.load(std::memory_order_acquire) + kQ < c.seq) { for (Lane& k : lanes_) if (k.up.load(std::memory_order_relaxed) < c.seq - 1) k.up.store(c.seq - 1, std::memory_order_release); while (l.taken.load(std::memory_order_acquire) + kQ < c.seq) _mm_pause(); }
    uq_[(c.seq - 1) % kQ] = c;
}
void Cache::flush() { for (auto& l : lanes_) l.up.store(seqno_, std::memory_order_release); }
bool Cache::landed(uint64_t seq) const { for (int g = 0; g < NG; ++g) if ((int32_t) (landed_[16 * g] - (uint32_t) seq) < 0) return false; return true; }
// puts a slot at the end of its list, as just used, or takes it out
void Cache::unlink(int s) { const size_t i = (size_t) s; if (in_[i] == 2) return; const int l = in_[i], p = prev_[i], n = next_[i]; (p >= 0 ? next_[(size_t) p] : head_[l]) = n; (n >= 0 ? prev_[(size_t) n] : tail_[l]) = p; in_[i] = 2; }
void Cache::link(int s) { unlink(s); const size_t i = (size_t) s; const int l = clean(s) ? 1 : 0; prev_[i] = tail_[l]; next_[i] = -1; (tail_[l] >= 0 ? next_[(size_t) tail_[l]] : head_[l]) = s; tail_[l] = s; in_[i] = (uint8_t) l; }
int Cache::victim() { for (int s = head_[1]; s >= 0; s = next_[(size_t) s]) { const size_t i = (size_t) s; if (owner_[i] < 0 || (used_[i] < step_ && clean(s) && landed(seq_[i]))) return s; } die("no expert slot can be given away"); }
int Cache::trunk_place() {      // a free place for a trunk part, or that of the most picked expert among those in VRAM used last: it will not leave soon
    if (!rfree_[0].empty()) { const int r = rfree_[0].back(); rfree_[0].pop_back(); return r; }
    int b = -1, n = 0; for (int s = tail_[1]; s >= 0 && n < 400; s = prev_[(size_t) s]) { const size_t i = (size_t) s; if (owner_[i] < 0 || half_[i] || !landed(seq_[i])) continue; ++n; if (b < 0 || uses_[(size_t) owner_[i]] > uses_[(size_t) owner_[(size_t) b]]) b = s; }
    if (b < 0) return -1; const size_t id = (size_t) owner_[(size_t) b]; const int r = rslot_[0][id]; rslot_[0][id] = -1; unlink(b); place(b); return r;
}
int Cache::helper_place() {      // a free place for a helpers' part, or that of the expert in VRAM that came in longest ago
    if (!rfree_[1].empty()) { const int r = rfree_[1].back(); rfree_[1].pop_back(); return r; }
    for (size_t n = twice_.size(); n-- > 0;) { const int id = twice_.front(); twice_.pop_front(); int& r = rslot_[1][(size_t) id]; const int s = vslot_[(size_t) id]; if (s < 0 || r < 0) continue; if (!landed(seq_[(size_t) s])) { twice_.push_back(id); continue; } const int p = r; r = -1; return p; }
    return -1;
}
void Cache::place(int s) {      // puts a slot into its list where its last use belongs
    const size_t i = (size_t) s; const int l = clean(s) ? 1 : 0; int at = tail_[l]; while (at >= 0 && used_[(size_t) at] > used_[i]) at = prev_[(size_t) at];
    const int n = at >= 0 ? next_[(size_t) at] : head_[l]; prev_[i] = at; next_[i] = n; (at >= 0 ? next_[(size_t) at] : head_[l]) = s; (n >= 0 ? prev_[(size_t) n] : tail_[l]) = s; in_[i] = (uint8_t) l;
}
void Cache::in_ram(int id) { const size_t i = (size_t) id; if (rslot_[0][i] >= 0 && rslot_[1][i] >= 0) return; if (!lazy_) die("expert %d is lost", id); for (int c = 0; c < 2; ++c) if (rslot_[c][i] < 0) { rslot_[c][i] = c ? helper_place() : trunk_place(); if (rslot_[c][i] < 0) die("no RAM for expert %d", id); } read_expert(id, rslot_[0][i], rslot_[1][i]); ++disk; }
void Cache::settle() { const double t = now_us(); quiet(true); while (!landed(seqno_) || backed_ != backno_) { harvest(); _mm_pause(); if (now_us() - t > 1e7) die("copies of experts hang"); } }
void Cache::bring(int id, int who) {
    const size_t i = (size_t) id; in_ram(id);
    const int s = victim(); const size_t k = (size_t) s; int keep = -1; if (const int y = owner_[k]; y >= 0) { vslot_[(size_t) y] = -1; if (rslot_[1][(size_t) y] < 0) { keep = helper_place(); if (keep < 0) die("no RAM to save expert %d", y); rslot_[1][(size_t) y] = keep; ++saves; } }
    owner_[k] = id; vslot_[i] = s; used_[k] = step_; seq_[k] = ++seqno_; ++gen_[k]; guessed_[k] = 0; half_[k] = !(who & 1); if (who & 1) bus_end_ = std::max(bus_end_, now_us()) + bus_us; link(s); ++loads; sent_[(seqno_ - 1) % kQ] = now_us(); order({s, {rslot_[0][i], rslot_[1][i]}, keep, gen_[k], seqno_, who}); twice_.push_back(id);
}
Cache::Place Cache::want(int l, int e, int tokens, bool may) {
    const int id = l * NE + e; bool miss = false, cpu = false; const int at = vslot_[(size_t) id];
    if (at < 0 || half_[(size_t) at]) {      // the trunk cards lack their part: whichever is done sooner, their buses or the CPU.  An expert wanted a second time while the CPU stood in is fetched if it takes not much longer
        const double now = now_us(), c = std::max(cpu_end_, now) + cpu_us[tokens], b = std::max(bus_end_, now) + bus_us; cpu = may && c < b + (at < 0 ? 0 : -60); if (cpu) cpu_end_ = c;
        if (at < 0) { bring(id, cpu ? 2 : 3); miss = true; }
        else if (!cpu) { const size_t k = (size_t) at; half_[k] = 0; bus_end_ = b; seq_[k] = ++seqno_; sent_[(seqno_ - 1) % kQ] = now; order({at, {rslot_[0][(size_t) id], rslot_[1][(size_t) id]}, -1, gen_[k], seqno_, 1}); ++late_parts; }
        flush(); cpu_parts += cpu;
    }
    ++uses_[(size_t) id]; const size_t s = (size_t) vslot_[(size_t) id]; if (guessed_[s]) { ++guess_hits; guessed_[s] = 0; } used_[s] = step_; if (pin_drafter && l >= NL) { used_[s] = ~0ull; unlink((int) s); } else link((int) s); const bool wait = !landed(seq_[s]); stalls += wait; return {(int) s, gen_[s], wait, miss, cpu};
}
void Cache::guess(int l, int W, const float (*lg)[NE], const float* bias) {      // (only the main layers guess ahead)
    if (guess_ranks > 0) {
        uint32_t lo = landed_[0]; for (int g = 1; g < NG; ++g) { const uint32_t v = landed_[16 * g]; if ((int32_t) (v - lo) < 0) lo = v; } int under = (int) ((uint32_t) seqno_ - lo), n = 0;
        if (under < guess_queue) { Pick p[kW]; for (int w = 0; w < W; ++w) p[w] = route(lg[w], bias, NE, NP);
            for (int i = 0; i < std::min(guess_ranks, NP) && under < guess_queue; ++i) for (int w = 0; w < W && under < guess_queue; ++w) { const int id = l * NE + p[w].e[i]; if (vslot_[(size_t) id] >= 0 || rslot_[0][(size_t) id] < 0 || rslot_[1][(size_t) id] < 0) continue; bring(id); guessed_[(size_t) vslot_[(size_t) id]] = 1; ++guesses; ++n; ++under; } }
        if (n) flush();
    }
    ++step_;
}
void Cache::harvest() {      // copies back that have landed: RAM holds that part again
    for (;;) {
        if (backed_ == backno_) return; const uint64_t q = backed_ + 1; for (int g = 0; g < NT; ++g) if ((int32_t) (landed_[16 * (NG + g)] - (uint32_t) q) < 0) return;
        const Copy& u = bq_[backed_ % kQ]; ++backed_; const size_t s = (size_t) u.slot; going_[s] = 0; rslot_[0][(size_t) owner_[s]] = u.ram[0]; if (in_[s] != 2) { unlink((int) s); place((int) s); }
    }
}
void Cache::tidy() {      // the slots about to be given away: those without their trunk part in RAM that are older than the 300th that could go now
    harvest(); int at = head_[1]; for (int k = 0; k < 300 && at >= 0; ++k) at = next_[(size_t) at]; const uint64_t limit = at >= 0 ? used_[(size_t) at] : ~0ull;
    for (int s = head_[0]; s >= 0 && backno_ - backed_ < 40 && used_[(size_t) s] <= limit; ) { const size_t i = (size_t) s; const int next = next_[i]; if (!going_[i] && landed(seq_[i])) { const int r = trunk_place(); if (r < 0) break; going_[i] = 1; ++backs; ++backno_; bq_[(backno_ - 1) % kQ] = {s, {r, -1}, -1, 0, backno_}; } s = next; }
    for (int g = 0; g < NT; ++g) lanes_[g].back.store(backno_, std::memory_order_release);
}
void Cache::end() { ++step_; if ((++windows_ & 255) == 0) for (auto& u : uses_) u >>= 1; }
void Cache::quiet(bool on) { quiet_ = on; if (on) tidy(); }
void Cache::watch(bool on) {
    if (eye_.joinable()) { watching_ = false; eye_.join(); } if (!on) return; watching_ = true; for (double& x : took_) x = 0; seen_ = 0;
    eye_ = std::thread([this] { uint32_t at[NG], all = landed_[0]; for (int g = 0; g < NG; ++g) at[g] = landed_[16 * g]; while (watching_) { uint32_t lo = landed_[0]; for (int g = 0; g < NG; ++g) { const uint32_t v = landed_[16 * g]; if ((int32_t) (v - lo) < 0) lo = v; while (at[g] != v) { ++at[g]; const double t = now_us(); land_[(size_t) ((at[g] - 1) % kQ) * NG + g] = t; took_[g] += t - sent_[(at[g] - 1) % kQ]; } } while (all != lo) { ++all; took_[NG] += now_us() - sent_[(all - 1) % kQ]; ++seen_; } _mm_pause(); } });
}
void Cache::test_loads() {
    const int n = std::min(64, ram_slots_[0] - 2); for (int i = 0; i < n; ++i) for (int c = 0; c < 2; ++c) if (rslot_[c][(size_t) i] < 0) rslot_[c][(size_t) i] = c ? helper_place() : trunk_place();
    for (int batch : {1, 1, 48}) { double all = 0, per[NG] = {}; int k = 0; for (int i = 0; i + batch <= n; i += batch, ++k) { ++step_; const double t0 = now_us(); for (int j = 0; j < batch; ++j) { if (vslot_[(size_t) (i + j)] >= 0) { const int s = vslot_[(size_t) (i + j)]; owner_[(size_t) s] = -1; vslot_[(size_t) (i + j)] = -1; link(s); } bring(i + j); } flush(); bool in[NG] = {}; for (int left = NG; left;) for (int g = 0; g < NG; ++g) if (!in[g] && (int32_t) (landed_[16 * g] - (uint32_t) seqno_) >= 0) { in[g] = true; --left; per[g] += now_us() - t0; } all += now_us() - t0; }
        std::string s; for (double p : per) { char b[32]; std::snprintf(b, sizeof b, " %.0f", p / k / batch); s += b; } info("%d experts at a time: %.0f us each; by card:%s", batch, all / k / batch, s.c_str()); }
}
void Cache::loads_since(double t0, std::FILE* f) const { for (uint64_t q = seqno_ > 1000 ? seqno_ - 1000 : 0; q < seqno_; ++q) if (sent_[q % kQ] >= t0) { const Copy& u = uq_[q % kQ]; const int id = owner_[(size_t) u.slot]; std::fprintf(f, "load %llu layer %d ordered %.1f landed", (unsigned long long) q + 1, id / NE, sent_[q % kQ] - t0); for (int g = 0; g < NG; ++g) std::fprintf(f, " %.1f", land_[(q % kQ) * NG + (size_t) g] - t0); std::fprintf(f, "\n"); } }
void Cache::report(const PlanRec* p) {
    std::string s; for (int g = 0; g < NG; ++g) s += " " + std::to_string(landed_[16 * g]); info("loads issued %llu, landed by card:%s; copies back issued %llu, done %llu", (unsigned long long) seqno_, s.c_str(), (unsigned long long) backno_, (unsigned long long) backed_);
    const int ne = (int) (p[0].a & 255u); info("last plan: tag %u, %d experts, %u pairs, %u of the experts for the trunk cards", p[0].tag, ne, p[0].b & 255u, p[0].a >> 8 & 255u);
    for (int x = 0; x < ne; ++x) { const PlanRec& r = p[1 + x]; const int slot = (int) (r.a & 0x7fffu); s.clear(); for (int g = 0; g < NG; ++g) { Engine::Card& c = e_.card_[g]; uint32_t v = 0; CK(cudaSetDevice(c.dev)); CK(cudaMemcpyAsync(&v, c.ready + slot, 4, cudaMemcpyDeviceToHost, c.down)); CK(cudaStreamSynchronize(c.down)); s += " " + std::to_string((int) (int16_t) (uint16_t) (v - (r.a >> 16))); } info("  expert %d slot %d%s generation %u, tokens %02x: ready (2 is all)%s", x, slot, r.a >> 15 & 1 ? " (wait)" : "", r.a >> 17, r.b & 255, s.c_str()); }
}
std::string Cache::stats() { char b[512]; std::snprintf(b, sizeof b, "%lld loads (%lld guessed ahead, %lld of them used), the trunk cards' part by the CPU %lld times and fetched later %lld times, %lld uses that waited, %lld copies back by the trunk cards and %lld by the helpers, %lld read from disk", (long long) loads, (long long) guesses, (long long) guess_hits, (long long) cpu_parts, (long long) late_parts, (long long) stalls, (long long) backs, (long long) saves, (long long) disk); loads = guesses = guess_hits = stalls = backs = saves = disk = cpu_parts = late_parts = 0; std::string r = b; if (seen_ > 0) { const double n = (double) seen_; std::snprintf(b, sizeof b, "; a load took %.0f us from its order (by card", took_[NG] / n); r += b; for (int g = 0; g < NG; ++g) { std::snprintf(b, sizeof b, " %.0f", took_[g] / n); r += b; } r += ")"; for (double& x : took_) x = 0; seen_ = 0; } return r; }
int Cache::verify() {
    settle(); std::atomic<int> seen{0}, bad{0}; const double t0 = now_us(); std::atomic<int> wrong[2][NG] = {};
    parallel(kExperts, 12, [&](int id) {
        if (!is_expert(id)) return; thread_local std::vector<uint8_t> w[3], s[NG], v; const std::string P = Engine::prefix(id / NE) + "ffn.experts." + std::to_string(id % NE) + ".w"; for (int i = 0; i < 3; ++i) w[i] = e_.pack.read(P + std::to_string(i + 1) + ".weight");
        uint8_t* o[NG]; for (int g = 0; g < NG; ++g) { s[g].resize(slice_bytes(rows_of(g))); o[g] = s[g].data(); } slice_expert(w[0].data(), w[1].data(), w[2].data(), o); const int slot = vslot_[(size_t) id];
        auto same = [&](const uint8_t* a, int g, int where, int at) { ++seen; const size_t n = s[g].size(); if (!std::memcmp(a, o[g], n)) return; ++wrong[where][g]; size_t k = 0, first = n, last = 0, zero = 0; for (size_t i = 0; i < n; ++i) if (a[i] != o[g][i]) { ++k; first = std::min(first, i); last = i; zero += a[i] == 0; } if (++bad <= 24) info("wrong: layer %d expert %d, card %d, %s place %d: %zu of %zu bytes, from %zu to %zu, %zu of them zero", id / NE, id % NE, g, where ? "VRAM" : "RAM", at, k, n, first, last, zero); };
        for (int g = 0; g < NG; ++g) { if (const int r = rslot_[kind(g)][(size_t) id]; r >= 0) same(ram(g, r), g, 0, r); if (slot >= 0 && (g >= NT || !half_[(size_t) slot])) { v.resize(s[g].size()); CK(cudaSetDevice(e_.card_[g].dev)); CK(cudaMemcpy(v.data(), e_.card_[g].pool + (size_t) slot * v.size(), v.size(), cudaMemcpyDeviceToHost)); same(v.data(), g, 1, slot); } }
    });
    std::string t; for (int p = 0; p < 2; ++p) { t += p ? "; in VRAM" : " in RAM"; for (int g = 0; g < NG; ++g) t += " " + std::to_string((int) wrong[p][g]); } info("%d parts of experts checked in %.0f s, %d wrong; by card:%s", (int) seen, (now_us() - t0) / 1e6, (int) bad, t.c_str()); return bad;
}
void Cache::load_all() {
    const double t0 = now_us(); std::vector<uint32_t> cnt(kExperts, 0); if (std::FILE* f = std::fopen((e_.pack.dir + "/expert-profile.bin").c_str(), "rb")) { (void) !std::fread(cnt.data(), 4, kExperts, f); std::fclose(f); }
    std::vector<int> ord; for (int i = 0; i < kExperts; ++i) if (is_expert(i)) ord.push_back(i); std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) a] > cnt[(size_t) b]; }); for (int i = 0; i < kExperts; ++i) uses_[(size_t) i] = cnt[(size_t) i] >> 4;
    // everything passes through RAM: first the hottest, which go to VRAM; then those of their places that RAM has no room for go to the others
    const int n = slots(); std::atomic<int> done{0};
    auto read = [&](std::vector<int> v) { for (int id : v) for (int c = 0; c < 2; ++c) if (rslot_[c][(size_t) id] < 0) { if (rfree_[c].empty()) die("no RAM while loading"); rslot_[c][(size_t) id] = rfree_[c].back(); rfree_[c].pop_back(); } std::sort(v.begin(), v.end()); parallel((int) v.size(), 20, [&](int i) { const size_t id = (size_t) v[(size_t) i]; read_expert((int) id, rslot_[0][id], rslot_[1][id]); if (++done % 2500 == 0) info("experts: %d of %d read, %.0f s", (int) done, kReal, (now_us() - t0) / 1e6); }); };
    read({ord.begin(), ord.begin() + n}); for (int i = n; i-- > 0;) { bring(ord[(size_t) i]); flush(); ++step_; } while (!landed(seqno_)) _mm_pause();
    for (int c = 0; c < 2; ++c) { const int only = std::max(0, kReal - ram_slots_[c] + (c ? 100 : 24)); if (c) twice_.clear(); for (int i = 0; i < only; ++i) { int& r = rslot_[c][(size_t) ord[(size_t) i]]; rfree_[c].push_back(r); r = -1; } }
    for (int i = n; i-- > 0;) if (rslot_[1][(size_t) ord[(size_t) i]] >= 0) twice_.push_back(ord[(size_t) i]);
    read({ord.begin() + n, ord.end()}); loads = 0;
    { std::vector<int> o((size_t) n); for (int i = 0; i < n; ++i) o[(size_t) i] = i; std::sort(o.begin(), o.end(), [&](int a, int b) { return used_[(size_t) a] < used_[(size_t) b]; }); for (int x : o) if (in_[(size_t) x] != 2) link(x); }      // (now that it is known who has a copy in RAM)
    { int only[2] = {}; for (int i = 0; i < n; ++i) for (int c = 0; c < 2; ++c) only[c] += rslot_[c][(size_t) ord[(size_t) i]] < 0; info("%d experts in VRAM, %d of them without their trunk part in RAM and %d without the helpers'; ready after %.0f s", n, only[0], only[1], (now_us() - t0) / 1e6); }
}
}  // namespace octo
