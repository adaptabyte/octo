// cachesim.cpp - replays a DS4_ROUTE_TRACE file against expert-cache policies. Accesses are distinct experts per window and layer.
// usage: cachesim trace.bin [skip_windows]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>
#include <vector>
struct Win { int T = 0; std::vector<int> acc; };   // acc: layer*384+e distinct, in layer order
int main(int argc, char** argv) {
    std::FILE* f = std::fopen(argv[1], "rb"); if (!f) return 1;
    std::vector<Win> W; std::vector<int> last_layer; int prev = 1000; int32_t tag;
    long rec = 0, inv = 0, picks = 0;
    while (std::fread(&tag, 4, 1, f) == 1) {
        if (tag == 'P') { int32_t h[2]; if (std::fread(h, 4, 2, f) != 2) break; std::vector<int32_t> v(h[1]); if (std::fread(v.data(), 4, h[1], f) != (size_t) h[1]) break; continue; }
        if (tag != 'R') { std::printf("bad tag %d at record %ld\n", tag, rec); break; }
        int32_t h[3]; if (std::fread(h, 4, 3, f) != 3) break; const int l = h[0], T = h[1], k = h[2];
        std::vector<int32_t> ids(T * k); std::vector<uint8_t> in(T * k);
        if (std::fread(ids.data(), 4, T * k, f) != (size_t) (T * k)) break; if (std::fread(in.data(), 1, T * k, f) != (size_t) (T * k)) break;
        ++rec; if (l >= 40) continue;
        if (l <= prev) { W.emplace_back(); W.back().T = T; }
        prev = l;
        std::vector<int> d; for (int i = 0; i < T * k; ++i) { d.push_back(l * 384 + ids[i]); ++picks; inv += in[i]; }
        std::sort(d.begin(), d.end()); d.erase(std::unique(d.begin(), d.end()), d.end());
        for (int x : d) W.back().acc.push_back(x);
    }
    while (!W.empty() && W.back().acc.size() < 200) W.pop_back();
    long T1 = 0, acc1 = 0, toks = 0, accT = 0; std::map<int, long> hist; std::map<int, double> dist;
    for (auto& w : W) { hist[w.T]++; dist[w.T] += w.acc.size(); toks += w.T; accT += w.acc.size(); if (w.T == 1) { T1++; acc1 += w.acc.size(); } }
    std::printf("records %ld windows %zu tokens %ld; in VRAM in the engine %.1f%% of picks\n", rec, W.size(), toks, 100.0 * inv / picks);
    for (auto& x : hist) std::printf("  T=%d: %ld windows, %.1f distinct experts each\n", x.first, x.second, dist[x.first] / x.second);
    // static popularity over the whole trace (an optimistic static placement)
    std::vector<double> cnt(15360, 0); for (auto& w : W) for (int a : w.acc) cnt[a] += 1;
    std::vector<int> ord(15360); for (int i = 0; i < 15360; ++i) ord[i] = i; std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    { double tot = 0; for (double c : cnt) tot += c; int never = 0; for (double c : cnt) never += c == 0; std::printf("experts never picked: %d of 15360\n", never);
      double s = 0; int j = 0; for (int K : {1000, 2000, 3000, 3800, 4500, 5000, 5500, 6000, 8000, 10000}) { while (j < K) s += cnt[ord[j++]]; std::printf("  hottest %5d hold %.1f%% of accesses (oracle static)\n", K, 100 * s / tot); } }
    // next-use lists for the perfect-foresight bound
    size_t n = 0; for (auto& w : W) n += w.acc.size(); std::vector<int> seq; seq.reserve(n); std::vector<int> wid; wid.reserve(n);
    for (size_t i = 0; i < W.size(); ++i) for (int a : W[i].acc) { seq.push_back(a); wid.push_back((int) i); }
    std::vector<int> nxt(n), lastp(15360, (int) n); for (size_t i = n; i-- > 0;) { nxt[i] = lastp[seq[i]]; lastp[seq[i]] = (int) i; }
    const size_t warm = W.size() / 5; long count_w = 0, count_t = 0; for (size_t i = warm; i < W.size(); ++i) { count_w++; count_t += W[i].T; }
    std::printf("policies, misses per window after the first fifth (%ld windows, %ld tokens)\n", count_w, count_t);
    std::printf("%6s %9s %9s %9s %9s %9s %9s %9s\n", "slots", "LRU", "heat.9", "heat.97", "heat.99", "heat.997", "OPT", "LRU+pin25");
    for (int C : {3000, 3800, 4400, 4800, 5200, 5600, 6000, 7000}) {
        double out[8]; int oi = 0;
        // global LRU
        for (int variant = 0; variant < 7; ++variant) {
            std::vector<char> in(15360, 0); long miss = 0; int have = 0;
            if (variant == 0 || variant == 6) {
                const int pin = variant == 6 ? C / 4 : 0; std::vector<char> pn(15360, 0); for (int i = 0; i < pin; ++i) { pn[ord[i]] = 1; }
                std::vector<int> stamp(15360, -1); std::set<std::pair<int, int>> q; const int cap = C - pin; int t = 0;
                for (int i = 0; i < cap; ++i) { const int e = ord[pin + i]; in[e] = 1; stamp[e] = -1000000 - i; q.insert({stamp[e], e}); ++have; }
                for (size_t i = 0; i < n; ++i) { const int a = seq[i]; ++t; if (pn[a]) continue; if (in[a]) { q.erase({stamp[a], a}); } else { if (wid[i] >= (int) warm) ++miss; if (have >= cap) { auto it = q.begin(); in[it->second] = 0; q.erase(it); --have; } in[a] = 1; ++have; } stamp[a] = t; q.insert({t, a}); }
            } else if (variant <= 4) {
                // decayed frequency (per window), evict the lowest heat; a miss always fills
                const double dec = variant == 1 ? 0.9 : variant == 2 ? 0.97 : variant == 3 ? 0.99 : 0.997; double inc = 1.0; std::vector<double> ht(15360, 0); std::set<std::pair<double, int>> q;
                for (int i = 0; i < C; ++i) { const int e = ord[i]; in[e] = 1; ht[e] = 1e-9 * (C - i); q.insert({ht[e], e}); ++have; }
                int cw = 0;
                for (size_t i = 0; i < n; ++i) { if (wid[i] != cw) { cw = wid[i]; inc /= dec; if (inc > 1e100) { q.clear(); for (int e = 0; e < 15360; ++e) { ht[e] /= inc; if (in[e]) q.insert({ht[e], e}); } inc = 1.0; } }
                    const int a = seq[i]; if (in[a]) { q.erase({ht[a], a}); ht[a] += inc; q.insert({ht[a], a}); } else { if (wid[i] >= (int) warm) ++miss; ht[a] += inc; auto it = q.begin(); in[it->second] = 0; q.erase(it); in[a] = 1; q.insert({ht[a], a}); } }
            } else {
                // perfect foresight (Belady)
                std::set<std::pair<int, int>> q; std::vector<int> nu(15360, 0);
                for (int i = 0; i < C; ++i) { const int e = ord[i]; in[e] = 1; nu[e] = lastp[e]; q.insert({nu[e], e}); ++have; }
                for (size_t i = 0; i < n; ++i) { const int a = seq[i]; if (in[a]) q.erase({nu[a], a}); else { if (wid[i] >= (int) warm) ++miss; auto it = std::prev(q.end()); in[it->second] = 0; q.erase(it); in[a] = 1; } nu[a] = nxt[i]; q.insert({nu[a], a}); }
            }
            out[oi++] = (double) miss / count_w;
        }
        std::printf("%6d", C); for (int i = 0; i < oi; ++i) std::printf(" %9.1f", out[i]); std::printf("\n");
    }
    return 0;
}
