// evict_sim.cpp - replays the experts an engine run wanted (octo --picks FILE) against rules for who leaves VRAM.  evict_sim FILE SLOTS expert-profile.bin
// Dec 25, 13 prompts of 400 tokens, 5,011 slots: least recently used 10.24% misses, every other rule 10.1 to 29%, knowing the future 4.9%.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <functional>
#include <list>
#include <queue>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <cmath>
using namespace std;
int main(int c, char** v) {
    FILE* f = fopen(v[1], "rb"); vector<uint32_t> t; { uint32_t b[4096]; size_t n; while ((n = fread(b, 4, 4096, f)) > 0) t.insert(t.end(), b, b + n); } fclose(f); const int N = atoi(v[2]); constexpr int M = 43 * 384;
    vector<uint32_t> prof(M, 0); if (c > 3) { FILE* p = fopen(v[3], "rb"); if (p) { (void) !fread(prof.data(), 4, M, p); fclose(p); } }
    // the drafter's experts are pinned: left out
    struct Ev { uint32_t id; int step; int win; }; vector<Ev> e; int step = 0, win = 0; long picks = 0; for (uint32_t x : t) { if (x == 0xffffffffu) { ++step; continue; } if (x == 0xfffffffeu) { ++step; ++win; continue; } ++picks; if (x < 40 * 384) e.push_back({x, step, win}); }
    const int slots = N - 384; vector<uint32_t> ord; for (uint32_t i = 0; i < 40 * 384; ++i) ord.push_back(i); stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return prof[a] > prof[b]; });
    printf("%zu wanted, %d windows, %d slots\n", e.size(), win, slots); const size_t skip = e.size() / 10;
    // next use, for Belady
    vector<size_t> next(e.size()); { vector<size_t> last(M, (size_t) 1 << 40); for (size_t i = e.size(); i-- > 0;) { next[i] = last[e[i].id]; last[e[i].id] = i; } }
    // every rule is a priority an expert gets when it is used and keeps until its next use; the lowest leaves
    auto pol = [&](const string& name, function<double(uint32_t id, size_t i, double old)> prio) {      // prio: the new priority of an expert just used (higher stays longer); fixed until its next use
        vector<double> p(M, 0); set<pair<double, uint32_t>> q; vector<char> in(M, 0); vector<int> lt(M, -1); for (int k = 0; k < slots; ++k) { const uint32_t x = ord[k]; p[x] = prio(x, 0, NAN) - 1e-3 * k / slots; in[x] = 1; q.insert({p[x], x}); }
        long miss = 0, tot = 0; for (size_t i = 0; i < e.size(); ++i) { const uint32_t x = e[i].id; if (in[x]) q.erase({p[x], x}); else { if (i >= skip) ++miss; auto it = q.begin(); while (lt[it->second] == e[i].step) ++it; in[it->second] = 0; q.erase(it); in[x] = 1; } p[x] = prio(x, i + 1, p[x]); q.insert({p[x], x}); lt[x] = e[i].step; if (i >= skip) ++tot; }
        printf("%-40s %7ld misses, %.2f%%\n", name.c_str(), miss, 100.0 * miss / tot); fflush(stdout); return miss; };
    pol("LRU", [&](uint32_t, size_t i, double) { return (double) i; });
    { // Belady
        vector<double> p(M, 0); set<pair<double, uint32_t>> q; vector<char> in(M, 0); vector<int> lt(M, -1); vector<size_t> first(M, (size_t) 1 << 40); for (size_t i = e.size(); i-- > 0;) first[e[i].id] = i; for (int k = 0; k < slots; ++k) { const uint32_t x = ord[k]; p[x] = -(double) first[x]; in[x] = 1; q.insert({p[x], x}); }
        long miss = 0, tot = 0; for (size_t i = 0; i < e.size(); ++i) { const uint32_t x = e[i].id; if (in[x]) q.erase({p[x], x}); else { if (i >= skip) ++miss; auto it = q.begin(); while (lt[it->second] == e[i].step) ++it; in[it->second] = 0; q.erase(it); in[x] = 1; } p[x] = -(double) next[i]; q.insert({p[x], x}); lt[x] = e[i].step; if (i >= skip) ++tot; } printf("%-40s %7ld misses, %.2f%%\n", "the best possible (knows the future)", miss, 100.0 * miss / tot); }
    // LRFU: a sum of uses that fades with a half life of H wants
    for (double H : {3e3, 1e4, 2e4, 4e4, 8e4, 1.6e5, 3.2e5}) { vector<double> s(M, 0), at(M, 0); const double k = log(2) / H; pol("fading count, half life " + to_string((int) H), [&](uint32_t x, size_t i, double) { s[x] = log1p(exp(max(-700.0, s[x] - k * ((double) i - at[x])))) ; at[x] = (double) i; return s[x] + k * (double) i; }); }
    // recency plus a bonus by how often it was used (uses halved every 256 windows), as time
    for (double B : {2e3, 5e3, 1e4, 2e4, 4e4}) { vector<double> u(M, 0); for (int i = 0; i < M; ++i) u[i] = prof[i] / 16.0; int w = 0; pol("LRU + " + to_string((int) B) + " x log2(1 + uses)", [&](uint32_t x, size_t i, double old) { if (i && e[i - 1].win / 256 != w) { w = e[i - 1].win / 256; for (auto& y : u) y /= 2; } if (!isnan(old)) u[x] += 1; return (double) i + B * log2(1 + u[x]); }); }
    // LRU-2: the time of the use before the last, uses within one window counted once
    { vector<size_t> l1(M, 0), l2(M, 0); vector<int> lw(M, -1); for (double a : {0.3, 0.5, 0.7}) { fill(l1.begin(), l1.end(), 0); fill(l2.begin(), l2.end(), 0); fill(lw.begin(), lw.end(), -1); pol("mean of the last two uses, weight " + to_string(a).substr(0, 3), [&](uint32_t x, size_t i, double) { const int w = i ? e[i - 1].win : 0; if (w != lw[x]) { l2[x] = l1[x]; lw[x] = w; } l1[x] = i; return a * (double) l2[x] + (1 - a) * (double) i; }); } }
}
