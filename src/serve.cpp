// serve.cpp - the engine behind an HTTP server: requests as lines on stdin, answers as lines on stdout, in the forms Maya's server speaks.
//   in:   GEN <max_new>[ key=value ...] <id,id,...>  |  STOP  |  QUIT
//   out:  INFO key=value ...  READY <context> stop, then for a request  PP <read> <all> <ms> <tok/s> <reused>  T <id>  LP <id> <logprob>[ <id>:<logprob> ...]
//         DONE <written> <prompt> <prompt ms> <writing ms> stop|length|cancel <drafts accepted> <offered> <reused> <experts found in VRAM> <looked up>  or ERR <why>
#include "session.hpp"
#include "cache.hpp"
#include "route.hpp"
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <unistd.h>
namespace octo {
constexpr int kTop = 20;
struct Request { int64_t max_new = 0; Sampling s; int logprobs = -1; bool spec = true, cold = false, over = false; std::vector<int32_t> ids; std::vector<int64_t> marks; };
static std::vector<int32_t> list(const char* p) { std::vector<int32_t> v; char* e; for (;;) { const long x = std::strtol(p, &e, 10); if (e == p) return v; v.push_back((int32_t) x); if (*e != ',') return v; p = e + 1; } }
static bool parse(const std::string& line, Request& r) {
    const char* p = line.c_str() + 4; char* e; r.max_new = std::strtoll(p, &e, 10); if (e == p) return false; p = e;
    for (;;) {
        while (*p == ' ') ++p; const char* a = p; while (*p && *p != ' ') ++p; if (p == a) break; const std::string w(a, (size_t) (p - a)); const size_t q = w.find('='); if (q == std::string::npos) { r.ids = list(w.c_str()); break; }
        const std::string k = w.substr(0, q); const char* v = w.c_str() + q + 1; Sampling& s = r.s;
        if (k == "temperature") s.temperature = std::strtof(v, nullptr); else if (k == "top_p") s.top_p = std::strtof(v, nullptr); else if (k == "top_k") s.top_k = std::atoi(v); else if (k == "min_p") s.min_p = std::strtof(v, nullptr); else if (k == "seed") s.seed = std::strtoull(v, nullptr, 10);
        else if (k == "penalty_repeat") s.repetition = std::strtof(v, nullptr); else if (k == "penalty_freq") s.frequency = std::strtof(v, nullptr); else if (k == "penalty_present") s.presence = std::strtof(v, nullptr); else if (k == "penalty_last_n") s.window = std::atoi(v);
        else if (k == "think_budget") s.think_budget = std::atoll(v); else if (k == "think_end") s.think_end = std::atoi(v); else if (k == "spec") r.spec = std::atoi(v) != 0; else if (k == "cold") r.cold = std::atoi(v) != 0; else if (k == "logprobs") r.logprobs = std::min(std::atoi(v), kTop);
        else if (k == "marks" || k == "shared" || k == "tail") { for (int32_t x : list(v)) if (x > 0) r.marks.push_back(x); }
        else if (k == "logit_bias") for (const char* b = v; *b;) { const long id = std::strtol(b, &e, 10); if (*e != ':') break; const float x = std::strtof(e + 1, &e); if (id >= 0 && id < VOCAB) s.bias.push_back({(int32_t) id, x}); if (*e != ',') break; b = e + 1; }
    }
    for (int32_t t : r.ids) if (t < 0 || t >= VOCAB) return false;
    return !r.ids.empty() && r.max_new > 0;
}
// a token's log-probability and those of the n likeliest, by the model's own logits
static void logprobs(int32_t tok, const float* v, int n) {
    const float mx = largest(v); const __m256 m = _mm256_set1_ps(mx); __m256 s = _mm256_setzero_ps(); double sum = 0;
    for (int i = 0; i < VOCAB; i += 8) { s = _mm256_add_ps(s, exp8(_mm256_sub_ps(_mm256_loadu_ps(v + i), m))); if ((i & 1023) == 1016 || i + 8 >= VOCAB) { alignas(32) float q[8]; _mm256_store_ps(q, s); for (float x : q) sum += x; s = _mm256_setzero_ps(); } }
    const float z = mx + (float) std::log(sum); std::vector<int32_t> o((size_t) VOCAB); for (int i = 0; i < VOCAB; ++i) o[(size_t) i] = i; std::partial_sort(o.begin(), o.begin() + n, o.end(), [&](int32_t a, int32_t b) { return v[a] > v[b]; });
    std::printf("LP %d %.7g", tok, v[tok] - z); for (int i = 0; i < n; ++i) std::printf(" %d:%.7g", o[(size_t) i], v[o[(size_t) i]] - z); std::printf("\n");
}
void serve(Engine& e, int64_t ctx) {
    std::mutex mu; std::condition_variable cv; std::deque<std::string> in; std::atomic<bool> stop{false}; bool busy = false;
    { Session w(e); Sampling g; w.prompt({0, 128803, 19923, 128804}); w.generate(24, g, [](int32_t, const float*) { return true; }); info("ready: %s", w.stats.text().c_str()); }      // (the first windows find the kernels and the caches cold)
    std::printf("INFO engine=octo vram_slots=%d logit_bias=1 logprobs=%d\nREADY %lld stop\n", e.slots(), kTop, (long long) ctx); std::fflush(stdout);
    std::thread([&] { std::string l; while (std::getline(std::cin, l)) { std::lock_guard<std::mutex> k(mu); if (l == "STOP") { if (!in.empty()) in.back() += '\n'; else if (busy) stop = true; } else if (l == "QUIT") break; else if (!l.empty()) { in.push_back(l); cv.notify_one(); } } std::fflush(stdout); _exit(0); }).detach();      // (a request stopped before its turn ends with a line break)
    Session q(e, true);
    for (;;) {
        std::string l; { std::unique_lock<std::mutex> k(mu); busy = false; cv.wait(k, [&] { return !in.empty(); }); l = in.front(); in.pop_front(); busy = true; stop = !l.empty() && l.back() == '\n'; }
        Request r; if (l.compare(0, 4, "GEN ") != 0) { std::printf("ERR unsupported command (GEN, STOP and QUIT)\n"); std::fflush(stdout); continue; }
        if (!parse(l, r)) { std::printf("ERR expected: GEN <max_new>[ key=value ...] <id,id,...>\n"); std::fflush(stdout); continue; }
        if ((int64_t) r.ids.size() + 1 > ctx) { std::printf("ERR the prompt (%zu tokens) is more than the context %lld\n", r.ids.size(), (long long) ctx); std::fflush(stdout); continue; }
        r.max_new = std::min<int64_t>(r.max_new, ctx - (int64_t) r.ids.size()); if (r.cold) q.forget(); q.speculate = r.spec; r.s.stop = {1}; const double t0 = now_us(); double told = t0;
        const bool read = q.prompt(r.ids, [&](int p, int n) { const double t = now_us(); if (t - told > 2.5e5 || p == n) { told = t; const double ms = (t - t0) / 1e3; std::printf("PP %d %d %.1f %.1f %d\n", p, n, ms, (p - q.stats.reused) * 1e3 / std::max(ms, 1e-3), q.stats.reused); std::fflush(stdout); } return !stop; }, r.marks);
        int32_t end = -2; if (read && !stop) end = q.generate((int) r.max_new, r.s, [&](int32_t t, const float* v) { std::printf("T %d\n", t); if (r.logprobs >= 0) logprobs(t, v, r.logprobs); std::fflush(stdout); return !stop; });
        const GenStats& S = q.stats; std::printf("DONE %d %d %.1f %.1f %s %d %d %d %.0f %.0f\n", S.tokens, S.prompt, S.prompt_us / 1e3, S.gen_us / 1e3, end >= 0 ? "stop" : end == -1 ? "length" : "cancel", S.accepted, S.drafted, S.reused, S.experts - S.misses, S.experts); std::fflush(stdout);
        info("%s", S.text().c_str()); info("  %s; %s", e.cache().stats().c_str(), q.memory().c_str());
    }
}
}  // namespace octo
