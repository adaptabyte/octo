// session.cpp - see session.hpp.
#include "session.hpp"
#include "cache.hpp"
#include "reader.hpp"
#include <algorithm>
#include <cmath>
#include <immintrin.h>
namespace octo {
std::string GenStats::text() const {
    char b[512]; std::snprintf(b, sizeof b, "prompt %d tokens (%d reused) in %.0f ms, %.0f tok/s; %d tokens in %.0f ms, %.1f tok/s: %d windows (%.2f tokens each), %.2f drafted and %.2f accepted a window, %.2f ms a window, %.2f ms a draft (%.2f on the cards, %.1f misses), %.1f misses a window; widths", prompt, reused, prompt_us / 1e3, prompt_us > 0 ? (prompt - reused) * 1e6 / prompt_us : 0, tokens, gen_us / 1e3, gen_us > 0 ? tokens * 1e6 / gen_us : 0, windows, windows ? (double) tokens / windows : 0,
        windows ? (double) drafted / windows : 0, windows ? (double) accepted / windows : 0, windows ? window_us / windows / 1e3 : 0, windows ? draft_us / windows / 1e3 : 0, windows ? draft_win_us / windows / 1e3 : 0, windows ? draft_misses / windows : 0, windows ? misses / windows : 0); std::string s = b; for (int w = 1; w <= kW; ++w) if (by_width[w]) s += " " + std::to_string(w) + ":" + std::to_string(by_width[w]); return s;
}
void Session::feed(const int32_t* t, int W, const float** lg) { e_.window(t, W, (int64_t) ids_.size(), lg); ids_.insert(ids_.end(), t, t + W); fresh_ = W; top_ = std::max<int64_t>(top_, (int64_t) ids_.size()); }
Session::Session(Engine& e, bool remember) : e_(e) {
    if (!remember || !e.keep) return; n_images_ = (int) std::min<size_t>(64, e.keep_bytes / 6 / Engine::kImage); images_ = e.keep; slabs_ = e.keep + (size_t) n_images_ * Engine::kImage; n_slabs_ = (int) ((e.keep_bytes - (size_t) n_images_ * Engine::kImage) / kSlab);
    for (int i = n_images_; i-- > 0;) free_images_.push_back(i); for (int i = n_slabs_; i-- > 0;) free_slabs_.push_back(i);
}
void Session::drop(Talk& t) { for (const Point& p : t.points) free_images_.push_back(p.image); for (int s : t.slabs) free_slabs_.push_back(s); t.points.clear(); t.slabs.clear(); t.ids.clear(); }
bool Session::drop_oldest(const Talk* keep) { auto o = talks_.end(); for (auto i = talks_.begin(); i != talks_.end(); ++i) if (&*i != keep && (o == talks_.end() || i->used < o->used)) o = i; if (o == talks_.end()) return false; drop(*o); talks_.erase(o); return true; }
int Session::take_image(const Talk* keep) {
    if (!images_) return -1; while (free_images_.empty() && drop_oldest(keep)) {} if (free_images_.empty() && points_.size() > 1) { free_images_.push_back(points_[1].image); points_.erase(points_.begin() + 1); } if (free_images_.empty()) return -1; const int i = free_images_.back(); free_images_.pop_back(); return i;
}
void Session::drop_points(int64_t beyond) { while (!points_.empty() && points_.back().pos > beyond) { free_images_.push_back(points_.back().image); points_.pop_back(); } }
void Session::add_point(int64_t pos, int image) {      // the points stay in order; the first one (likely the end of the instructions) is kept longest
    auto at = std::lower_bound(points_.begin(), points_.end(), pos, [](const Point& p, int64_t x) { return p.pos < x; }); if (at != points_.end() && at->pos == pos) { free_images_.push_back(at->image); at->image = image; return; }
    points_.insert(at, {pos, image}); if ((int) points_.size() > kPoints) { free_images_.push_back(points_[1].image); points_.erase(points_.begin() + 1); }
}
// the conversation in the caches gets a copy in RAM, with a point at its end, and hands over its points
Session::Talk* Session::park(const Talk* keep) {
    const int64_t n = (int64_t) ids_.size() & ~(int64_t) 1; const int need = (int) ((Engine::rows_bytes(n) + kSlab - 1) / kSlab); if (!slabs_ || n < 256 || need > n_slabs_) return nullptr;
    if (points_.empty() || points_.back().pos < n - 64) if (const int i = take_image(keep); i >= 0) { e_.image(image_at(i), true); add_point(n, i); } if (points_.empty()) return nullptr;
    for (auto i = talks_.begin(); i != talks_.end();) if (&*i != keep && i->ids.size() <= ids_.size() && std::equal(i->ids.begin(), i->ids.end(), ids_.begin())) { drop(*i); i = talks_.erase(i); } else ++i;      // (those this one went on from)
    while ((int) free_slabs_.size() < need) if (!drop_oldest(keep)) return nullptr;
    talks_.emplace_back(); Talk& t = talks_.back(); t.ids.assign(ids_.begin(), ids_.begin() + n); t.read = read_; t.used = ++clock_; std::vector<uint8_t*> at; for (int i = 0; i < need; ++i) { t.slabs.push_back(free_slabs_.back()); free_slabs_.pop_back(); at.push_back(slabs_ + (size_t) t.slabs.back() * kSlab); }
    e_.rows(n, at, kSlab, true); t.points.swap(points_); return &t;
}
// a conversation in RAM goes on in the caches from a point at `at`; it stays in RAM too, others may branch off it
void Session::resume(Talk& t, int64_t at, bool rows_here) {
    t.used = ++clock_; if (!rows_here) { std::vector<uint8_t*> s; for (int x : t.slabs) s.push_back(slabs_ + (size_t) x * kSlab); e_.rows((int64_t) t.ids.size(), s, kSlab, false); }
    const Point last = *point(t.points, at); e_.image(image_at(last.image), false); drop_points(-1); ids_.assign(t.ids.begin(), t.ids.begin() + last.pos); top_ = last.pos; read_ = std::min(t.read, last.pos);
    for (const Point& p : {t.points.front(), last}) if (points_.empty() || points_.back().pos < p.pos) if (const int i = take_image(&t); i >= 0) { std::memcpy(image_at(i), image_at(p.image), Engine::kImage); add_point(p.pos, i); }
}
void Session::forget() { drop_points(-1); ids_.clear(); top_ = read_ = 0; fresh_ = 0; last_ = nullptr; }
std::string Session::memory() const { char b[160]; size_t n = 0; for (const Talk& t : talks_) n += t.ids.size(); std::snprintf(b, sizeof b, "%zu conversations of %zu tokens in RAM besides the one in the caches (%zu points)", talks_.size(), n, points_.size()); return b; }
bool Session::rewind(int64_t pos) {      // the rings hold 256 rows and a window needs 128: a short way back needs nothing
    if (pos + kRing - WIN >= top_ || pos == 0) { ids_.resize((size_t) pos); if (pos == 0) top_ = 0; return true; }
    return false;
}
bool Session::prompt(const std::vector<int32_t>& ids, const std::function<bool(int, int)>& progress, const std::vector<int64_t>& marks) {
    const double t0 = now_us(); stats = GenStats{}; stats.prompt = (int) ids.size(); last_ = nullptr; if (ids.empty()) return false; const int n = (int) ids.size();
    // where to go on: in the caches, or in a conversation kept in RAM that shares clearly more (the last token is read again: its logits are needed)
    auto common = [&](const std::vector<int32_t>& a) { size_t k = 0; while (k < a.size() && k + 1 < ids.size() && a[k] == ids[k]) ++k; return (int64_t) k; };
    const int64_t c = common(ids_); const bool near = c + kRing - WIN >= top_; const Point* own = near ? nullptr : point(points_, c); int64_t at = near ? c : own ? own->pos : 0;
    Talk* from = nullptr; for (Talk& t : talks_) if (const Point* b = point(t.points, common(t.ids)); b && b->pos > at + (from ? 0 : 64)) { from = &t; at = b->pos; }
    if (from) { park(from); resume(*from, at, false); }
    else if (at < read_ - 1024 && !near) { if (Talk* t = park(nullptr); t && at > 0) resume(*t, at, true); else if (at > 0 && !t) { e_.image(image_at(own->image), false); ids_.resize((size_t) at); top_ = at; } }      // (much of an earlier prompt would be lost)
    else if (!near && at > 0) { e_.image(image_at(own->image), false); ids_.resize((size_t) at); top_ = at; }
    ids_.resize((size_t) at); if (at == 0) top_ = 0; drop_points(at); read_ = std::min(read_, at);
    int k = (int) at; stats.reused = k; fresh_ = 0; Reader* R = e_.reader(); std::vector<int64_t> want; for (int64_t m : marks) if ((m & ~(int64_t) 1) > k && m < n) want.push_back(m & ~(int64_t) 1);
    if (R && n - 1 - k >= least_together) while (k < n - 1) {
        int m = std::min(R->most(), n - 1 - k); if (const int rest = n - 1 - k - m; rest > 0 && rest < 64) m -= 64;
        std::vector<Point> got; if (images_) for (int64_t w : want) if (w > k && w <= k + m) if (const int i = take_image(); i >= 0) { std::memset(image_at(i) + (size_t) NL * kRing * kRow, 0, (size_t) ND * kRing * kRow); R->marks.push_back({w, image_at(i)}); got.push_back({w, i}); }
        R->read(&ids[(size_t) k], m, k); ids_.insert(ids_.end(), &ids[(size_t) k], &ids[(size_t) k] + m); k += m; top_ = k; for (const Point& p : got) add_point(p.pos, p.image); if (n - 1 - k < WIN) R->context(WIN - (n - 1 - k), k);
        read_ = k; if (progress && !progress(k, n)) return false;
    }
    for (int p = k; p < n;) {
        const int w = std::min(kW, n - p); const bool end = p + w == n; const float* lg = nullptr; feed(&ids[(size_t) p], w, end ? &lg : nullptr); p += w; if (end) { last_ = lg; last_row_ = w - 1; }
        if (!end && n - p < WIN + kW) { e_.draft(-1, p, w, nullptr, nullptr); fresh_ = 0; }      // the drafter's window
        read_ = p; if (progress && !progress(p, n)) return false;
    }
    if (images_ && n >= 64) if (points_.empty() || points_.back().pos < (n & ~1) - 8) if (const int i = take_image(); i >= 0) { e_.image(image_at(i), true); add_point(n & ~1, i); }
    if (e_.crew()) e_.crew()->rest(true); stats.prompt_us = now_us() - t0; return true;
}
int32_t Session::sample(const float* lg, const Sampling& p, std::mt19937_64& rng) {
    if (think_ == 0) return p.think_end;
    const bool plain = p.presence == 0 && p.frequency == 0 && p.repetition == 1 && p.bias.empty(); thread_local std::vector<float> own; const float* v = lg;
    if (!plain) { own.assign(lg, lg + VOCAB); for (int32_t t = 0; t < VOCAB; ++t) if (count_[(size_t) t]) { float& x = own[(size_t) t]; if (p.repetition != 1) x = x > 0 ? x / p.repetition : x * p.repetition; x -= p.presence + p.frequency * (float) count_[(size_t) t]; } for (const auto& b : p.bias) own[(size_t) b.first] += b.second; v = own.data(); }
    const float mx = plain && mx_ ? *mx_ : largest(v);
    if (p.temperature <= 0) { const __m256 b = _mm256_set1_ps(mx); for (int i = 0; i < VOCAB; i += 8) if (int k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), b, _CMP_EQ_OQ))) return i + __builtin_ctz((unsigned) k); return 0; }
    // words less likely than e^-20 of the best cannot matter; what is left is few
    const float T = p.temperature; thread_local std::vector<std::pair<float, int32_t>> c; c.clear(); const __m256 lim = _mm256_set1_ps(mx - 20.f * T); for (int i = 0; i < VOCAB; i += 8) if (int k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(v + i), lim, _CMP_GE_OQ))) for (; k; k &= k - 1) { const int j = i + __builtin_ctz((unsigned) k); c.push_back({std::exp((v[j] - mx) / T), j}); }
    double sum = 0; for (auto& x : c) sum += x.first;
    if (p.top_k > 0 || p.top_p < 1 || p.min_p > 0) {
        std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; }); size_t n = c.size(); if (p.top_k > 0) n = std::min(n, (size_t) p.top_k); if (p.min_p > 0) { size_t k = 1; while (k < n && c[k].first >= p.min_p) ++k; n = k; }
        if (p.top_p < 1) { double a = 0; size_t k = 0; const double all = sum; while (k < n && a < p.top_p * all) a += c[k++].first; n = std::max<size_t>(k, 1); } c.resize(n); sum = 0; for (auto& x : c) sum += x.first;
    }
    double r = std::uniform_real_distribution<double>(0, sum)(rng); for (auto& x : c) { r -= x.first; if (r < 0) return x.second; } return c.back().second;
}
// how many drafts to try: the number with the most tokens to be had a microsecond, by the times windows of each width have taken lately
int Session::width(const float conf[KD]) const {
    if (fixed) return std::min(fixed, KD); double p = 1, got = 1, best = 0; int k = 0; auto time = [&](int w) { return t_[w] > 0 ? t_[w] : 9000. + 3500. * (w - 1); };
    for (int i = 0; i <= KD; ++i) { if (i) { p *= conf[i - 1]; got += p; } const double r = got / (td_ + time(i + 1)); if (r > best) { best = r; k = i; } } return k;
}
int32_t Session::generate(int max_new, const Sampling& p, const std::function<bool(int32_t, const float*)>& emit) {
    if (!last_) return -1; const double t0 = now_us(); std::mt19937_64 rng(p.seed ? p.seed : std::random_device{}()); GenStats& S = stats; int32_t end = -1; count_.assign(VOCAB, 0);
    std::vector<int32_t> past; size_t old = 0; if (p.window > 0) { past.assign(ids_.end() - std::min<ptrdiff_t>((ptrdiff_t) ids_.size(), p.window), ids_.end()); for (int32_t t : past) ++count_[(size_t) t]; } think_ = p.think_budget > 0 && p.think_end >= 0 ? p.think_budget : -1;
    auto took = [&](int32_t t) { ++S.tokens; ++count_[(size_t) t]; if (p.window > 0) { past.push_back(t); if (past.size() - old > (size_t) p.window) --count_[(size_t) past[old++]]; } if (think_ > 0) --think_; if (t == p.think_end) think_ = -1; };
    auto stops = [&](int32_t t) { return std::find(p.stop.begin(), p.stop.end(), t) != p.stop.end(); };
    const float* row = last_ + (size_t) last_row_ * VOCAB; int32_t cur = sample(row, p, rng); last_ = nullptr;
    for (;;) {
        if (stops(cur)) { end = cur; break; }
        took(cur); const bool go = emit(cur, row); if (!go) { end = -2; break; } if (S.tokens >= max_new) break;
        int32_t d[KD]; float c[KD]; int k = 0; const int64_t pos = (int64_t) ids_.size();
        if (speculate) { const double a = now_us(); const WindowStats ds = e_.draft(cur, pos, fresh_, d, c); S.draft_win_us += ds.us; S.draft_misses += ds.misses; const double u = now_us() - a; td_ += 0.05 * (u - td_); S.draft_us += u; k = std::min(width(c), max_new - S.tokens); }
        int32_t t[kW]; t[0] = cur; for (int i = 0; i < k; ++i) t[i + 1] = d[i]; const float* lg = nullptr; const WindowStats w = e_.window(t, k + 1, pos, &lg); S.window_us += w.us; S.misses += w.misses; S.experts += w.distinct; ++S.windows; ++S.by_width[k + 1]; S.drafted += k; { double& v = t_[k + 1]; v = v > 0 ? v + 0.05 * (w.us - v) : w.us; }
        float mx[kW]; pool().run(k + 1, [&](int i) { mx[i] = largest(lg + (size_t) i * VOCAB); });      // (also brings the logits near)
        top_ = std::max(top_, pos + k + 1); ids_.push_back(cur); fresh_ = 1; int32_t next = -1; bool over = false;
        for (int i = 0;; ++i) { mx_ = &mx[i]; row = lg + (size_t) i * VOCAB; next = sample(row, p, rng); if (i == k || next != d[i]) break; if (stops(next)) { end = next; over = true; break; } took(next); ++S.accepted; ids_.push_back(next); ++fresh_; if (!emit(next, row)) { end = -2; over = true; break; } if (S.tokens >= max_new) { over = true; break; } }
        mx_ = nullptr; if (over) break; cur = next;
    }
    if (e_.crew()) e_.crew()->rest(true); S.gen_us = now_us() - t0; return end;
}
}  // namespace octo
