// engram.cpp - see engram.hpp.
#include "engram.hpp"
#include "device.hpp"
#include "scales.hpp"
#include <cmath>
#include <immintrin.h>
#include <unistd.h>
namespace octo {
Engram::Engram(const Pack& p) : pk_(p) {
    std::FILE* f = std::fopen((p.dir + "/engram.bin").c_str(), "rb"); int32_t h[7]; if (!f || std::fread(h, 4, 7, f) != 7 || std::memcmp(h, "DSE1", 4) || h[2] != 2 || h[3] != 4 || h[4] * 3 != EGC || h[5] != EGD) die("%s/engram.bin is not this model's", p.dir.c_str());
    map_.resize((size_t) h[1]); pad_ = h[6]; bool ok = std::fread(map_.data(), 4, map_.size(), f) == map_.size(); ok = ok && std::fread(mult_, 8, 8, f) == 8 && std::fread(prime_, 8, 2 * EGC, f) == 2 * EGC && std::fread(off_, 8, 2 * EGC, f) == 2 * EGC; std::fclose(f); if (!ok) die("engram.bin is short");
    for (int k = 0; k < 2; ++k) { const std::string n = k ? "layers.14.engram.embed." : "layers.1.engram.embed."; const Tensor &w = p.at(n + "weight"), &s = p.at(n + "scale"); file_[k] = w.file; wo_[k] = w.off; so_[k] = s.off; }
    for (int i = 0; i < 256; ++i) val_[i] = e4m3_value((uint8_t) i);
    for (int i = 0; i < 48; ++i) th_.emplace_back([this] { work(); });
}
Engram::~Engram() { { std::lock_guard<std::mutex> l(mu_); quit_ = true; } cv_.notify_all(); for (auto& t : th_) t.join(); }
void Engram::rows(const std::vector<int32_t>& hist, int64_t p, int k, int64_t out[EGC]) const {
    auto tok = [&](int64_t q) { const int32_t t = q >= 0 ? hist[(size_t) q] : -1; return t < 0 ? (int64_t) pad_ : (int64_t) map_[(size_t) t]; };
    int64_t roll = tok(p) * mult_[k][0]; bool cut = false;
    for (int i = 1; i < 4; ++i) { cut = cut || p - i < 0 || hist[(size_t) (p - i)] < 0; roll ^= (cut ? (int64_t) pad_ : tok(p - i)) * mult_[k][i]; for (int h = 0; h < 8; ++h) { const int c = (i - 1) * 8 + h; int64_t m = roll % prime_[k][c]; if (m < 0) m += prime_[k][c]; out[c] = m + off_[k][c]; } }
}
void Engram::read(const Job& j) const {
    uint8_t w[EGD], s[EGD / 32]; const int fd = pk_.fd(file_[j.table], false);
    if (pread(fd, w, sizeof w, (off_t) (wo_[j.table] + (uint64_t) j.row * EGD)) != (ssize_t) sizeof w || pread(fd, s, sizeof s, (off_t) (so_[j.table] + (uint64_t) j.row * 8)) != (ssize_t) sizeof s) die("reading the n-gram table failed");
    for (int b = 0; b < 8; ++b) { const float z = std::ldexp(1.f, (int) s[b] - 127 + kScaleG); uint32_t* o = j.out + (size_t) b * kUnitWords; for (int i = 0; i < 32; i += 2) o[((i >> 1) & 3) * 4 + (i >> 3)] = (uint32_t) _cvtss_sh(val_[w[b * 32 + i]] * z, 0) | (uint32_t) _cvtss_sh(val_[w[b * 32 + i + 1]] * z, 0) << 16; }
}
void Engram::work() { for (;;) { Job j; { std::unique_lock<std::mutex> l(mu_); cv_.wait(l, [&] { return quit_ || !q_.empty(); }); if (quit_) return; j = q_.front(); q_.pop_front(); ++busy_; } read(j); { std::lock_guard<std::mutex> l(mu_); if (--busy_ == 0 && q_.empty()) done_.notify_all(); } } }
void Engram::issue(const std::vector<int32_t>& hist, int64_t pos, int W, uint32_t* const out[2]) {
    std::lock_guard<std::mutex> l(mu_);
    for (int k = 0; k < 2; ++k) for (int w = 0; w < W; ++w) { int64_t r[EGC]; rows(hist, pos + w, k, r); for (int c = 0; c < EGC; ++c) q_.push_back({k, r[c], out[k] + (size_t) c * 8 * kUnitWords + w * 16}); }
    cv_.notify_all();
}
void Engram::rows_of(const std::vector<int32_t>& hist, int64_t pos, int W, int k, uint32_t* out) const { for (int w = 0; w < W; ++w) { int64_t r[EGC]; rows(hist, pos + w, k, r); for (int c = 0; c < EGC; ++c) read({k, r[c], out + (size_t) c * 8 * kUnitWords + w * 16}); } }
void Engram::finish() { std::unique_lock<std::mutex> l(mu_); done_.wait(l, [&] { return busy_ == 0 && q_.empty(); }); }
}  // namespace octo
