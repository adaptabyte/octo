// session.hpp - conversations on the engine: reads prompts, keeps what the caches hold already, generates with the drafter's help, samples.
//
// One conversation lies in the caches, others in RAM.  A conversation can go on where the window rows are at hand: near its end, or at a point - a copy of
// them made at the end of a prompt, or where the caller expects later prompts to part from this one.
#pragma once
#include "engine.hpp"
#include <functional>
#include <list>
#include <random>
namespace octo {
struct Sampling { float temperature = 0, top_p = 1, min_p = 0; int top_k = 0; float presence = 0, frequency = 0, repetition = 1; uint64_t seed = 0; std::vector<std::pair<int32_t, float>> bias; std::vector<int32_t> stop;
    int window = 0;                                   // the penalties count the last so many tokens, the prompt's among them (0: those of the answer)
    int64_t think_budget = 0; int32_t think_end = -1; };      // after so many tokens without it, think_end is the next one
struct GenStats { int tokens = 0, windows = 0, drafted = 0, accepted = 0, reused = 0, prompt = 0, by_width[kW + 1] = {}; double prompt_us = 0, gen_us = 0, draft_us = 0, window_us = 0, misses = 0, experts = 0, draft_misses = 0, draft_win_us = 0; std::string text() const; };
class Session {
public:
    explicit Session(Engine& e, bool remember = false);      // remember: keeps conversations in the engine's RAM for them
    // makes the caches hold `ids`, taking over the part they share with what is there; progress(done, total) may return false to give up.  Returns false then
    // marks: positions where points are wanted
    bool prompt(const std::vector<int32_t>& ids, const std::function<bool(int, int)>& progress = nullptr, const std::vector<int64_t>& marks = {});
    // up to max_new tokens; emit(token, the logits it was picked from) returns false to end.  A stop token is not emitted; returns it, or -1 when the length ended it, -2 when emit did
    int32_t generate(int max_new, const Sampling& p, const std::function<bool(int32_t, const float*)>& emit);
    const std::vector<int32_t>& held() const { return ids_; }
    GenStats stats; bool speculate = true; int fixed = 0;      // fixed: always this many drafts (tests)
    void forget(); std::string memory() const;
private:
    struct Point { int64_t pos; int image; };
    struct Talk { std::vector<int32_t> ids; std::vector<Point> points; std::vector<int> slabs; int64_t read = 0; uint64_t used = 0; };      // read: how much of it came with prompts
    static constexpr size_t kSlab = 16u << 20; static constexpr int kPoints = 10;
    uint8_t* image_at(int i) const { return images_ + (size_t) i * Engine::kImage; } int take_image(const Talk* keep = nullptr); void drop(Talk& t); void drop_points(int64_t beyond); bool drop_oldest(const Talk* keep); Talk* park(const Talk* keep); void resume(Talk& t, int64_t at, bool rows_here); void add_point(int64_t pos, int image);
    static const Point* point(const std::vector<Point>& v, int64_t upto) { const Point* b = nullptr; for (const Point& p : v) if (p.pos <= upto) b = &p; return b; }
    std::list<Talk> talks_; std::vector<Point> points_; std::vector<int> free_images_, free_slabs_; uint8_t *images_ = nullptr, *slabs_ = nullptr; uint64_t clock_ = 0; int64_t read_ = 0; int n_images_ = 0, n_slabs_ = 0; public: int least_together = 32;      // fewer new tokens than that are read by windows
private:
    int32_t sample(const float* logits, const Sampling& p, std::mt19937_64& rng); void feed(const int32_t* t, int W, const float** lg); int width(const float conf[KD]) const; bool rewind(int64_t pos);
    Engine& e_; std::vector<int32_t> ids_; int fresh_ = 0; const float* last_ = nullptr; int last_row_ = 0;      // tokens the caches hold; the last window's tokens the drafter has not taken up; where the last token's logits lie
    int64_t top_ = 0;      // how far the key rows' rings were written
    double t_[kW + 1] = {}, td_ = 2000; std::vector<int> count_; const float* mx_ = nullptr; int64_t think_ = -1;      // mx_: the largest logit of the row to sample, when known; think_: tokens left of the thinking budget (-1: no such limit)
};
void serve(Engine& e, int64_t ctx);      // serve.cpp: requests from stdin until it ends
}  // namespace octo
