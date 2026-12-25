// crew.hpp - the CPU as a ninth card.  An expert that is not in VRAM reaches the helpers quickly, their buses are wide; the trunk cards' part of it takes
// more than twice as long.  So the CPU computes that part from RAM, exactly the rows and the layout the trunk cards would get, while the helpers load theirs.
#pragma once
#include "common.hpp"
#include <atomic>
#include <thread>
#include <vector>
namespace octo {
class Crew {
public:
    static constexpr int kMost = 6;                                                          // experts a layer
    struct Expert { const uint8_t* part[NT]; uint32_t mask; float g[kW]; };                  // its slices for the trunk cards (slices.hpp); the tokens that use it, their weights
    explicit Crew(int threads); ~Crew();
    // the outputs of `n` experts for W tokens, summed, into the owners' mailboxes out[t] [kW][S].  x[t]: owner t's units of the input in RAM, read as they come in; kf: their scale; rs: 1 / rms of each token's
    void start(const Expert* e, int n, int W, const uint32_t* const x[NT], float kf, const float* rs, float* const out[NT]);
    void wait();                                                                             // until the last job is done
    void rest(bool on) { rest_ = on; }                                                       // on: nothing is coming for a while, the threads may sleep
    double busy_us = 0; int64_t jobs = 0, experts = 0;
private:
    void work(int id); void run(int id); void take_input(int k); void rows(int k); void pack(int k); void down(int r);
    std::vector<std::thread> th_; std::atomic<uint64_t> round_{0}; std::atomic<int> done_[4]; int size_[4] = {}; std::atomic<int> in_{0}; std::atomic<bool> stop_{false}, rest_{true}, go_{false};
    Expert e_[kMost]; int n_ = 0, W_ = 0, T_[kMost] = {}, tok_[kMost][kW] = {}; const uint32_t* x_[NT] = {}; float* out_[NT] = {}; float kf_ = 1, rs_[kW] = {}; double t0_ = 0;
    struct Buffers; Buffers* b_ = nullptr;
};
}  // namespace octo
