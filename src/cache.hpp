// cache.hpp - where every routed expert lies: VRAM slots (the same slot number on all eight cards) and page-locked RAM.
//
// The conductor thread alone decides: want() for an expert a layer picked, guess() for those the next layer will probably pick.  A missing expert goes
// into the slot unused longest among those whose expert RAM holds too, and eight threads (one a card) copy its slices at once: the gate and up part
// first, a mark, the down part, a mark.  The kernels wait on those marks, so an expert is used while its tail is still arriving.
// RAM and VRAM together hold little more than one copy of everything.  The trunk cards' part of an expert and the helpers' have places in RAM of their
// own.  The trunk cards' buses are narrow: a slot can only be given away when RAM still has their part of its expert, and tidy() copies it back in time for
// the coldest, into the places of experts so hot that a second copy is of no use.  The helpers' buses are twice as wide: they save their part of the expert
// that leaves just before they load the one that comes.
// A slot is never given away in the step that used it; by the next layer's routing every card has finished reading it.
#pragma once
#include "device.hpp"
#include <atomic>
#include <cuda_runtime.h>
#include <deque>
#include <memory>
#include <string>
#include <thread>
namespace octo {
class Engine; struct Options;
constexpr int kExperts = NLT * NE;      // ids, layer * NE + expert; the drafter's layers use only their first NED
constexpr bool is_expert(int id) { return id % NE < experts_of(id / NE); }
constexpr int kReal = NL * NE + ND * NED;
class Cache {
public:
    void settle();                                                                              // waits until nothing is on its way
    struct Place { int slot; uint32_t gen; bool wait, miss; };
    Cache(Engine& e, const Options& o); ~Cache();
    void begin() { ++step_; } void step(); void end();                                                       // around a window
    Place want(int l, int e);
    void guess(int l, int W, const float (*logits)[NE], const float* bias);
    void quiet(bool on);                                                                        // on: no load can come for a while, so copies back to RAM may use the bus
    void flush();                                                                               // hands what want / guess queued to the copying threads
    int slots() const { return (int) owner_.size(); }
    void test_loads();                                                                          // tests: how long loads take, alone and together
    void loads_since(double t0, std::FILE* f) const;                                              // tests: when each load since then was ordered and landed, while watching
    void report(const PlanRec* plan);                                                           // after a hang: what each card has of a plan's experts
    std::string stats();                                                                        // since the last call
    int verify();                                                                               // tests: every part of every expert, in VRAM and in RAM, against the pack; -> how many are wrong
    int64_t loads = 0, guesses = 0, guess_hits = 0, stalls = 0, backs = 0, saves = 0, disk = 0;
    std::FILE* picks = nullptr;                                                                 // tests: every expert wanted, 0xffffffff after a layer, 0xfffffffe after a window
    // guesses: the first `guess_ranks` of each token's expected picks, while fewer than `guess_queue` loads are on their way
    int guess_ranks = 6, guess_queue = 2; bool pin_drafter = true;
    void watch(bool on);                                                                        // tests: measures how long loads take from here on; stats() tells
private:
    friend class Reader;
    void in_ram(int id);                                                                        // an expert that is not in VRAM: RAM has it (tests read it from disk now)
    struct Copy { int slot, ram[2], save; uint32_t gen; uint64_t seq; };      // ram: the place of the trunk cards' part, of the helpers'; save: where the helpers put what lies in the slot first (-1: nowhere)
    struct Lane { std::thread th; std::atomic<uint64_t> up{0}, back{0}, taken{0}; };      // taken: orders the lane has read
    void lane(int g); void order(const Copy& c); void load_all(); void read_expert(int id, int rt, int rh); int victim(); void bring(int id); void link(int s); void unlink(int s); void place(int s); void tidy(); void harvest(); int trunk_place(); int helper_place(); bool clean(int s) const { const int id = owner_[(size_t) s]; return id < 0 || rslot_[0][(size_t) id] >= 0; } static int kind(int g) { return g < NT ? 0 : 1; } bool landed(uint64_t seq) const;
    uint8_t* ram(int g, int r) const { return ram_[g] + (size_t) r * slice_bytes(rows_of(g)); }
    Engine& e_; bool lazy_; std::atomic<bool> stop_{false}, quiet_{true};
    std::vector<int> vslot_, rslot_[2], owner_; std::vector<uint32_t> gen_; std::vector<uint64_t> used_, seq_; std::vector<uint8_t> guessed_, going_; uint64_t step_ = 1, seqno_ = 0, backno_ = 0, backed_ = 0;     // going_: the trunk cards' part of a slot is on its way to RAM
    std::vector<int> prev_, next_, rfree_[2]; std::vector<uint8_t> in_; int head_[2], tail_[2]; std::vector<uint32_t> uses_; uint64_t windows_ = 0; /* the lists: slots in the order of their last use, [1] those whose expert lies in RAM too, [0] the others; uses_: how often an expert was picked, halved now and then */ uint8_t* ram_[NG] = {}; int ram_slots_[2] = {}; std::deque<int> twice_;      // twice_: experts loaded, the oldest first: their helpers' part may still have its place in RAM
   
    std::thread eye_; std::atomic<bool> watching_{false}; std::vector<double> sent_, land_; double took_[NG + 1] = {}; int64_t seen_ = 0;
    static constexpr int kQ = 4096; std::vector<Copy> uq_, bq_; Lane lanes_[NG]; volatile uint32_t* landed_ = nullptr;   // [NG * 16] the last load each card has whole; [NG * 16 + NG * 16] the last copy back
};
}  // namespace octo
