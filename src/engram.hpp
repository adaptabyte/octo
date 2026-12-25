// engram.hpp - the n-gram memory: hashes the last four tokens of a position into 24 rows a table and reads them from disk into a mailbox in RAM.
#pragma once
#include "slices.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
namespace octo {
class Engram {
public:
    explicit Engram(const Pack& p); ~Engram();
    void issue(const std::vector<int32_t>& hist, int64_t pos, int W, uint32_t* const out[2]);   // rows of positions pos .. pos + W - 1 as FP16 units [192][kW][16 words]
    void finish();                                                                              // every read of the last issue has landed
    void rows(const std::vector<int32_t>& hist, int64_t p, int table, int64_t out[EGC]) const;
    void rows_of(const std::vector<int32_t>& hist, int64_t pos, int W, int table, uint32_t* out) const;      // the same for one table, by the caller's own thread
private:
    struct Job { int table; int64_t row; uint32_t* out; };      // out: the first of a row's eight units
    void work(); void read(const Job& j) const;
    const Pack& pk_; std::vector<int32_t> map_; int64_t mult_[2][4], prime_[2][EGC], off_[2][EGC]; int pad_ = 0; int file_[2]; uint64_t wo_[2], so_[2]; float val_[256];
    std::mutex mu_; std::condition_variable cv_, done_; std::deque<Job> q_; int busy_ = 0; bool quit_ = false; std::vector<std::thread> th_;
};
}  // namespace octo
