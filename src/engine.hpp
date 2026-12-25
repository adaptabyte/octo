// engine.hpp - the host side: weights on the cards, the mailboxes, the conductor that routes every layer, the expert cache.
#pragma once
#include "device.hpp"
#include "slices.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <thread>
namespace octo {
struct Options { std::string pack; int gpus[NG] = {2, 4, 3, 5, 0, 1, 6, 7}; int64_t ctx = 32768; bool lazy = false; double ram_gib = 213; int reserve_mib = 700; int slots = 0; bool verbose = false; int chunk = 4096, places = 36; double remember_gib = 0; };      // chunk: the most tokens of a prompt that are read together (0: none); places: experts a helper's ring holds meanwhile; remember: RAM for conversations
struct WindowStats { double us = 0; int distinct = 0, misses = 0; double t_layer[NLT + 1] = {}; double t_in = 0, t_plan = 0; double at[NLT][3] = {}; };      // at: first routing word, last one, plan out
class Cache;
class Engram;
class Reader;
class Engine {
public:
    explicit Engine(const Options& o); ~Engine();
    // decodes W tokens at pos (positions before pos are in the caches); logits: W x VOCAB floats, or null
    WindowStats window(const int32_t* tok, int W, int64_t pos, const float** logits, int l0 = 0, int l1 = NL, int nctx = 0);
    // the drafter: takes up the last window's first nctx tokens (they end at pos), then, unless next < 0, proposes up to KD tokens to follow `next`, the token at pos.
    // conf[i]: how likely the i-th is right, given that those before it are
    WindowStats draft(int32_t next, int64_t pos, int nctx, int32_t out[KD], float conf[KD], const float** logits = nullptr);
    static std::string prefix(int l) { return l < NL ? "layers." + std::to_string(l) + "." : "mtp." + std::to_string(l - NL) + "."; }
    std::vector<float> peek(int rank, const float* dev, size_t n);                    // tests: a copy of a card's buffer
    int verify();                                                                     // tests: all weights as they lie on the cards and in RAM against the pack; -> how many blocks are wrong
    const TrunkMem& mem(int t) const { return card_[t].m; }
    const LayerT& layer(int t, int l) const { return card_[t].Lh[(size_t) l]; }
    int slots() const { return slots_; }
    // what a conversation leaves in the caches, to and from page-locked RAM.  All trunk cards hold the same rows: one gives them, all take them
    static constexpr size_t kImage = (size_t) NLT * kRing * kRow;                      // the window rows of every layer
    void image(uint8_t* p, bool save); static size_t rows_bytes(int64_t n) { return (size_t) (3 * (n / 2) + n) * (kRow + 68); }
    void rows(int64_t n, const std::vector<uint8_t*>& slabs, size_t slab, bool save);      // the compressed rows and index keys of the first n tokens
    uint8_t* keep = nullptr; size_t keep_bytes = 0;                                     // that RAM
    Cache& cache() { return *cache_; }
    Reader* reader() { return reader_.get(); }
    uint32_t dbg_ = 0;
    std::string trace_;       // set to a file name: the next window writes its time line there
    void profile(bool on); std::string profile_text(int windows);                    // cycles a stage, averaged over the cores
    Pack pack;
private:
    friend class Cache; friend class Reader;
    struct Card { int dev = 0, blocks = 0; cudaStream_t run = nullptr, up = nullptr, down = nullptr; uint8_t* pool = nullptr; uint32_t* ready = nullptr; TrunkMem m{}; LayerT* L = nullptr; std::vector<LayerT> Lh; const uint8_t* head = nullptr; const float *onorm = nullptr, *dnorm = nullptr, *conf = nullptr; float* kf = nullptr;
        uint32_t *hx[2] = {}, *ha[2] = {}, *hs[2] = {}, *hp[2] = {}; std::vector<LayerX> Xh; LayerX* X = nullptr; size_t used = 0; uint32_t* prof = nullptr; double mhz = 0; uint64_t* ev = nullptr; volatile uint32_t* ping = nullptr; };
    [[noreturn]] void give_up(const char* where, int l); void* vram(int r, size_t bytes); void* put(int r, const void* p, size_t bytes); struct Put { int r; const void* p; size_t n; uint64_t sum; }; std::vector<Put> put_; size_t weights_ = 0;      // what was put on the cards; the first weights_ of it are weights, the others tables
    void load_dense(); void mailboxes(); void conduct(int l, int W, uint32_t tag, WindowStats& st);
    Options o_; Card card_[NG]; int slots_ = 0;
    float *ramE_ = nullptr, *ramL_ = nullptr, *ramD_[2][NT] = {}, *ramR_[2][NT] = {}, head_f_ = 1; uint32_t *ramG_[2] = {}, *ramC_[2][NT] = {}; PlanRec* plan_ = nullptr; uint32_t *abort_ = nullptr, *fail_ = nullptr;
    float* ramQ_[NT] = {}; int flip_ = 0, chose_ = 1; bool ctx_left_ = false, fill_ = false;
    std::vector<uint16_t> embed_, mk_embed_, mk_head_; std::vector<float> bias_[NLT], bias_vl_[NLT], conf_mk_; std::unique_ptr<Cache> cache_; std::unique_ptr<Engram> eng_; std::unique_ptr<Reader> reader_;
    uint32_t tag_ = 1000; int prevW_ = 0, prevL_ = 0; bool prof_ = false; float f_plain_[32], f_comp_[32]; std::vector<int32_t> hist_;
};
void launch_trunk(const Window& a, int blocks, cudaStream_t st);
void launch_helper(const HelperWindow& a, int blocks, cudaStream_t st);
void parallel(int n, int threads, const std::function<void(int)>& f);
float largest(const float* logits);
// a few threads that stay awake between uses close together: for work of some ten microseconds
class Pool {
public:
    explicit Pool(int n); ~Pool(); void run(int n, const std::function<void(int)>& f);
private:
    void work(); std::vector<std::thread> th_; std::atomic<uint64_t> round_{0}; std::atomic<int> next_{0}, left_{0}; int n_ = 0; const std::function<void(int)>* f_ = nullptr; std::atomic<bool> stop_{false};
};
Pool& pool();
}  // namespace octo
