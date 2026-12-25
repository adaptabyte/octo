// reader.hpp - the host side of batch.hpp: takes a prompt through the layers in chunks.
#pragma once
#include "batch.hpp"
#include "engine.hpp"
#include <map>
namespace octo {
class Reader {
public:
    Reader(Engine& e, int tokens, int places);      // most tokens of a chunk (a multiple of 64), places in a helper's ring; to be made before the expert slots, which take what memory is left
    int most() const { return C_; }
    // tokens pos .. pos + n - 1 into the caches (n >= 16, those before pos are there).  l1 < NL (tests): stops once the streams that enter layer l1 are made, or after its attention when `half`
    void read(const int32_t* tok, int n, int64_t pos, int l1 = NL, bool half = false);
    // positions inside the next chunk whose window rows are wanted as they stand there: an image (Engine::kImage) each
    struct Mark { int64_t pos; uint8_t* image; }; std::vector<Mark> marks;
    void context(int n, int64_t end);      // the drafter's key rows for the last n tokens of the chunk just read, which ended at `end`
    std::vector<float> streams(int t, int tok, int n) const;      // tests: [n][4][S] from token tok of the last chunk on
    bool prof = false; std::string profile_text();
private:
    static constexpr int kEvents = 256, kGroup = 6, kPart = 1024;      // experts a group in the ring; tokens that attend together
    struct Card {
        cudaStream_t run, in, out, up; std::vector<cudaEvent_t> ev; int nev = 0; const uint8_t* used = nullptr;
        float *h, *y, *sums, *sums4, *cfA, *cfF, *rope0, *rope1, *tap, *gsum; uint8_t *po, *pi, *wr, *mask, *stage; uint32_t *x, *x1, *qx, *q, *xo, *z, *sel, *keys; float* cst_new;
        cudaEvent_t used_pi, attn_done; std::vector<cudaEvent_t> loaded, done; std::vector<uint8_t> once;
        Job* jobs; const uint8_t* parts[NG]; const float* sp[NT];
    };
    struct Group { int slot, n; int id[kGroup]; };
    void* ram(size_t bytes); void use(int r) { CK(cudaSetDevice(e_.card_[r].dev)); }
    cudaEvent_t mark(int r, cudaStream_t s) { Card& c = c_[r]; cudaEvent_t e = c.ev[(size_t) (c.nev++ % kEvents)]; CK(cudaEventRecord(e, s)); return e; }
    static void await(cudaStream_t s, cudaEvent_t e) { CK(cudaStreamWaitEvent(s, e, 0)); }
    cudaEvent_t post(int r, void* to, const void* from, size_t bytes);
    void fetch(int r, void* to, const void* from, size_t bytes, cudaEvent_t after);
    void arrived(int r) { await(c_[r].run, mark(r, c_[r].in)); }
    void lap(const char* name);
    void first_half(int l, int n, int64_t pos, bool stop); void choose(int l, int n, int64_t pos, int units); void attend(int l, int n, int64_t pos); void second_half(int l, int n); void experts(int l, int n, bool ahead); void helper(int x, int l, int n); void upload(int x, const Group& g); void keep_rows(int l, int n, int64_t pos);
    Engine& e_; int C_, places_; int64_t cap_; Card c_[NG]; size_t xpart_ = 0;
    uint16_t* emb_[NT]; float *rope_[2]; uint8_t *ramA_[NT], *ramD_[NG]; float *ramS_[2][NT], *ramG_[NT], *ramR_[NT]; uint32_t *ramX_[NT], *ramN_[2], *ramSel_; uint16_t* ramQ_[NT]; Pair* pairs_; Job* jobs_[NG];
    cudaEvent_t eA_[NT], eS_[NT], eD_[NG][NT], eX_[NT], eR_[NT], eQ_[NT]; int w0_ = 0, cut_[NT + 1] = {};
    // the experts of the layer at hand: tokens by expert, and what the helpers fetch
    std::vector<int> first_, count_; std::vector<Group> ready_, fresh_, ahead_; int next_ = 0; std::vector<int> hits_; int len_ = 0;
    std::map<std::string, double> laps_; double lap0_ = 0; int64_t read_ = 0, fetched_ = 0, wasted_ = 0; double t_route_ = 0;
};
}  // namespace octo
