// batch.hpp - reading a prompt.  Up to some thousand tokens go through a layer together, so that an expert crosses the bus once for all of them.
//
// Unlike a decode window (trunk.cu) this is many short kernels that the host strings together.  Everything the cards tell each other goes through page-locked
// RAM: a card posts its part once, the others fetch it.  Partial sums travel as FP16 with a power of two for every 32 values ("packed").
// The trunk cards do the dense part and the experts that lie in VRAM.  The helpers do those too, and all the others: their buses are twice as wide and the
// trunk cards' are busy with sums.  An expert that is not in VRAM comes to a helper as its own slice and one trunk card's, a quarter of the expert's rows
// together, into a ring of places beside the cache, which a prompt so leaves alone.
#pragma once
#include "device.hpp"
#include <cuda_runtime.h>
namespace octo {
// packed sums of n tokens, `units` x 32 values each: [n][units][32] FP16, then [n][units] FP32 powers of two
HD_ constexpr size_t packed(int64_t n, int units) { return (size_t) n * units * 68; }
constexpr int kSums = NMIX + 2;                                 // 24 mixes, |h|^2, |x|^2
constexpr int kGateSums = 12;                                   // the n-gram gate's: [4 streams] x (dot, |h|^2, |key|^2), by kind
struct Pair { int32_t tok; float g, rs, pad; };                 // a token of an expert: its row, weight, 1 / rms of its input
struct Job { const uint8_t* w; int32_t first, count, kind, pad; };      // up to 64 tokens of an expert's slice.  kind 0: this card's own rows, 1: a trunk card's on a helper, 2: the shared expert

struct BProduct {      // y = A x.  Inputs [groups of 8 tokens][U units][512 bytes]
    const uint8_t *A, *Z; const uint32_t* x; int R, U, n; float f;      // tile rows of 16, units of 32 columns, tokens
    int split; size_t part;                                             // every `split` tile rows have inputs of their own, `part` words further on (0: all have the same)
    float* y; int ys;                                                   // sums [n][ys], or
    uint32_t* o; const float* rope;                                     // queries as fragments [n][16 columns][32 lanes][4], rotated; or units [groups][OL * 2 / 32]
};
struct BPack { const float* y; int ys, n, units, parts; uint8_t* o; };      // part p: columns p * units * 32 on, packed(n, units) bytes further on
struct BMerge {        // the residual streams of my 1280 dimensions
    enum { kUpdate = 1, kEmbed = 2, kGateIn = 4, kGate = 8, kOut = 16, kTap = 32 };
    int n, what, me, parts; float* h; const float* own; const uint8_t* part[NG]; const float* cf;      // the sublayer's output: mine [n][D] from my first column on, and the others' packed parts; the mixing coefficients [n][24]
    const uint16_t* emb; const float *key, *val, *egw; float* gate_sums; const float* gate[NT];        // embeddings [n][S]; n-gram keys [n][4][S] and values [n][S]
    const float *norm, *fn; float k; uint32_t* x; float* sums; float* tap; int tap0;                   // out: units [groups][40], sums [n][kSums]
};
struct BCoef { int n; const float* sums[NT]; float sc[3]; const float* base; float* cf; };
struct BRows { int n, units, si; int64_t pos; const uint8_t* part[NT]; const float* sums[NT]; const LayerT* L; const float *rope0, *rope1; uint8_t* wr; float *cst, *cst_new; };      // rope1 begins one position early
struct BNorm { int n, units; const uint8_t* part[NT]; const float* norm; uint32_t* x; };
struct BAttention { int n0, n; int64_t pos; const uint32_t* q; const LayerT* L; const uint8_t* wr; const uint32_t* sel; const float *rope0, *rope1; uint32_t* o; };      // tokens n0 .. n0 + n of the chunk; q and o from n0 on
struct BIndex { int n; const float* y; const float* rope1; uint16_t* o; };                             // index queries, FP4 values: [n][heads][IXD]
struct BChoose { int n0, n, units, chunk, l; int64_t pos; const LayerT* L; const uint16_t* q[NT]; const uint8_t* part[NT]; uint32_t *sel, *keys; uint8_t* mask; int64_t cap; };      // tokens n0 .. n0 + n; q[p]: head group p's queries from n0 on; units, chunk: of the packed parts; keys: scratch [cores][cap + cap / 8]; mask [n][cap / 8]
struct BExperts { const Job* jobs; const Pair* pairs; const uint32_t* x; size_t part; float k; float* y; const uint8_t *sgu, *sgu_s, *sd, *sd_s; int dbg = 0; };                     // x: [4 owners][groups][40 units]

enum Out { kToSums, kToQueries, kToUnits };
void b_product(const BProduct& a, int fmt, Out out, cudaStream_t st);      // fmt: 8, 16
void b_pack(const BPack& a, bool trunk, cudaStream_t st);
void b_merge(const BMerge& a, cudaStream_t st);
void b_coef(const BCoef& a, cudaStream_t st);
void b_rows(const BRows& a, cudaStream_t st);
void b_norm(const BNorm& a, cudaStream_t st);
void b_attention(const BAttention& a, cudaStream_t st);
void b_index(const BIndex& a, cudaStream_t st);
void b_choose(const BChoose& a, int cores, cudaStream_t st);
void b_experts(const BExperts& a, int jobs, bool trunk, cudaStream_t st);
void bx_pack(const BPack& a, cudaStream_t st);                             // the same two on a helper
void bx_experts(const BExperts& a, int jobs, cudaStream_t st);
}  // namespace octo
