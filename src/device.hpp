// device.hpp - what the host fills in for the kernels: weight pointers, the mailboxes between the cards, and a window's arguments.
//
// Mailboxes.  A message is an array of 32-bit words, all kEmpty before it is written; the reader polls the words themselves, so no fence or flag
// is needed and a word is used the moment it lands.  Every mailbox has two copies used by alternate layers.  Cards of one family write into each
// other's VRAM, the two families meet in page-locked RAM.  Inputs of the tile products travel as FP16 pairs in units of 32 values: a unit is
// [kW tokens][4 lanes][4 words] = 512 bytes, and a lane's 16 bytes are its own fragments (tc.cuh).  Sums stay FP32.
//   A  trunk -> trunk    a card's partial sums of the attention's small projections           [4 src][kW][MA] FP32
//   B  trunk -> trunk    partial attention outputs, each owner's 1280 dimensions               [4 src][kW][S] FP32
//   C  trunk -> all      the experts' input, each owner's 40 of its 160 units, through RAM to every card              units
//   T  trunk -> trunk    partial sums over it for the mixing coefficients                      [4 src][kW][32] FP32
//   D  all   -> trunk    partial expert outputs, each owner's 1280 dimensions                  [4 src][kW][S] FP32 in VRAM; in RAM [5][kW][S] the helpers' and the CPU's
//   R  trunk -> CPU      partial router sums: this layer's and the next layer's guess          [4 src][kW][MR] in RAM
//   I  trunk -> trunk    index queries, FP4 values                                             [kW][32 heads][128] FP16
//   H  trunk -> trunk    histograms of the positions' scores                                   [2 uses][2 rounds][4 src][kW][1024] 16 bits
//   K  trunk -> trunk    partial sums of the drafter's context rows                           [4 src][kW][ND * HDIM] FP32
//   P  CPU   -> all      the layer's experts: where each lies, the tokens that use it, weights  [NL][kPlan] in RAM, passed on to VRAM by every card
#pragma once
#include "common.hpp"
namespace octo {
constexpr int MA = 2944, A_KV = 1280, A_MIX = 1792, A_SSH = 1816, A_SSX = 1817, A_CKV = 1824, A_CGATE = 2336, A_PROJ = 2848;
constexpr int MT = 32, T_SSH = 24, T_SSX = 25;         // the C mailbox's tail: 24 mixes, |h|^2, |x|^2
constexpr int MR = 832, R_NEXT = 384, R_SSX = 768;      // R_SSX: |x|^2 of each 32-dimension unit of the slice, 40 of them
constexpr int MGT = 16;                                 // the n-gram gate's partial sums: [4 streams] x (dot, |h|^2, |key|^2)
constexpr int kUnitWords = 16 * kW;                     // a unit of 32 inputs for all tokens
constexpr int kUS = S / 32, kUD = D / 32;               // units of my slice, of a full input
constexpr int kRow = 1024;                              // bytes of a key row: 512 FP16 values, 16 units of [4 lanes][4 words]
constexpr int kGroups = (WIN + TOPK) / 8;               // groups of eight key rows a token attends to

struct LayerT {              // one layer's weights on a trunk card, tiles of 16 rows by 32 columns
    const uint8_t *qk, *qk_s;             // q_a and kv, my columns [112][40]
    const uint8_t *qb, *qb_s;             // my heads' queries [512][40]
    const uint8_t *oa, *oa_s;             // my two groups of the output projection [128][128]
    const uint8_t *ob, *ob_s;             // its full half, my columns [320][64]
    const uint8_t *gate, *comp;           // FP16: the router's rows, this layer's 24 and the next one's [48][80 half tiles]; the compressor's, its gate's, the index weights' [66][80]
    const uint8_t *sgu, *sgu_s, *sd, *sd_s;     // my rows of the shared expert: gate then up [2 FT / 16][160], down [320][FT / 32]
    const uint8_t *eg, *eg_s, *iqb, *iqb_s;     // n-gram keys and values [400][192]; the index queries
    const uint8_t *mp, *mp_s, *cr, *cr_s; const float* mn;      // the drafter's first layer: the projection of its context [320][120], its norm, and the key rows of all three layers [96][40]
    const float *attn_norm, *ffn_norm, *q_norm, *kv_norm, *fn_a, *fn_f, *base_a, *base_f, *sink, *cnorm, *iknorm, *egw; const uint16_t* iwk;
    uint8_t *ring, *ck, *ik; uint32_t* iks;     // window rows [kRing][kRow], compressed rows [cap][kRow], index keys [cap][4 lanes][4 units] FP4 words and their scales [cap] four UE8M0
    float gate_f, comp_f;                 // the FP16 matrices' factors
    float ka, kf;                         // the attention's and the experts' input travel times these powers of two
    float sc_a[3], sc_f[3];
    int ratio, src, ix, eng;              // compression ratio, makes compressed rows, chooses positions, n-gram table (-1: none)
    int rt, rn, draft;                    // tile rows of the router: this layer's, the next one's as a guess; a layer of the drafter
};
struct LayerX { const uint8_t *sgu, *sgu_s, *sd, *sd_s; };     // a helper's rows of the shared expert
// a plan: records of four words, a tag, two of payload and a check over them: a card may read a record while the CPU writes it and get half of it.
// [0] experts | those of them the trunk cards compute << 8 | 1 << 16 when the CPU has a part, pairs | the trunk cards' << 8 (what only the helpers and the CPU
// compute comes last);  [1 + x], x < 6 W: the slot (bit 15: wait for it) with twice its generation << 16, the first pair << 8 | the tokens that use it;
// [1 + 6 W + k]: two pairs' weights;  [1 + 9 W + k]: two tokens' 1 / rms of the experts' input.  All records are written, so that all are read at once.
struct PlanRec { uint32_t tag, a, b, check; };
HD_ constexpr uint32_t plan_check(uint32_t tag, uint32_t a, uint32_t b) { return (tag * 0x9E3779B1u ^ (a + 0x7F4A7C15u) * 0x85EBCA77u) + (b ^ b >> 15) * 0xC2B2AE3Du; }
HD_ constexpr int plan_len(int W) { return 1 + 9 * W + (W + 1) / 2; }
constexpr int kPlan = plan_len(kW);

struct TrunkMem {            // a trunk card's own buffers and the addresses it writes to
    float *boxA[2], *boxB[2], *boxD[2], *boxG[2], *boxT[2]; uint32_t* boxC[2];                              // mine
    float *toA[2][NT], *toB[2][NT], *toD[2][NT], *toG[2][NT], *toT[2][NT];            // my part in card p's
    float *ramD[2], *ramR[2]; uint32_t* ramC[2];               // RAM: helpers' partial outputs for me [NX][kW][S]; for the CPU [kW][MR]; my units for the helpers
    float *h, *hm;                                             // residual streams before the attention and between the sublayers [kW][4][S]
    uint32_t *x1[2], *q[2], *xo[2], *z[2], *ar[2], *as_[2], *planv[2];   // attention input [40 units]; queries [kW][32][32 lanes][4]; its outputs [2 groups][128 units]; between the output projections [64 units]; activations [pairs][units][16]; the plan
    float *sc[2], *agg1[2], *agg2[2], *aggG[2], *cA[2], *cF[2], *rdy[2];  // scores [kW][kGroups][32 lanes][4]; ...
    float *egk; uint32_t* egr[2];          // n-gram key and value rows of my dimensions [kW][5][S]; the table rows [192 units]
    float *tap, *cst;                      // the drafter's features [3][kW][S]; the compressor's last raw rows [4 sources][16][2][HDIM]
    uint32_t *tx, *cx; float *boxK, *rdyK, *toK[NT];     // the features as units [120], the drafter's context [40 units], its rows' partial sums and marks [ND][kW]
    float* ramQ;                           // RAM: the confidence head's partial sums [kW][40]
    // choosing compressed positions; two copies used by alternate choices
    uint32_t *boxI[2], *boxH[2], *sel[2], *toI[2][NT], *toH[2][NT], *toSel[2][NT];      // queries, histograms, the chosen positions [kW][TOPK]
    uint32_t *hist[2], *cnt[2], *here[2], *ixkey, *gkey, *list; uint8_t* cmask; int capl;      // my counts; how many blocks have come by; my positions' scores as sortable words [kW][capl], those of groups of eight; my chosen ones; the groups that count [kW][capl / 8]
};
struct Window {
    int W, Wp, me, l0, l1; int64_t pos;     // Wp: the rows of the window before (its mailboxes are emptied at this one's first layers)
    int flip, nctx, ctx_left;               // layer l uses the mailboxes (l + flip) & 1; accepted tokens whose features the drafter takes up before layer l0 (positions before pos); the window before did so
    int Wl;                                 // the layers it ran, when it ended without logits, else 0
    uint64_t copy;                          // bit l: which copy of the choice's buffers layer l uses.  Choices alternate, over windows too: each empties what the one before used
    uint32_t tag, want;                     // plans of this window carry tag + layer; want bit 0: logits
    const LayerT* L; const uint8_t* pool; size_t slot; const uint32_t* ready;    // slot s: pool + s * slot; its generation in ready[s]
    const PlanRec* plan;                    // RAM [NL][kPlan]
    const uint32_t* ramC[2][NT];            // RAM: every owner's units of the experts' input
    const float* ramE; const uint32_t* ramG[2];  // embeddings [kW][D]; n-gram rows [192 units]
    float rope[2][kW][RDIM / 2][2];              // cos and sin of each row's position: [0] plain window layers, [1] compressed layers
    float rope_src[kW][RDIM / 2][2];             // of the first token of the group a row completes (ratio 2)
    float rope_ctx[kW][RDIM / 2][2];             // of the drafter's context tokens
    float* ramL;                                 // logits out [kW][VOCAB] in RAM
    const uint8_t* head; const float* onorm; const float* conf; float head_f, kh, eg_f;     // the head's tiles [2020][320], the norm before it, the confidence head's weights (drafts only), its factor, the scale of its input, the n-gram rows' factor
    uint32_t *abort_, *fail, *prof;              // RAM, RAM, VRAM [blocks][kProf] cycles a stage, when profiling
    uint64_t* ev; uint32_t* ping;                // a time line, when tracing: VRAM [NL + 1][kEv] times of block 0, and two words of RAM to set the clocks by
    uint32_t dbg;                                // experiments
    TrunkMem m;
};
struct HelperWindow {
    int W, Wp, me, l0, l1, flip; uint32_t tag; const uint8_t* pool; size_t slot; const uint32_t* ready; const PlanRec* plan;
    const uint32_t* ramC[2][NT];                                 // each owner's units
    float* ramD[2][NT];                                          // my partial output for owner p [kW][S]
    uint32_t *x[2], *ar[2], *as_[2], *planv[2]; const float* kf; const LayerX* L; uint32_t *abort_, *fail, *prof; uint64_t* ev; uint32_t* ping; uint32_t dbg;
};
constexpr int kProf = 32, kEv = 16;
}  // namespace octo
