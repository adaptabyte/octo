// helper.cu - a decode window on a helper card: for every layer, the experts' input from RAM, this card's rows of the experts (experts.cuh), and the
// partial outputs back through RAM to the trunk cards that own the dimensions.  One kernel, one block a core, chained by data like trunk.cu.
#include "experts.cuh"
namespace octo {
struct Helper {
    const HelperWindow& a; float* sh; PlanRec* pr; Env env; const int W, b, nb, t, lane; uint32_t c0 = 0;
    DEV Helper(const HelperWindow& a_, float* sh_) : a(a_), sh(sh_ + kPlan * 4), pr(reinterpret_cast<PlanRec*>(sh_)), env{a_.abort_, a_.fail, false, (uint32_t) a_.me * 40 + blockIdx.x}, W(a_.W), b(blockIdx.x), nb(gridDim.x), t(threadIdx.x), lane(threadIdx.x & 31) {}
    DEV void event(int l, int i) { if (a.ev && b == 0 && t == 0) a.ev[l * kEv + i] = gns(); }
    DEV void mark(int i) { if (a.prof && t == 0) { const uint32_t c = (uint32_t) clock64(); if (i >= 0) a.prof[(size_t) b * kProf + i] += c - c0; c0 = c; } }
    DEV void clear(uint32_t* p, int words) { const int n = words / 4; for (int i = lo(n, b, nb) + t, e = lo(n, b + 1, nb); i < e; i += kN) st4u(p + 4 * i, make_uint4(kEmpty, kEmpty, kEmpty, kEmpty)); }
    DEV void run() {
        for (int l = a.l0; l < a.l1; ++l) {
            const int par = (l + a.flip) & 1, w8 = l < a.l0 + 2 ? max(a.W, a.Wp) : a.W; const LayerX& L = a.L[l]; mark(-1); if (l == a.l0 && a.ev && b == 0 && t == 0) set_clocks(a.ev, a.ping, a.tag);
            const ExpertIO io{a.x[par], a.ar[par], a.ar[par ^ 1], a.as_[par], a.as_[par ^ 1], a.planv[par], a.plan + (size_t) l * kPlan, L.sgu, L.sgu_s, L.sd, L.sd_s, a.pool, a.ready, a.slot, a.tag + l, a.kf[l], a.ev ? a.ev + l * kEv + 8 : nullptr}; Experts<RX, FX> E(io, env, nb, W, pr, sh);
            E.relay(a.ramC[par], -1, 0x810 + l);
            E.input(0x830 + l); mark(0); event(l, 0);
            if (FX) E.shared_sums(); mark(6); event(l, 2); E.plan(0x820 + l); mark(1); event(l, 9); if (FX) E.shared_acts(); E.gate(); mark(3); event(l, 10); clear(a.x[par ^ 1], kUD * kUnitWords);
            E.down([&](int o, int w, float4 v) { st4(a.ramD[par][o / S] + (size_t) w * S + o % S, v); }, 0x840 + l); E.clear(w8); wsync(); mark(5); event(l, 11);
        }
    }
};
__global__ void __launch_bounds__(kN, 1) helper_kernel(const __grid_constant__ HelperWindow a) { extern __shared__ __align__(16) float sh[]; Helper x(a, sh); x.run(); }
void launch_helper(const HelperWindow& a, int blocks, cudaStream_t st) {
    constexpr size_t bytes = (kPlan * 4 + Experts<RX, FX>::words(0)) * 4; static bool set[NG] = {}; if (!set[a.me]) { CK(cudaFuncSetAttribute(helper_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes)); set[a.me] = true; }
    helper_kernel<<<blocks, kN, bytes, st>>>(a); CK(cudaGetLastError());
}
}  // namespace octo
