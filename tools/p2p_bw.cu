// p2p_bw.cu - how fast kernels can push small messages to a peer's VRAM or to RAM: blocks, store width, and arrival seen by polling the data itself
// (no fences: the receiver waits until no word holds the empty pattern).
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
__device__ __forceinline__ uint64_t gns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void st4(float4* p, float4 v) { asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
__device__ __forceinline__ float4 ldv(const float4* p) { float4 v; asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v; }
constexpr uint32_t kEmpty = 0xFFFFFFFFu;   // a NaN no sum produces
// both cards: write n float4 to the other's box (slot it & 1), then wait for the same from it, clearing what was read for its next use
template <int kT>
__global__ void __launch_bounds__(kT) swap_loop(float4* to, float4* from, int n, int stride, int iters, uint32_t* res, uint64_t* t_out) {
    const int t = blockIdx.x * kT + threadIdx.x, T = gridDim.x * kT;
    const uint64_t t0 = gns(); bool ok = true;
    for (int it = 0; it < iters && ok; ++it) {
        const int sl = it & 1; const float v = (float) it;
        for (int i = t; i < n; i += T) st4(to + (size_t) sl * stride + i, make_float4(v, v, v, v));
        for (int i = t; i < n && ok; i += T) {
            float4* p = from + (size_t) sl * stride + i; float4 g; uint32_t k = 0;
            do { g = ldv(p); if ((++k & 0xffffu) == 0 && gns() - t0 > 4000000000ull) { ok = false; break; } }
            while (__float_as_uint(g.x) == kEmpty || __float_as_uint(g.y) == kEmpty || __float_as_uint(g.z) == kEmpty || __float_as_uint(g.w) == kEmpty);
            const float e = __uint_as_float(kEmpty); st4(p, make_float4(e, e, e, e));
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) { *t_out = gns() - t0; *res = ok ? 1 : 2; }
}
__global__ void push(float4* to, int n, int reps) { const int t = blockIdx.x * blockDim.x + threadIdx.x, T = gridDim.x * blockDim.x; for (int r = 0; r < reps; ++r) for (int i = t; i < n; i += T) st4(to + i, make_float4(r, r, r, r)); __threadfence_system(); }
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    struct P { int a, b; const char* n; }; uint32_t* res; CK(cudaHostAlloc(&res, 4096, cudaHostAllocPortable | cudaHostAllocMapped)); uint64_t* tm = (uint64_t*) (res + 512);
    for (P p : {P{2, 4, "5060Ti-5060Ti across roots"}, P{2, 3, "5060Ti-5060Ti same root"}, P{0, 7, "3060-3060"}, P{2, 0, "5060Ti-3060 through RAM"}}) {
        const int d[2] = {p.a, p.b}; cudaStream_t st[2]; float4 *box[2], *to[2], *from[2]; const int cap = 1 << 16; const bool ram = p.a == 2 && p.b == 0;
        for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); CK(cudaStreamCreate(&st[i])); if (!ram) CK(cudaDeviceEnablePeerAccess(d[1 - i], 0)); if (ram) CK(cudaHostAlloc((void**) &box[i], 2 * cap * 16, cudaHostAllocPortable | cudaHostAllocMapped)); else CK(cudaMalloc(&box[i], 2 * cap * 16)); }
        for (int i = 0; i < 2; ++i) { from[i] = box[i]; to[i] = box[1 - i]; }
        std::printf("%s\n", p.n);
        { const size_t n = cap; for (int bl : {1, 4, 16}) { CK(cudaSetDevice(d[0])); push<<<bl, 256, 0, st[0]>>>(to[0], n, 1); CK(cudaStreamSynchronize(st[0])); const double t0 = now_us(); push<<<bl, 256, 0, st[0]>>>(to[0], n, 64); CK(cudaStreamSynchronize(st[0])); std::printf("  one-way stores, %2d blocks: %.1f GB/s\n", bl, 64.0 * n * 16 / (now_us() - t0) / 1e3); } }
        for (int kb : {2, 8, 16, 32, 64}) { std::printf("  swap %2d KB each way:", kb); for (int bl : {1, 2, 4, 8, 16}) {
            const int n = kb * 64, it = 4000; for (int i = 0; i < 2; ++i) { if (ram) memset(box[i], 0xff, 2 * cap * 16); else { CK(cudaSetDevice(d[i])); CK(cudaMemset(box[i], 0xff, 2 * cap * 16)); } res[64 * i] = 0; }
            for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); swap_loop<256><<<bl, 256, 0, st[i]>>>(to[i], from[i], n, cap, it, res + 64 * i, tm + i); CK(cudaGetLastError()); }
            for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); CK(cudaStreamSynchronize(st[i])); }
            std::printf("  %db %.2f us%s", bl, tm[0] / 1e3 / it, res[0] == 1 && res[64] == 1 ? "" : "!"); } std::printf("\n"); }
    }
    std::printf("P2P_BW_DONE\n");
}
