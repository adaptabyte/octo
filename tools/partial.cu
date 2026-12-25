// partial.cu - how long a small store to another card's VRAM or to RAM takes to be seen, by its size, with and without a fence.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
__device__ __forceinline__ uint64_t gns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void st1(uint32_t* p, uint32_t v) { asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ldv(const uint32_t* p) { uint32_t v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
// one warp a side; n of its lanes store a word each, then wait for the other side's.  own: the poll goes to local VRAM unless the boxes are in RAM
__global__ void pong(uint32_t* to, const uint32_t* from, int n, int iters, int first, int fence, int spread, uint32_t* busy, uint32_t* res) {
    const int l = threadIdx.x; bool ok = true; const uint64_t t0 = gns(); uint32_t junk = 0;
    if (blockIdx.x > 0) { while (ldv(res) == 0 && gns() - t0 < 3000000000ull) for (int i = 0; i < 64; ++i) junk += ldv(busy + ((blockIdx.x * 7919u + i * 131u + l * 32u) & 0xFFFFFu)); if (junk == 12345u) busy[0] = junk; return; }   // (other cores load the memory system)
    for (int i = 1; i <= iters && ok; ++i) {
        if (first) { if (l < n) st1(to + l * spread, i); if (fence) __threadfence_system(); }
        if (l < n) while (ldv(from + l * spread) != (uint32_t) i) if (gns() - t0 > 3000000000ull) { ok = false; break; }
        ok = __all_sync(0xffffffffu, ok);
        if (!first) { if (l < n) st1(to + l * spread, i); if (fence) __threadfence_system(); }
    }
    __syncwarp(); if (l == 0) *res = ok ? 1 : 2;
}
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    struct P { int a, b; bool ram; const char* n; };
    for (P p : {P{2, 4, false, "5060 Ti <-> 5060 Ti, VRAM"}, P{2, 0, true, "5060 Ti <-> 3060, RAM"}}) {
        const int d[2] = {p.a, p.b}; cudaStream_t st[2]; uint32_t *box[2], *busy[2], *res[2];
        for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); CK(cudaStreamCreate(&st[i])); if (!p.ram) CK(cudaDeviceEnablePeerAccess(d[1 - i], 0)); if (p.ram) CK(cudaHostAlloc((void**) &box[i], 1 << 16, cudaHostAllocPortable | cudaHostAllocMapped)); else CK(cudaMalloc(&box[i], 1 << 16)); CK(cudaMalloc(&busy[i], 4 << 20)); CK(cudaMemset(busy[i], 0, 4 << 20)); CK(cudaMalloc(&res[i], 4)); }
        for (int blocks : {1, 24}) for (int fence : {0, 1}) { std::printf("%s, %s, %s: round trip us by words stored:", p.n, blocks > 1 ? "other cores busy" : "idle", fence ? "fence" : "no fence");
            for (int n : {1, 4, 8, 16, 20, 32}) for (int spread : {1}) {
                const int it = 3000; for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); if (p.ram) std::memset(box[i], 0, 1 << 16); else CK(cudaMemset(box[i], 0, 1 << 16)); CK(cudaMemset(res[i], 0, 4)); }
                const double t0 = now_us(); for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); pong<<<blocks, 32, 0, st[i]>>>(box[1 - i], box[i], n, it, i == 0, fence, spread, busy[i], res[i]); CK(cudaGetLastError()); }
                uint32_t r[2]; for (int i = 0; i < 2; ++i) { CK(cudaSetDevice(d[i])); CK(cudaStreamSynchronize(st[i])); CK(cudaMemcpy(&r[i], res[i], 4, cudaMemcpyDeviceToHost)); }
                std::printf(" %d: %.2f%s", n, (now_us() - t0) / it, r[0] == 1 && r[1] == 1 ? "" : "!"); }
            std::printf("\n"); }
    }
}
