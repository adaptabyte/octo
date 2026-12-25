// icache.cu - how much code a core holds and what running past it costs: straight-line code of N KB run in a loop by one or all warps.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cstdint>
template <int N> struct Code { __device__ __forceinline__ static void run(uint32_t& x, uint32_t a) { if constexpr (N >= 16) { Code<N / 2>::run(x, a); Code<N - N / 2>::run(x, a); } else { asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(a)); if constexpr (N > 1) Code<N - 1>::run(x, a); } } };
template <int KB> __global__ void code(uint32_t* out, int loops, uint32_t a, int stagger) {
    uint32_t x = threadIdx.x; if (stagger) { const uint64_t c = clock64(); while (clock64() - c < (uint64_t) blockIdx.x * stagger) {} }
    __syncthreads(); Code<KB * 64>::run(x, a); __syncthreads(); const uint64_t t0 = clock64();
    for (int i = 0; i < loops; ++i) { Code<KB * 64>::run(x, a); }
    __syncthreads(); const uint64_t t1 = clock64(); if (threadIdx.x == 0) out[blockIdx.x] = (uint32_t) (t1 - t0); if (x == 12345u) out[0] = 1;
}
template <int KB> void go(int nb, double) {
    uint32_t *o; cudaMalloc(&o, 4096); std::printf("%4d KB:", KB);
    for (int th : {32, 128, 480}) { const int L = 20; code<KB><<<nb, th>>>(o, L, 3u, 0); if (auto e = cudaGetLastError()) { std::printf("%s\n", cudaGetErrorString(e)); return; } uint32_t v[64]; cudaMemcpy(v, o, nb * 4, cudaMemcpyDeviceToHost); double s = 0; for (int i = 0; i < nb; ++i) s += v[i]; s /= nb;
        std::printf("  %3d threads %7.0f cycles a pass, %.2f a warp instruction and quarter core", th, s / L, s / L / (KB * 64) / ((th + 127) / 128)); }
    std::printf("\n"); std::fflush(stdout); cudaFree(o);
}
int main() { cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); std::printf("%s, %d cores\n", p.name, p.multiProcessorCount); const int n = p.multiProcessorCount;
    go<8>(n, 0); go<16>(n, 0); go<24>(n, 0); go<32>(n, 0); go<48>(n, 0); go<64>(n, 0); go<96>(n, 0); go<112>(n, 0); go<128>(n, 0); go<160>(n, 0); go<192>(n, 0); go<256>(n, 0); go<384>(n, 0); go<512>(n, 0); }
