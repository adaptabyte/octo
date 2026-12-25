// pf_test.cu - does prefetch.global.L2 bring weights into L2 ahead of their use, how much can be asked for at once, and how fast are L2 hits?
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
__device__ __forceinline__ void pf2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
// mode 0: none, 1: one prefetch a 128-byte line, 2: one a 32-byte sector, 3: loads of a word a line
__global__ void run(const uint8_t* base, size_t bytes, int mode, uint32_t wait_cy, uint32_t* out) {
    const int t = threadIdx.x, T = blockDim.x; const size_t n = bytes / gridDim.x / 8192 * 8192 + 8192; const uint8_t* p = base + (size_t) blockIdx.x * n; uint32_t junk = 0;
    __syncthreads(); const uint32_t c0 = (uint32_t) clock64();
    if (mode == 1) for (size_t i = (size_t) t * 128; i < n; i += (size_t) T * 128) pf2(p + i);
    if (mode == 2) for (size_t i = (size_t) t * 32; i < n; i += (size_t) T * 32) pf2(p + i);
    if (mode == 4) for (size_t i = (size_t) t * 16; i < n; i += (size_t) T * 16) junk ^= ((const uint4*) (p + i))->x;     // everything, to see how fast a second read is
    if (mode == 5) { constexpr int W = 32; const int lines = (int) (n / 128); if (t < W) for (int i = t; i < lines; i += W) { pf2(p + (size_t) i * 128); const uint32_t due = c0 + (uint32_t) ((i / W + 1) * wait_cy); while ((int32_t) ((uint32_t) clock64() - due) < 0) {} } }   // one warp asks for a line a lane every wait_cy cycles
    if (mode == 3) for (size_t i = (size_t) t * 128; i < n; i += (size_t) T * 128) junk += *(const uint32_t*) (p + i);
    __syncthreads(); const uint32_t c1 = (uint32_t) clock64();
    while ((uint32_t) clock64() - c0 < wait_cy) {}
    __syncthreads(); const uint32_t c2 = (uint32_t) clock64(); uint4 a = make_uint4(0, 0, 0, 0);
    for (size_t i = (size_t) t * 16; i < n; i += (size_t) T * 64) { uint4 v[4]; for (int k = 0; k < 4; ++k) { const size_t o = i + (size_t) k * T * 16; v[k] = o < n ? *(const uint4*) (p + o) : make_uint4(0, 0, 0, 0); } for (int k = 0; k < 4; ++k) { a.x ^= v[k].x; a.y ^= v[k].y; a.z ^= v[k].z; a.w ^= v[k].w; } }
    junk ^= a.x ^ a.y ^ a.z ^ a.w; __syncthreads(); const uint32_t c3 = (uint32_t) clock64();
    if (t == 0) { out[blockIdx.x * 2] = c1 - c0; out[blockIdx.x * 2 + 1] = c3 - c2; } if (junk == 77777u) out[0] = 0;
}
int main() {
    for (int d : {2, 0}) {
        CK(cudaSetDevice(d)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, d)); const int sm = pr.multiProcessorCount; const double mhz = d == 2 ? 2900 : 1850; uint8_t* buf; const size_t cap = (size_t) 6 << 30; CK(cudaMalloc(&buf, cap)); CK(cudaMemset(buf, 1, cap)); uint32_t* o; CK(cudaMalloc(&o, 4096)); size_t at = 0;
        size_t l2 = 0; std::printf("%s: %d cores; read times in us (at %.0f MHz)\n", pr.name, sm, mhz); (void) l2;
        auto go = [&](size_t bytes, int mode, uint32_t w) { double iss = 0, rd = 0; const int it = 12; for (int k = 0; k < it; ++k) { if (at + bytes + (4 << 20) > cap) at = 0; run<<<sm, 512>>>(buf + at, bytes, mode, w, o); at += (bytes + (4 << 20)) & ~(size_t) 0xfffff; uint32_t h[128]; CK(cudaMemcpy(h, o, sm * 8, cudaMemcpyDeviceToHost)); uint32_t a = 0, b = 0; for (int i = 0; i < sm; ++i) { a = std::max(a, h[2 * i]); b = std::max(b, h[2 * i + 1]); } iss += a; rd += b; } std::printf("  %6.1f+%5.1f", iss / it / mhz, rd / it / mhz); };
        std::printf("read everything, then again:\n"); for (size_t mb : {1, 2, 4, 8, 12, 16, 20, 24, 28, 32}) { std::printf(" %zu MB", mb); go(mb << 20, 4, 0); } std::printf("\n");
        std::printf("one warp prefetching 4 KB every N cycles, then a full read (8 MB):\n"); for (int cy : {200, 400, 600, 800, 900, 1000, 1100, 1200, 1400, 1800}) { std::printf(" %d", cy); go((size_t) 8 << 20, 5, (uint32_t) cy); } std::printf("\n");
        CK(cudaFree(buf));
    }
}
