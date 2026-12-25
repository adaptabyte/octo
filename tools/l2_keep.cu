// l2_keep.cu - do weights prefetched into L2 survive other reads, and does an eviction hint help?
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
template <int H> __device__ __forceinline__ void pf2(const void* p) { if constexpr (H) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p)); else asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
template <int H> __device__ __forceinline__ uint4 rd(const void* p) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
template <int H> __device__ uint32_t readall(const uint8_t* p, size_t n, int t, int T) { uint4 a = make_uint4(0, 0, 0, 0); for (size_t i = (size_t) t * 16; i < n; i += (size_t) T * 64) { uint4 v[4]; for (int k = 0; k < 4; ++k) { const size_t o = i + (size_t) k * T * 16; v[k] = o < n ? rd<H>(p + o) : make_uint4(0, 0, 0, 0); } for (int k = 0; k < 4; ++k) { a.x ^= v[k].x; a.y ^= v[k].y; a.z ^= v[k].z; a.w ^= v[k].w; } } return a.x ^ a.y ^ a.z ^ a.w; }
// rounds of: prefetch `keep` bytes (paced), read `other` bytes, read the kept ones back (timed); every round on fresh memory, as a run of layers would
template <int H> __global__ void run(const uint8_t* A, size_t keep, const uint8_t* B, size_t other, int rounds, uint32_t pace, uint32_t* out) {
    const int t = threadIdx.x, T = blockDim.x; const size_t n = keep / gridDim.x / 8192 * 8192, m = other / gridDim.x / 8192 * 8192; uint32_t junk = 0, tot = 0;
    for (int r = 0; r < rounds; ++r) {
        const uint8_t *p = A + (size_t) r * keep + (size_t) blockIdx.x * n, *q = B + (size_t) r * other + (size_t) blockIdx.x * m; __syncthreads(); const uint32_t c0 = (uint32_t) clock64();
        if (t < 32) for (int i = t; i < (int) (n / 128); i += 32) { pf2<H>(p + (size_t) i * 128); const uint32_t due = c0 + (uint32_t) ((i / 32 + 1) * pace); while ((int32_t) ((uint32_t) clock64() - due) < 0) {} }
        __syncthreads(); junk ^= readall<0>(q, m, t, T); __syncthreads(); const uint32_t c1 = (uint32_t) clock64(); junk ^= readall<0>(p, n, t, T); __syncthreads(); if (r >= 4) tot += (uint32_t) clock64() - c1;
    }
    if (t == 0) out[blockIdx.x] = tot / (rounds - 4); if (junk == 77777u) out[0] = 0;
}
int main() {
    CK(cudaSetDevice(2)); uint8_t *a, *b; CK(cudaMalloc(&a, (size_t) 2 << 30)); CK(cudaMalloc(&b, (size_t) 2 << 30)); CK(cudaMemset(a, 1, (size_t) 2 << 30)); CK(cudaMemset(b, 1, (size_t) 2 << 30)); uint32_t* o; CK(cudaMalloc(&o, 4096));
    std::printf("reading the prefetched weights back, us (2.1 TB/s from L2, 0.41 from memory)\n");
    for (int keep : {8, 16, 20, 24, 28}) for (int other : {0, 8, 16, 24}) { std::printf("  %2d MB kept, %2d MB of experts read between:", keep, other); for (int h = 0; h < 2; ++h) { if (h) run<1><<<36, 512>>>(a, (size_t) keep << 20, b, (size_t) other << 20, 24, 900, o); else run<0><<<36, 512>>>(a, (size_t) keep << 20, b, (size_t) other << 20, 24, 900, o); uint32_t v[36]; CK(cudaMemcpy(v, o, sizeof v, cudaMemcpyDeviceToHost)); uint32_t m = 0; for (uint32_t x : v) m = std::max(m, x); std::printf("  %s %5.1f", h ? "evict last" : "plain", m / 2800.0); } std::printf("   (all hits %.1f, none %.1f)\n", keep / 2.05, keep / 0.4); }
}
