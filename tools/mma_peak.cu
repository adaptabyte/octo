// mma_peak.cu - what the tensor cores of a card do at most: products alone, then with shared-memory loads and scaled sums as sweep.cuh has them.
#include "../src/kernels.cuh"
#include <algorithm>
#include <cstdio>
using namespace octo;
template <int V, int N> __global__ void __launch_bounds__(512, 1) peak(int iters, float* out) {
    extern __shared__ __align__(16) uint4 sx[]; const int t = threadIdx.x, lane = t & 31; for (int i = t; i < 2048; i += 512) sx[i] = make_uint4(i, 0, 0, i); __syncthreads();
    float acc[N][4]; for (auto& a : acc) for (float& v : a) v = 0; Frag a{(uint32_t) t & 0x3C003C00u, 0, 0, 0}, b = a; const float z = t < 1000 ? 1.f : 0.f;
    for (int k = 0; k < iters; ++k) for (int q = 0; q < N; ++q) {
        uint4 v = make_uint4(t, t, t, t); if (V >= 1) v = sx[((k * 8 + q) & 63) * 32 + lane];
        if (V >= 2) { float m[4] = {0, 0, 0, 0}; mma(m, a, v.x, v.y); mma(m, b, v.z, v.w); for (int i = 0; i < 4; ++i) acc[q][i] = fmaf(m[i], z, acc[q][i]); } else { mma(acc[q], a, v.x, v.y); mma(acc[q], b, v.z, v.w); }
    }
    float s = 0; for (auto& x : acc) for (float v : x) s += v; if (s == 12345.f) out[t] = s;
}
template <int V, int N> void run(const char* name, int sm, float* out) { const int it = 20000; double best = 1e30; for (int r = 0; r < 3; ++r) { const double t = now_us(); peak<V, N><<<sm, 512, 2048 * 16>>>(it, out); CK(cudaDeviceSynchronize()); best = std::min(best, now_us() - t); } std::printf("  %-40s %5.1f T products/s\n", name, (double) sm * 16 * it * N * 2 * 2048 / best / 1e6); }
int main() { for (int dev : {DEVICES}) { CK(cudaSetDevice(dev)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev)); std::printf("%s\n", p.name); float* out; CK(cudaMalloc(&out, 4096)); const int sm = p.multiProcessorCount;
    run<0, 8>("products alone, 8 sums", sm, out); run<0, 4>("products alone, 4 sums", sm, out); run<1, 8>("inputs from shared memory", sm, out); run<2, 8>("... and scaled sums", sm, out); run<2, 4>("... of 4 sums", sm, out); } }
