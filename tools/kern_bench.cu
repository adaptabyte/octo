// kern_bench.cu - how close the decode kernels come to each card's memory bandwidth.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "fpdec.cuh"
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int D = 5120;
// ---- a routed expert's slice of R intermediate rows: gate codes [R][2560], up codes [R][2560], down codes [R/32][5120][16],
//      then the scales: gate [R][160], up [R][160], down [R/32][5120]
__device__ __forceinline__ const uint8_t* gate_c(const uint8_t* b, int R) { return b; }
__device__ __forceinline__ const uint8_t* up_c(const uint8_t* b, int R) { return b + (size_t) R * 2560; }
__device__ __forceinline__ const uint8_t* down_c(const uint8_t* b, int R) { return b + (size_t) R * 5120; }
__device__ __forceinline__ const uint8_t* gate_s(const uint8_t* b, int R) { return b + (size_t) R * 7680; }
__device__ __forceinline__ const uint8_t* up_s(const uint8_t* b, int R) { return b + (size_t) R * 7840; }
__device__ __forceinline__ const uint8_t* down_s(const uint8_t* b, int R) { return b + (size_t) R * 8000; }

template <int K> __device__ __forceinline__ void dot4_step(uint4 v, const float* x, float& s) {
    const uint32_t w = K < 8 ? v.x : K < 16 ? v.y : K < 24 ? v.z : v.w;
    s = fmaf(e2m1_of<K & 7>(w), x[K], s);
    if constexpr (K + 1 < 32) dot4_step<K + 1>(v, x, s);
}
__device__ __forceinline__ float dot32_fp4(uint4 v, const float* x) { float s = 0; dot4_step<0>(v, x, s); return s; }
template <int K> __device__ __forceinline__ void dot8_step(uint4 v, const float* x, float& s) {
    const uint32_t w = K < 4 ? v.x : K < 8 ? v.y : K < 12 ? v.z : v.w;
    s = fmaf(e4m3_of<K & 3>(w), x[K], s);
    if constexpr (K + 1 < 16) dot8_step<K + 1>(v, x, s);
}
__device__ __forceinline__ float dot16_fp8(uint4 v, const float* x) { float s = 0; dot8_step<0>(v, x, s); return s; }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ uint4 ldc(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }

// gate and up of nE experts for one token.  A team of 5 warps shares a row (1024 columns a warp, 32 a thread), so a thread's 32 inputs stay
// in registers for every row it reads.  Two rows (four 16-byte loads) are in flight a thread.
template <int kTeams>
__global__ void __launch_bounds__(160 * kTeams) gate_up(const float* x, const uint8_t* const* slot, const float* wt, int nE, int R, float* a) {
    constexpr int kMaxRows = 192;
    __shared__ float part[kTeams][kMaxRows][2][5];
    const int tid = threadIdx.x, team = tid / 160, t = tid % 160, warp = t / 32;
    float xs[32];
    for (int i = 0; i < 32; i += 4) { const float4 v = *reinterpret_cast<const float4*>(x + t * 32 + i); xs[i] = v.x * kE2M1in; xs[i + 1] = v.y * kE2M1in; xs[i + 2] = v.z * kE2M1in; xs[i + 3] = v.w * kE2M1in; }
    const int nteam = gridDim.x * kTeams, me = blockIdx.x * kTeams + team, total = nE * R;
    int k = 0;
    for (int u = me; u < total; u += 2 * nteam, k += 2) {
        const int u1 = u + nteam; const bool two = u1 < total;
        const int e0 = u / R, r0 = u % R, e1 = two ? u1 / R : e0, r1 = two ? u1 % R : r0;
        const uint8_t *b0 = slot[e0], *b1 = slot[e1];
        const uint4 g0 = ldc(gate_c(b0, R) + (size_t) r0 * 2560 + t * 16), p0 = ldc(up_c(b0, R) + (size_t) r0 * 2560 + t * 16);
        const uint4 g1 = ldc(gate_c(b1, R) + (size_t) r1 * 2560 + t * 16), p1 = ldc(up_c(b1, R) + (size_t) r1 * 2560 + t * 16);
        const uint32_t sg0 = gate_s(b0, R)[r0 * 160 + t], sp0 = up_s(b0, R)[r0 * 160 + t], sg1 = gate_s(b1, R)[r1 * 160 + t], sp1 = up_s(b1, R)[r1 * 160 + t];
        const float a0 = wsum(dot32_fp4(g0, xs) * ue8m0(sg0)), a1 = wsum(dot32_fp4(p0, xs) * ue8m0(sp0));
        const float a2 = wsum(dot32_fp4(g1, xs) * ue8m0(sg1)), a3 = wsum(dot32_fp4(p1, xs) * ue8m0(sp1));
        if ((t & 31) == 0) { part[team][k][0][warp] = a0; part[team][k][1][warp] = a1; part[team][k + 1][0][warp] = a2; part[team][k + 1][1][warp] = a3; }
    }
    __syncthreads();
    int kk = 0;
    for (int u = me; u < total; u += nteam, ++kk) {
        if (kk % 160 != t) continue;
        float g = 0, p = 0; for (int i = 0; i < 5; ++i) { g += part[team][kk][0][i]; p += part[team][kk][1][i]; }
        g = fminf(g * kE2M1out, 10.f); p = fmaxf(fminf(p * kE2M1out, 10.f), -10.f);
        a[u] = g / (1.f + expf(-g)) * p * wt[u / R];
    }
}
// down of nE experts: a warp has 32 outputs and every nsub-th (expert, 32-column) unit, whose 32 activations come from shared memory
template <int kSub, int kOut>
__global__ void __launch_bounds__(32 * kSub * kOut) down(const float* a, const uint8_t* const* slot, int nE, int R, float* y) {
    constexpr int kMaxA = 8 * 320;
    __shared__ float as[kMaxA]; __shared__ float part[kOut * 32][kSub];
    const int tid = threadIdx.x, nt = 32 * kSub * kOut, lane = tid & 31, warp = tid / 32, og = warp / kSub, sub = warp % kSub, na = nE * R;
    for (int i = tid * 4; i < na; i += nt * 4) { const float4 v = *reinterpret_cast<const float4*>(a + i); *reinterpret_cast<float4*>(as + i) = make_float4(v.x * kE2M1in, v.y * kE2M1in, v.z * kE2M1in, v.w * kE2M1in); }
    __syncthreads();
    const int ncb = R / 32, units = nE * ncb;
    for (int o0 = blockIdx.x * kOut * 32; o0 < D; o0 += gridDim.x * kOut * 32) {
        const int o = o0 + og * 32 + lane;
        float s = 0;
        if (o < D) for (int u = sub; u < units; u += 4 * kSub) {
            uint4 c[4]; uint32_t sc[4]; int n = 0;
            for (int q = 0; q < 4; ++q) { const int v = u + q * kSub; if (v < units) { const uint8_t* b = slot[v / ncb]; const int cb = v % ncb; c[q] = ldc(down_c(b, R) + ((size_t) cb * D + o) * 16); sc[q] = down_s(b, R)[(size_t) cb * D + o]; n = q + 1; } }
            for (int q = 0; q < n; ++q) {
                float xs[32]; const float4* p = reinterpret_cast<const float4*>(as + (u + q * kSub) * 32);
                for (int i = 0; i < 8; ++i) { const float4 f = p[i]; xs[4 * i] = f.x; xs[4 * i + 1] = f.y; xs[4 * i + 2] = f.z; xs[4 * i + 3] = f.w; }
                s = fmaf(dot32_fp4(c[q], xs), ue8m0(sc[q]), s);
            }
        }
        part[og * 32 + lane][sub] = s;
        __syncthreads();
        if (sub == 0 && o < D) { float r = 0; for (int i = 0; i < kSub; ++i) r += part[og * 32 + lane][i]; y[o] = r * kE2M1out; }
        __syncthreads();
    }
}
// y = A x for an E4M3 matrix [N][C] with a scale a 32x32 block.  Rows go round teams of nw = C / 512 warps; a thread keeps its 16 inputs a load in registers.
template <int kCW, int kTeams>   // warps a row (C = 512 * kCW)
__global__ void __launch_bounds__(32 * kCW * kTeams) mv_fp8(const uint8_t* A, const uint8_t* S, const float* x, int N, float* y) {
    constexpr int C = 512 * kCW, kPT = 32 * kCW;
    __shared__ float part[kTeams][32][kCW];
    const int tid = threadIdx.x, team = tid / kPT, t = tid % kPT, warp = t / 32;
    float xs[16]; for (int i = 0; i < 16; i += 4) { const float4 v = *reinterpret_cast<const float4*>(x + t * 16 + i); xs[i] = v.x; xs[i + 1] = v.y; xs[i + 2] = v.z; xs[i + 3] = v.w; }
    // a team takes 32 rows at a time (one scale row): 32 rows, 4 loads in flight
    for (int b = blockIdx.x * kTeams + team; b < N / 32; b += gridDim.x * kTeams) {
        const float sc = ue8m0(S[(size_t) b * (C / 32) + t / 2]) * kE4M3;
        for (int r = 0; r < 32; r += 4) {
            const uint8_t* p = A + ((size_t) b * 32 + r) * C + t * 16;
            const uint4 c0 = ldc(p), c1 = ldc(p + C), c2 = ldc(p + 2 * C), c3 = ldc(p + 3 * C);
            const float s0 = wsum(dot16_fp8(c0, xs) * sc), s1 = wsum(dot16_fp8(c1, xs) * sc), s2 = wsum(dot16_fp8(c2, xs) * sc), s3 = wsum(dot16_fp8(c3, xs) * sc);
            if ((t & 31) == 0) { part[team][r][warp] = s0; part[team][r + 1][warp] = s1; part[team][r + 2][warp] = s2; part[team][r + 3][warp] = s3; }
        }
        __syncthreads();
        if (t < 32) { float s = 0; for (int i = 0; i < kCW; ++i) s += part[team][t][i]; y[(size_t) b * 32 + t] = s; }
        __syncthreads();
    }
}
int main(int argc, char** argv) {
    int nd; CK(cudaGetDeviceCount(&nd));
    for (int d : {2, 0}) {
        CK(cudaSetDevice(d)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, d)); const int sm = pr.multiProcessorCount;
        cudaStream_t st; CK(cudaStreamCreate(&st));
        const int R = pr.major >= 12 ? 320 : 256; const size_t sb = ((size_t) R * 8160 + 255) & ~(size_t) 255; const int slots = (int) ((size_t) 6 << 30) / 1 > 0 ? 1200 : 1200;
        uint8_t* pool; CK(cudaMalloc(&pool, sb * slots));
        { std::vector<uint8_t> h(sb); for (size_t i = 0; i < (size_t) R * 7680; ++i) h[i] = (uint8_t) (rand() >> 7); for (size_t i = (size_t) R * 7680; i < sb; ++i) h[i] = (uint8_t) (120 + rand() % 6); for (int s = 0; s < slots; ++s) CK(cudaMemcpyAsync(pool + sb * s, h.data(), sb, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st)); }
        float *x, *a, *y, *wt; CK(cudaMalloc(&x, 1 << 20)); CK(cudaMalloc(&a, 1 << 20)); CK(cudaMalloc(&y, 1 << 20)); CK(cudaMalloc(&wt, 4096));
        { std::vector<float> h(1 << 18); for (auto& v : h) v = (rand() % 2000 - 1000) * 1e-3f; CK(cudaMemcpy(x, h.data(), 1 << 20, cudaMemcpyHostToDevice)); CK(cudaMemcpy(wt, h.data(), 4096, cudaMemcpyHostToDevice)); }
        const int it = 150, nE = 6; const uint8_t** tab; CK(cudaMalloc(&tab, it * 8 * sizeof(void*)));
        { std::vector<const uint8_t*> h(it * 8); int s = 0; for (auto& p : h) p = pool + sb * (s++ % slots); CK(cudaMemcpy(tab, h.data(), h.size() * sizeof(void*), cudaMemcpyHostToDevice)); }
        auto timeit = [&](const char* n, double bytes, auto&& f) { double best = 1e30; for (int rep = 0; rep < 4; ++rep) { CK(cudaStreamSynchronize(st)); const double t0 = now_us(); for (int i = 0; i < it; ++i) f(i); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); best = std::min(best, (now_us() - t0) / it); }
            std::printf("  %-34s %7.2f us  %6.1f GB/s\n", n, best, bytes / best / 1e3); };
        std::printf("GPU %d %s, %d SMs, R=%d\n", d, pr.name, sm, R);
        const double gub = nE * R * 5440.0, dnb = nE * R * 2720.0;
        timeit("gate_up 1 team  x1/SM", gub, [&](int i) { gate_up<1><<<sm, 160, 0, st>>>(x, tab + i * 8, wt, nE, R, a); });
        timeit("gate_up 1 team  x3/SM", gub, [&](int i) { gate_up<1><<<sm * 3, 160, 0, st>>>(x, tab + i * 8, wt, nE, R, a); });
        timeit("gate_up 1 team  x5/SM", gub, [&](int i) { gate_up<1><<<sm * 5, 160, 0, st>>>(x, tab + i * 8, wt, nE, R, a); });
        timeit("gate_up 2 teams x2/SM", gub, [&](int i) { gate_up<2><<<sm * 2, 320, 0, st>>>(x, tab + i * 8, wt, nE, R, a); });
        timeit("down sub3 out1 x2/SM", dnb, [&](int i) { down<3, 1><<<sm * 2, 96, 0, st>>>(a, tab + i * 8, nE, R, y); });
        timeit("down sub3 out1 x4/SM", dnb, [&](int i) { down<3, 1><<<sm * 4, 96, 0, st>>>(a, tab + i * 8, nE, R, y); });
        timeit("down sub3 out5 x1/SM", dnb, [&](int i) { down<3, 5><<<sm, 480, 0, st>>>(a, tab + i * 8, nE, R, y); });
        timeit("down sub2 out4 x2/SM", dnb, [&](int i) { down<2, 4><<<sm * 2, 256, 0, st>>>(a, tab + i * 8, nE, R, y); });
        // q_b slice: [8192][1280 -> 1536], o_b [5120][2048], o_a [1024][4096]
        timeit("fp8 [5120][2048] t1 x4/SM", 5120 * 2048.0, [&](int i) { mv_fp8<4, 1><<<sm * 4, 128, 0, st>>>(pool + (size_t) (i % 100) * 11000000, pool, x, 5120, y); });
        timeit("fp8 [5120][2048] t2 x2/SM", 5120 * 2048.0, [&](int i) { mv_fp8<4, 2><<<sm * 2, 256, 0, st>>>(pool + (size_t) (i % 100) * 11000000, pool, x, 5120, y); });
        timeit("fp8 [2048][4096] t1 x2/SM", 2048 * 4096.0, [&](int i) { mv_fp8<8, 1><<<sm * 2, 256, 0, st>>>(pool + (size_t) (i % 100) * 11000000, pool, x, 2048, y); });
        timeit("empty launch", 0, [&](int i) { gate_up<1><<<1, 160, 0, st>>>(x, tab, wt, 0, R, a); });
    }
    std::printf("KERN_BENCH_DONE\n");
}
