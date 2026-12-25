// mma_bench.cu - the tensor-core products: exactness against the CPU, and speed against the memory's.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "../src/tc.cuh"
using namespace octo;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
constexpr int D = 5120;
TC uint64_t pol() { uint64_t c; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(c)); return c; }
TC uint4 ld16(const void* p) { uint4 v; asm("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol())); return v; }
TC uint32_t ld4(const void* p) { uint32_t v; asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol())); return v; }
// gate and up rows of nE experts: tile rows [nE * 2 * R / 16], each 80 x 512 bytes of codes and 80 x 32 of scales; a block of 16 warps takes a tile row, 320 columns a warp
__global__ void __launch_bounds__(544) gate_mma(const uint8_t* const* slot, int nE, int R, const uint4* x, const float* sx, float* out) {
    __shared__ float part[16][32][4]; const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, j = lane & 3; if (warp >= 16) return;
    uint4 b[10]; float2 s[10]; for (int u = 0; u < 10; ++u) { b[u] = x[(warp * 10 + u) * 32 + lane]; s[u] = reinterpret_cast<const float2*>(sx)[(warp * 10 + u) * 4 + j]; }
    const int per = R / 8, total = nE * per;       // R / 16 gate tile rows, then as many of up
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
        const uint8_t* e = slot[t / per]; const int r = t % per; const uint8_t *c = e + ((size_t) r * 80 + warp * 5) * 512 + lane * 16, *z = e + (size_t) R * 5120 + ((size_t) r * 80 + warp * 5) * 32 + g * 4;
        uint4 q[5]; uint32_t k[5]; for (int i = 0; i < 5; ++i) { q[i] = ld16(c + i * 512); k[i] = ld4(z + i * 32); }
        float acc[4] = {0, 0, 0, 0};
        for (int i = 0; i < 5; ++i) for (int u = 0; u < 2; ++u) {
            const uint4& f = b[2 * i + u]; const float2& v = s[2 * i + u]; float m[4] = {0, 0, 0, 0}; mma(m, fp4_frag(u ? q[i].z : q[i].x), f.x, f.y); mma(m, fp4_frag(u ? q[i].w : q[i].y), f.z, f.w);
            const float z0 = __uint_as_float(((u ? k[i] >> 16 : k[i]) & 255u) << 23), z1 = __uint_as_float(((u ? k[i] >> 24 : k[i] >> 8) & 255u) << 23);
            acc[0] += m[0] * (z0 * v.x); acc[1] += m[1] * (z0 * v.y); acc[2] += m[2] * (z1 * v.x); acc[3] += m[3] * (z1 * v.y);
        }
        *reinterpret_cast<float4*>(part[warp][lane]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __barrier_sync_count(1, 512);
        if (warp < 4) { float r2 = 0; const int i = warp; for (int w = 0; w < 16; ++w) r2 += part[w][lane][i]; out[(size_t) t * 128 + ((i >> 1) * 8 + g) * 8 + 2 * j + (i & 1)] = r2 * kFp4; }
        __barrier_sync_count(1, 512);
    }
}
// y = A x for FP8 rows, C = 32 * U * T columns: T warps a tile row, U units a warp
template <int U, int T> __global__ void __launch_bounds__(544) rows_mma(const uint8_t* A, const uint8_t* Z, int R, const uint4* x, const float* sx, float* out) {
    __shared__ float part[16][32][4]; const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, j = lane & 3, me = warp % T, team = warp / T, nt = 16 / T; if (warp >= 16) return;
    uint4 b[U]; float2 s[U]; for (int u = 0; u < U; ++u) { b[u] = x[(me * U + u) * 32 + lane]; s[u] = reinterpret_cast<const float2*>(sx)[(me * U + u) * 4 + j]; }
    for (int t0 = blockIdx.x; t0 * nt < R / 16; t0 += gridDim.x) {
        const int t = t0 * nt + team; const bool on = t < R / 16; float acc[4] = {0, 0, 0, 0};
        if (on) {
            const uint8_t *c = A + ((size_t) t * T + me) * U * 512 + lane * 16, *z = Z + ((size_t) (t >> 1) * T + me) * U; uint4 q[U]; uint32_t k[U]; for (int i = 0; i < U; ++i) { q[i] = ld16(c + i * 512); k[i] = z[i]; }
            for (int i = 0; i < U; ++i) { float m[4] = {0, 0, 0, 0}; mma(m, fp8_frag(q[i].x, q[i].y), b[i].x, b[i].y); mma(m, fp8_frag(q[i].z, q[i].w), b[i].z, b[i].w); const float f = __uint_as_float(k[i] << 23), f0 = f * s[i].x, f1 = f * s[i].y; acc[0] += m[0] * f0; acc[1] += m[1] * f1; acc[2] += m[2] * f0; acc[3] += m[3] * f1; }
        }
        *reinterpret_cast<float4*>(part[warp][lane]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __barrier_sync_count(1, 512);
        if (warp < 4 * nt) { const int i = warp & 3, tm = warp >> 2, tt = t0 * nt + tm; if (tt < R / 16) { float r2 = 0; for (int w = 0; w < T; ++w) r2 += part[tm * T + w][lane][i]; out[(size_t) tt * 128 + ((i >> 1) * 8 + g) * 8 + 2 * j + (i & 1)] = r2 * kFp8; } }
        __barrier_sync_count(1, 512);
    }
}
static uint16_t half_of(float v) { const __half h = __float2half_rn(v); uint16_t u; std::memcpy(&u, &h, 2); return u; }
static float e4m3(uint8_t c) { const int e = (c >> 3) & 15, m = c & 7; const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(8.f + (float) m, e - 10); return c & 128 ? -v : v; }
int main() {
    static const float kE2M1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    for (int d : {2, 0}) {
        CK(cudaSetDevice(d)); cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, d)); const int sm = pr.multiProcessorCount, R = pr.major >= 12 ? 320 : 256; cudaStream_t st; CK(cudaStreamCreate(&st)); std::printf("GPU %d %s, %d cores, R = %d\n", d, pr.name, sm, R);
        // inputs: 8 tokens, 5120 values each, FP16 with a scale a unit
        std::vector<float> xv(8 * D); std::vector<uint16_t> xh(8 * D); std::vector<float> xs(160 * 8); srand(5); for (auto& v : xv) v = (float) (rand() % 20001 - 10000) * 1e-4f * ((rand() % 97) ? 1.f : 40.f);
        for (int u = 0; u < 160; ++u) for (int w = 0; w < 8; ++w) { float mx = 0; for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(xv[(size_t) w * D + u * 32 + i])); int e; std::frexp(mx, &e); const float s = std::ldexp(1.f, e - 14); xs[(size_t) u * 8 + w] = s; for (int i = 0; i < 32; ++i) { const uint16_t h = half_of(xv[(size_t) w * D + u * 32 + i] / s); xh[((size_t) u * 8 + w) * 32 + unit_place(i)] = h; __half hh; std::memcpy(&hh, &h, 2); xv[(size_t) w * D + u * 32 + i] = __half2float(hh) * s; } }
        uint4* gx; float* gs; CK(cudaMalloc(&gx, xh.size() * 2)); CK(cudaMalloc(&gs, xs.size() * 4)); CK(cudaMemcpy(gx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
        // an expert's gate and up part with random codes
        const size_t sb = (size_t) R * 8160; const int slots = 1200; std::vector<uint8_t> code((size_t) 2 * R * D), sc((size_t) 2 * R * 160), h(sb); for (auto& c : code) c = (uint8_t) (rand() >> 5 & 15); for (auto& c : sc) c = (uint8_t) (118 + rand() % 8);
        for (int t = 0; t < R / 8; ++t) for (int q = 0; q < 80; ++q) { pack_fp4([&](int r, int c) { return (uint32_t) code[((size_t) t * 16 + r) * D + q * 64 + c]; }, &h[((size_t) t * 80 + q) * 512]); for (int g = 0; g < 8; ++g) for (int k = 0; k < 4; ++k) h[(size_t) R * 5120 + ((size_t) t * 80 + q) * 32 + g * 4 + k] = sc[((size_t) t * 16 + g + (k & 1) * 8) * 160 + q * 2 + (k >> 1)]; }
        uint8_t* pool; CK(cudaMalloc(&pool, sb * slots)); for (int s = 0; s < slots; ++s) CK(cudaMemcpy(pool + sb * s, h.data(), sb, cudaMemcpyHostToDevice));
        const int it = 100; const uint8_t** tab; CK(cudaMalloc(&tab, it * 24 * sizeof(void*))); { std::vector<const uint8_t*> p(it * 24); int s = 0; for (auto& q : p) q = pool + sb * (s++ % slots); CK(cudaMemcpy(tab, p.data(), p.size() * sizeof(void*), cudaMemcpyHostToDevice)); }
        float* out; CK(cudaMalloc(&out, (size_t) 24 * 2 * 320 * 8 * 4 + 5120 * 8 * 4));
        auto timeit = [&](const char* n, double bytes, auto&& f) { double best = 1e30; for (int rep = 0; rep < 4; ++rep) { CK(cudaStreamSynchronize(st)); const double t0 = now_us(); for (int i = 0; i < it; ++i) f(i); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); best = std::min(best, (now_us() - t0) / it); } std::printf("  %-40s %7.2f us  %6.1f GB/s\n", n, best, bytes / best / 1e3); };
        gate_mma<<<sm, 544, 0, st>>>(tab, 1, R, gx, gs, out); CK(cudaGetLastError()); std::vector<float> y((size_t) 2 * R * 8); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(y.data(), out, y.size() * 4, cudaMemcpyDeviceToHost));
        { double worst = 0; for (int r = 0; r < 2 * R; r += 7) for (int w = 0; w < 8; ++w) { double s = 0, a = 0; for (int c = 0; c < D; ++c) { const double p = (double) kE2M1[code[(size_t) r * D + c]] * std::ldexp(1.0, (int) sc[(size_t) r * 160 + c / 32] - 127) * xv[(size_t) w * D + c]; s += p; a += std::fabs(p); } worst = std::max(worst, std::fabs(y[(size_t) r * 8 + w] - s) / a); } std::printf("  FP4 rows, 8 tokens: largest error %.1e of the sum of magnitudes\n", worst); }
        timeit("an empty launch", 0, [&](int i) { gate_mma<<<sm, 544, 0, st>>>(tab, 0, R, gx, gs, out); });
        for (int nE : {6, 18}) { char n[64]; std::snprintf(n, 64, "FP4 gate and up, %d experts, 8 tokens", nE); timeit(n, nE * R * 5440.0, [&](int i) { gate_mma<<<sm, 544, 0, st>>>(tab + i * 24, nE, R, gx, gs, out); }); }
        // FP8: [5120][2048] and [8192][1280]
        const int RR = 8192; std::vector<uint8_t> c8((size_t) RR * 1280), z8((size_t) RR / 32 * 40), h8(c8.size()); for (auto& c : c8) { c = (uint8_t) (rand() >> 5); if ((c & 127) == 127) c &= 0xfe; } for (auto& c : z8) c = (uint8_t) (110 + rand() % 8);
        for (int t = 0; t < RR / 16; ++t) for (int q = 0; q < 40; ++q) pack_fp8([&](int r, int c) { return (uint32_t) c8[((size_t) t * 16 + r) * 1280 + q * 32 + c]; }, &h8[((size_t) t * 40 + q) * 512]);
        uint8_t *m8, *gz; CK(cudaMalloc(&m8, h8.size() * 100)); CK(cudaMalloc(&gz, z8.size())); for (int i = 0; i < 100; ++i) CK(cudaMemcpy(m8 + h8.size() * i, h8.data(), h8.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(gz, z8.data(), z8.size(), cudaMemcpyHostToDevice));
        float* o2; CK(cudaMalloc(&o2, (size_t) RR * 8 * 4)); rows_mma<10, 4><<<sm, 544, 0, st>>>(m8, gz, RR, gx, gs, o2); CK(cudaGetLastError()); y.resize((size_t) RR * 8); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(y.data(), o2, y.size() * 4, cudaMemcpyDeviceToHost));
        { double worst = 0; for (int r = 0; r < RR; r += 37) for (int w = 0; w < 8; ++w) { double s = 0, a = 0; for (int c = 0; c < 1280; ++c) { const double p = (double) e4m3(c8[(size_t) r * 1280 + c]) * std::ldexp(1.0, (int) z8[(size_t) (r / 32) * 40 + c / 32] - 127) * xv[(size_t) w * D + c]; s += p; a += std::fabs(p); } worst = std::max(worst, std::fabs(y[(size_t) r * 8 + w] - s) / a); } std::printf("  FP8 rows, 8 tokens: largest error %.1e of the sum of magnitudes\n", worst); }
        timeit("FP8 [8192][1280], 4 warps a row", RR * 1280.0, [&](int i) { rows_mma<10, 4><<<sm, 544, 0, st>>>(m8 + h8.size() * (i % 100), gz, RR, gx, gs, o2); });
        timeit("FP8 [2048][5120], 16 warps a row", RR * 1280.0, [&](int i) { rows_mma<10, 16><<<sm, 544, 0, st>>>(m8 + h8.size() * (i % 100), gz, RR / 4, gx, gs, o2); });
        std::fflush(stdout);
    }
    std::printf("DONE\n");
}
