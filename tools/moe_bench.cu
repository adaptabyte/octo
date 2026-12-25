// moe_bench.cu - the prompt reader's experts kernel alone, on both kinds of card: how long jobs of different sizes take, and what each part of them costs.
#include "../src/sweep.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>
using namespace octo;
#ifndef ONLY_X
constexpr int R0 = RT, R1 = 0, F0 = FT; const int kDev = 2;
#else
constexpr int R0 = RX, R1 = RT, F0 = FX; const int kDev = 0;
#endif
int main() {
    CK(cudaSetDevice(kDev)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, kDev)); const int sm = p.multiProcessorCount; std::printf("%s, %d cores\n", p.name, sm); constexpr int C = 4096; const size_t part = C / 8 * kUS * kUnitWords;
    uint8_t* pool; const int slots = 200; const size_t slot = slice_bytes(RT); CK(cudaMalloc(&pool, slots * slot)); { std::vector<uint8_t> v(slot); for (size_t i = 0; i < slot; ++i) v[i] = (uint8_t) (i * 2654435761u >> 13 & 0x55); for (int s = 0; s < slots; ++s) CK(cudaMemcpy(pool + s * slot, v.data(), slot, cudaMemcpyHostToDevice)); }
    uint32_t* x; float* y; CK(cudaMalloc(&x, 4 * part * 4)); CK(cudaMemset(x, 0, 4 * part * 4)); CK(cudaMalloc(&y, (size_t) C * D * 4)); CK(cudaMemset(y, 0, (size_t) C * D * 4)); Job* J; Pair* P; CK(cudaHostAlloc(&J, 1 << 20, cudaHostAllocMapped)); CK(cudaHostAlloc(&P, 1 << 24, cudaHostAllocMapped)); for (int i = 0; i < 65536; ++i) P[i] = {(int) ((unsigned) i * 2654435761u >> 20) % C, 1.f, 1.f, 0};
    constexpr size_t bytes = experts_bytes<R0, R1, F0>(); CK(cudaFuncSetAttribute(experts_kernel<R0, R1, F0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes));
    BExperts a{}; a.jobs = J; a.pairs = P; a.x = x; a.part = part; a.k = 1; a.y = y; a.sgu = pool; a.sgu_s = pool + 100 * slot; a.sd = pool + 50 * slot; a.sd_s = pool + 101 * slot;
    for (int dbg : {0, 1, 2, 6}) for (int kind : {0, 2}) for (int cnt : {64, 32}) { a.dbg = dbg;
        if (kind == 1 && !R1) continue; const int n = sm * 8, R = kind == 0 ? R0 : kind == 1 ? R1 : F0; for (int i = 0; i < n; ++i) J[i] = {pool + (size_t) (i % slots) * slot, i * 64 % 65000, cnt, kind, 0};
        double best = 1e30; for (int r = 0; r < 4; ++r) { const double t = now_us(); experts_kernel<R0, R1, F0><<<n, kN, bytes>>>(a); CK(cudaDeviceSynchronize()); best = std::min(best, now_us() - t); }
        const double macs = (double) n * cnt * R * 3 * D, w = (double) n * R * 3 * D * (kind == 2 ? 1.03 : 0.53); std::printf("%s kind %d (%d rows), %2d tokens: %6.1f us a job a core, %5.1f T products/s, weights at %5.0f GB/s\n", dbg == 0 ? "all        " : dbg == 1 ? "first stage" : dbg == 2 ? "second     " : "no atomics ", kind, R, cnt, best * sm / n, macs / best / 1e6, w / best / 1e3);
    }
    std::printf("DONE\n");
}
