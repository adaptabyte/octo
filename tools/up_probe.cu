// up_probe.cu - what RAM delivers to the cards' copy engines: any set of cards at once, in pieces of an expert's size, and what card-to-card copies cost it.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const int dev[8] = {2, 4, 3, 5, 0, 1, 6, 7}; constexpr size_t P = 2621440, N = 256; uint8_t *ram[8], *box[8], *peer[8]; cudaStream_t up[8], out[8];
    for (int a = 0; a < 8; ++a) for (int b = 0; b < 8; ++b) if (a != b && a < 4 && b < 4) { CK(cudaSetDevice(dev[a])); CK(cudaDeviceEnablePeerAccess(dev[b], 0)); }
    for (int g = 0; g < 8; ++g) { CK(cudaSetDevice(dev[g])); CK(cudaHostAlloc((void**) &ram[g], P * N, 0)); std::memset(ram[g], g, P * N); CK(cudaMalloc(&box[g], P * 16)); CK(cudaMalloc(&peer[g], P * 16)); CK(cudaStreamCreate(&up[g])); CK(cudaStreamCreate(&out[g])); }
    // up: cards that read RAM; from: whose pinned pages they read (0: their own, 1: another card's); swap: trunk cards copy to each other meanwhile
    auto run = [&](const char* name, std::vector<int> cards, bool foreign, bool swap) {
        std::vector<std::thread> t; std::vector<double> gb(8, 0), px(8, 0); const double t0 = now();
        for (int g : cards) t.emplace_back([&, g] { CK(cudaSetDevice(dev[g])); size_t n = 0; cudaEvent_t e[4]; for (auto& x : e) CK(cudaEventCreate(&x)); while (now() - t0 < 0.6) { const uint8_t* s = ram[foreign ? (g + 4) % 8 : g]; for (int k = 0; k < 4; ++k) CK(cudaMemcpyAsync(box[g] + (n + k) % 16 * P, s + (n * 37 + k) % N * P, P, cudaMemcpyHostToDevice, up[g])); CK(cudaEventRecord(e[n / 4 % 4], up[g])); n += 4; if (n >= 16) CK(cudaEventSynchronize(e[n / 4 % 4])); } CK(cudaStreamSynchronize(up[g])); gb[g] = n * (double) P / (now() - t0) / 1e9; });
        if (swap) for (int g = 0; g < 4; ++g) t.emplace_back([&, g] { CK(cudaSetDevice(dev[g])); size_t n = 0; while (now() - t0 < 0.6) { for (int q = 0; q < 4; ++q) if (q != g) { CK(cudaMemcpyAsync(peer[q] + g * P, box[g], P, cudaMemcpyDeviceToDevice, out[g])); ++n; } CK(cudaStreamSynchronize(out[g])); } px[g] = n * (double) P / (now() - t0) / 1e9; });
        for (auto& x : t) x.join(); double s = 0; std::printf("%-46s", name); for (int g = 0; g < 8; ++g) { std::printf(" %5.1f", gb[g]); s += gb[g]; } std::printf("  all %6.1f GB/s", s); if (swap) std::printf("  swaps %.1f %.1f %.1f %.1f", px[0], px[1], px[2], px[3]); std::printf("\n"); std::fflush(stdout);
    };
    run("one trunk card", {0}, false, false); run("one helper", {4}, false, false); run("one helper, another card's pages", {4}, true, false); run("the trunk cards", {0, 1, 2, 3}, false, false); run("the helpers", {4, 5, 6, 7}, false, false); run("the helpers, the trunk cards' pages", {4, 5, 6, 7}, true, false); run("all", {0, 1, 2, 3, 4, 5, 6, 7}, false, false);
    run("swaps alone", {}, false, true); run("the helpers and swaps", {4, 5, 6, 7}, false, true); run("all and swaps", {0, 1, 2, 3, 4, 5, 6, 7}, false, true); std::printf("DONE\n");
}
