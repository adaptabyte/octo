// link_probe.cu - what the cards can do to each other and to RAM on this box: peer access matrix, flag round trips, an 8-card
// reduce-scatter + all-gather inside one long kernel, and reads of page-locked RAM from inside kernels (alone and all at once).
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__device__ __forceinline__ uint64_t gns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void st_rlx(uint32_t* p, uint32_t v) { asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) { uint32_t v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ bool spin(const uint32_t* p, uint32_t v) { const uint64_t t0 = gns(); uint32_t n = 0; while (ld_acq(p) < v) if ((++n & 1023u) == 0u && gns() - t0 > 2000000000ull) return false; return true; }
__device__ __forceinline__ void st4(float4* p, float4 v) { asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory"); }
__device__ __forceinline__ float4 ld4(const float4* p) { float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); return v; }

__global__ void ping(uint32_t* mine, uint32_t* peer, int iters, int first, uint32_t* res) {
    bool ok = true;
    for (int i = 1; i <= iters && ok; ++i) {
        if (first) { st_rel(peer, (uint32_t) i); ok = spin(mine, (uint32_t) i); }
        else { ok = spin(mine, (uint32_t) i); st_rel(peer, (uint32_t) i); }
    }
    *res = ok ? 1u : 2u;
}

constexpr int kMaxN = 8;
struct Mesh {               // one card's view: same family = the peer's VRAM, other family = page-locked RAM
    float* rs_to[kMaxN]; const float* rs_from[kMaxN];
    float* ag_to[kMaxN]; const float* ag_from[kMaxN];
    uint32_t* flag_to[kMaxN]; const uint32_t* flag_from[kMaxN];
    int n, me;
};
constexpr int kSlots = 2;   // epochs in flight
// rows W, slice elements per row S (padded to the largest share), gathered part G floats per row
template <int kT>
__global__ void __launch_bounds__(kT) ar_loop(Mesh m, const float* in, float* out, int W, int S, int G, int iters, uint32_t* res, uint64_t* t_out) {
    const int tid = threadIdx.x;
    __shared__ int ok_s;
    if (tid == 0) ok_s = 1;
    const int sv = W * S / 4, gv = W * G / 4;
    __syncthreads();
    uint64_t t0 = 0;
    if (tid == 0) t0 = gns();
    uint32_t ep = 0;
    for (int it = 0; it < iters; ++it) {
        // reduce-scatter: my partial's slice p to card p
        ++ep;
        const int sl = (int) (ep & (kSlots - 1));
        for (int i = tid; i < sv * m.n; i += kT) {
            const int p = i / sv, j = i % sv;
            const float4 v = reinterpret_cast<const float4*>(in)[i];
            if (p != m.me) st4(reinterpret_cast<float4*>(m.rs_to[p]) + (size_t) sl * sv + j, v);
        }
        __syncthreads();
        if (tid == 0) __threadfence_system();
        __syncthreads();
        if (tid < m.n && tid != m.me) st_rlx(m.flag_to[tid], ep);
        if (tid < m.n && tid != m.me) { if (!spin(m.flag_from[tid], ep)) ok_s = 0; }
        __syncthreads();
        if (!ok_s) break;
        // sum my slice
        for (int j = tid; j < sv; j += kT) {
            float4 a = make_float4(0, 0, 0, 0);
            for (int p = 0; p < m.n; ++p) {
                const float4 b = p == m.me ? reinterpret_cast<const float4*>(in)[(size_t) p * sv + j]
                                           : ld4(reinterpret_cast<const float4*>(m.rs_from[p]) + (size_t) sl * sv + j);
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            reinterpret_cast<float4*>(out)[j] = a;
        }
        __syncthreads();
        // all-gather: my part (its first floats the slice) to every card
        ++ep;
        const int sl2 = (int) (ep & (kSlots - 1));
        for (int i = tid; i < gv * m.n; i += kT) {
            const int p = i / gv, j = i % gv;
            if (p == m.me) continue;
            const float4 v = reinterpret_cast<const float4*>(out)[j];
            st4(reinterpret_cast<float4*>(m.ag_to[p]) + (size_t) sl2 * gv + j, v);
        }
        __syncthreads();
        if (tid == 0) __threadfence_system();
        __syncthreads();
        if (tid < m.n && tid != m.me) st_rlx(m.flag_to[tid], ep);
        if (tid < m.n && tid != m.me) { if (!spin(m.flag_from[tid], ep)) ok_s = 0; }
        __syncthreads();
        if (!ok_s) break;
        float acc = 0;
        for (int i = tid; i < gv * m.n; i += kT) { const int p = i / gv, j = i % gv; if (p != m.me) { const float4 b = ld4(reinterpret_cast<const float4*>(m.ag_from[p]) + (size_t) sl2 * gv + j); acc += b.x + b.y + b.z + b.w; } }
        if (acc == 1234.5f) out[tid] = acc;
        __syncthreads();
    }
    if (tid == 0) { *t_out = gns() - t0; *res = ok_s ? 1u : 2u; }
}

// reads n float4 of page-locked RAM from the SMs; the sum keeps the loads alive
__global__ void hostread(const float4* src, size_t n, float* out) {
    const size_t T = (size_t) gridDim.x * blockDim.x, t = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0;
    for (size_t i = t; i < n; i += T) { const float4 v = ld4(src + i); s += v.x + v.y + v.z + v.w; }
    if (s == 12345.678f) *out = s;
}

int main(int argc, char** argv) {
    int nd = 0; CK(cudaGetDeviceCount(&nd));
    std::printf("devices %d\n", nd);
    std::vector<cudaDeviceProp> pr(nd);
    for (int d = 0; d < nd; ++d) { CK(cudaGetDeviceProperties(&pr[d], d)); std::printf(" %d %s sm_%d%d SMs %d bus %02x\n", d, pr[d].name, pr[d].major, pr[d].minor, pr[d].multiProcessorCount, pr[d].pciBusID); }
    std::printf("can access peer:\n");
    bool all = true;
    for (int a = 0; a < nd; ++a) { for (int b = 0; b < nd; ++b) { int c = a == b; if (a != b) { cudaDeviceCanAccessPeer(&c, a, b); all = all && c; } std::printf(" %d", c); } std::printf("\n"); }
    if (!all) std::printf("NOT every pair has peer access\n");
    std::vector<cudaStream_t> st(nd);
    for (int a = 0; a < nd; ++a) { CK(cudaSetDevice(a)); CK(cudaStreamCreate(&st[a])); for (int b = 0; b < nd; ++b) if (a != b && pr[a].major == pr[b].major) { cudaError_t e = cudaDeviceEnablePeerAccess(b, 0); if (e != cudaSuccess) { std::printf("enable %d->%d: %s\n", a, b, cudaGetErrorString(e)); cudaGetLastError(); } } }
    uint32_t* h_res; CK(cudaHostAlloc(&h_res, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
    uint64_t* h_t = (uint64_t*) (h_res + 256);
    auto fam = [&](int d) { return pr[d].major; };
    for (int wc = 0; wc < 2; ++wc) {
    const unsigned hf = cudaHostAllocPortable | cudaHostAllocMapped | (wc ? cudaHostAllocWriteCombined : 0);
    std::printf("== RAM mailboxes %s\n", wc ? "write-combined" : "cached");
    std::vector<uint32_t*> fl(nd); uint32_t* hfl; CK(cudaHostAlloc(&hfl, 65536, hf)); for (int i = 0; i < 16384; ++i) hfl[i] = 0;
    for (int d = 0; d < nd; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&fl[d], 65536)); CK(cudaMemset(fl[d], 0, 65536)); }
    std::printf("flag round trip (us); same family: VRAM, across: RAM\n");
    for (int a = 0; a < nd; ++a) {
        for (int b = 0; b < nd; ++b) {
            if (b <= a) { std::printf("     -"); continue; }
            uint32_t *fa = fl[a], *fb = fl[b];
            if (fam(a) != fam(b)) { fa = hfl; fb = hfl + 64; fa[0] = fb[0] = 0; }
            else { CK(cudaSetDevice(a)); CK(cudaMemset(fl[a], 0, 64)); CK(cudaSetDevice(b)); CK(cudaMemset(fl[b], 0, 64)); }
            const int it = 5000; h_res[0] = h_res[32] = 0;
            const double t0 = now_us();
            CK(cudaSetDevice(b)); ping<<<1, 1, 0, st[b]>>>(fb, fa, it, 0, h_res + 32); CK(cudaGetLastError());
            CK(cudaSetDevice(a)); ping<<<1, 1, 0, st[a]>>>(fa, fb, it, 1, h_res); CK(cudaGetLastError());
            CK(cudaStreamSynchronize(st[a])); CK(cudaSetDevice(b)); CK(cudaStreamSynchronize(st[b]));
            std::printf(" %5.2f%s", (now_us() - t0) / it, h_res[0] == 1 && h_res[32] == 1 ? "" : "!");
        }
        std::printf("\n");
    }
    auto exch = [&](std::vector<int> ds, const char* what) {
      for (int W : {1, 2, 4}) {
        const int n = (int) ds.size(), S = 5120 / n, G = S + 384 + 32;
        const size_t rsb = (size_t) kSlots * W * S * 4, agb = (size_t) kSlots * W * G * 4;
        std::vector<Mesh> M(n); std::vector<char*> box(n); std::vector<float*> in(n), out(n); char* hb; const size_t cell = (rsb + agb + 511) / 256 * 256;
        CK(cudaHostAlloc(&hb, cell * n * n, hf)); std::memset(hb, 0, cell * n * n); for (int i = 0; i < 16384; ++i) hfl[i] = 0;
        for (int i = 0; i < n; ++i) { CK(cudaSetDevice(ds[i])); CK(cudaMalloc(&box[i], cell * n)); CK(cudaMemset(box[i], 0, cell * n)); CK(cudaMalloc(&in[i], (size_t) n * W * S * 4)); CK(cudaMalloc(&out[i], (size_t) W * G * 4 + 4096)); CK(cudaMemset(in[i], 0, (size_t) n * W * S * 4)); CK(cudaMemset(out[i], 0, (size_t) W * G * 4)); CK(cudaMemset(fl[ds[i]], 0, 65536)); }
        for (int i = 0; i < n; ++i) { Mesh& m = M[i]; m.n = n; m.me = i;
            for (int p = 0; p < n; ++p) { const bool same = fam(ds[i]) == fam(ds[p]);
                char* to = same ? box[p] + cell * i : hb + cell * (i * n + p); char* from = same ? box[i] + cell * p : hb + cell * (p * n + i);
                m.rs_to[p] = (float*) to; m.rs_from[p] = (float*) from; m.ag_to[p] = (float*) (to + rsb); m.ag_from[p] = (float*) (from + rsb);
                m.flag_to[p] = same ? fl[ds[p]] + 64 * i : hfl + 64 * (i * n + p); m.flag_from[p] = same ? fl[ds[i]] + 64 * p : hfl + 64 * (p * n + i); } }
        const int it = 2000;
        for (int i = 0; i < n; ++i) h_res[32 * i] = 0;
        for (int i = 0; i < n; ++i) { CK(cudaSetDevice(ds[i])); ar_loop<256><<<1, 256, 0, st[ds[i]]>>>(M[i], in[i], out[i], W, S, G, it, h_res + 32 * i, h_t + i); CK(cudaGetLastError()); }
        bool ok = true;
        for (int i = 0; i < n; ++i) { CK(cudaSetDevice(ds[i])); CK(cudaStreamSynchronize(st[ds[i]])); ok = ok && h_res[32 * i] == 1; }
        std::printf("%s W=%d: reduce-scatter 5120 + gather %d F32: %.2f us both%s\n", what, W, G * n, h_t[0] / 1e3 / it, ok ? "" : " TIMEOUT");
        for (int i = 0; i < n; ++i) { CK(cudaSetDevice(ds[i])); cudaFree(box[i]); cudaFree(in[i]); cudaFree(out[i]); } cudaFreeHost(hb);
      }
    };
    std::vector<int> all8, f5, f3; for (int d = 0; d < nd; ++d) { all8.push_back(d); (fam(d) >= 12 ? f5 : f3).push_back(d); }
    exch(all8, "8 cards"); exch(f5, "4x 5060 Ti"); exch(f3, "4x 3060");
    }
    // --- reading RAM: kernels' own loads against the copy engines, alone and all at once
    const size_t B = (size_t) 256 << 20;
    std::vector<float*> h(nd), dv(nd);
    for (int d = 0; d < nd; ++d) { CK(cudaHostAlloc(&h[d], B, cudaHostAllocPortable | cudaHostAllocMapped)); std::memset(h[d], 1, B); CK(cudaSetDevice(d)); CK(cudaMalloc(&dv[d], B)); }
    auto run = [&](bool kern, std::vector<int> ds, int reps) {
        std::vector<double> t(ds.size()); std::vector<std::thread> th;
        for (size_t i = 0; i < ds.size(); ++i) th.emplace_back([&, i] {
            const int d = ds[i]; CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(st[d])); const double t0 = now_us();
            for (int r = 0; r < reps; ++r) { if (kern) hostread<<<pr[d].multiProcessorCount * 4, 256, 0, st[d]>>>((const float4*) h[d], B / 16, dv[d]); else CK(cudaMemcpyAsync(dv[d], h[d], B, cudaMemcpyHostToDevice, st[d])); }
            CK(cudaStreamSynchronize(st[d])); t[i] = (double) B * reps / (now_us() - t0) / 1e3; });
        for (auto& x : th) x.join();
        double s = 0; std::printf("  %s:", kern ? "kernel loads" : "copy engine "); for (size_t i = 0; i < ds.size(); ++i) { std::printf(" %d:%.1f", ds[i], t[i]); s += t[i]; } std::printf("  sum %.1f GB/s\n", s);
    };
    std::printf("reads of page-locked RAM (GB/s)\n");
    for (int d : {0, 2, 4, 7}) { run(false, {d}, 6); run(true, {d}, 6); }
    std::vector<int> every; for (int d = 0; d < nd; ++d) every.push_back(d);
    run(false, every, 12); run(true, every, 12);
    run(false, {0, 7}, 12); run(false, {1, 2, 3}, 12); run(false, {4, 5, 6}, 12); run(false, {2, 4}, 12); run(false, {2, 3, 4, 5}, 12);
    std::printf("LINK_PROBE_DONE\n");
    return 0;
}
