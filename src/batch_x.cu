// batch_x.cu - the prompt reader's kernels on a helper card.
#include "sweep.cuh"
namespace octo {
void bx_pack(const BPack& a, cudaStream_t st) { pack_kernel<1><<<std::min(112, (a.parts * a.n * a.units + 15) / 16), kN, 0, st>>>(a); CK(cudaGetLastError()); }
void bx_experts(const BExperts& a, int jobs, cudaStream_t st) {
    if (!jobs) return; constexpr size_t bytes = experts_bytes<RX, RT, FX>(); static thread_local int set = 0; int dev; CK(cudaGetDevice(&dev)); if (!(set >> dev & 1)) { CK(cudaFuncSetAttribute(experts_kernel<RX, RT, FX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes)); set |= 1 << dev; }
    experts_kernel<RX, RT, FX><<<jobs, kN, bytes, st>>>(a); CK(cudaGetLastError());
}
}  // namespace octo
