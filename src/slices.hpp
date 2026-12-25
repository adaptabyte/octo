// slices.hpp - the pack on disk (ds4 tensors.txt over ggml MXFP4 / BF16 files) and the layouts the kernels read.
//
// A routed expert's slice of R rows (R a multiple of 64), 8160 R bytes, in tiles of 16 rows by 64 columns, 512 bytes of codes and 32 of scales each:
//   gate then up codes [2 R / 16][80 tiles]   their scales   down codes [320 output tiles][R / 64]   their scales
// The gate and up part comes first: an expert still arriving is used from there while its down part lands.
#pragma once
#include "common.hpp"
#include <map>
namespace octo {
struct Tensor { std::string dtype; int file = 0; uint64_t off = 0, bytes = 0; std::vector<int64_t> shape; };
class Pack {
public:
    std::string dir, root;
    std::vector<std::string> files;
    std::map<std::string, Tensor> t;
    void open(const std::string& dir);
    const Tensor& at(const std::string& n) const { auto i = t.find(n); if (i == t.end()) die("the pack has no tensor %s", n.c_str()); return i->second; }
    void read(const std::string& n, void* dst) const { const Tensor& x = at(n); read_at(x.file, x.off, x.bytes, dst); }
    std::vector<uint8_t> read(const std::string& n) const { std::vector<uint8_t> v(at(n).bytes); read(n, v.data()); return v; }
    std::vector<float> f32(const std::string& n) const;                       // F32 or BF16, widened
    void read_at(int file, uint64_t off, uint64_t bytes, void* dst) const;    // past the page cache
    int fd(int file, bool direct) const { return direct ? dfd_[(size_t) file] : bfd_[(size_t) file]; }
private:
    std::vector<int> dfd_, bfd_;
};
// one expert (its three matrices as ggml MXFP4 rows) into the eight cards' slices; out[g] has slice_bytes(rows_of(g)) bytes
void slice_expert(const uint8_t* w1, const uint8_t* w2, const uint8_t* w3, uint8_t* const out[NG]);
void tiles_fp8(const uint8_t* codes, int64_t rows, int64_t cols, std::vector<uint8_t>& out);      // E4M3 rows -> tiles of 16 x 32
float tiles_fp16(const float* w, int64_t rows, int64_t cols, std::vector<uint8_t>& out);         // appends FP16 half tiles of 16 x 16; returns the factor that gives the values back
// a BF16 matrix whose values are E4M3 x a power of two per 32 x 32 block -> codes and scales; false when some value is not
bool to_fp8(const uint16_t* bf16, int64_t rows, int64_t cols, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales);
float e4m3_value(uint8_t c);
inline float bf16_value(uint16_t v) { uint32_t u = (uint32_t) v << 16; float f; std::memcpy(&f, &u, 4); return f; }
}  // namespace octo
