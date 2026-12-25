// common.hpp - DeepSeek-V4.1-Flash's fixed shape, how this engine divides it over eight cards, and small helpers.
//
// Four "trunk" cards (the RTX 5060 Tis) split every dense layer four ways; four "helper" cards (the RTX 3060s) hold and compute experts only.
// Every routed expert is sliced over all eight by its intermediate rows, in units of 32: 10 units a trunk card, 8 a helper (72 = 2304 / 32),
// the ratio of their memory bandwidths.  A slot number therefore means the same expert on every card.
#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define HD_ __host__ __device__ __forceinline__
#else
#define HD_ inline
#endif

namespace octo {
constexpr int D = 5120, NL = 40, HC = 4, NHEAD = 64, HDIM = 512, RDIM = 64, QL = 1280, OL = 1024, OGRP = 8;
constexpr int NE = 384, NP = 6, FF = 2304, IXH = 32, IXD = 128, TOPK = 512, VOCAB = 129280, WIN = 128;
constexpr int EGC = 24, EGD = 256, EGIN = EGC * EGD;           // n-gram table columns a token, values a row
constexpr int NT = 4, NX = 4, NG = NT + NX;                    // trunk cards, helper cards
constexpr int S = D / NT;                                      // residual dimensions a trunk card owns
constexpr int HT = NHEAD / NT;                                 // attention heads a trunk card computes (two output groups)
constexpr int FT = 192, FX = FF / NT - FT;                     // shared-expert rows a trunk card and a helper compute (each a multiple of 32, 576 together)
constexpr int frow0_of(int rank) { return rank < NT ? rank * FT : NT * FT + (rank - NT) * FX; }
constexpr int kW = 8;                                          // most tokens a decode window holds
constexpr int NMIX = (2 + HC) * HC;                            // hyper-connection mixes a token and side
constexpr int kUnits[2] = {10, 8};                             // expert slice units: trunk, helper
constexpr int RT = 32 * kUnits[0], RX = 32 * kUnits[1];        // expert rows on a trunk card, on a helper
constexpr int rows_of(int rank) { return rank < NT ? RT : RX; }
constexpr int row0_of(int rank) { return rank < NT ? rank * RT : NT * RT + (rank - NT) * RX; }
constexpr size_t slice_bytes(int rows) { return (size_t) rows * 8160; }   // MXFP4 with its scales, see slices.hpp
constexpr size_t slice_head(int rows) { return (size_t) rows * 5440; }    // of them, the gate and up part
constexpr int ND = 3, NLT = NL + ND, NED = 128, NPD = 3, KD = 5;       // the drafter: three more layers of the same make with fewer experts, over a block of five tokens
constexpr int experts_of(int l) { return l < NL ? NE : NED; }
constexpr int picks_of(int l) { return l < NL ? NP : NPD; }
constexpr int ratio_of(int l) { return l < 2 || l >= NL ? 0 : l < 20 ? 2 : 1; }
constexpr bool is_kv_src(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
constexpr bool is_ix_src(int l) { return is_kv_src(l) || l == 24 || l == 28 || l == 32 || l == 36; }
constexpr int kv_src_of(int l) { return l < 2 || l >= NL ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20; }
constexpr int engram_of(int l) { return l == 1 ? 0 : l == 14 ? 1 : -1; }
constexpr int kRing = 256;                                     // window rows kept a layer (128 are read)
constexpr uint32_t kEmpty = 0xFFFFFFFFu;                       // a mailbox word nobody has written yet: a NaN no sum produces

inline double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
[[noreturn]] inline void die(const char* f, ...) { va_list a; va_start(a, f); std::fprintf(stderr, "octo: "); std::vfprintf(stderr, f, a); std::fprintf(stderr, "\n"); va_end(a); std::fflush(nullptr); std::_Exit(1); }      // (at once: a normal end would wait for threads and cards that hang)
inline void info(const char* f, ...) { va_list a; va_start(a, f); std::fprintf(stderr, "octo: "); std::vfprintf(stderr, f, a); std::fprintf(stderr, "\n"); va_end(a); }
}  // namespace octo
#if defined(__CUDACC__) || defined(OCTO_CUDA)
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t octo_err_ = (x); if (octo_err_ != cudaSuccess) octo::die("%s: %s (%s:%d)", #x, cudaGetErrorString(octo_err_), __FILE__, __LINE__); } while (0)
#endif
