// rows.cuh - key rows: from a token's raw sums to the forms the caches hold.  A warp makes a row, sixteen of its 512 values a lane.
#pragma once
#include "kernels.cuh"
namespace octo {
DEV void rotate(float (&v)[16], const float (*cs)[2], bool inv) {
    for (int i = 0; i < 8; ++i) { const float c = cs[i][0], s = inv ? -cs[i][1] : cs[i][1], x = v[2 * i], y = v[2 * i + 1]; v[2 * i] = x * c - y * s; v[2 * i + 1] = x * s + y * c; }
}
// a key row's 512 values as FP16 units: [16 units][4 lanes][4 words]
DEV void put_row(uint8_t* o, const float (&v)[16], int lane) { for (int i = 0; i < 16; i += 2) { const int d = lane * 16 + i, k = d & 31; st1u(o + (size_t) (d >> 5) * 64 + (((k >> 1) & 3) * 4 + (k >> 3)) * 4, half2(v[i], v[i + 1])); } }
// a window row: normalized, rotated, rounded to FP8 as the model's own cache does
DEV void window_row_of(float (&v)[16], const float* norm, const float (*cs)[2], uint8_t* to, int lane) {
    float s = 0; for (int i = 0; i < 16; ++i) s += v[i] * v[i]; s = rsqrtf(wsum(s) / HDIM + 1e-20f);
    for (int i = 0; i < 16; ++i) v[i] = v[i] * s * norm[lane * 16 + i];
    if (lane >= 28) rotate(v, cs + (lane - 28) * 8, false);
    float mx = 0; for (int i = 0; i < 16; ++i) { v[i] = to_bf16(v[i]); mx = fmaxf(mx, fabsf(v[i])); } mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float sc = pow2_ceil(fmaxf(mx, 1e-4f) * (1.f / 448.f)), inv = 1.f / sc; for (int i = 0; i < 16; ++i) v[i] = e4m3_val(e4m3_code(fminf(fmaxf(v[i] * inv, -448.f), 448.f))) * sc;
    put_row(to, v, lane);
}
// two tokens' raw rows and gates pooled into one: into k1
DEV void pool_rows(const float (&k0)[16], const float (&g0)[16], float (&k1)[16], const float (&g1)[16]) { for (int i = 0; i < 16; ++i) { const float f = 1.f / (1.f + expf(g1[i] - g0[i])); k1[i] = k0[i] * f + k1[i] * (1.f - f); } }
// a source layer's compressed row g and its index key, from the pooled raw row
DEV void compressed_row_of(float (&k1)[16], const LayerT& L, const float (*cs)[2], int64_t g, int lane) {
    float s = 0; for (int i = 0; i < 16; ++i) { k1[i] = to_bf16(k1[i]); s += k1[i] * k1[i]; } s = rsqrtf(wsum(s) / HDIM + 1e-20f);
    float v[16]; for (int i = 0; i < 16; ++i) k1[i] = v[i] = to_bf16(k1[i] * s * L.cnorm[lane * 16 + i]);
    if (lane >= 28) rotate(v, cs + (lane - 28) * 8, false);
    // FP4 with an E4M3 scale per 16 values
    float mx = 0; for (int i = 0; i < 16; ++i) { v[i] = to_bf16(v[i]); mx = fmaxf(mx, fabsf(v[i])); }
    const float z = e4m3_val(e4m3_code(fmaxf(mx, 6.f / 512.f) / 6.f)); for (int i = 0; i < 16; ++i) v[i] = e2m1_val(e2m1_code(fminf(fmaxf(v[i] / z, -6.f), 6.f))) * z;   // (a true division: BF16 values over a 4-bit scale often tie exactly)
    put_row(L.ck + (size_t) g * kRow, v, lane);
    // the index key: 128 values, four a lane
    float ik[4] = {0, 0, 0, 0};
    for (int r = 0; r < IXD; ++r) { const uint4 *q = reinterpret_cast<const uint4*>(L.iwk + (size_t) r * HDIM + lane * 16); const uint4 q0 = q[0], q1 = q[1];
        const float f[16] = {bf16_lo(q0.x), bf16_hi(q0.x), bf16_lo(q0.y), bf16_hi(q0.y), bf16_lo(q0.z), bf16_hi(q0.z), bf16_lo(q0.w), bf16_hi(q0.w), bf16_lo(q1.x), bf16_hi(q1.x), bf16_lo(q1.y), bf16_hi(q1.y), bf16_lo(q1.z), bf16_hi(q1.z), bf16_lo(q1.w), bf16_hi(q1.w)};
        float d = 0; for (int i = 0; i < 16; ++i) d = fmaf(f[i], k1[i], d); d = wsum(d); if ((r >> 2) == lane) ik[r & 3] = d; }
    s = rsqrtf(wsum(ik[0] * ik[0] + ik[1] * ik[1] + ik[2] * ik[2] + ik[3] * ik[3]) / IXD + 1e-20f);
    for (int i = 0; i < 4; ++i) ik[i] *= s * L.iknorm[lane * 4 + i];
    if (lane >= 16) for (int i = 0; i < 2; ++i) { const float* q = cs[(lane - 16) * 2 + i]; const float x = ik[2 * i], y = ik[2 * i + 1]; ik[2 * i] = x * q[0] - y * q[1]; ik[2 * i + 1] = x * q[1] + y * q[0]; }
    mx = 0; for (int i = 0; i < 4; ++i) { ik[i] = to_bf16(ik[i]); mx = fmaxf(mx, fabsf(ik[i])); } for (int o2 = 1; o2 < 8; o2 <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
    const float sc = pow2_ceil(fmaxf(mx, 7.0523e-38f) * (1.f / 6.f)), inv = 1.f / sc;
    for (int i = 0; i < 2; ++i) {      // pair i of the lane's four values belongs to fragment (lane & 7) / 2 of word [2 (lane & 1) + i][unit lane / 8]
        const uint32_t c0 = e2m1_code(fminf(fmaxf(ik[2 * i] * inv, -6.f), 6.f)), c1 = e2m1_code(fminf(fmaxf(ik[2 * i + 1] * inv, -6.f), 6.f)); uint32_t f = fp4_bits((lane & 7) >> 1, c0, c1); f |= __shfl_xor_sync(0xffffffffu, f, 2); f |= __shfl_xor_sync(0xffffffffu, f, 4);
        if ((lane & 6) == 0) st1u(L.ik + (size_t) g * 64 + ((2 * (lane & 1) + i) * 4 + (lane >> 3)) * 4, f);
    }
    uint32_t e = (lane & 7) == 0 ? (__float_as_uint(sc) >> 23 & 255u) << (8 * (lane >> 3)) : 0u; for (int o2 = 8; o2 < 32; o2 <<= 1) e |= __shfl_xor_sync(0xffffffffu, e, o2); if (lane == 0) st1u(L.iks + g, e);
}
}  // namespace octo
