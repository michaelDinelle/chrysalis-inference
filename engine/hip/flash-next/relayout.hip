#include "kernels.h"

__device__ __forceinline__ uint32_t ld_u32_u(const uint8_t *p) {
    const uint16_t *s = (const uint16_t *)p;
    return s[0] | ((uint32_t)s[1] << 16);
}
__device__ __forceinline__ int4 ld_i4_u(const uint8_t *p) {
    return make_int4(ld_u32_u(p), ld_u32_u(p + 4), ld_u32_u(p + 8), ld_u32_u(p + 12));
}

template <int QT, int NB>
__global__ __launch_bounds__(256) void k_relayout(const uint8_t *raw, QTensor t, int64_t b0, int64_t nblocks) {
    constexpr int BB = qbytes_of(QT);
    __shared__ uint4 buf[NB * BB / 16 + 1];
    const int64_t blk0 = (int64_t)blockIdx.x * NB;
    const int n = (int)min<int64_t>(NB, nblocks - blk0);
    const int tid = threadIdx.x;
    const size_t total_b = (size_t)n * BB;
    const uint8_t *base = raw + blk0 * BB;
    if (((uintptr_t)base & 15) == 0) {
        const size_t n16 = total_b / 16;
        for (size_t i = tid; i < n16; i += 256) buf[i] = ((const uint4 *)base)[i];
        const size_t rem = n16 * 16;
        for (size_t i = rem + tid * 2; i < total_b; i += 512)
            *(uint16_t *)((uint8_t *)buf + i) = *(const uint16_t *)(base + i);
    } else {
        for (size_t i = tid * 2; i < total_b; i += 512)
            *(uint16_t *)((uint8_t *)buf + i) = *(const uint16_t *)(base + i);
    }
    __syncthreads();
    const uint8_t *sb = (const uint8_t *)buf;
    const int64_t o0 = b0 + blk0;
    if constexpr (QT == Q8_0) {
        if (tid < n) t.d[o0 + tid] = *(const half *)(sb + tid * 34);
        for (int i = tid; i < n * 2; i += 256) {
            const int b = i >> 1, c = i & 1;
            ((int4 *)(t.q + o0 * 32))[i] = ld_i4_u(sb + b * 34 + 2 + c * 16);
        }
    } else if constexpr (QT == IQ4_NL) {
        if (tid < n) {
            t.d[o0 + tid] = *(const half *)(sb + tid * 18);
            ((int4 *)(t.q + o0 * 16))[tid] = ld_i4_u(sb + tid * 18 + 2);
        }
    } else if constexpr (QT == IQ4_XS) {
        if (tid < n) {
            const uint8_t *p = sb + tid * 136;
            t.d[o0 + tid] = *(const half *)p;
            t.sh[o0 + tid] = *(const uint16_t *)(p + 2);
            ((uint32_t *)(t.sc + o0 * 4))[tid] = ld_u32_u(p + 4);
        }
        for (int i = tid; i < n * 8; i += 256) {
            const int b = i >> 3, c = i & 7;
            ((int4 *)(t.q + o0 * 128))[i] = ld_i4_u(sb + b * 136 + 8 + c * 16);
        }
    } else if constexpr (QT == Q3_K) {
        if (tid < n) {
            const uint8_t *p = sb + tid * 110;
            t.d[o0 + tid] = *(const half *)(p + 108);
            const uint16_t *s16 = (const uint16_t *)(p + 96);
            uint8_t sc[12];
#pragma unroll
            for (int k = 0; k < 6; k++) { sc[2 * k] = (uint8_t)s16[k]; sc[2 * k + 1] = (uint8_t)(s16[k] >> 8); }
            int8_t so[16];
#pragma unroll
            for (int g = 0; g < 16; g++)
                so[g] = (int8_t)((((sc[g & 7] >> (4 * (g >> 3))) & 0xf) | (((sc[8 + (g & 3)] >> (2 * (g >> 2))) & 3) << 4)) - 32);
            ((int4 *)(t.sc + o0 * 16))[tid] = *(const int4 *)so;
        }
        for (int i = tid; i < n * 2; i += 256) {
            const int b = i >> 1, c = i & 1;
            ((int4 *)(t.qh + o0 * 32))[i] = ld_i4_u(sb + b * 110 + c * 16);
        }
        for (int i = tid; i < n * 4; i += 256) {
            const int b = i >> 2, c = i & 3;
            ((int4 *)(t.q + o0 * 64))[i] = ld_i4_u(sb + b * 110 + 32 + c * 16);
        }
    } else if constexpr (QT == Q2_K) {
        if (tid < n) {
            const uint8_t *p = sb + tid * 84;
            ((int4 *)(t.sc + o0 * 16))[tid] = ld_i4_u(p);
            t.d[o0 + tid] = *(const half *)(p + 80);
            t.dm[o0 + tid] = *(const half *)(p + 82);
        }
        for (int i = tid; i < n * 4; i += 256) {
            const int b = i >> 2, c = i & 3;
            ((int4 *)(t.q + o0 * 64))[i] = ld_i4_u(sb + b * 84 + 16 + c * 16);
        }
    } else if constexpr (QT == Q6_K) {
        if (tid < n) {
            const uint8_t *p = sb + tid * 210;
            ((int4 *)(t.sc + o0 * 16))[tid] = ld_i4_u(p + 192);
            t.d[o0 + tid] = *(const half *)(p + 208);
        }
        for (int i = tid; i < n * 8; i += 256) {
            const int b = i >> 3, c = i & 7;
            ((int4 *)(t.q + o0 * 128))[i] = ld_i4_u(sb + b * 210 + c * 16);
        }
        for (int i = tid; i < n * 4; i += 256) {
            const int b = i >> 2, c = i & 3;
            ((int4 *)(t.qh + o0 * 64))[i] = ld_i4_u(sb + b * 210 + 128 + c * 16);
        }
    }
}

__device__ __forceinline__ void copy_words(const uint8_t *src, uint8_t *dst, int len) {
    const uint16_t *s16 = (const uint16_t *)src;
    for (int w = 0; w < len / 4; w++) ((uint32_t *)dst)[w] = s16[2 * w] | ((uint32_t)s16[2 * w + 1] << 16);
}

__global__ void k_place(PlaceArgs a) {
    constexpr int64_t NGU = (int64_t)FE * D / 256, NDN = (int64_t)D * FE / 32;
    const Place &p = a.p[blockIdx.y];
    const int64_t t = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (blockIdx.x == 0 && blockIdx.y == 0)
        for (int i = threadIdx.x; i < a.npatch; i += blockDim.x) {
            if (a.patch[i].slot_of >= 0) a.slot_of[a.patch[i].slot_of] = a.patch[i].value;
            if (a.patch[i].fmt >= 0) a.fmt[a.patch[i].fmt] = (uint8_t)a.patch[i].value;
        }
    if ((int)blockIdx.y >= a.n) return;
    const int bb = qbytes_of(p.type);
    if (t < 2 * NGU) {
        const int m = t >= NGU;
        const int64_t b = t - m * NGU;
        const QTensor v = slot_view(m ? a.up : a.gate, p.slot, p.type);
        const uint8_t *src = p.src + (m * NGU + b) * bb;
        if (p.type == IQ4_XS) {
            v.d[b] = *(const half *)src;
            v.sh[b] = *(const uint16_t *)(src + 2);
            copy_words(src + 4, v.sc + b * 4, 4);
            copy_words(src + 8, v.q + b * 128, 128);
        } else if (p.type == Q3_K) {
            copy_words(src, v.qh + b * 32, 32);
            copy_words(src + 32, v.q + b * 64, 64);
            v.d[b] = *(const half *)(src + 108);
            const uint16_t *s16 = (const uint16_t *)(src + 96);
            uint8_t sc[12];
            for (int k = 0; k < 6; k++) { sc[2 * k] = (uint8_t)s16[k]; sc[2 * k + 1] = (uint8_t)(s16[k] >> 8); }
            for (int g = 0; g < 16; g++)
                ((int8_t *)v.sc)[b * 16 + g] = (int8_t)((((sc[g & 7] >> (4 * (g >> 3))) & 0xf) | (((sc[8 + (g & 3)] >> (2 * (g >> 2))) & 3) << 4)) - 32);
        } else {
            copy_words(src, v.sc + b * 16, 16);
            copy_words(src + 16, v.q + b * 64, 64);
            v.d[b] = *(const half *)(src + 80);
            v.dm[b] = *(const half *)(src + 82);
        }
    } else if (t < 2 * NGU + NDN) {
        int r0;
        const QTensor dv = down_view(a.down, p.slot, r0);
        const int64_t b = t - 2 * NGU, o = (int64_t)r0 * (FE / 32) + b;
        const uint8_t *src = p.src + 2 * NGU * bb + b * 18;
        dv.d[o] = *(const half *)src;
        copy_words(src + 2, dv.q + o * 16, 16);
    }
}

void place_experts(const PlaceArgs &a, hipStream_t st) {
    constexpr int64_t blocks = (2 * ((int64_t)FE * D / 256) + (int64_t)D * FE / 32 + 255) / 256;
    if (a.n) k_place<<<dim3(blocks, a.n), 256, 0, st>>>(a);
    else if (a.npatch) k_place<<<dim3(1, 1), 256, 0, st>>>(a);
}

void relayout(const QTensor &t, const uint8_t *raw_dev, hipStream_t st, int64_t b0, int64_t nb) {
    const int64_t n = (int64_t)t.rows * t.cols;
    const int64_t nblocks = nb >= 0 ? nb : n / qk_of(t.type);
    if (t.type == Q8_0) k_relayout<Q8_0, 128><<<(nblocks + 127) / 128, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else if (t.type == IQ4_NL) k_relayout<IQ4_NL, 256><<<(nblocks + 255) / 256, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else if (t.type == IQ4_XS) k_relayout<IQ4_XS, 32><<<(nblocks + 31) / 32, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else if (t.type == Q3_K) k_relayout<Q3_K, 64><<<(nblocks + 63) / 64, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else if (t.type == Q2_K) k_relayout<Q2_K, 64><<<(nblocks + 63) / 64, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else if (t.type == Q6_K) k_relayout<Q6_K, 32><<<(nblocks + 31) / 32, 256, 0, st>>>(raw_dev, t, b0, nblocks);
    else FAIL("relayout: type %d", t.type);
}

