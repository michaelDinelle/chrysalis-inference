#include "kernels.h"

__device__ __forceinline__ float block_sum(float v, float *red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < 8; i++) s += red[i];
    __syncthreads();
    return s;
}

__global__ __launch_bounds__(256) void k_rmsnorm(const float *x, const float *w, int n, int ldx, int ldo,
                                                  float *of, half *oh, QAct oq) {
    __shared__ float red[8];
    const float *xr = x + (size_t)blockIdx.x * ldx;
    float ss = 0;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / n + EPS);
    const size_t o = (size_t)blockIdx.x * ldo;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float v = xr[i] * inv * w[i];
        if (of) of[o + i] = v;
        if (oh) oh[o + i] = __float2half(v);
        if (oq.q) {
            const float d = warp_max(fabsf(v)) / 127.0f;
            oq.q[o + i] = (int8_t)__float2int_rn(d > 0 ? v / d : 0.0f);
            if ((threadIdx.x & 31) == 0) oq.d[(o + i) / 32] = d;
        }
    }
}

void rmsnorm(const float *x, const float *w, int T, int n, int ldx, int ldo, float *of, half *oh, QAct oq, hipStream_t st) {
    k_rmsnorm<<<T, 256, 0, st>>>(x, w, n, ldx, ldo, of, oh, oq);
}

__global__ __launch_bounds__(256) void k_norm_rows(const float *x, const float *w, float *of, half *oh, QAct oq) {
    __shared__ float red[8];
    const float *xr = x + (size_t)blockIdx.y * D;
    float ss = 0;
    for (int i = threadIdx.x; i < D; i += 256) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / D + EPS);
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t o = (size_t)blockIdx.y * D + i;
    const float v = xr[i] * inv * w[i];
    if (of) of[o] = v;
    if (oh) oh[o] = __float2half(v);
    if (oq.q) {
        const float d = warp_max(fabsf(v)) / 127.0f;
        oq.q[o] = (int8_t)__float2int_rn(d > 0 ? v / d : 0.0f);
        if ((threadIdx.x & 31) == 0) oq.d[o / 32] = d;
    }
}
void norm_rows(const float *x, const float *w, int T, float *of, half *oh, QAct oq, hipStream_t st) {
    k_norm_rows<<<dim3(D / 256, T), 256, 0, st>>>(x, w, of, oh, oq);
}

__global__ void k_swiglu_h(half *g, const half *u, int64_t n) {
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i < n) g[i] = __float2half(silu(__half2float(g[i])) * __half2float(u[i]));
}
void swiglu_h(half *g, const half *u, int64_t n, hipStream_t st) {
    k_swiglu_h<<<(n + 255) / 256, 256, 0, st>>>(g, u, n);
}

__global__ void k_store_f16(const half *x, int n, float *y, int ldy, int accumulate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    const float v = __half2float(x[(size_t)t * n + i]);
    float *o = y + (size_t)t * ldy + i;
    *o = accumulate ? *o + v : v;
}
void store_f16(const half *x, int n, int T, float *y, int ldy, bool accumulate, hipStream_t st) {
    k_store_f16<<<dim3((n + 255) / 256, T), 256, 0, st>>>(x, n, y, ldy, accumulate);
}


template <int N>
__device__ void bitonic_desc(float *v, int *ix) {
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < N; i += blockDim.x) {
                const int p = i ^ j;
                if (p > i) {
                    const bool desc = (i & k) == 0;
                    if ((v[i] < v[p]) == desc) {
                        float tv = v[i]; v[i] = v[p]; v[p] = tv;
                        int ti = ix[i]; ix[i] = ix[p]; ix[p] = ti;
                    }
                }
            }
            __syncthreads();
        }
}

constexpr int SLICE = 4096;
__global__ __launch_bounds__(512) void k_topk1(const float *logits, int n, int ld, float *cv, int *ci) {
    __shared__ float v[SLICE];
    __shared__ int ix[SLICE];
    const int row = blockIdx.y, base = blockIdx.x * SLICE;
    for (int i = threadIdx.x; i < SLICE; i += blockDim.x) {
        const int j = base + i;
        v[i] = j < n ? logits[(size_t)row * ld + j] : -INFINITY;
        ix[i] = j;
    }
    __syncthreads();
    bitonic_desc<SLICE>(v, ix);
    for (int i = threadIdx.x; i < TOPK; i += blockDim.x) {
        const size_t o = ((size_t)row * gridDim.x + blockIdx.x) * TOPK + i;
        cv[o] = v[i]; ci[o] = ix[i];
    }
}
__global__ __launch_bounds__(512) void k_topk2(const float *cv, const int *ci, int ncand, float *ov, int *oi) {
    __shared__ float v[SLICE];
    __shared__ int ix[SLICE];
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < SLICE; i += blockDim.x) {
        v[i] = i < ncand ? cv[(size_t)row * ncand + i] : -INFINITY;
        ix[i] = i < ncand ? ci[(size_t)row * ncand + i] : 0;
    }
    __syncthreads();
    bitonic_desc<SLICE>(v, ix);
    for (int i = threadIdx.x; i < TOPK; i += blockDim.x) { ov[row * TOPK + i] = v[i]; oi[row * TOPK + i] = ix[i]; }
}

void topk(const float *logits, int T, int n, int ld, float *scratch_v, int *scratch_i, float *ov, int *oi, hipStream_t st) {
    const int nb = (n + SLICE - 1) / SLICE;
    if (nb * TOPK > SLICE) FAIL("topk: too many candidates");
    k_topk1<<<dim3(nb, T), 512, 0, st>>>(logits, n, ld, scratch_v, scratch_i);
    k_topk2<<<T, 512, 0, st>>>(scratch_v, scratch_i, nb * TOPK, ov, oi);
}

__global__ __launch_bounds__(1024) void k_logit_stats(const float *logits, int n, int ld, float *out) {
    __shared__ float tops[32];
    __shared__ double red[1024];
    const float *r = logits + (size_t)blockIdx.x * ld;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 1024) m = fmaxf(m, r[i]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) tops[threadIdx.x >> 5] = m;
    __syncthreads();
    m = tops[0];
    for (int w = 1; w < 32; w++) m = fmaxf(m, tops[w]);
    float acc[5] = {0, 0, 0, 0, 0};
    for (int i = threadIdx.x; i < n; i += 1024) {
        const float v = r[i];
        if (!(v > -INFINITY)) continue;
        const float d = v - m, e = expf(d);
        acc[0] += 1; acc[1] += v; acc[2] += v * v; acc[3] += e; acc[4] += d * e;
    }
    float *o = out + (size_t)blockIdx.x * LOGIT_STATS;
    for (int k = 0; k < 5; k++) {
        red[threadIdx.x] = acc[k];
        __syncthreads();
        for (int w = 512; w > 0; w >>= 1) {
            if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w];
            __syncthreads();
        }
        if (threadIdx.x == 0) o[1 + k] = (float)red[0];
        __syncthreads();
    }
    if (threadIdx.x == 0) o[0] = (float)n;
}
void logit_stats(const float *logits, int T, int n, int ld, float *out, hipStream_t st) {
    k_logit_stats<<<T, 1024, 0, st>>>(logits, n, ld, out);
}

__global__ void k_mask_logits(float *logits, const uint32_t *mask, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    logits += (size_t)blockIdx.y * n;
    mask += (size_t)blockIdx.y * ((n + 31) / 32);
    if (i < n && !((mask[i >> 5] >> (i & 31)) & 1u)) logits[i] = -INFINITY;
}
void mask_logits(float *logits, const uint32_t *mask, int n, int rows, hipStream_t st) {
    k_mask_logits<<<dim3((n + 255) / 256, rows), 256, 0, st>>>(logits, mask, n);
}

__global__ __launch_bounds__(1024) void k_argmax(const float *logits, int n, int ld, int *out) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float *r = logits + (size_t)blockIdx.x * ld;
    float best = -INFINITY; int bidx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) if (r[i] > best) { best = r[i]; bidx = i; }
    wave_argmax(best, bidx);
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = bidx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 32; w++) if (bv[w] > best || (bv[w] == best && bi[w] < bidx)) { best = bv[w]; bidx = bi[w]; }
        out[blockIdx.x] = bidx;
    }
}
void argmax(const float *logits, int T, int n, int ld, int *out, hipStream_t st) {
    k_argmax<<<T, 1024, 0, st>>>(logits, n, ld, out);
}

__global__ __launch_bounds__(256) void k_ssm_pack(const uint32_t *ssm, uint8_t *dst, uint32_t *esc_cnt, uint32_t esc_cap) {
    __shared__ uint8_t lds_esc[SSM_H];
    __shared__ uint32_t wsum[8];
    __shared__ uint32_t head_esc;
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const uint32_t *src = ssm + (size_t)h * SSM_H;
    uint32_t se = (src[tid * 64 + ((tid * 5) & 63)] >> 23) & 0xffu;
    for (int off = 16; off > 0; off >>= 1) se += __shfl_xor(se, off, 32);
    if (lane == 0) wsum[wid] = se;
    __syncthreads();
    uint32_t tot_e = 0;
    for (int w = 0; w < 8; w++) tot_e += wsum[w];
    __syncthreads();
    const int bi = ((int)(tot_e + 128u) >> 8) - 8;
    const uint32_t base = (uint32_t)(bi < 0 ? 0 : bi > 241 ? 241 : bi);
    uint32_t local_esc = 0;
    uint32_t *body = (uint32_t *)(dst + (size_t)h * SSM_PACK_HEAD);
    for (int r = 0; r < SSM_H / 8 / 256; r++) {
        const int g = r * 256 + tid;
        const uint4 a = *(const uint4 *)(src + g * 8);
        const uint4 b = *(const uint4 *)(src + g * 8 + 4);
        const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        uint32_t sm[8], nib = 0;
        uint8_t my_e[8];
        uint32_t ne = 0;
        for (int k = 0; k < 8; k++) {
            const uint32_t e = (u[k] >> 23) & 0xffu;
            sm[k] = ((u[k] >> 8) & 0x800000u) | (u[k] & 0x7fffffu);
            const uint32_t d = e - base;
            const uint32_t code = d < 15u ? d : 15u;
            nib |= code << (4 * k);
            if (code == 15u) my_e[ne++] = (uint8_t)e;
        }
        uint32_t *p = body + g * 7;
        p[0] = sm[0] | (sm[1] << 24);
        p[1] = (sm[1] >> 8) | (sm[2] << 16);
        p[2] = (sm[2] >> 16) | (sm[3] << 8);
        p[3] = sm[4] | (sm[5] << 24);
        p[4] = (sm[5] >> 8) | (sm[6] << 16);
        p[5] = (sm[6] >> 16) | (sm[7] << 8);
        p[6] = nib;
        uint32_t ws = ne;
        for (int s = 1; s < 32; s <<= 1) {
            const uint32_t v = __shfl_up(ws, s, 32);
            ws += lane >= s ? v : 0u;
        }
        if (lane == 31) wsum[wid] = ws;
        __syncthreads();
        uint32_t wbase = 0, rtot = 0;
        for (int w = 0; w < 8; w++) {
            if (w < wid) wbase += wsum[w];
            rtot += wsum[w];
        }
        const uint32_t off = local_esc + wbase + ws - ne;
        for (uint32_t k = 0; k < ne; k++) lds_esc[off + k] = my_e[k];
        local_esc += rtot;
        __syncthreads();
    }
    if (tid == 0) {
        head_esc = atomicAdd(esc_cnt, local_esc);
        ((SsmHeadMeta *)(dst + SSM_OFF_META))[h] = {head_esc, (uint8_t)base, {0, 0, 0}};
    }
    __syncthreads();
    uint8_t *esc_out = dst + SSM_OFF_ESC;
    for (uint32_t i = tid; i < local_esc; i += 256)
        if (head_esc + i < esc_cap) esc_out[head_esc + i] = lds_esc[i];
}

void ssm_pack(const float *ssm, uint8_t *dst, uint32_t *esc_cnt, uint32_t esc_cap, hipStream_t st) {
    CK(hipMemsetAsync(esc_cnt, 0, 4, st));
    k_ssm_pack<<<SSM_HEADS, 256, 0, st>>>((const uint32_t *)ssm, dst, esc_cnt, esc_cap);
}

__global__ __launch_bounds__(256) void k_ssm_unpack(const uint8_t *src, uint32_t *ssm, int h0) {
    __shared__ uint32_t head_esc;
    __shared__ uint32_t wsum[8];
    __shared__ uint8_t base_s;
    const int h = h0 + blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid == 0) {
        const SsmHeadMeta m = ((const SsmHeadMeta *)(src + SSM_OFF_META))[h];
        head_esc = m.esc_off;
        base_s = m.base;
    }
    __syncthreads();
    const uint32_t base = base_s;
    uint32_t esc_pos = head_esc;
    const uint32_t *body = (const uint32_t *)(src + (size_t)h * SSM_PACK_HEAD);
    const uint8_t *esc_in = src + SSM_OFF_ESC;
    uint32_t *dst = ssm + (size_t)h * SSM_H;
    for (int r = 0; r < SSM_H / 8 / 256; r++) {
        const int g = r * 256 + tid;
        const uint32_t *p = body + g * 7;
        const uint32_t p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3], p4 = p[4], p5 = p[5], nib = p[6];
        uint32_t m = nib & (nib >> 1);
        m &= m >> 2;
        m &= 0x11111111u;
        const uint32_t ne = (uint32_t)__popc(m);
        uint32_t ws = ne;
        for (int s = 1; s < 32; s <<= 1) {
            const uint32_t v = __shfl_up(ws, s, 32);
            ws += lane >= s ? v : 0u;
        }
        if (lane == 31) wsum[wid] = ws;
        __syncthreads();
        uint32_t wbase = 0, rtot = 0;
        for (int w = 0; w < 8; w++) {
            if (w < wid) wbase += wsum[w];
            rtot += wsum[w];
        }
        uint32_t off = esc_pos + wbase + ws - ne;
        const uint32_t sm[8] = {
            p0 & 0xffffffu,
            (p0 >> 24) | ((p1 & 0xffffu) << 8),
            (p1 >> 16) | ((p2 & 0xffu) << 16),
            p2 >> 8,
            p3 & 0xffffffu,
            (p3 >> 24) | ((p4 & 0xffffu) << 8),
            (p4 >> 16) | ((p5 & 0xffu) << 16),
            p5 >> 8
        };
        uint32_t u[8];
        for (int k = 0; k < 8; k++) {
            const uint32_t code = (nib >> (4 * k)) & 0xfu;
            const uint32_t e = code < 15u ? base + code : (uint32_t)esc_in[off++];
            u[k] = ((sm[k] & 0x800000u) << 8) | (e << 23) | (sm[k] & 0x7fffffu);
        }
        *(uint4 *)(dst + g * 8) = make_uint4(u[0], u[1], u[2], u[3]);
        *(uint4 *)(dst + g * 8 + 4) = make_uint4(u[4], u[5], u[6], u[7]);
        esc_pos += rtot;
        __syncthreads();
    }
}

void ssm_unpack(const uint8_t *src, float *ssm, int h0, int nh, hipStream_t st) {
    k_ssm_unpack<<<nh, 256, 0, st>>>(src, (uint32_t *)ssm, h0);
}
