#pragma once
#include "common.h"

enum { GEMV_STORE = 0, GEMV_ADD = 1, GEMV_GLU = 2 };
QTensor make_qtensor(Arena &a, int type, int rows, int cols);
void relayout(const QTensor &t, const uint8_t *raw_dev, gpuStream_t st, int64_t b0 = 0, int64_t nb = -1);
void f32_to_f16(const float *in, half *out, int64_t n, gpuStream_t st);
struct GemvSeg { QTensor W; float *y = nullptr; int ldy = 0; };
struct GemvArgs {
    GemvSeg seg[3]; int nseg = 1;
    QAct x{}; int T = 1, mode = GEMV_STORE;
    QTensor up; QAct gq{};
};
void gemv(const GemvArgs &a, gpuStream_t st);
void gemv(const QTensor &W, QAct x, int T, float *y, int ldy, int mode, gpuStream_t st);
#if defined(__HIP_PLATFORM_AMD__)
void gemm_q(const QTensor &W, const half *x, int ldx, int T, void *y, int ldy, int mode, bool y_f16, gpuStream_t st);
#else
void gemm_q(const QTensor &W, QAct x, int T, void *y, int ldy, int mode, bool y_f16, gpuStream_t st);
void gemm_q_glu(const QTensor &Wg, const QTensor &Wu, QAct x, int T, QAct out, gpuStream_t st);
#endif
void dequant(const QTensor &W, half *out, gpuStream_t st);
#if defined(__HIP_PLATFORM_AMD__)
struct EmbdHi { int32_t *map = nullptr; uint8_t **chunks = nullptr; };
void embed(const QTensor &W, const int *tokens, const half *const *rows, int T, float *out, gpuStream_t st, EmbdHi hi = {});
#else
void embed(const QTensor &W, const int *tokens, const half *const *rows, int T, float *out, gpuStream_t st);
#endif
void quant_act(const float *x, int64_t n, QAct out, gpuStream_t st);

constexpr int TOPK = 64;
void rmsnorm(const float *x, const float *w, int T, int n, int ldx, int ldo, float *of, half *oh, QAct oq, gpuStream_t st);
void norm_rows(const float *x, const float *w, int T, float *of, half *oh, QAct oq, gpuStream_t st);
#if defined(__HIP_PLATFORM_AMD__)
void swiglu_h(half *g, const half *u, int64_t n, gpuStream_t st);
struct SsmHeadMeta { uint32_t esc_off; uint8_t base, pad[3]; };
constexpr int SSM_HEADS = 48 * GV;
constexpr int SSM_H = GD * GD;
constexpr size_t SSM_PACK_HEAD = (size_t)SSM_H / 8 * 28;
constexpr size_t SSM_PACK_BODY = (size_t)SSM_HEADS * SSM_PACK_HEAD;
constexpr size_t SSM_CONV_BYTES = (size_t)48 * QKV * 3 * 4;
constexpr size_t SSM_HLAST_BYTES = (size_t)D * 4;
constexpr size_t SSM_META_BYTES = (size_t)SSM_HEADS * sizeof(SsmHeadMeta);
constexpr size_t SSM_ESC_CAP = 512 << 10;
constexpr size_t SSM_OFF_CONV = SSM_PACK_BODY;
constexpr size_t SSM_OFF_HLAST = SSM_OFF_CONV + SSM_CONV_BYTES;
constexpr size_t SSM_OFF_META = SSM_OFF_HLAST + SSM_HLAST_BYTES;
constexpr size_t SSM_OFF_CNT = SSM_OFF_META + SSM_META_BYTES;
constexpr size_t SSM_OFF_ESC = SSM_OFF_CNT + 256;
constexpr size_t SSM_PACK_TOTAL = SSM_OFF_ESC + SSM_ESC_CAP;
void ssm_pack(const float *ssm, uint8_t *dst, uint32_t *esc_cnt, uint32_t esc_cap, gpuStream_t st);
void ssm_unpack(const uint8_t *src, float *ssm, int h0, int nh, gpuStream_t st);
#endif
void store_f16(const half *x, int n, int T, float *y, int ldy, bool accumulate, gpuStream_t st);
void topk(const float *logits, int T, int n, int ld, float *scratch_v, int *scratch_i, float *ov, int *oi, gpuStream_t st);
constexpr int LOGIT_STATS = 6;
void logit_stats(const float *logits, int T, int n, int ld, float *out, gpuStream_t st);
void mask_logits(float *logits, const uint32_t *mask, int n, int rows, gpuStream_t st);
void argmax(const float *logits, int T, int n, int ld, int *out, gpuStream_t st);

struct GdnScanArgs {
    float *S; size_t S_layer;
    const float *qn, *kn; size_t in_layer;
    const float *vc; size_t v_layer;
    const float *ab; size_t ab_layer;
    const float *A, *dtb;
    int T, write_state;
    float *out;
};
void gdn_conv(const float *raw, int T, const float *w, float *state, bool update, float *qn, float *kn, float *vc, gpuStream_t st);
void gdn_conv_commit(float *state, const float *raw, int n, int raw_layer_stride, int nlayers, gpuStream_t st);
void gdn_scan(const GdnScanArgs &a, int nlayers, gpuStream_t st);
void gdn_out(const float *o, const float *z, const float *w, int T, half *oh, QAct oq, gpuStream_t st);
struct GdnStepArgs {
    const float *raw, *z;
    const half *hh, *Wab;
    const float *conv_w, *A, *dt, *norm_w;
    float *conv_state, *S;
    int T, verify;
    float *kn_out, *vc_out, *ab_out;
    QAct out;
};
void gdn_step(const GdnStepArgs &a, gpuStream_t st);

constexpr int MAX_SPLITS = 256;
struct AttnArgs {
    const half *Q16;
    KVRef kv; int layer;
    int T, pos0;
    int split_len = 0, nsplit = 1, partial = 0;
    const float *qg;
    half *out_h = nullptr;
    float *part_o = nullptr, *part_ml = nullptr;
};
void attn_prep(const float *qg, const float *k, const float *v, const float *qnw, const float *knw, int T, int pos0,
               int rope0, const int *rpos, KVRef kv, int layer, half *Q16, gpuStream_t st);
void attention(AttnArgs a, half *oh, QAct oq, gpuStream_t st);
#if defined(__HIP_PLATFORM_AMD__)
int decode_split(int nkeys);
#endif
