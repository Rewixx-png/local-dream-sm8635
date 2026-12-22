// Hexagon v73 simulator verification for ConvRot W4A8 native (weight.n:2x, mode=0)
// AND W4A8-via-W8A8 in-VTCM HVX nibble unpack (weight.b:deep, mode=1) for SM8635.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>

#include "htp-ctx.h"
#include "htp-tensor.h"
#include "dma-queue.h"
#include "hvx-base.h"
#include "hvx-reduce.h"

void HAP_debug_v2(int level, const char * file, int line, const char * format, ...) {
    (void) level; (void) file; (void) line; (void) format;
}
void HAP_debug_runtime(int level, const char * file, int line, const char * format, ...) {
    (void) level; (void) file; (void) line; (void) format;
}

// Single-threaded synchronous stubs for hexagon-sim (no QuRT RTOS worker threads).
static inline bool sim_work_queue_run(work_queue_t q, work_queue_func_t fn, void * arg, unsigned int n) {
    (void) q; (void) n;
    fn(1, 0, arg);
    return true;
}

static inline bool sim_hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if (d.func) d.func(d.data);
    return true;
}

static inline struct hmx_queue_desc sim_hmx_queue_pop(hmx_queue_t q) {
    (void) q;
    struct hmx_queue_desc empty = { NULL, NULL };
    return empty;
}

static inline bool sim_dma_push_1d(dma_queue_t q, dma_ptr p, size_t size) {
    (void) q;
    memcpy(p.dst, p.src, size);
    return true;
}

static inline bool sim_dma_push_2d(dma_queue_t q, dma_ptr p, size_t dst_stride, size_t src_stride,
                                   size_t width, size_t height) {
    (void) q;
    uint8_t * d = (uint8_t *) p.dst;
    const uint8_t * s = (const uint8_t *) p.src;
    for (size_t r = 0; r < height; ++r) {
        memcpy(d + r * dst_stride, s + r * src_stride, width);
    }
    return true;
}

static inline void sim_dma_flush(dma_queue_t q) {
    (void) q;
}

#define work_queue_run(q, fn, arg, n)            sim_work_queue_run((q), (fn), (arg), (n))
#define hmx_queue_push(q, d)                     sim_hmx_queue_push((q), (d))
#define hmx_queue_pop(q)                         sim_hmx_queue_pop((q))
#define dma_queue_push_single_1d(q, p, sz)       sim_dma_push_1d((q), (p), (sz))
#define dma_queue_push(q, p, ds, ss, w, h)       sim_dma_push_2d((q), (p), (ds), (ss), (w), (h))
#define dma_queue_flush(q)                       sim_dma_flush((q))

#include "hmx-w4a8-gemm.c"

static int sum_s4_pair(uint8_t x) {
    return (x & 7) - (x & 8) + ((x >> 4) & 7) - (x >> 7) * 8;
}

static void repack_convrot_host(uint8_t * dst, const uint8_t * src, uint32_t k, uint32_t n) {
    const size_t row_bytes = k / 2;
    int32_t * correction = (int32_t *) (dst + row_bytes * n);
    memset(correction, 0, n * sizeof(int32_t));
    for (size_t col = 0; col < n; col += 64) {
        for (size_t tile = 0; tile < row_bytes; tile += 16) {
            for (size_t q = tile; q < tile + 16; q += 2) {
                for (size_t lane = col; lane < col + 32; ++lane) {
                    const uint8_t * lo = src + lane * row_bytes + q;
                    const uint8_t * hi = lo + 32 * row_bytes;
                    for (int j = 0; j < 2; ++j) {
                        *dst++ = (uint8_t) ((lo[j] & 0x0f) | (hi[j] << 4));
                        *dst++ = (uint8_t) ((lo[j] >> 4) | (hi[j] & 0xf0));
                    }
                    correction[lane]      += sum_s4_pair(lo[0]) + sum_s4_pair(lo[1]);
                    correction[lane + 32] += sum_s4_pair(hi[0]) + sum_s4_pair(hi[1]);
                }
            }
        }
    }
    for (size_t col = 0; col < n; ++col) {
        correction[col] *= -128;
    }
}

static int run_convrot_case(uint8_t * vtcm, size_t vtcm_size,
                            uint32_t k0, uint32_t k1, uint32_t n, uint32_t m,
                            uint32_t group, int32_t mode) {
    const uint32_t k = k0 + k1;
    const size_t raw_w_bytes = (size_t) (k / 2) * n;
    const size_t rep_w_bytes = raw_w_bytes + n * sizeof(int32_t);

    uint8_t * w_raw = (uint8_t *) memalign(128, raw_w_bytes);
    uint8_t * w_rep = (uint8_t *) memalign(128, rep_w_bytes);
    float *   x0    = (float *)   memalign(128, (size_t) k0 * m * sizeof(float));
    float *   x1    = k1 ? (float *) memalign(128, (size_t) k1 * m * sizeof(float)) : NULL;
    float *   s     = (float *)   memalign(128, (size_t) n * sizeof(float));
    float *   dst   = (float *)   memalign(128, (size_t) m * n * sizeof(float));

    uint32_t seed = 918273u ^ (k << 8) ^ (n << 4) ^ (uint32_t) (mode + 1);
    for (size_t i = 0; i < raw_w_bytes; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const uint8_t lo = (uint8_t) ((seed >> 16) & 0x0f);
        seed = seed * 1664525u + 1013904223u;
        const uint8_t hi = (uint8_t) ((seed >> 16) & 0x0f);
        w_raw[i] = (uint8_t) (lo | (hi << 4));
    }
    for (uint32_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        s[i] = 0.05f + 0.10f * (float) ((seed >> 16) & 0xffff) / 65536.0f;
    }
    for (size_t i = 0; i < (size_t) k0 * m; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x0[i] = (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
    for (size_t i = 0; i < (size_t) k1 * m; ++i) {
        seed = seed * 1664525u + 1013904223u;
        x1[i] = (float) ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
    memset(dst, 0x55, (size_t) m * n * sizeof(float));
    repack_convrot_host(w_rep, w_raw, k, n);

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_threads = 1;
    ctx.hmx_queue = (hmx_queue_t) (uintptr_t) 1;
    ctx.vtcm_base = vtcm;
    ctx.vtcm_size = vtcm_size;

    struct htp_tensor tw, tx, ts, ttail, tdst;
    memset(&tw, 0, sizeof(tw));
    memset(&tx, 0, sizeof(tx));
    memset(&ts, 0, sizeof(ts));
    memset(&ttail, 0, sizeof(ttail));
    memset(&tdst, 0, sizeof(tdst));

    tw.data = (uint32_t) (uintptr_t) w_rep;
    tw.ne[0] = k / 2; tw.ne[1] = n; tw.ne[2] = 1; tw.ne[3] = 1;
    tw.flags = HTP_TENSOR_REPACK;

    tx.data = (uint32_t) (uintptr_t) x0;
    tx.ne[0] = k0; tx.ne[1] = m; tx.ne[2] = 1; tx.ne[3] = 1;

    ts.data = (uint32_t) (uintptr_t) s;
    ts.ne[0] = n; ts.ne[1] = 1; ts.ne[2] = 1; ts.ne[3] = 1;

    if (k1) {
        ttail.data = (uint32_t) (uintptr_t) x1;
        ttail.ne[0] = k1; ttail.ne[1] = m; ttail.ne[2] = 1; ttail.ne[3] = 1;
    }

    tdst.data = (uint32_t) (uintptr_t) dst;
    tdst.ne[0] = n; tdst.ne[1] = m; tdst.ne[2] = 1; tdst.ne[3] = 1;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx;
    octx.src[0] = &tw;
    octx.src[1] = &tx;
    octx.src[2] = &ts;
    octx.src[3] = k1 ? &ttail : NULL;
    octx.dst = &tdst;
    octx.op_params[0] = (int32_t) group;
    octx.op_params[1] = mode;

    memset(vtcm, 0xaa, vtcm_size);
    const int st = op_matmul_convrot(&octx);
#ifdef CONTROL
    memset(dst, 0, (size_t) m * n * sizeof(float));
#endif

    // FP32 exact reference (regular radix-4 R_4 rotation + signed 4-bit nibbles)
    float * rot = (float *) malloc(k * sizeof(float));
    const float inv_sqrt_g = 1.0f / sqrtf((float) group);
    float err2 = 0.0f, ref2 = 0.0f, max_err = 0.0f;
    for (uint32_t r = 0; r < m; ++r) {
        memcpy(rot, x0 + (size_t) r * k0, k0 * sizeof(float));
        if (k1) memcpy(rot + k0, x1 + (size_t) r * k1, k1 * sizeof(float));
        for (uint32_t g = 0; g < k; g += group) {
            for (uint32_t stride = 1; stride < group; stride *= 4) {
                const uint32_t step = stride * 4;
                for (uint32_t base = g; base < g + group; base += step) {
                    for (uint32_t j = 0; j < stride; ++j) {
                        const float a = rot[base + j];
                        const float b = rot[base + j + stride];
                        const float c = rot[base + j + 2 * stride];
                        const float d = rot[base + j + 3 * stride];
                        const float ab = a + b, cd = c + d;
                        const float ab_d = a - b, cd_d = c - d;
                        rot[base + j]              = ab + cd_d;
                        rot[base + j + stride]     = ab - cd_d;
                        rot[base + j + 2 * stride] = cd + ab_d;
                        rot[base + j + 3 * stride] = cd - ab_d;
                    }
                }
            }
        }
        for (uint32_t i = 0; i < k; ++i) rot[i] *= inv_sqrt_g;

        for (uint32_t col = 0; col < n; ++col) {
            const uint8_t * wr = w_raw + (size_t) col * (k / 2);
            float dot = 0.0f;
            for (uint32_t q = 0; q < k / 2; ++q) {
                const int lo = ((int) (wr[q] & 0x0f) ^ 8) - 8;
                const int hi = ((int) (wr[q] >> 4) ^ 8) - 8;
                dot += (float) lo * rot[2 * q] + (float) hi * rot[2 * q + 1];
            }
            const float ref = dot * s[col];
            const float diff = dst[(size_t) r * n + col] - ref;
            err2 += diff * diff;
            ref2 += ref * ref;
            if (fabsf(diff) > max_err) max_err = fabsf(diff);
        }
    }

    const float rel = sqrtf(err2 / (ref2 > 1e-20f ? ref2 : 1e-20f));
    const int ok = (st == HTP_STATUS_OK) && (rel < 0.03f);
    printf("convrot-sim mode=%d (%s) k=%u+%u n=%u m=%u g=%u: st=%d rel-err=%.4f max-err=%.4f %s\n",
           (int) mode, mode == 0 ? "w4a8-native" : "w4-via-w8a8",
           (unsigned) k0, (unsigned) k1, (unsigned) n, (unsigned) m, (unsigned) group,
           st, rel, max_err, ok ? "ok" : "WRONG");

    free(rot); free(dst); free(s); free(x1); free(x0); free(w_rep); free(w_raw);
    return ok ? 0 : 1;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    uint32_t ssr;
    __asm__ volatile("%0 = ssr" : "=r"(ssr));
    ssr |= (1u << 26); // enable HMX in hexagon-sim
    __asm__ volatile("ssr = %0; isync" : : "r"(ssr));

    const uint32_t vb = __rdcfg(__vtcm_base) << 16;
    for (uint32_t off = 0; off < (4u << 20); off += (1u << 20)) {
        add_translation((void *) (vb + off), (void *) (vb + off), 0);
    }
    // Keep scratch within 1 MB page on simulator (simulator splits VTCM into 1 MB TLB pages).
    uint8_t * vtcm = (uint8_t *) vb;
    const size_t vtcm_page = 960u * 1024u;

    int fail = 0;
    // Mode 0: native W4A8 ConvRot (weight.n:2x)
    fail |= run_convrot_case(vtcm, vtcm_page, 256, 0,   64,  64, 256, 0);
    fail |= run_convrot_case(vtcm, vtcm_page, 256, 256, 128, 70, 256, 0);
    // Mode 1: W4A8-via-W8A8 HVX nibble unpack -> weight.b:deep (SM8635 fallback!)
    fail |= run_convrot_case(vtcm, vtcm_page, 256, 0,   64,  64, 256, 1);
    fail |= run_convrot_case(vtcm, vtcm_page, 256, 256, 128, 70, 256, 1);

    printf("test_convrot_sim: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}
