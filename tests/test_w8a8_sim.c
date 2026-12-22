// Hexagon v73 simulator verification for INT8 HMX Flash Attention (flash-attn-w8a8.c)
// on single-part and multi-part key layouts sized for 4 MiB VTCM (SM8635).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>

#define FA_I8_SIM
#include "flash-attn-w8a8.c"

void HAP_debug_v2(int level, const char * file, int line, const char * format, ...) {
    (void) level; (void) file; (void) line; (void) format;
}
void HAP_debug_runtime(int level, const char * file, int line, const char * format, ...) {
    (void) level; (void) file; (void) line; (void) format;
}

static uint32_t rng_seed = 42u;
static float frnd(void) {
    rng_seed = rng_seed * 1664525u + 1013904223u;
    return (float) ((rng_seed >> 8) & 0xffff) / 32768.0f - 1.0f;
}
static float gauss(void) {
    return (frnd() + frnd() + frnd() + frnd()) * 0.87f;
}

static int run_fa_case(uint8_t * vtcm, size_t vtcm_size, int n, int kv, int d, uint32_t parts) {
    float *  q = (float *)  memalign(128, (size_t) n * d * sizeof(float));
    __fp16 * k = (__fp16 *) memalign(128, (size_t) kv * d * sizeof(__fp16));
    __fp16 * v = (__fp16 *) memalign(128, (size_t) kv * d * sizeof(__fp16));
    float *  y = (float *)  memalign(128, (size_t) n * d * sizeof(float));
    memset(y, 0x7f, (size_t) n * d * sizeof(float));

    for (int i = 0; i < kv * d; ++i) k[i] = (__fp16) gauss();
    for (int i = 0; i < kv * d; ++i) v[i] = (__fp16) (gauss() * (1 + (i % d) % 5));
    for (int r = 0; r < n; ++r) {
        const float w = (r % 2) ? 0.0f : 0.6f;
        for (int i = 0; i < d; ++i) {
            q[r * d + i] = gauss() * (1.0f - w) + w * (float) k[(r * 7 % kv) * d + i];
        }
    }

    fa_i8_state s;
    memset(&s, 0, sizeof(s));
    s.vtcm = vtcm; s.n_threads = 1; s.n_kv = (uint32_t) kv; s.n_q = (uint32_t) n;
    s.dk = (uint32_t) d; s.dv = (uint32_t) d; s.scale = 1.0f / sqrtf((float) d);
    const uint32_t w = fa_i8_solve(&s.L, fa_i8_part((uint32_t) kv, parts), (uint32_t) n,
                                   (uint32_t) d, (uint32_t) d, 1, vtcm_size);
    if (!w) {
        printf("fa-i8-sim q=%d kv=%d d=%d parts=%u: solve FAILED\n", n, kv, d, (unsigned) parts);
        free(y); free(v); free(k); free(q);
        return 1;
    }
    memset(vtcm, 0x55, s.L.total);
    s.q = (const uint8_t *) q; s.k = (const uint8_t *) k;
    s.v = (const uint8_t *) v; s.dst = (uint8_t *) y;
    s.q_nb1 = (size_t) d * 4; s.k_nb1 = (size_t) d * 2;
    s.v_nb1 = (size_t) d * 2; s.dst_nb2 = (size_t) d * 4;

    if (!fa_i8_head_parts(NULL, &s, parts, w)) {
        printf("fa-i8-sim q=%d kv=%d d=%d parts=%u: exec FAILED\n", n, kv, d, (unsigned) parts);
        free(y); free(v); free(k); free(q);
        return 1;
    }

    float * p = (float *) malloc((size_t) kv * sizeof(float));
    float err2 = 0.0f, ref2 = 0.0f;
    for (int r = 0; r < n; ++r) {
        float mx = -1e30f, sum = 0.0f;
        for (int c = 0; c < kv; ++c) {
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += q[r * d + i] * (float) k[c * d + i];
            p[c] = dot * s.scale;
            if (p[c] > mx) mx = p[c];
        }
        for (int c = 0; c < kv; ++c) sum += (p[c] = expf(p[c] - mx));
        for (int i = 0; i < d; ++i) {
            float o = 0.0f;
            for (int c = 0; c < kv; ++c) o += p[c] * (float) v[c * d + i];
            o /= sum;
            const float diff = y[r * d + i] - o;
            err2 += diff * diff;
            ref2 += o * o;
        }
    }
    const float rel = sqrtf(err2 / (ref2 > 1e-20f ? ref2 : 1e-20f));
    const int ok = rel < 0.03f;
    printf("fa-i8-sim q=%d kv=%d d=%d parts=%u waves=%u: rel-err=%.4f %s\n",
           n, kv, d, (unsigned) parts, (unsigned) w, rel, ok ? "ok" : "WRONG");

    free(p); free(y); free(v); free(k); free(q);
    return ok ? 0 : 1;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    uint32_t ssr;
    __asm__ volatile("%0 = ssr" : "=r"(ssr));
    ssr |= (1u << 26);
    __asm__ volatile("ssr = %0; isync" : : "r"(ssr));

    const uint32_t vb = __rdcfg(__vtcm_base) << 16;
    for (uint32_t off = 0; off < (4u << 20); off += (1u << 20)) {
        add_translation((void *) (vb + off), (void *) (vb + off), 0);
    }
    uint8_t * vtcm = (uint8_t *) vb;
    const size_t vtcm_page = 1u << 20;

    int fail = 0;
    fail |= run_fa_case(vtcm, vtcm_page, 64,  128, 128, 1); // single-part Qwen head_dim=128
    fail |= run_fa_case(vtcm, vtcm_page, 133, 320, 128, 2); // multi-part (4 MiB VTCM key partitioning)
    printf("test_w8a8_sim: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail;
}
