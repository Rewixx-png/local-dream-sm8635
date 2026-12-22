// Standalone host verification test for ggml-cpu ConvRot W4A8 fallback
// (regular radix-4 R_4 Hadamard rotation + signed 4-bit two's-complement nibbles + tail).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// Mirror exact algorithm from ggml/src/ggml-cpu/ops.cpp (ggml_compute_forward_mul_mat_convrot).
static void convrot_rotate_row_f32(float * row, int64_t k, int group_size) {
    const float inv_sqrt_g = 1.0f / sqrtf((float) group_size);
    for (int64_t g = 0; g < k; g += group_size) {
        for (int stride = 1; stride < group_size; stride *= 4) {
            const int step = stride * 4;
            for (int64_t base = g; base < g + group_size; base += step) {
                for (int j = 0; j < stride; ++j) {
                    const float a = row[base + j];
                    const float b = row[base + j + stride];
                    const float c = row[base + j + 2 * stride];
                    const float d = row[base + j + 3 * stride];
                    const float ab      = a + b;
                    const float cd      = c + d;
                    const float ab_diff = a - b;
                    const float cd_diff = c - d;
                    row[base + j]              = ab + cd_diff;
                    row[base + j + stride]     = ab - cd_diff;
                    row[base + j + 2 * stride] = cd + ab_diff;
                    row[base + j + 3 * stride] = cd - ab_diff;
                }
            }
        }
    }
    for (int64_t i = 0; i < k; ++i) {
        row[i] *= inv_sqrt_g;
    }
}

static float convrot_dot_w4_f32(const uint8_t * w_row, const float * x_rot, int64_t k) {
    const int64_t n_bytes = k / 2;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int64_t q = 0;
    for (; q + 2 <= n_bytes; q += 2) {
        const uint8_t b0 = w_row[q];
        const uint8_t b1 = w_row[q + 1];
        sum0 += (float) (((int) (b0 & 0x0f) ^ 8) - 8) * x_rot[2 * q + 0];
        sum1 += (float) (((int) (b0 >> 4)   ^ 8) - 8) * x_rot[2 * q + 1];
        sum2 += (float) (((int) (b1 & 0x0f) ^ 8) - 8) * x_rot[2 * q + 2];
        sum3 += (float) (((int) (b1 >> 4)   ^ 8) - 8) * x_rot[2 * q + 3];
    }
    float sum = (sum0 + sum1) + (sum2 + sum3);
    for (; q < n_bytes; ++q) {
        const uint8_t b = w_row[q];
        sum += (float) (((int) (b & 0x0f) ^ 8) - 8) * x_rot[2 * q] +
               (float) (((int) (b >> 4)   ^ 8) - 8) * x_rot[2 * q + 1];
    }
    return sum;
}

// Explicit dense Kronecker R_4^{\otimes p} reference in FP64.
static std::vector<double> build_r4_kron(int group_size) {
    static const double R4[4][4] = {
        {  1.0,  1.0,  1.0, -1.0 },
        {  1.0,  1.0, -1.0,  1.0 },
        {  1.0, -1.0,  1.0,  1.0 },
        { -1.0,  1.0,  1.0,  1.0 },
    };
    std::vector<double> mat = { 1.0 };
    int cur = 1;
    while (cur < group_size) {
        int next = cur * 4;
        std::vector<double> tmp((size_t) next * next, 0.0);
        for (int i = 0; i < cur; ++i) {
            for (int j = 0; j < cur; ++j) {
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        tmp[(size_t) (i * 4 + r) * next + (j * 4 + c)] =
                            mat[(size_t) i * cur + j] * R4[r][c];
                    }
                }
            }
        }
        mat.swap(tmp);
        cur = next;
    }
    const double inv = 1.0 / std::sqrt((double) group_size);
    for (double & v : mat) v *= inv;
    return mat;
}

static bool test_case(int k0, int k1, int n, int m, int group) {
    const int k = k0 + k1;
    uint32_t seed = (uint32_t) (k * 131 + n * 17 + m * 7 + group);
    auto next_u32 = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };

    std::vector<uint8_t> w((size_t) (k / 2) * n);
    for (auto & b : w) {
        b = (uint8_t) (((next_u32() >> 16) & 0x0f) | (((next_u32() >> 20) & 0x0f) << 4));
    }
    std::vector<float> s(n), x0((size_t) k0 * m), x1((size_t) k1 * m);
    for (auto & v : s)  v = 0.02f + 0.15f * (float) ((next_u32() >> 16) & 0xffff) / 65536.0f;
    for (auto & v : x0) v = (float) ((next_u32() >> 8) & 0xffff) / 32768.0f - 1.0f;
    for (auto & v : x1) v = (float) ((next_u32() >> 8) & 0xffff) / 32768.0f - 1.0f;

    const auto R = build_r4_kron(group);

    // Check R^T R == I (orthogonality)
    double orth_err = 0.0;
    for (int i = 0; i < group; ++i) {
        for (int j = 0; j < group; ++j) {
            double dot = 0.0;
            for (int t = 0; t < group; ++t) dot += R[(size_t) i * group + t] * R[(size_t) j * group + t];
            orth_err = std::max(orth_err, std::fabs(dot - (i == j ? 1.0 : 0.0)));
        }
    }

    std::vector<float> rot(k);
    double err2 = 0.0, ref2 = 0.0, max_err = 0.0;
    for (int r = 0; r < m; ++r) {
        std::memcpy(rot.data(), x0.data() + (size_t) r * k0, (size_t) k0 * sizeof(float));
        if (k1 > 0) {
            std::memcpy(rot.data() + k0, x1.data() + (size_t) r * k1, (size_t) k1 * sizeof(float));
        }

        // Dense FP64 reference rotation
        std::vector<double> ref_rot(k, 0.0);
        for (int g = 0; g < k; g += group) {
            for (int i = 0; i < group; ++i) {
                double acc = 0.0;
                for (int j = 0; j < group; ++j) {
                    acc += R[(size_t) i * group + j] * (double) rot[g + j];
                }
                ref_rot[g + i] = acc;
            }
        }

        convrot_rotate_row_f32(rot.data(), k, group);

        for (int col = 0; col < n; ++col) {
            const uint8_t * wr = w.data() + (size_t) col * (k / 2);
            const double out = (double) convrot_dot_w4_f32(wr, rot.data(), k) * (double) s[col];
            double dot = 0.0;
            for (int q = 0; q < k / 2; ++q) {
                const int lo = ((int) (wr[q] & 0x0f) ^ 8) - 8;
                const int hi = ((int) (wr[q] >> 4) ^ 8) - 8;
                dot += (double) lo * ref_rot[2 * q] + (double) hi * ref_rot[2 * q + 1];
            }
            const double ref = dot * (double) s[col];
            err2 += (out - ref) * (out - ref);
            ref2 += ref * ref;
            max_err = std::max(max_err, std::fabs(out - ref));
        }
    }

    const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
    const bool ok = orth_err < 1e-12 && rel < 1e-5;
    std::printf("convrot-cpu k=%d+%d n=%d m=%d g=%d: orth=%.2e rel=%.2e max=%.2e %s\n",
                k0, k1, n, m, group, orth_err, rel, max_err, ok ? "PASS" : "FAIL");
    return ok;
}

// Also verify SM8635 4 MiB VTCM budget calculation for Qwen-Image 2.1 worst-case layer (K=12288, N=3072).
static bool test_vtcm_budget() {
    auto min_vtcm = [](uint32_t k, uint32_t n, int mode) -> size_t {
        const uint32_t nslices = (mode == 1 || k > 4096) ? 4 : 3;
        const size_t tile_bytes = 4096u * nslices;
        const size_t a_bytes_per_tile = 64u * (size_t) k + 64u * sizeof(float);
        const size_t b_stride = (mode == 1 ? 64u : 32u) * (size_t) k;
        const size_t fixed = ((4u * 256u + sizeof(float) * n + sizeof(int32_t) * n + 2047u) & ~size_t(2047u));
        return fixed + 2u * b_stride + a_bytes_per_tile + 2u * tile_bytes;
    };
    const size_t vtcm_4mb = 4u * 1024u * 1024u;
    const size_t m0 = min_vtcm(12288, 3072, 0);
    const size_t m1 = min_vtcm(12288, 3072, 1);
    const size_t m1_huge = min_vtcm(24576, 3072, 1);
    const bool ok = (m0 <= vtcm_4mb) && (m1 <= vtcm_4mb) && (m1_huge > vtcm_4mb);
    std::printf("convrot-vtcm K=12288 N=3072: w4a8=%zu B (%.2f MiB), w4-via-w8a8=%zu B (%.2f MiB), K=24576=%zu B -> %s\n",
                m0, m0 / (1024.0 * 1024.0), m1, m1 / (1024.0 * 1024.0), m1_huge, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all = true;
    all &= test_case(256, 0, 64, 1, 4);
    all &= test_case(256, 0, 64, 5, 16);
    all &= test_case(256, 0, 128, 17, 64);
    all &= test_case(512, 0, 128, 64, 256);
    all &= test_case(256, 256, 64, 9, 256); // segmented activation tail (src[3])
    all &= test_vtcm_budget();
    std::printf("test_convrot_cpu: %s\n", all ? "ALL PASS" : "FAILED");
    return all ? 0 : 1;
}
