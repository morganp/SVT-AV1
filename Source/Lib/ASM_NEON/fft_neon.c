/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at https://www.aomedia.org/license/patent-license.
 */

#include "EbConfigMacros.h"

#if CONFIG_ENABLE_FILM_GRAIN

#include <arm_neon.h>

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "fft_common.h"

// The 1D transforms work on columns. They read every input before writing any output, so they can run in place.
GEN_FFT_4(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
          vsubq_f32)
GEN_FFT_8(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
          vsubq_f32, vmulq_f32)
GEN_FFT_16(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
           vsubq_f32, vmulq_f32)
GEN_FFT_32(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
           vsubq_f32, vmulq_f32)

GEN_IFFT_4(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
           vsubq_f32)
GEN_IFFT_8(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
           vsubq_f32, vmulq_f32)
GEN_IFFT_16(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
            vsubq_f32, vmulq_f32)
GEN_IFFT_32(static AOM_FORCE_INLINE void, neon, float, float32x4_t, vld1q_f32, vst1q_f32, vdupq_n_f32, vaddq_f32,
            vsubq_f32, vmulq_f32)

// Two column versions, for the two real columns of the inverse transform.
GEN_IFFT_4(static AOM_FORCE_INLINE void, neon_x2, float, float32x2_t, vld1_f32, vst1_f32, vdup_n_f32, vadd_f32,
           vsub_f32)
GEN_IFFT_8(static AOM_FORCE_INLINE void, neon_x2, float, float32x2_t, vld1_f32, vst1_f32, vdup_n_f32, vadd_f32,
           vsub_f32, vmul_f32)
GEN_IFFT_16(static AOM_FORCE_INLINE void, neon_x2, float, float32x2_t, vld1_f32, vst1_f32, vdup_n_f32, vadd_f32,
            vsub_f32, vmul_f32)
GEN_IFFT_32(static AOM_FORCE_INLINE void, neon_x2, float, float32x2_t, vld1_f32, vst1_f32, vdup_n_f32, vadd_f32,
            vsub_f32, vmul_f32)

static AOM_FORCE_INLINE void transpose_float_neon(const float* in, float* out, int32_t n) {
    for (int32_t y = 0; y < n; y += 4) {
        for (int32_t x = 0; x < n; x += 4) {
            const float32x4_t   a0 = vld1q_f32(in + (y + 0) * n + x);
            const float32x4_t   a1 = vld1q_f32(in + (y + 1) * n + x);
            const float32x4_t   a2 = vld1q_f32(in + (y + 2) * n + x);
            const float32x4_t   a3 = vld1q_f32(in + (y + 3) * n + x);
            const float32x4x2_t b0 = vzipq_f32(a0, a2);
            const float32x4x2_t b1 = vzipq_f32(a1, a3);
            const float32x4x2_t c0 = vzipq_f32(b0.val[0], b1.val[0]);
            const float32x4x2_t c1 = vzipq_f32(b0.val[1], b1.val[1]);
            vst1q_f32(out + (x + 0) * n + y, c0.val[0]);
            vst1q_f32(out + (x + 1) * n + y, c0.val[1]);
            vst1q_f32(out + (x + 2) * n + y, c1.val[0]);
            vst1q_f32(out + (x + 3) * n + y, c1.val[1]);
        }
    }
}

static AOM_FORCE_INLINE void store_complex(float* out, const float* re, const float* im, int32_t n2) {
    if (n2 == 2) {
        const float32x2x2_t v = {{vld1_f32(re), vld1_f32(im)}};
        vst2_f32(out, v);
        return;
    }
    for (int32_t x = 0; x < n2; x += 4) {
        const float32x4x2_t v = {{vld1q_f32(re + x), vld1q_f32(im + x)}};
        vst2q_f32(out + 2 * x, v);
    }
}

// Assembles the interleaved complex output from the two real passes. See unpack_2d_output() in fft.c.
static AOM_FORCE_INLINE void unpack_2d_output_neon(const float* in, float* out, int32_t n) {
    const int32_t n2 = n / 2;

    // Rows 0 and n / 2 only have contributions from one row. Columns 0 and n / 2 are fixed up after each row.
    for (int32_t y = 0; y <= n2; y += n2) {
        const float* row = in + y * n;
        float*       dst = out + 2 * y * n;
        store_complex(dst, row, row + n2, n2);
        dst[1]          = 0;
        dst[2 * n2]     = row[n2];
        dst[2 * n2 + 1] = 0;
    }

    for (int32_t y = 1; y < n2; ++y) {
        const float* a    = in + y * n;
        const float* b    = in + (y + n2) * n;
        float*       dst0 = out + 2 * y * n;
        float*       dst1 = out + 2 * (n - y) * n;
        if (n2 == 2) {
            const float32x2_t   ar = vld1_f32(a);
            const float32x2_t   ai = vld1_f32(a + n2);
            const float32x2_t   br = vld1_f32(b);
            const float32x2_t   bi = vld1_f32(b + n2);
            const float32x2x2_t v0 = {{vsub_f32(ar, bi), vadd_f32(br, ai)}};
            const float32x2x2_t v1 = {{vadd_f32(ar, bi), vsub_f32(ai, br)}};
            vst2_f32(dst0, v0);
            vst2_f32(dst1, v1);
        } else {
            for (int32_t x = 0; x < n2; x += 4) {
                const float32x4_t   ar = vld1q_f32(a + x);
                const float32x4_t   ai = vld1q_f32(a + n2 + x);
                const float32x4_t   br = vld1q_f32(b + x);
                const float32x4_t   bi = vld1q_f32(b + n2 + x);
                const float32x4x2_t v0 = {{vsubq_f32(ar, bi), vaddq_f32(br, ai)}};
                const float32x4x2_t v1 = {{vaddq_f32(ar, bi), vsubq_f32(ai, br)}};
                vst2q_f32(dst0 + 2 * x, v0);
                vst2q_f32(dst1 + 2 * x, v1);
            }
        }
        dst0[0]          = a[0];
        dst0[1]          = b[0];
        dst0[2 * n2]     = a[n2];
        dst0[2 * n2 + 1] = b[n2];
        dst1[0]          = a[0];
        dst1[1]          = -b[0];
        dst1[2 * n2]     = a[n2];
        dst1[2 * n2 + 1] = -b[n2];
    }
}

// out = a + b and out = a - b over the n / 2 elements of half a row.
static AOM_FORCE_INLINE void add_sub_rows(const float* a, const float* b, float* sum, float* diff, int32_t n2) {
    if (n2 == 2) {
        const float32x2_t va = vld1_f32(a);
        const float32x2_t vb = vld1_f32(b);
        vst1_f32(sum, vadd_f32(va, vb));
        vst1_f32(diff, vsub_f32(va, vb));
        return;
    }
    for (int32_t x = 0; x < n2; x += 4) {
        const float32x4_t va = vld1q_f32(a + x);
        const float32x4_t vb = vld1q_f32(b + x);
        vst1q_f32(sum + x, vaddq_f32(va, vb));
        vst1q_f32(diff + x, vsubq_f32(va, vb));
    }
}

#define GEN_2D(n)                                                                                                     \
    void svt_aom_fft##n##x##n##_float_neon(const float* input, float* temp, float* output) {                         \
        for (int32_t x = 0; x < (n); x += 4) {                                                                        \
            svt_aom_fft1d_##n##_neon(input + x, output + x, n);                                                       \
        }                                                                                                             \
        transpose_float_neon(output, temp, n);                                                                        \
        for (int32_t x = 0; x < (n); x += 4) {                                                                        \
            svt_aom_fft1d_##n##_neon(temp + x, output + x, n);                                                        \
        }                                                                                                             \
        transpose_float_neon(output, temp, n);                                                                        \
        unpack_2d_output_neon(temp, output, n);                                                                       \
    }                                                                                                                 \
                                                                                                                      \
    /* Same steps as svt_aom_ifft_2d_gen(), with the rearrangement done on rows and followed by a transpose. */       \
    void svt_aom_ifft##n##x##n##_float_neon(const float* input, float* temp, float* output) {                        \
        const int32_t n2 = (n) / 2;                                                                                   \
        /* Row layout: the two real columns 0 and n / 2, then the real parts, then the imaginary parts. */            \
        for (int32_t y = 0; y < (n); ++y) {                                                                           \
            const float* src = input + 2 * y * (n);                                                                   \
            float*       dst = output + y * (n);                                                                      \
            if (n2 == 2) {                                                                                            \
                const float32x2x2_t v = vld2_f32(src);                                                                \
                vst1_f32(dst + n2, v.val[1]);                                                                         \
                vst1_f32(dst + 1, v.val[0]);                                                                          \
            } else {                                                                                                  \
                float32x4x2_t v[4];                                                                                   \
                for (int32_t x = 0; x < n2; x += 4) {                                                                 \
                    v[x / 4] = vld2q_f32(src + 2 * x);                                                                \
                    vst1q_f32(dst + n2 + x, v[x / 4].val[1]);                                                         \
                }                                                                                                     \
                for (int32_t x = 0; x < n2; x += 4) {                                                                 \
                    vst1q_f32(dst + 1 + x, v[x / 4].val[0]);                                                          \
                }                                                                                                     \
            }                                                                                                         \
            const float* real = y <= n2 ? src : input + 2 * (y - n2) * (n) + 1;                                       \
            dst[0]            = real[0];                                                                              \
            dst[1]            = real[2 * n2];                                                                         \
        }                                                                                                             \
        for (int32_t x = 0; x < (n); x += 4) {                                                                        \
            svt_aom_fft1d_##n##_neon(output + x, temp + x, n);                                                        \
        }                                                                                                             \
        svt_aom_ifft1d_##n##_neon_x2(output, temp, n);                                                                \
                                                                                                                      \
        for (int32_t y = 0; y <= n2; y += n2) {                                                                       \
            memcpy(output + y * (n) + 1, temp + y * (n) + 2, (n2 - 1) * sizeof(*output));                             \
            memcpy(output + y * (n) + n2 + 1, temp + y * (n) + n2 + 1, (n2 - 1) * sizeof(*output));                   \
            output[y * (n)]      = temp[y * (n)];                                                                     \
            output[y * (n) + n2] = temp[y * (n) + 1];                                                                 \
        }                                                                                                             \
        for (int32_t y = 1; y < n2; ++y) {                                                                            \
            const float* a    = temp + y * (n);                                                                       \
            const float* b    = temp + (y + n2) * (n);                                                                \
            float*       dst0 = output + y * (n);                                                                     \
            float*       dst1 = output + ((n) - y) * (n);                                                             \
            /* Element 0 of each half is junk here and is set below. */                                               \
            add_sub_rows(a + 1, b + n2, dst0, dst1, n2);                                                              \
            add_sub_rows(a + n2, b + 1, dst1 + n2, dst0 + n2, n2);                                                    \
            dst0[0]  = a[0];                                                                                          \
            dst0[n2] = a[1];                                                                                          \
            dst1[0]  = temp[((n) - y) * (n)];                                                                         \
            dst1[n2] = temp[((n) - y) * (n) + 1];                                                                     \
        }                                                                                                             \
        transpose_float_neon(output, temp, n);                                                                        \
        for (int32_t x = 0; x < (n); x += 4) {                                                                        \
            svt_aom_ifft1d_##n##_neon(temp + x, temp + x, n);                                                         \
        }                                                                                                             \
        transpose_float_neon(temp, output, n);                                                                        \
    }

GEN_2D(4)
GEN_2D(8)
GEN_2D(16)
GEN_2D(32)

#endif // CONFIG_ENABLE_FILM_GRAIN
