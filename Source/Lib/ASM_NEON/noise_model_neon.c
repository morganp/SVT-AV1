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
#include <assert.h>

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "noise_model.h"
#include "noise_util.h"

// Every kernel here does the same floating point operations in the same order as the C code, so results are bit exact.

void svt_av1_add_block_observations_internal_neon(uint32_t n, const double val, const double recp_sqr_norm,
                                                  double* buffer, double* buffer_norm, double* b, double* A) {
    uint32_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const float64x2_t norm = vmulq_n_f64(vld1q_f64(buffer + i), recp_sqr_norm);
        vst1q_f64(buffer_norm + i, norm);
        vst1q_f64(b + i, vaddq_f64(vld1q_f64(b + i), vmulq_n_f64(norm, val)));
    }
    for (; i < n; ++i) {
        buffer_norm[i] = buffer[i] * recp_sqr_norm;
        b[i] += buffer_norm[i] * val;
    }

    for (i = 0; i < n; ++i) {
        const float64x2_t norm = vdupq_n_f64(buffer_norm[i]);
        double*           row  = A + i * n;
        uint32_t          j    = 0;
        for (; j + 8 <= n; j += 8) {
            float64x2x4_t       a   = vld1q_f64_x4(row + j);
            const float64x2x4_t buf = vld1q_f64_x4(buffer + j);
            a.val[0]                = vaddq_f64(a.val[0], vmulq_f64(norm, buf.val[0]));
            a.val[1]                = vaddq_f64(a.val[1], vmulq_f64(norm, buf.val[1]));
            a.val[2]                = vaddq_f64(a.val[2], vmulq_f64(norm, buf.val[2]));
            a.val[3]                = vaddq_f64(a.val[3], vmulq_f64(norm, buf.val[3]));
            vst1q_f64_x4(row + j, a);
        }
        for (; j + 2 <= n; j += 2) {
            vst1q_f64(row + j, vaddq_f64(vld1q_f64(row + j), vmulq_f64(norm, vld1q_f64(buffer + j))));
        }
        for (; j < n; ++j) {
            row[j] += buffer_norm[i] * buffer[j];
        }
    }
}

static AOM_FORCE_INLINE float32x4_t load_f64_to_f32(const double* src) {
    return vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(src)), vld1q_f64(src + 2));
}

void svt_av1_pointwise_multiply_neon(const float* a, float* b, float* c, double* b_d, double* c_d, int32_t n) {
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t va = vld1q_f32(a + i);
        vst1q_f32(b + i, vmulq_f32(va, load_f64_to_f32(b_d + i)));
        vst1q_f32(c + i, vmulq_f32(va, load_f64_to_f32(c_d + i)));
    }
    for (; i < n; i++) {
        b[i] = a[i] * (float)b_d[i];
        c[i] = a[i] * (float)c_d[i];
    }
}

void svt_av1_apply_window_function_to_plane_neon(int32_t y_size, int32_t x_size, float* result_ptr,
                                                 uint32_t result_stride, float* block, float* plane,
                                                 const float* window_function) {
    for (int32_t y = 0; y < y_size; ++y) {
        int32_t x = 0;
        for (; x + 4 <= x_size; x += 4) {
            const float32x4_t sum = vaddq_f32(vld1q_f32(block + x), vld1q_f32(plane + x));
            const float32x4_t res = vmulq_f32(sum, vld1q_f32(window_function + x));
            vst1q_f32(result_ptr + x, vaddq_f32(vld1q_f32(result_ptr + x), res));
        }
        for (; x < x_size; ++x) {
            result_ptr[x] += (block[x] + plane[x]) * window_function[x];
        }
        result_ptr += result_stride;
        block += x_size;
        plane += x_size;
        window_function += x_size;
    }
}

void svt_aom_noise_tx_filter_neon(int32_t block_size, float* block_ptr, const float psd) {
    if (block_size % 4) {
        svt_aom_noise_tx_filter_c(block_size, block_ptr, psd);
        return;
    }
    const float k_beta               = 1.1f;
    const float k_beta_m1_div_k_beta = (k_beta - 1.0f) / k_beta;
    const float psd_mul_k_beta       = k_beta * psd;
    // Anything above this float is also above the double 1e-6 that the C code compares with.
    const float       k_eps     = 1e-6f;
    const float32x4_t threshold = vdupq_n_f32(AOMMAX(psd_mul_k_beta, k_eps));
    const float32x4_t low_gain  = vdupq_n_f32(k_beta_m1_div_k_beta);
    const float32x4_t vpsd      = vdupq_n_f32(psd);

    for (int32_t i = 0; i < block_size * block_size; i += 4) {
        float32x4x2_t     v    = vld2q_f32(block_ptr + 2 * i);
        const float32x4_t p    = vaddq_f32(vmulq_f32(v.val[0], v.val[0]), vmulq_f32(v.val[1], v.val[1]));
        const uint32x4_t  mask = vcgtq_f32(p, threshold);
        const float32x4_t val  = vdivq_f32(vsubq_f32(p, vpsd), vmaxq_f32(p, vdupq_n_f32(k_eps)));
        const float32x4_t gain = vbslq_f32(mask, val, low_gain);
        v.val[0]               = vmulq_f32(v.val[0], gain);
        v.val[1]               = vmulq_f32(v.val[1], gain);
        vst2q_f32(block_ptr + 2 * i, v);
    }
}

// Converts four pixels to doubles, scales them, stores them and adds them to the running products with A.
// The sums must be updated one pixel at a time to round like the C code.
static AOM_FORCE_INLINE void extract_4_pixels(const uint32x4_t px, const float64x2_t recp_norm, const double* A,
                                              double* block, float64x2_t* sum01, double* sum2) {
    const float64x2_t v0 = vmulq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(px))), recp_norm);
    const float64x2_t v1 = vmulq_f64(vcvtq_f64_u64(vmovl_high_u32(px)), recp_norm);
    vst1q_f64(block, v0);
    vst1q_f64(block + 2, v1);
    *sum01 = vaddq_f64(*sum01, vmulq_laneq_f64(vld1q_f64(A + 0), v0, 0));
    *sum01 = vaddq_f64(*sum01, vmulq_laneq_f64(vld1q_f64(A + 3), v0, 1));
    *sum01 = vaddq_f64(*sum01, vmulq_laneq_f64(vld1q_f64(A + 6), v1, 0));
    *sum01 = vaddq_f64(*sum01, vmulq_laneq_f64(vld1q_f64(A + 9), v1, 1));
    *sum2 += vgetq_lane_f64(v0, 0) * A[2];
    *sum2 += vgetq_lane_f64(v0, 1) * A[5];
    *sum2 += vgetq_lane_f64(v1, 0) * A[8];
    *sum2 += vgetq_lane_f64(v1, 1) * A[11];
}

#define MAX_FINDER_BLOCK_SIZE 64

void svt_aom_flat_block_finder_extract_block_neon(const AomFlatBlockFinder* block_finder, const uint8_t* const data,
                                                  int32_t w, int32_t h, int32_t stride, int32_t offsx, int32_t offsy,
                                                  double* plane, double* block) {
    const int32_t block_size = block_finder->block_size;
    if (block_size % 4 || block_size > MAX_FINDER_BLOCK_SIZE) {
        svt_aom_flat_block_finder_extract_block_c(block_finder, data, w, h, stride, offsx, offsy, plane, block);
        return;
    }
    const int32_t     n         = block_size * block_size;
    const double*     A         = block_finder->A;
    const float64x2_t recp_norm = vdupq_n_f64(1 / block_finder->normalization);
    const bool        inside    = offsx >= 0 && offsx + block_size <= w;
    float64x2_t       sum01     = vdupq_n_f64(0);
    double            sum2      = 0;
    double            at_a_inv__b[kLowPolyNumParams];
    double            plane_coords[kLowPolyNumParams];
    assert(kLowPolyNumParams == 3);

    for (int32_t yi = 0; yi < block_size; ++yi) {
        const int32_t y     = clamp(offsy + yi, 0, h - 1);
        const double* A_row = A + 3 * yi * block_size;
        double*       dst   = block + yi * block_size;
        if (block_finder->use_highbd) {
            uint16_t        padded[MAX_FINDER_BLOCK_SIZE];
            const uint16_t* src = (const uint16_t*)data + (ptrdiff_t)y * stride;
            if (inside) {
                src += offsx;
            } else {
                for (int32_t xi = 0; xi < block_size; ++xi) {
                    padded[xi] = src[clamp(offsx + xi, 0, w - 1)];
                }
                src = padded;
            }
            for (int32_t xi = 0; xi < block_size; xi += 4) {
                extract_4_pixels(vmovl_u16(vld1_u16(src + xi)), recp_norm, A_row + 3 * xi, dst + xi, &sum01, &sum2);
            }
        } else {
            uint8_t        padded[MAX_FINDER_BLOCK_SIZE];
            const uint8_t* src = data + (ptrdiff_t)y * stride;
            if (inside) {
                src += offsx;
            } else {
                for (int32_t xi = 0; xi < block_size; ++xi) {
                    padded[xi] = src[clamp(offsx + xi, 0, w - 1)];
                }
                src = padded;
            }
            for (int32_t xi = 0; xi < block_size; xi += 4) {
                uint32_t four;
                memcpy(&four, src + xi, sizeof(four));
                const uint16x8_t px = vmovl_u8(vcreate_u8(four));
                extract_4_pixels(vmovl_u16(vget_low_u16(px)), recp_norm, A_row + 3 * xi, dst + xi, &sum01, &sum2);
            }
        }
    }
    vst1q_f64(at_a_inv__b, sum01);
    at_a_inv__b[2] = sum2;
    multiply_mat_3_3_1(block_finder->at_a_inv, at_a_inv__b, plane_coords);

    const float64x2_t c0 = vdupq_n_f64(plane_coords[0]);
    const float64x2_t c1 = vdupq_n_f64(plane_coords[1]);
    const float64x2_t c2 = vdupq_n_f64(plane_coords[2]);
    for (int32_t i = 0; i < n; i += 4) {
        const float64x2x3_t a0 = vld3q_f64(A + 3 * i);
        const float64x2x3_t a1 = vld3q_f64(A + 3 * i + 6);
        float64x2_t         p0 = vaddq_f64(vmulq_f64(a0.val[0], c0), vmulq_f64(a0.val[1], c1));
        float64x2_t         p1 = vaddq_f64(vmulq_f64(a1.val[0], c0), vmulq_f64(a1.val[1], c1));
        p0                     = vaddq_f64(p0, vmulq_f64(a0.val[2], c2));
        p1                     = vaddq_f64(p1, vmulq_f64(a1.val[2], c2));
        vst1q_f64(plane + i, p0);
        vst1q_f64(plane + i + 2, p1);
        vst1q_f64(block + i, vsubq_f64(vld1q_f64(block + i), p0));
        vst1q_f64(block + i + 2, vsubq_f64(vld1q_f64(block + i + 2), p1));
    }
}

// Error diffusion, eight rows at a time. A pixel needs the errors of its left neighbour and of the three pixels above
// it (x - 1, x and x + 1), so row k can run two pixels behind row k - 1. At step t, lane k handles pixel t - 2 * k of
// row k. The errors from above are then the errors of lane k - 1 at steps t - 3, t - 2 and t - 1.
#define DITHER_ROWS 8

typedef struct DitherState {
    float32x4_t e1[2], e2[2], e3[2]; // errors at steps t - 1, t - 2 and t - 3
} DitherState;

// Quantises eight pixels and updates the errors. The additions follow the order of the C code.
static AOM_FORCE_INLINE void dither_step(DitherState* s, const float32x4_t base[2], const uint32x4_t* mask,
                                         const float32x4_t norm, uint32x4_t out[2]) {
    const float32x4_t zero = vdupq_n_f32(0);
    float32x4_t       err[2];
    for (int i = 0; i < 2; ++i) {
        // Lane 0 finds the errors of the row above already added to memory.
        const float32x4_t up1 = vextq_f32(i ? s->e1[0] : zero, s->e1[i], 3);
        const float32x4_t up2 = vextq_f32(i ? s->e2[0] : zero, s->e2[i], 3);
        const float32x4_t up3 = vextq_f32(i ? s->e3[0] : zero, s->e3[i], 3);
        float32x4_t       r   = vaddq_f32(base[i], vmulq_n_f32(up3, 1.0f / 16.0f));
        r                     = vaddq_f32(r, vmulq_n_f32(up2, 5.0f / 16.0f));
        r                     = vaddq_f32(r, vmulq_n_f32(up1, 3.0f / 16.0f));
        r                     = vaddq_f32(r, vmulq_n_f32(s->e1[i], 7.0f / 16.0f));

        float32x4_t v = vaddq_f32(vmulq_f32(r, norm), vdupq_n_f32(0.5f));
        v             = vrndq_f32(vminq_f32(vmaxq_f32(v, zero), norm));
        out[i]        = vcvtq_u32_f32(v);
        err[i]        = vsubq_f32(r, vdivq_f32(v, norm));
        if (mask) {
            err[i] = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(err[i]), mask[i]));
        }
    }
    for (int i = 0; i < 2; ++i) {
        s->e3[i] = s->e2[i];
        s->e2[i] = s->e1[i];
        s->e1[i] = err[i];
    }
}

#define DITHER_AND_QUANTIZE_NEON(INT_TYPE, suffix, narrow, store_lane)                                                \
    static AOM_FORCE_INLINE void dither_8_rows_##suffix(float*    result,                                             \
                                                        ptrdiff_t result_stride,                                      \
                                                        INT_TYPE* denoised,                                           \
                                                        ptrdiff_t stride,                                             \
                                                        int32_t   width,                                              \
                                                        bool      has_row_below,                                      \
                                                        float     block_normalization) {                              \
        const float32x4_t norm  = vdupq_n_f32(block_normalization);                                                   \
        const float32x4_t zero  = vdupq_n_f32(0);                                                                     \
        DitherState       s     = {{zero, zero}, {zero, zero}, {zero, zero}};                                         \
        float*            below = result + DITHER_ROWS * result_stride;                                               \
        const int32_t     lag   = 2 * (DITHER_ROWS - 1);                                                              \
        /* From one lane to the next: one row down and two pixels to the left. */                                     \
        const ptrdiff_t r_step = result_stride - 2;                                                                   \
        const ptrdiff_t d_step = stride - 2;                                                                          \
        for (int32_t t = 0; t < width + lag; ++t) {                                                                   \
            float32x4_t   base[2];                                                                                    \
            uint32x4_t    out[2];                                                                                     \
            const int32_t x_last = t - lag;                                                                           \
            if (x_last >= 1 && t < width) {                                                                           \
                const float* r = result + t;                                                                          \
                for (int i = 0; i < 2; ++i) {                                                                         \
                    base[i] = vld1q_dup_f32(r + (4 * i + 0) * r_step);                                                \
                    base[i] = vld1q_lane_f32(r + (4 * i + 1) * r_step, base[i], 1);                                   \
                    base[i] = vld1q_lane_f32(r + (4 * i + 2) * r_step, base[i], 2);                                   \
                    base[i] = vld1q_lane_f32(r + (4 * i + 3) * r_step, base[i], 3);                                   \
                }                                                                                                     \
                dither_step(&s, base, NULL, norm, out);                                                               \
                const uint16x8_t out16 = vcombine_u16(vmovn_u32(out[0]), vmovn_u32(out[1]));                          \
                INT_TYPE*        d     = denoised + t;                                                                \
                store_lane(d + 0 * d_step, narrow(out16), 0);                                                         \
                store_lane(d + 1 * d_step, narrow(out16), 1);                                                         \
                store_lane(d + 2 * d_step, narrow(out16), 2);                                                         \
                store_lane(d + 3 * d_step, narrow(out16), 3);                                                         \
                store_lane(d + 4 * d_step, narrow(out16), 4);                                                         \
                store_lane(d + 5 * d_step, narrow(out16), 5);                                                         \
                store_lane(d + 6 * d_step, narrow(out16), 6);                                                         \
                store_lane(d + 7 * d_step, narrow(out16), 7);                                                         \
            } else {                                                                                                  \
                /* Some lanes are left or right of the picture: give them no input and no error. */                   \
                float    base_buf[DITHER_ROWS] = {0};                                                                 \
                uint32_t mask_buf[DITHER_ROWS] = {0};                                                                 \
                uint32_t out_buf[DITHER_ROWS];                                                                        \
                for (int k = 0; k < DITHER_ROWS; ++k) {                                                               \
                    const int32_t x = t - 2 * k;                                                                      \
                    if (x >= 0 && x < width) {                                                                        \
                        base_buf[k] = result[k * result_stride + x];                                                  \
                        mask_buf[k] = 0xffffffff;                                                                     \
                    }                                                                                                 \
                }                                                                                                     \
                const uint32x4_t mask[2] = {vld1q_u32(mask_buf), vld1q_u32(mask_buf + 4)};                            \
                base[0]                  = vld1q_f32(base_buf);                                                       \
                base[1]                  = vld1q_f32(base_buf + 4);                                                   \
                dither_step(&s, base, mask, norm, out);                                                               \
                vst1q_u32(out_buf, out[0]);                                                                           \
                vst1q_u32(out_buf + 4, out[1]);                                                                       \
                for (int k = 0; k < DITHER_ROWS; ++k) {                                                               \
                    if (mask_buf[k]) {                                                                                \
                        denoised[k * stride + t - 2 * k] = (INT_TYPE)out_buf[k];                                      \
                    }                                                                                                 \
                }                                                                                                     \
            }                                                                                                         \
            if (has_row_below && x_last >= 0) {                                                                       \
                const float err = vgetq_lane_f32(s.e1[1], 3);                                                         \
                if (x_last > 0) {                                                                                     \
                    below[x_last - 1] += err * (3.0f / 16.0f);                                                        \
                }                                                                                                     \
                below[x_last] += err * (5.0f / 16.0f);                                                                \
                if (x_last + 1 < width) {                                                                             \
                    below[x_last + 1] += err * (1.0f / 16.0f);                                                        \
                }                                                                                                     \
            }                                                                                                         \
        }                                                                                                             \
    }                                                                                                                 \
                                                                                                                      \
    void svt_aom_dither_and_quantize_##suffix##_neon(float*    result,                                                \
                                                     int32_t   result_stride,                                         \
                                                     INT_TYPE* denoised,                                              \
                                                     int32_t   w,                                                     \
                                                     int32_t   h,                                                     \
                                                     int32_t   stride,                                                \
                                                     int32_t   chroma_sub_w,                                          \
                                                     int32_t   chroma_sub_h,                                          \
                                                     int32_t   block_size,                                            \
                                                     float     block_normalization) {                                 \
        const int32_t width  = w >> chroma_sub_w;                                                                     \
        const int32_t height = h >> chroma_sub_h;                                                                     \
        float*        src    = result + (block_size >> chroma_sub_h) * result_stride + (block_size >> chroma_sub_w);  \
        int32_t       y      = 0;                                                                                     \
        for (; y + DITHER_ROWS <= height; y += DITHER_ROWS) {                                                         \
            dither_8_rows_##suffix(src + (ptrdiff_t)y * result_stride,                                                \
                                   result_stride,                                                                     \
                                   denoised + (ptrdiff_t)y * stride,                                                  \
                                   stride,                                                                            \
                                   width,                                                                             \
                                   y + DITHER_ROWS < height,                                                          \
                                   block_normalization);                                                              \
        }                                                                                                             \
        if (y < height) {                                                                                             \
            svt_aom_dither_and_quantize_##suffix##_c(result + (ptrdiff_t)y * result_stride,                           \
                                                     result_stride,                                                   \
                                                     denoised + (ptrdiff_t)y * stride,                                \
                                                     w,                                                               \
                                                     (height - y) << chroma_sub_h,                                    \
                                                     stride,                                                          \
                                                     chroma_sub_w,                                                    \
                                                     chroma_sub_h,                                                    \
                                                     block_size,                                                      \
                                                     block_normalization);                                            \
        }                                                                                                             \
    }

#define NARROW_NONE(v) (v)

DITHER_AND_QUANTIZE_NEON(uint8_t, lowbd, vmovn_u16, vst1_lane_u8)
DITHER_AND_QUANTIZE_NEON(uint16_t, highbd, NARROW_NONE, vst1q_lane_u16)

#endif // CONFIG_ENABLE_FILM_GRAIN
