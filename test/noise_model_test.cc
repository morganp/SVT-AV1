/*
 * Copyright(c) 2022 Intel Corporation
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */
#include <math.h>
#include <vector>

#include "gtest/gtest.h"
#include "random.h"
#include "definitions.h"
#include "aom_dsp_rtcd.h"
#include "noise_util.h"
#include "noise_model.h"

namespace {
using svt_av1_test_tool::SVTRandom;
#if CONFIG_ENABLE_FILM_GRAIN
const int32_t MAX_SIZE = 300;
const int32_t test_time = 20;

void rand_double_array(double *buf, int32_t size, SVTRandom *rnd_float) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = (double)rnd_float->random_float();
    }
}

void rand_float_array(float *buf, int32_t size, SVTRandom *rnd_float) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd_float->random_float();
    }
}

void rand_u8_array(uint8_t *buf, int32_t size, SVTRandom *rnd) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd->random();
    }
}

void rand_u16_array(uint16_t *buf, int32_t size, SVTRandom *rnd) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd->random();
    }
}

static void run_fg_add_block_observations_internal_test(decltype(svt_av1_add_block_observations_internal) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    double *buffer = new double[MAX_SIZE];
    // only output
    double *buffer_norm_ref = new double[MAX_SIZE];
    double *buffer_norm_mod = new double[MAX_SIZE];
    // input and output
    double *b_buff_ref = new double[MAX_SIZE];
    double *b_buff_mod = new double[MAX_SIZE];
    double *a_buff_ref = new double[MAX_SIZE * MAX_SIZE];
    double *a_buff_mod = new double[MAX_SIZE * MAX_SIZE];

    memset(buffer_norm_ref, 0, sizeof(double) * MAX_SIZE);
    memset(buffer_norm_mod, 0, sizeof(double) * MAX_SIZE);
    // only input
    rand_double_array(buffer, MAX_SIZE, &rnd_float);

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;
        double val = (double)rnd_float.random_float();
        double recp_sqr = (double)rnd_float.random_float();

        // input and output
        rand_double_array(b_buff_ref, MAX_SIZE, &rnd_float);
        memcpy(b_buff_mod, b_buff_ref, sizeof(double) * MAX_SIZE);
        rand_double_array(a_buff_ref, MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(a_buff_mod, a_buff_ref, sizeof(double) * MAX_SIZE * MAX_SIZE);

        svt_av1_add_block_observations_internal_c(
            n, val, recp_sqr, buffer, buffer_norm_ref, b_buff_ref, a_buff_ref);
        tst_func(
            n, val, recp_sqr, buffer, buffer_norm_mod, b_buff_mod, a_buff_mod);

        // compare results
        ASSERT_EQ(0, memcmp(b_buff_ref, b_buff_mod, sizeof(double) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations b_buff_ mismatch!\n";
        ASSERT_EQ(
            0,
            memcmp(
                a_buff_ref, a_buff_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations a_buff_ mismatch!\n";
        ASSERT_EQ(
            0,
            memcmp(buffer_norm_ref, buffer_norm_mod, sizeof(double) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations buffer_norm_ mismatch!\n";
    }

    delete[] buffer;
    delete[] buffer_norm_ref;
    delete[] buffer_norm_mod;
    delete[] b_buff_ref;
    delete[] b_buff_mod;
    delete[] a_buff_ref;
    delete[] a_buff_mod;
}

static void run_fg_pointwise_multiply_test(decltype(svt_av1_pointwise_multiply) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    float *a_buff = new float[MAX_SIZE];
    double *b_d_buff = new double[MAX_SIZE];
    double *c_d_buff = new double[MAX_SIZE];
    // only output
    float *b_buff_ref = new float[MAX_SIZE];
    float *b_buff_mod = new float[MAX_SIZE];
    float *c_buff_ref = new float[MAX_SIZE];
    float *c_buff_mod = new float[MAX_SIZE];

    memset(b_buff_ref, 0, sizeof(float) * MAX_SIZE);
    memset(b_buff_mod, 0, sizeof(float) * MAX_SIZE);
    memset(c_buff_ref, 0, sizeof(float) * MAX_SIZE);
    memset(c_buff_mod, 0, sizeof(float) * MAX_SIZE);

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;

        // input
        rand_float_array(a_buff, MAX_SIZE, &rnd_float);
        rand_double_array(b_d_buff, MAX_SIZE, &rnd_float);
        rand_double_array(c_d_buff, MAX_SIZE, &rnd_float);

        svt_av1_pointwise_multiply_c(
            a_buff, b_buff_ref, c_buff_ref, b_d_buff, c_d_buff, n);
        tst_func(
            a_buff, b_buff_mod, c_buff_mod, b_d_buff, c_d_buff, n);

        // compare results
        ASSERT_EQ(0, memcmp(b_buff_ref, b_buff_mod, sizeof(float) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "pointwise_multiply b_buff_ mismatch!\n";
        ASSERT_EQ(0, memcmp(c_buff_ref, c_buff_mod, sizeof(float) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "pointwise_multiply c_buff_ mismatch!\n";
    }

    delete[] a_buff;
    delete[] b_d_buff;
    delete[] c_d_buff;
    delete[] b_buff_ref;
    delete[] b_buff_mod;
    delete[] c_buff_ref;
    delete[] c_buff_mod;
}

static void run_fg_apply_window_to_plane_test(decltype(svt_av1_apply_window_function_to_plane) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    float *block = new float[MAX_SIZE * MAX_SIZE];
    float *plane = new float[MAX_SIZE * MAX_SIZE];
    float *window = new float[MAX_SIZE * MAX_SIZE];
    // input and output
    float *out_ref = new float[MAX_SIZE * MAX_SIZE];
    float *out_mod = new float[MAX_SIZE * MAX_SIZE];

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;

        // input
        rand_float_array(block, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_float_array(plane, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_float_array(window, MAX_SIZE * MAX_SIZE, &rnd_float);
        // input and output
        rand_float_array(out_ref, MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(out_mod, out_ref, sizeof(float) * MAX_SIZE * MAX_SIZE);

        svt_av1_apply_window_function_to_plane_c(
            MAX_SIZE, n, out_ref, MAX_SIZE, block, plane, window);
        tst_func(
            MAX_SIZE, n, out_mod, MAX_SIZE, block, plane, window);

        // compare results
        ASSERT_EQ(0,
                  memcmp(out_ref, out_mod, sizeof(float) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "apply_window_to_plane mismatch!\n";
    }

    delete[] block;
    delete[] plane;
    delete[] window;
    delete[] out_ref;
    delete[] out_mod;
}

static void run_fg_noise_tx_filter_test(decltype(svt_aom_noise_tx_filter) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // input and output
    float *out_ref = new float[2 * MAX_SIZE * MAX_SIZE];
    float *out_mod = new float[2 * MAX_SIZE * MAX_SIZE];

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;
        float psd = rnd_float.random_float();

        // input and output
        rand_float_array(out_ref, 2 * MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(out_mod, out_ref, sizeof(float) * 2 * MAX_SIZE * MAX_SIZE);

        svt_aom_noise_tx_filter_c(n, out_ref, psd);
        tst_func(n, out_mod, psd);

        // compare results
        ASSERT_EQ(0,
                  memcmp(out_ref, out_mod, sizeof(float) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "apply_window_to_plane mismatch!\n";
    }

    delete[] out_ref;
    delete[] out_mod;
}

static void run_lbd_fg_flat_block_finder_extract_block_test(decltype(svt_aom_flat_block_finder_extract_block) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);
    SVTRandom rnd_uint8(0, 255);

    // input
    uint8_t *data = new uint8_t[MAX_SIZE * MAX_SIZE];
    AomFlatBlockFinder *block_finder = new AomFlatBlockFinder;
    block_finder->at_a_inv = new double[MAX_SIZE * MAX_SIZE];
    block_finder->A = new double[MAX_SIZE * MAX_SIZE];
    block_finder->num_params = 10; /*unused*/
    block_finder->normalization = 255;
    block_finder->use_highbd = 0;

    // output
    double *block_ref = new double[MAX_SIZE * MAX_SIZE];
    double *block_mod = new double[MAX_SIZE * MAX_SIZE];
    double *plane_ref = new double[MAX_SIZE * MAX_SIZE];
    double *plane_mod = new double[MAX_SIZE * MAX_SIZE];
    for (int i = 0; i < MAX_SIZE * MAX_SIZE; i++) {
        block_ref[i] = 0.0;
        block_mod[i] = 0.0;
        plane_ref[i] = 0.0;
        plane_mod[i] = 0.0;
    }

    for (int i = 0; i < test_time; i++) {
        block_finder->block_size = (50 + test_time) % MAX_SIZE;
        int32_t offsx = i == 0   ? -1
                        : i == 1 ? (MAX_SIZE + 100)
                                 : rnd_uint8.random() % 10;
        int32_t offsy = rnd_uint8.random() % 10;

        // input
        rand_u8_array(data, MAX_SIZE * MAX_SIZE, &rnd_uint8);
        rand_double_array(
            block_finder->at_a_inv, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_double_array(block_finder->A, MAX_SIZE * MAX_SIZE, &rnd_float);

        // input and output
        svt_aom_flat_block_finder_extract_block_c(block_finder,
                                                  data,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  offsx,
                                                  offsy,
                                                  plane_ref,
                                                  block_ref);
        tst_func(block_finder,
                                                     data,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     offsx,
                                                     offsy,
                                                     plane_mod,
                                                     block_mod);

        // compare results
        ASSERT_EQ(
            0,
            memcmp(block_ref, block_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block block_ mismatch !\n ";
        ASSERT_EQ(
            0,
            memcmp(plane_ref, plane_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block plane_ mismatch !\n ";
    }

    delete[] data;
    delete[] block_ref;
    delete[] block_mod;
    delete[] plane_ref;
    delete[] plane_mod;
    delete[] block_finder->at_a_inv;
    delete[] block_finder->A;
    delete block_finder;
}

static void run_hbd_fg_flat_block_finder_extract_block_test(decltype(svt_aom_flat_block_finder_extract_block) tst_func) {
    SVTRandom rnd_float(-10.0f, 10.0f);
    SVTRandom rnd_uint16(0, 1023);

    // input
    uint16_t *data = new uint16_t[MAX_SIZE * MAX_SIZE];
    AomFlatBlockFinder *block_finder = new AomFlatBlockFinder;
    block_finder->at_a_inv = new double[MAX_SIZE * MAX_SIZE];
    block_finder->A = new double[MAX_SIZE * MAX_SIZE];
    block_finder->num_params = 10; /*unused*/
    block_finder->normalization = 1023;
    block_finder->use_highbd = 1;

    // output
    double *block_ref = new double[MAX_SIZE * MAX_SIZE];
    double *block_mod = new double[MAX_SIZE * MAX_SIZE];
    double *plane_ref = new double[MAX_SIZE * MAX_SIZE];
    double *plane_mod = new double[MAX_SIZE * MAX_SIZE];
    for (int i = 0; i < MAX_SIZE * MAX_SIZE; i++) {
        block_ref[i] = 0.0;
        block_mod[i] = 0.0;
        plane_ref[i] = 0.0;
        plane_mod[i] = 0.0;
    }

    for (int i = 0; i < test_time; i++) {
        block_finder->block_size = (50 + test_time) % MAX_SIZE;
        int32_t offsx = i == 0   ? -1
                        : i == 1 ? (MAX_SIZE + 100)
                                 : rnd_uint16.random() % 10;
        int32_t offsy = rnd_uint16.random() % 10;

        // input
        rand_u16_array(data, MAX_SIZE * MAX_SIZE, &rnd_uint16);
        rand_double_array(
            block_finder->at_a_inv, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_double_array(block_finder->A, MAX_SIZE * MAX_SIZE, &rnd_float);

        // input and output
        svt_aom_flat_block_finder_extract_block_c(block_finder,
                                                  (uint8_t *)data,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  offsx,
                                                  offsy,
                                                  plane_ref,
                                                  block_ref);
        tst_func(block_finder,
                                                     (uint8_t *)data,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     offsx,
                                                     offsy,
                                                     plane_mod,
                                                     block_mod);

        // compare results
        ASSERT_EQ(
            0,
            memcmp(block_ref, block_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block block_ mismatch !\n ";
        ASSERT_EQ(
            0,
            memcmp(plane_ref, plane_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block plane_ mismatch !\n ";
    }

    delete[] data;
    delete[] block_ref;
    delete[] block_mod;
    delete[] plane_ref;
    delete[] plane_mod;
    delete[] block_finder->at_a_inv;
    delete[] block_finder->A;
    delete block_finder;
}

// The tests above use a block size that is not a multiple of four or eight, so
// also check the sizes that the encoder uses, with a real block finder.
static void run_block_finder_sizes_test(
    decltype(svt_aom_flat_block_finder_extract_block) tst_func) {
    const int32_t w = 100, h = 80, stride = 112;
    SVTRandom rnd(0, 1023);
    uint16_t *data = new uint16_t[stride * h];
    double *buf = new double[4 * 32 * 32];
    for (int32_t bs = 4; bs <= 32; bs *= 2) {
        const int32_t n = bs * bs;
        for (int highbd = 0; highbd < 2; highbd++) {
            AomFlatBlockFinder finder;
            ASSERT_TRUE(svt_aom_flat_block_finder_init(
                &finder, bs, highbd ? 10 : 8, highbd));
            for (int32_t i = 0; i < stride * h; i++)
                data[i] = rnd.random();
            for (int32_t y = -bs; y < h + bs; y += 3) {
                for (int32_t x = -bs; x < w + bs; x += 3) {
                    svt_aom_flat_block_finder_extract_block_c(&finder,
                                                              (uint8_t *)data,
                                                              w,
                                                              h,
                                                              stride,
                                                              x,
                                                              y,
                                                              buf,
                                                              buf + n);
                    tst_func(&finder,
                             (uint8_t *)data,
                             w,
                             h,
                             stride,
                             x,
                             y,
                             buf + 2 * n,
                             buf + 3 * n);
                    ASSERT_EQ(0,
                              memcmp(buf, buf + 2 * n, 2 * n * sizeof(*buf)))
                        << "block size " << bs << " at " << x << "," << y;
                }
            }
            svt_aom_flat_block_finder_free(&finder);
        }
    }
    delete[] data;
    delete[] buf;
}

// Small transforms, with a filter threshold that splits the coefficients.
static void run_noise_tx_filter_sizes_test(
    decltype(svt_aom_noise_tx_filter) tst_func) {
    SVTRandom rnd(-0.01f, 0.01f);
    float ref[2 * 32 * 32], mod[2 * 32 * 32];
    for (int32_t bs = 2; bs <= 32; bs *= 2) {
        for (int i = 0; i < 200; i++) {
            const float psd = i % 4 ? fabsf(rnd.random_float()) / 100 : 0.0f;
            rand_float_array(ref, 2 * bs * bs, &rnd);
            // exact zeros and values around the 1e-6 limit
            ref[0] = ref[1] = 0.0f;
            ref[2] = 0.001f;
            ref[3] = 0.0f;
            memcpy(mod, ref, sizeof(ref));
            svt_aom_noise_tx_filter_c(bs, ref, psd);
            tst_func(bs, mod, psd);
            ASSERT_EQ(0, memcmp(ref, mod, 2 * bs * bs * sizeof(*ref)))
                << "block size " << bs;
        }
    }
}

template <typename Pixel, typename Func>
static void run_dither_and_quantize_test(Func ref_func, Func tst_func,
                                         int bit_depth) {
    const int32_t widths[] = {1, 2, 7, 14, 15, 16, 17, 33, 176};
    const int32_t heights[] = {1, 2, 7, 8, 9, 16, 31, 144};
    const float norm = (float)((1 << bit_depth) - 1);
    // The range goes past 0 and 1 to test the clamping.
    SVTRandom rnd(-0.1f, 1.1f);
    SVTRandom rnd_small(-0.01f, 0.01f);
    for (const int32_t w : widths) {
        for (const int32_t h : heights) {
            for (int sub = 0; sub < 2; sub++) {
                for (int32_t block_size = 8; block_size <= 32;
                     block_size *= 2) {
                    const int32_t rs = w + 2 * block_size + 3;
                    const int32_t rh = h + 2 * block_size;
                    const int32_t stride = w + 5;
                    std::vector<float> res_ref(rs * rh);
                    // 0: noise, 1: noise on a grey picture, 2: black
                    for (int kind = 0; kind < 3; kind++) {
                        for (auto &v : res_ref) {
                            v = kind == 0   ? rnd.random_float()
                                : kind == 1 ? 0.5f + rnd_small.random_float()
                                            : 0.0f;
                        }
                        if (kind == 2)
                            res_ref[(block_size >> sub) * (rs + 1)] = 0.001f;
                        std::vector<float> res_tst(res_ref);
                        std::vector<Pixel> out_ref(stride * h, 77);
                        std::vector<Pixel> out_tst(out_ref);
                        ref_func(res_ref.data(),
                                 rs,
                                 out_ref.data(),
                                 w << sub,
                                 h << sub,
                                 stride,
                                 sub,
                                 sub,
                                 block_size,
                                 norm);
                        tst_func(res_tst.data(),
                                 rs,
                                 out_tst.data(),
                                 w << sub,
                                 h << sub,
                                 stride,
                                 sub,
                                 sub,
                                 block_size,
                                 norm);
                        ASSERT_EQ(out_ref, out_tst)
                            << w << "x" << h << " block size " << block_size
                            << " kind " << kind;
                    }
                }
            }
        }
    }
}

#ifdef ARCH_X86_64
TEST(fg_add_block_observations_internal, AVX2) {
    run_fg_add_block_observations_internal_test(svt_av1_add_block_observations_internal_avx2);
}

TEST(fg_pointwise_multiply, AVX2) {
    run_fg_pointwise_multiply_test(svt_av1_pointwise_multiply_avx2);
}

TEST(fg_apply_window_to_plane, AVX2) {
    run_fg_apply_window_to_plane_test(svt_av1_apply_window_function_to_plane_avx2);
}

TEST(fg_noise_tx_filter, AVX2) {
    run_fg_noise_tx_filter_test(svt_aom_noise_tx_filter_avx2);
}

TEST(fg_flat_block_finder_extract_block, lbd_AVX2) {
    run_lbd_fg_flat_block_finder_extract_block_test(svt_aom_flat_block_finder_extract_block_avx2);
}

TEST(fg_flat_block_finder_extract_block, hbd_AVX2) {
    run_hbd_fg_flat_block_finder_extract_block_test(svt_aom_flat_block_finder_extract_block_avx2);
}

#endif  // ARCH_X86_64

#ifdef ARCH_AARCH64
TEST(fg_add_block_observations_internal, NEON) {
    run_fg_add_block_observations_internal_test(svt_av1_add_block_observations_internal_neon);
}

TEST(fg_pointwise_multiply, NEON) {
    run_fg_pointwise_multiply_test(svt_av1_pointwise_multiply_neon);
}

TEST(fg_apply_window_to_plane, NEON) {
    run_fg_apply_window_to_plane_test(svt_av1_apply_window_function_to_plane_neon);
}

TEST(fg_noise_tx_filter, NEON) {
    run_fg_noise_tx_filter_test(svt_aom_noise_tx_filter_neon);
}

TEST(fg_flat_block_finder_extract_block, lbd_NEON) {
    run_lbd_fg_flat_block_finder_extract_block_test(svt_aom_flat_block_finder_extract_block_neon);
}

TEST(fg_flat_block_finder_extract_block, hbd_NEON) {
    run_hbd_fg_flat_block_finder_extract_block_test(svt_aom_flat_block_finder_extract_block_neon);
}

TEST(fg_flat_block_finder_extract_block, sizes_NEON) {
    run_block_finder_sizes_test(svt_aom_flat_block_finder_extract_block_neon);
}

TEST(fg_noise_tx_filter, sizes_NEON) {
    run_noise_tx_filter_sizes_test(svt_aom_noise_tx_filter_neon);
}

TEST(fg_dither_and_quantize, lbd_NEON) {
    run_dither_and_quantize_test<uint8_t>(
        svt_aom_dither_and_quantize_lowbd_c,
        svt_aom_dither_and_quantize_lowbd_neon,
        8);
}

TEST(fg_dither_and_quantize, hbd_NEON) {
    run_dither_and_quantize_test<uint16_t>(
        svt_aom_dither_and_quantize_highbd_c,
        svt_aom_dither_and_quantize_highbd_neon,
        10);
}

#endif  // ARCH_AARCH64
#endif  // CONFIG_ENABLE_FILM_GRAIN
}  // namespace
