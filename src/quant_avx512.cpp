#include "quant_avx512.h"

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

__forceinline float fp16_to_fp32(uint16_t h) {
    __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

__forceinline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__forceinline __m256 fast_exp_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.44269504089f);
    const __m256 ln2 = _mm256_set1_ps(0.69314718056f);
    __m256 k = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, ln2, x);
    __m256 p = _mm256_set1_ps(0.0013888889f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.0083333338f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(ki));
}

__forceinline void silu_mul_16_avx2(const float* g, const float* u, float* dst) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    __m256 g0 = _mm256_loadu_ps(g);
    __m256 u0 = _mm256_loadu_ps(u);
    __m256 e0 = fast_exp_avx2(_mm256_sub_ps(zero, g0));
    _mm256_storeu_ps(dst, _mm256_div_ps(_mm256_mul_ps(g0, u0), _mm256_add_ps(one, e0)));

    __m256 g1 = _mm256_loadu_ps(g + 8);
    __m256 u1 = _mm256_loadu_ps(u + 8);
    __m256 e1 = fast_exp_avx2(_mm256_sub_ps(zero, g1));
    _mm256_storeu_ps(dst + 8, _mm256_div_ps(_mm256_mul_ps(g1, u1), _mm256_add_ps(one, e1)));
}

__forceinline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

__forceinline int32_t hsum_epi32_128(__m128i s) {
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__forceinline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum_epi32_128(_mm_add_epi32(lo, hi));
}

__forceinline float hmax_ps_256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

__forceinline void unpack_q4_k_scales_mins_fast(const uint8_t* __restrict sc_ptr,
                                                uint32_t& sc03, uint32_t& sc47,
                                                uint32_t& mn03, uint32_t& mn47) {
    uint32_t u0, u1, u2;
    std::memcpy(&u0, sc_ptr, 4);
    std::memcpy(&u1, sc_ptr + 4, 4);
    std::memcpy(&u2, sc_ptr + 8, 4);
    sc03 = u0 & 0x3F3F3F3Fu;
    sc47 = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
    mn03 = u1 & 0x3F3F3F3Fu;
    mn47 = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
}

__forceinline int32_t sum_mins_q4k_sse(uint32_t mn03, uint32_t mn47, const int16_t* __restrict bs) {
    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs));
    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bs + 8));
    __m128i bsum8 = _mm_hadd_epi16(b0, b1);
    uint64_t mn64 = static_cast<uint64_t>(mn03) | (static_cast<uint64_t>(mn47) << 32);
    __m128i mn8 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(static_cast<long long>(mn64)));
    return hsum_epi32_128(_mm_madd_epi16(mn8, bsum8));
}

__forceinline int32_t sum_bsums_q6k_avx2(const int8_t* __restrict sc, const int16_t* __restrict bs) {
    __m256i vsc = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc)));
    __m256i vbs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bs));
    return hsum_epi32_256(_mm256_madd_epi16(vsc, vbs));
}

__forceinline __m256i make_scale_pair_i16(int s0, int s1) {
    __m128i a = _mm_set1_epi16(static_cast<short>(s0));
    __m128i b = _mm_set1_epi16(static_cast<short>(s1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

__forceinline float dot_q4k_q8k_inline(int nb, const BlockQ4K* __restrict x, const BlockQ8K* __restrict y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        const float d = yd * fp16_to_fp32(x[i].d);
        const float dmin = yd * fp16_to_fp32(x[i].dmin);
        uint32_t sc03, sc47, mn03, mn47;
        unpack_q4_k_scales_mins_fast(x[i].scales, sc03, sc47, mn03, mn47);
        int32_t sum_mins = sum_mins_q4k_sse(mn03, mn47, y[i].bsums);

        __m256i acc = _mm256_setzero_si256();
        const uint8_t* q = x[i].qs;
        const int8_t* q8 = y[i].qs;

        for (int c = 0; c < 4; ++c) {
            uint32_t sw = (c < 2) ? sc03 : sc47;
            int sh = (c & 1) << 4;
            __m256i slo = _mm256_set1_epi16(static_cast<short>((sw >> sh) & 0xFFu));
            __m256i shi = _mm256_set1_epi16(static_cast<short>((sw >> (sh + 8)) & 0xFFu));
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64));
            __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64 + 32));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo), slo));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi), shi));
        }
        sumf += d * static_cast<float>(hsum_epi32_256(acc)) - dmin * static_cast<float>(sum_mins);
    }
    return sumf;
}

__forceinline void dot_q4k_q8k_2rows_inline(int nb,
                                            const BlockQ4K* __restrict x0,
                                            const BlockQ4K* __restrict x1,
                                            const BlockQ8K* __restrict y,
                                            float& out0, float& out1) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float s0 = 0.0f, s1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        const float d0 = yd * fp16_to_fp32(x0[i].d);
        const float dm0 = yd * fp16_to_fp32(x0[i].dmin);
        const float d1 = yd * fp16_to_fp32(x1[i].d);
        const float dm1 = yd * fp16_to_fp32(x1[i].dmin);

        uint32_t sc03_0, sc47_0, mn03_0, mn47_0;
        uint32_t sc03_1, sc47_1, mn03_1, mn47_1;
        unpack_q4_k_scales_mins_fast(x0[i].scales, sc03_0, sc47_0, mn03_0, mn47_0);
        unpack_q4_k_scales_mins_fast(x1[i].scales, sc03_1, sc47_1, mn03_1, mn47_1);

        int32_t sm0 = sum_mins_q4k_sse(mn03_0, mn47_0, y[i].bsums);
        int32_t sm1 = sum_mins_q4k_sse(mn03_1, mn47_1, y[i].bsums);

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const uint8_t* q0 = x0[i].qs;
        const uint8_t* q1 = x1[i].qs;
        const int8_t* q8 = y[i].qs;

        for (int c = 0; c < 4; ++c) {
            int sh = (c & 1) << 4;
            uint32_t sw0 = (c < 2) ? sc03_0 : sc47_0;
            uint32_t sw1 = (c < 2) ? sc03_1 : sc47_1;

            __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64));
            __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64 + 32));

            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + c * 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(r0, m4), ylo),
                                                            _mm256_set1_epi16(static_cast<short>((sw0 >> sh) & 0xFFu))));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r0, 4), m4), yhi),
                                                            _mm256_set1_epi16(static_cast<short>((sw0 >> (sh + 8)) & 0xFFu))));

            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + c * 32));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(r1, m4), ylo),
                                                            _mm256_set1_epi16(static_cast<short>((sw1 >> sh) & 0xFFu))));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r1, 4), m4), yhi),
                                                            _mm256_set1_epi16(static_cast<short>((sw1 >> (sh + 8)) & 0xFFu))));
        }
        s0 += d0 * static_cast<float>(hsum_epi32_256(acc0)) - dm0 * static_cast<float>(sm0);
        s1 += d1 * static_cast<float>(hsum_epi32_256(acc1)) - dm1 * static_cast<float>(sm1);
    }
    out0 = s0;
    out1 = s1;
}

__forceinline float dot_q6k_q8k_inline(int nb, const BlockQ6K* __restrict x, const BlockQ8K* __restrict y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        const int8_t* q8 = y[i].qs;

        int32_t sum_bsums = sum_bsums_q6k_avx2(sc, y[i].bsums);

        __m256i acc = _mm256_setzero_si256();
        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64 + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + h * 32));

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 0));
            __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 32));
            __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 64));
            __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 96));

            const int8_t* sh = sc + h * 8;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), make_scale_pair_i16(sh[0], sh[1])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), make_scale_pair_i16(sh[2], sh[3])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), make_scale_pair_i16(sh[4], sh[5])));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), make_scale_pair_i16(sh[6], sh[7])));
        }
        sumf += d * static_cast<float>(hsum_epi32_256(acc) - 32 * sum_bsums);
    }
    return sumf;
}

__forceinline void dot_q6k_q8k_2rows_inline(int nb,
                                            const BlockQ6K* __restrict x0,
                                            const BlockQ6K* __restrict x1,
                                            const BlockQ8K* __restrict y,
                                            float& out0, float& out1) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float s0 = 0.0f, s1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float yd = y[i].d;
        const float d0 = yd * fp16_to_fp32(x0[i].d);
        const float d1 = yd * fp16_to_fp32(x1[i].d);
        const int8_t* q8 = y[i].qs;

        int32_t sb0 = sum_bsums_q6k_avx2(x0[i].scales, y[i].bsums);
        int32_t sb1 = sum_bsums_q6k_avx2(x1[i].scales, y[i].bsums);

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        for (int h = 0; h < 2; ++h) {
            __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 0));
            __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 32));
            __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 64));
            __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + h * 128 + 96));

            {
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].ql + h * 64));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].ql + h * 64 + 32));
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0[i].qh + h * 32));
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
                __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
                const int8_t* sh = x0[i].scales + h * 8;
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), make_scale_pair_i16(sh[0], sh[1])));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), make_scale_pair_i16(sh[2], sh[3])));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), make_scale_pair_i16(sh[4], sh[5])));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), make_scale_pair_i16(sh[6], sh[7])));
            }
            {
                __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].ql + h * 64));
                __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].ql + h * 64 + 32));
                __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1[i].qh + h * 32));
                __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
                __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
                __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
                __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));
                const int8_t* sh = x1[i].scales + h * 8;
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), make_scale_pair_i16(sh[0], sh[1])));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), make_scale_pair_i16(sh[2], sh[3])));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), make_scale_pair_i16(sh[4], sh[5])));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), make_scale_pair_i16(sh[6], sh[7])));
            }
        }
        s0 += d0 * static_cast<float>(hsum_epi32_256(acc0) - 32 * sb0);
        s1 += d1 * static_cast<float>(hsum_epi32_256(acc1) - 32 * sb1);
    }
    out0 = s0;
    out1 = s1;
}

__forceinline void dot_q4k_q8k_m2_inline(int nb, const BlockQ4K* __restrict x,
                                         const BlockQ8K* __restrict y0,
                                         const BlockQ8K* __restrict y1,
                                         float& out0, float& out1) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const float dminx = fp16_to_fp32(x[i].dmin);
        uint32_t sc03, sc47, mn03, mn47;
        unpack_q4_k_scales_mins_fast(x[i].scales, sc03, sc47, mn03, mn47);

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const uint8_t* q = x[i].qs;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;

        for (int c = 0; c < 4; ++c) {
            uint32_t sw = (c < 2) ? sc03 : sc47;
            int sh = (c & 1) << 4;
            __m256i slo = _mm256_set1_epi16(static_cast<short>((sw >> sh) & 0xFFu));
            __m256i shi = _mm256_set1_epi16(static_cast<short>((sw >> (sh + 8)) & 0xFFu));
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);

            __m256i ylo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + c * 64));
            __m256i yhi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + c * 64 + 32));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo0), slo));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi0), shi));

            __m256i ylo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + c * 64));
            __m256i yhi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + c * 64 + 32));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo1), slo));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi1), shi));
        }

        int32_t sm0 = sum_mins_q4k_sse(mn03, mn47, y0[i].bsums);
        int32_t sm1 = sum_mins_q4k_sse(mn03, mn47, y1[i].bsums);
        sum0 += (dx * y0[i].d) * static_cast<float>(hsum_epi32_256(acc0)) - (dminx * y0[i].d) * static_cast<float>(sm0);
        sum1 += (dx * y1[i].d) * static_cast<float>(hsum_epi32_256(acc1)) - (dminx * y1[i].d) * static_cast<float>(sm1);
    }
    out0 = sum0;
    out1 = sum1;
}

__forceinline void dot_q6k_q8k_m2_inline(int nb, const BlockQ6K* __restrict x,
                                         const BlockQ8K* __restrict y0,
                                         const BlockQ8K* __restrict y1,
                                         float& out0, float& out1) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();

        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64 + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + h * 32));

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            const int8_t* sh = sc + h * 8;
            __m256i s1 = make_scale_pair_i16(sh[0], sh[1]);
            __m256i s2 = make_scale_pair_i16(sh[2], sh[3]);
            __m256i s3 = make_scale_pair_i16(sh[4], sh[5]);
            __m256i s4 = make_scale_pair_i16(sh[6], sh[7]);

            const int8_t* q80 = y0[i].qs + h * 128;
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 0))), s1));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 32))), s2));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 64))), s3));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 96))), s4));

            const int8_t* q81 = y1[i].qs + h * 128;
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 0))), s1));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 32))), s2));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 64))), s3));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 96))), s4));
        }

        int32_t sb0 = sum_bsums_q6k_avx2(sc, y0[i].bsums);
        int32_t sb1 = sum_bsums_q6k_avx2(sc, y1[i].bsums);
        sum0 += (dx * y0[i].d) * static_cast<float>(hsum_epi32_256(acc0) - 32 * sb0);
        sum1 += (dx * y1[i].d) * static_cast<float>(hsum_epi32_256(acc1) - 32 * sb1);
    }
    out0 = sum0;
    out1 = sum1;
}

}

void quantize_row_q8_K_avx512(const float* x, BlockQ8K* y, int n) {
    const int nb = n / 256;
    const __m256 v_sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 v_min127 = _mm256_set1_ps(-127.0f);
    const __m256 v_max127 = _mm256_set1_ps(127.0f);

    for (int i = 0; i < nb; ++i) {
        const float* xb = x + i * 256;
        __m256 vmax = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8) {
            __m256 v = _mm256_loadu_ps(xb + j);
            __m256 av = _mm256_andnot_ps(v_sign_mask, v);
            vmax = _mm256_max_ps(vmax, av);
        }
        float amax = hmax_ps_256(vmax);
        if (amax == 0.0f) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, 256);
            std::memset(y[i].bsums, 0, 32);
            continue;
        }
        const float d = amax / 127.0f;
        const float id = 127.0f / amax;
        y[i].d = d;
        const __m256 vid = _mm256_set1_ps(id);

        for (int g = 0; g < 16; ++g) {
            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xb + g * 16), vid);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xb + g * 16 + 8), vid);
            v0 = _mm256_max_ps(v_min127, _mm256_min_ps(v_max127, v0));
            v1 = _mm256_max_ps(v_min127, _mm256_min_ps(v_max127, v1));
            __m256i i0 = _mm256_cvtps_epi32(v0);
            __m256i i1 = _mm256_cvtps_epi32(v1);
            y[i].bsums[g] = static_cast<int16_t>(hsum_epi32_256(_mm256_add_epi32(i0, i1)));

            __m128i a0 = _mm256_castsi256_si128(i0);
            __m128i a1 = _mm256_extracti128_si256(i0, 1);
            __m128i b0 = _mm256_castsi256_si128(i1);
            __m128i b1 = _mm256_extracti128_si256(i1, 1);
            __m128i p0 = _mm_packs_epi32(a0, a1);
            __m128i p1 = _mm_packs_epi32(b0, b1);
            __m128i pb = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + g * 16), pb);
        }
    }
}

void dequantize_row_q4_K(const BlockQ4K* x, float* y, int n) {
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d = fp16_to_fp32(x[i].d);
        const float min_val = fp16_to_fp32(x[i].dmin);
        float* out = y + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, x[i].scales, sc, m);
            const float d1 = d * sc;
            const float m1 = min_val * m;
            get_scale_min_k4(is + 1, x[i].scales, sc, m);
            const float d2 = d * sc;
            const float m2 = min_val * m;
            for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequantize_row_q6_K(const BlockQ6K* x, float* y, int n) {
    const int nb = n / 256;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        float* out = y + i * 256;
        for (int n128 = 0; n128 < 256; n128 += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l + 0]  = d * sc[is + 0] * q1;
                out[l + 32] = d * sc[is + 2] * q2;
                out[l + 64] = d * sc[is + 4] * q3;
                out[l + 96] = d * sc[is + 6] * q4;
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

float vec_dot_q4_K_q8_K_avx512(int nb, const BlockQ4K* x, const BlockQ8K* y) {
    return dot_q4k_q8k_inline(nb, x, y);
}

float vec_dot_q6_K_q8_K_avx512(int nb, const BlockQ6K* x, const BlockQ8K* y) {
    return dot_q6k_q8k_inline(nb, x, y);
}

void vec_dot_q4_K_q8_K_multi_avx512(int nb, const BlockQ4K* x, const BlockQ8K* const* ys, int m, float* out) {
    if (m == 1) {
        out[0] = dot_q4k_q8k_inline(nb, x, ys[0]);
        return;
    }
    if (m == 2) {
        dot_q4k_q8k_m2_inline(nb, x, ys[0], ys[1], out[0], out[1]);
        return;
    }
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int k = 0; k < m; ++k) out[k] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const float dminx = fp16_to_fp32(x[i].dmin);
        uint32_t sc03, sc47, mn03, mn47;
        unpack_q4_k_scales_mins_fast(x[i].scales, sc03, sc47, mn03, mn47);

        __m256i accs[8];
        for (int k = 0; k < m; ++k) accs[k] = _mm256_setzero_si256();

        const uint8_t* q = x[i].qs;
        for (int c = 0; c < 4; ++c) {
            uint32_t sw = (c < 2) ? sc03 : sc47;
            int sh = (c & 1) << 4;
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            __m256i slo = _mm256_set1_epi16(static_cast<short>((sw >> sh) & 0xFFu));
            __m256i shi = _mm256_set1_epi16(static_cast<short>((sw >> (sh + 8)) & 0xFFu));

            for (int k = 0; k < m; ++k) {
                __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + c * 64));
                __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + c * 64 + 32));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo), slo));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi), shi));
            }
        }

        for (int k = 0; k < m; ++k) {
            int32_t sum_mins = sum_mins_q4k_sse(mn03, mn47, ys[k][i].bsums);
            const float yd = ys[k][i].d;
            out[k] += (dx * yd) * static_cast<float>(hsum_epi32_256(accs[k])) -
                      (dminx * yd) * static_cast<float>(sum_mins);
        }
    }
}

void vec_dot_q6_K_q8_K_multi_avx512(int nb, const BlockQ6K* x, const BlockQ8K* const* ys, int m, float* out) {
    if (m == 1) {
        out[0] = dot_q6k_q8k_inline(nb, x, ys[0]);
        return;
    }
    if (m == 2) {
        dot_q6k_q8k_m2_inline(nb, x, ys[0], ys[1], out[0], out[1]);
        return;
    }
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int k = 0; k < m; ++k) out[k] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;

        __m256i accs[8];
        for (int k = 0; k < m; ++k) accs[k] = _mm256_setzero_si256();

        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + h * 64 + 32));
            __m256i qhv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + h * 32));

            __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql0, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(qhv, m2), 4));
            __m256i q2 = _mm256_or_si256(_mm256_and_si256(ql1, m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), m2), 4));
            __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), m2), 4));
            __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                         _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), m2), 4));

            const int8_t* sh = sc + h * 8;
            __m256i s1 = make_scale_pair_i16(sh[0], sh[1]);
            __m256i s2 = make_scale_pair_i16(sh[2], sh[3]);
            __m256i s3 = make_scale_pair_i16(sh[4], sh[5]);
            __m256i s4 = make_scale_pair_i16(sh[6], sh[7]);

            for (int k = 0; k < m; ++k) {
                __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 0));
                __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 32));
                __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 64));
                __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 96));

                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), s1));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), s2));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), s3));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), s4));
            }
        }

        for (int k = 0; k < m; ++k) {
            int32_t sum_bsums = sum_bsums_q6k_avx2(sc, ys[k][i].bsums);
            int32_t total_i = hsum_epi32_256(accs[k]) - 32 * sum_bsums;
            out[k] += (dx * ys[k][i].d) * static_cast<float>(total_i);
        }
    }
}

CpuMoeExecutor::~CpuMoeExecutor() {
    shutdown();
}

void CpuMoeExecutor::init(int n_threads, int n_embd, int n_ff_exp, int n_expert_used, int max_batch) {
    shutdown();
    n_threads_ = std::max(1, n_threads);
    n_embd_ = n_embd;
    n_ff_exp_ = n_ff_exp;
    n_expert_used_ = n_expert_used;
    max_batch_ = max_batch;

    const int nb_embd = n_embd_ / 256;
    const int nb_ff = n_ff_exp_ / 256;
    const int max_pairs = max_batch_ * n_expert_used_;

    x_q8_.resize(static_cast<size_t>(max_batch_) * nb_embd);
    active_exps_.reserve(256);
    exp_tok_indices_.resize(max_pairs);
    exp_tok_weights_.resize(max_pairs);
    inter_fp32_.resize(static_cast<size_t>(max_pairs) * n_ff_exp_);
    inter_q8_.resize(static_cast<size_t>(max_pairs) * nb_ff);
    exp_bucket_next_.resize(max_pairs);
    exp_bucket_tok_.resize(max_pairs);
    exp_bucket_w_.resize(max_pairs);

    stop_.store(false, std::memory_order_relaxed);
    job_gen_.store(0, std::memory_order_relaxed);
    done_count_.store(0, std::memory_order_relaxed);
    sleeping_.store(0, std::memory_order_relaxed);

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const int n_logical = static_cast<int>(si.dwNumberOfProcessors);
    const int n_phys = std::max(1, n_logical / 2);
    const bool do_pin = (n_logical >= 4 && n_threads_ < n_logical);

    auto core_for = [n_phys, n_logical](int t) -> int {
        if (t < n_phys) return (t * 2) % n_logical;
        return ((t - n_phys) * 2 + 1) % n_logical;
    };

    if (do_pin) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << core_for(0)));
    }

    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        int c = core_for(t);
        workers_.emplace_back([this, t, do_pin, c]() {
            if (do_pin) {
                SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << c));
            }
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
            worker_loop(t);
        });
    }
}

void CpuMoeExecutor::shutdown() {
    if (workers_.empty()) return;
    stop_.store(true, std::memory_order_release);
    job_gen_.fetch_add(1, std::memory_order_seq_cst);
    WakeByAddressAll(&job_gen_);
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void CpuMoeExecutor::worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
        uint64_t g = job_gen_.load(std::memory_order_acquire);
        if (g == seen) {
            int spin = 0;
            while ((g = job_gen_.load(std::memory_order_acquire)) == seen && spin < 250000) {
                _mm_pause();
                ++spin;
            }
            if (g == seen) {
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                g = job_gen_.load(std::memory_order_seq_cst);
                if (g == seen) {
                    WaitOnAddress(&job_gen_, &seen, sizeof(seen), INFINITE);
                    g = job_gen_.load(std::memory_order_acquire);
                }
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = g;
        run_phase_work(tid);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMoeExecutor::dispatch_phase(int phase) {
    cur_job_.phase = phase;
    next_task_.store(0, std::memory_order_relaxed);
    if (n_threads_ > 1) {
        done_count_.store(0, std::memory_order_relaxed);
        job_gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            WakeByAddressAll(&job_gen_);
        }
    }
    run_phase_work(0);
    if (n_threads_ > 1) {
        const int target = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }
}

void CpuMoeExecutor::run_phase_work(int tid) {
    (void)tid;
    const CpuLayerMoeWeights& w = *cur_job_.w;
    const BlockQ8K* xq8 = cur_job_.x_q8_ptr;
    const int nb_embd = n_embd_ / 256;
    const int nb_ff = n_ff_exp_ / 256;

    if (cur_job_.phase == 0) {
        constexpr int ROWS_PER_TASK = 16;
        const int chunks_per_exp = n_ff_exp_ / ROWS_PER_TASK;
        const int total_tasks = cur_job_.n_unique * chunks_per_exp;

        while (true) {
            int task = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_tasks) break;
            const int ui = task / chunks_per_exp;
            const int r0 = (task % chunks_per_exp) * ROWS_PER_TASK;
            const ActiveExpert& ae = active_exps_[ui];

            const uint8_t* gate_e = w.gate_base + static_cast<uint64_t>(ae.expert_id) * w.gate_exp_stride;
            const uint8_t* up_e   = w.up_base   + static_cast<uint64_t>(ae.expert_id) * w.up_exp_stride;

            if (ae.count == 1) {
                const BlockQ8K* y0 = xq8 + static_cast<size_t>(exp_tok_indices_[ae.offset]) * nb_embd;
                float* dst = inter_fp32_.data() + static_cast<size_t>(ae.offset) * n_ff_exp_ + r0;
                alignas(32) float gbuf[ROWS_PER_TASK];
                alignas(32) float ubuf[ROWS_PER_TASK];
                for (int i = 0; i < ROWS_PER_TASK; i += 2) {
                    const uint8_t* gp0 = gate_e + static_cast<uint64_t>(r0 + i) * w.gate_row_bytes;
                    const uint8_t* gp1 = gp0 + w.gate_row_bytes;
                    if (i + 2 < ROWS_PER_TASK) {
                        _mm_prefetch(reinterpret_cast<const char*>(gp0 + 2 * w.gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(gp0 + 2 * w.gate_row_bytes + 512), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(gp0 + 3 * w.gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(gp0 + 3 * w.gate_row_bytes + 512), _MM_HINT_T0);
                    }
                    dot_q4k_q8k_2rows_inline(nb_embd,
                                             reinterpret_cast<const BlockQ4K*>(gp0),
                                             reinterpret_cast<const BlockQ4K*>(gp1),
                                             y0, gbuf[i], gbuf[i + 1]);
                }
                for (int i = 0; i < ROWS_PER_TASK; i += 2) {
                    const uint8_t* up0 = up_e + static_cast<uint64_t>(r0 + i) * w.up_row_bytes;
                    const uint8_t* up1 = up0 + w.up_row_bytes;
                    if (i + 2 < ROWS_PER_TASK) {
                        _mm_prefetch(reinterpret_cast<const char*>(up0 + 2 * w.up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up0 + 2 * w.up_row_bytes + 512), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up0 + 3 * w.up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up0 + 3 * w.up_row_bytes + 512), _MM_HINT_T0);
                    }
                    dot_q4k_q8k_2rows_inline(nb_embd,
                                             reinterpret_cast<const BlockQ4K*>(up0),
                                             reinterpret_cast<const BlockQ4K*>(up1),
                                             y0, ubuf[i], ubuf[i + 1]);
                }
                silu_mul_16_avx2(gbuf, ubuf, dst);
            } else if (ae.count == 2) {
                const BlockQ8K* y0 = xq8 + static_cast<size_t>(exp_tok_indices_[ae.offset]) * nb_embd;
                const BlockQ8K* y1 = xq8 + static_cast<size_t>(exp_tok_indices_[ae.offset + 1]) * nb_embd;
                float* dst0 = inter_fp32_.data() + static_cast<size_t>(ae.offset) * n_ff_exp_ + r0;
                float* dst1 = inter_fp32_.data() + static_cast<size_t>(ae.offset + 1) * n_ff_exp_ + r0;
                alignas(32) float g0[ROWS_PER_TASK], u0[ROWS_PER_TASK];
                alignas(32) float g1[ROWS_PER_TASK], u1[ROWS_PER_TASK];
                for (int i = 0; i < ROWS_PER_TASK; ++i) {
                    const uint8_t* gp = gate_e + static_cast<uint64_t>(r0 + i) * w.gate_row_bytes;
                    if (i + 1 < ROWS_PER_TASK) {
                        _mm_prefetch(reinterpret_cast<const char*>(gp + w.gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(gp + w.gate_row_bytes + 512), _MM_HINT_T0);
                    }
                    dot_q4k_q8k_m2_inline(nb_embd, reinterpret_cast<const BlockQ4K*>(gp), y0, y1, g0[i], g1[i]);
                }
                for (int i = 0; i < ROWS_PER_TASK; ++i) {
                    const uint8_t* up = up_e + static_cast<uint64_t>(r0 + i) * w.up_row_bytes;
                    if (i + 1 < ROWS_PER_TASK) {
                        _mm_prefetch(reinterpret_cast<const char*>(up + w.up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up + w.up_row_bytes + 512), _MM_HINT_T0);
                    }
                    dot_q4k_q8k_m2_inline(nb_embd, reinterpret_cast<const BlockQ4K*>(up), y0, y1, u0[i], u1[i]);
                }
                silu_mul_16_avx2(g0, u0, dst0);
                silu_mul_16_avx2(g1, u1, dst1);
            } else {
                for (int base = 0; base < ae.count; base += MAX_MULTI) {
                    const int m = std::min(MAX_MULTI, ae.count - base);
                    const BlockQ8K* yptrs[MAX_MULTI];
                    for (int k = 0; k < m; ++k) {
                        int tok = exp_tok_indices_[ae.offset + base + k];
                        yptrs[k] = xq8 + static_cast<size_t>(tok) * nb_embd;
                    }
                    float gvals[MAX_MULTI];
                    float uvals[MAX_MULTI];
                    for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                        const uint8_t* gp = gate_e + static_cast<uint64_t>(r) * w.gate_row_bytes;
                        const uint8_t* up = up_e   + static_cast<uint64_t>(r) * w.up_row_bytes;
                        if (r + 1 < r0 + ROWS_PER_TASK) {
                            _mm_prefetch(reinterpret_cast<const char*>(gp + w.gate_row_bytes), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(up + w.up_row_bytes), _MM_HINT_T0);
                        }
                        vec_dot_q4_K_q8_K_multi_avx512(nb_embd, reinterpret_cast<const BlockQ4K*>(gp), yptrs, m, gvals);
                        vec_dot_q4_K_q8_K_multi_avx512(nb_embd, reinterpret_cast<const BlockQ4K*>(up), yptrs, m, uvals);
                        for (int k = 0; k < m; ++k) {
                            inter_fp32_[static_cast<size_t>(ae.offset + base + k) * n_ff_exp_ + r] =
                                fast_silu(gvals[k]) * uvals[k];
                        }
                    }
                }
            }
        }
    } else if (cur_job_.phase == 1) {
        const int total_pairs = active_exps_.empty() ? 0
            : (active_exps_.back().offset + active_exps_.back().count);
        while (true) {
            int p = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (p >= total_pairs) break;
            quantize_row_q8_K_avx512(inter_fp32_.data() + static_cast<size_t>(p) * n_ff_exp_,
                                     inter_q8_.data() + static_cast<size_t>(p) * nb_ff,
                                     n_ff_exp_);
        }
    } else {
        constexpr int ROWS_PER_TASK = 32;
        const int total_tasks = n_embd_ / ROWS_PER_TASK;
        const bool is_q6 = (w.down_type == GgmlType::Q6_K);
        float* out_base = cur_job_.out_batch;

        while (true) {
            int task = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (task >= total_tasks) break;
            const int r0 = task * ROWS_PER_TASK;

            for (int t = 0; t < cur_job_.n_tokens; ++t) {
                std::memset(out_base + static_cast<size_t>(t) * n_embd_ + r0, 0, ROWS_PER_TASK * sizeof(float));
            }

            for (int ui = 0; ui < cur_job_.n_unique; ++ui) {
                const ActiveExpert& ae = active_exps_[ui];
                const uint8_t* down_e = w.down_base + static_cast<uint64_t>(ae.expert_id) * w.down_exp_stride;

                if (ae.count == 1) {
                    const int pidx = ae.offset;
                    const BlockQ8K* y0 = inter_q8_.data() + static_cast<size_t>(pidx) * nb_ff;
                    float* dst = out_base + static_cast<size_t>(exp_tok_indices_[pidx]) * n_embd_;
                    const float wt = exp_tok_weights_[pidx];
                    if (is_q6) {
                        for (int r = r0; r < r0 + ROWS_PER_TASK; r += 2) {
                            const uint8_t* dp0 = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            const uint8_t* dp1 = dp0 + w.down_row_bytes;
                            if (r + 4 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp0 + 4 * w.down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(dp0 + 5 * w.down_row_bytes), _MM_HINT_T0);
                            }
                            float v0, v1;
                            dot_q6k_q8k_2rows_inline(nb_ff,
                                                     reinterpret_cast<const BlockQ6K*>(dp0),
                                                     reinterpret_cast<const BlockQ6K*>(dp1),
                                                     y0, v0, v1);
                            dst[r]     += wt * v0;
                            dst[r + 1] += wt * v1;
                        }
                    } else {
                        for (int r = r0; r < r0 + ROWS_PER_TASK; r += 2) {
                            const uint8_t* dp0 = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            const uint8_t* dp1 = dp0 + w.down_row_bytes;
                            if (r + 4 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp0 + 4 * w.down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(dp0 + 5 * w.down_row_bytes), _MM_HINT_T0);
                            }
                            float v0, v1;
                            dot_q4k_q8k_2rows_inline(nb_ff,
                                                     reinterpret_cast<const BlockQ4K*>(dp0),
                                                     reinterpret_cast<const BlockQ4K*>(dp1),
                                                     y0, v0, v1);
                            dst[r]     += wt * v0;
                            dst[r + 1] += wt * v1;
                        }
                    }
                } else if (ae.count == 2) {
                    const int p0 = ae.offset;
                    const int p1 = ae.offset + 1;
                    const BlockQ8K* y0 = inter_q8_.data() + static_cast<size_t>(p0) * nb_ff;
                    const BlockQ8K* y1 = inter_q8_.data() + static_cast<size_t>(p1) * nb_ff;
                    float* dst0 = out_base + static_cast<size_t>(exp_tok_indices_[p0]) * n_embd_;
                    float* dst1 = out_base + static_cast<size_t>(exp_tok_indices_[p1]) * n_embd_;
                    const float w0 = exp_tok_weights_[p0];
                    const float w1 = exp_tok_weights_[p1];
                    if (is_q6) {
                        for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                            const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            if (r + 3 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 3 * w.down_row_bytes), _MM_HINT_T0);
                            }
                            float v0, v1;
                            dot_q6k_q8k_m2_inline(nb_ff, reinterpret_cast<const BlockQ6K*>(dp), y0, y1, v0, v1);
                            dst0[r] += w0 * v0;
                            dst1[r] += w1 * v1;
                        }
                    } else {
                        for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                            const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            if (r + 4 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 4 * w.down_row_bytes), _MM_HINT_T0);
                            }
                            float v0, v1;
                            dot_q4k_q8k_m2_inline(nb_ff, reinterpret_cast<const BlockQ4K*>(dp), y0, y1, v0, v1);
                            dst0[r] += w0 * v0;
                            dst1[r] += w1 * v1;
                        }
                    }
                } else {
                    for (int base = 0; base < ae.count; base += MAX_MULTI) {
                        const int m = std::min(MAX_MULTI, ae.count - base);
                        const BlockQ8K* yptrs[MAX_MULTI];
                        int toks[MAX_MULTI];
                        float wts[MAX_MULTI];
                        for (int k = 0; k < m; ++k) {
                            const int pidx = ae.offset + base + k;
                            yptrs[k] = inter_q8_.data() + static_cast<size_t>(pidx) * nb_ff;
                            toks[k] = exp_tok_indices_[pidx];
                            wts[k] = exp_tok_weights_[pidx];
                        }
                        float vals[MAX_MULTI];
                        if (is_q6) {
                            for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                                const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                                if (r + 3 < r0 + ROWS_PER_TASK) {
                                    _mm_prefetch(reinterpret_cast<const char*>(dp + 3 * w.down_row_bytes), _MM_HINT_T0);
                                }
                                vec_dot_q6_K_q8_K_multi_avx512(nb_ff, reinterpret_cast<const BlockQ6K*>(dp), yptrs, m, vals);
                                for (int k = 0; k < m; ++k) {
                                    out_base[static_cast<size_t>(toks[k]) * n_embd_ + r] += wts[k] * vals[k];
                                }
                            }
                        } else {
                            for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                                const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                                if (r + 4 < r0 + ROWS_PER_TASK) {
                                    _mm_prefetch(reinterpret_cast<const char*>(dp + 4 * w.down_row_bytes), _MM_HINT_T0);
                                }
                                vec_dot_q4_K_q8_K_multi_avx512(nb_ff, reinterpret_cast<const BlockQ4K*>(dp), yptrs, m, vals);
                                for (int k = 0; k < m; ++k) {
                                    out_base[static_cast<size_t>(toks[k]) * n_embd_ + r] += wts[k] * vals[k];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void CpuMoeExecutor::execute_active(const CpuLayerMoeWeights& w,
                                    const BlockQ8K* x_q8_ptr,
                                    const int32_t* topk_ids,
                                    const float* topk_weights,
                                    int n_tokens,
                                    float* out_batch) {
    std::memset(exp_bucket_head_, -1, sizeof(exp_bucket_head_));
    int n_nodes = 0;
    int touched[256];
    int n_touched = 0;

    for (int t = 0; t < n_tokens; ++t) {
        for (int k = 0; k < n_expert_used_; ++k) {
            int e = topk_ids[t * n_expert_used_ + k];
            if (e < 0 || e >= 256 || w.gpu_mask[e]) continue;
            if (exp_bucket_head_[e] == -1) {
                touched[n_touched++] = e;
            }
            exp_bucket_tok_[n_nodes] = t;
            exp_bucket_w_[n_nodes] = topk_weights[t * n_expert_used_ + k];
            exp_bucket_next_[n_nodes] = exp_bucket_head_[e];
            exp_bucket_head_[e] = n_nodes++;
        }
    }

    if (n_touched == 0) {
        std::memset(out_batch, 0, static_cast<size_t>(n_tokens) * n_embd_ * sizeof(float));
        return;
    }

    std::sort(touched, touched + n_touched);
    active_exps_.clear();
    int off = 0;
    for (int i = 0; i < n_touched; ++i) {
        int e = touched[i];
        int start = off;
        for (int idx = exp_bucket_head_[e]; idx != -1; idx = exp_bucket_next_[idx]) {
            exp_tok_indices_[off] = exp_bucket_tok_[idx];
            exp_tok_weights_[off] = exp_bucket_w_[idx];
            ++off;
        }
        active_exps_.push_back({e, off - start, start});
    }

    cur_job_.w = &w;
    cur_job_.x_q8_ptr = x_q8_ptr;
    cur_job_.n_tokens = n_tokens;
    cur_job_.n_unique = static_cast<int>(active_exps_.size());
    cur_job_.out_batch = out_batch;

    dispatch_phase(0);
    if (off <= 16) {
        const int nb_ff = n_ff_exp_ / 256;
        for (int p = 0; p < off; ++p) {
            quantize_row_q8_K_avx512(inter_fp32_.data() + static_cast<size_t>(p) * n_ff_exp_,
                                     inter_q8_.data() + static_cast<size_t>(p) * nb_ff,
                                     n_ff_exp_);
        }
    } else {
        dispatch_phase(1);
    }
    dispatch_phase(2);
}

void CpuMoeExecutor::compute_moe(const CpuLayerMoeWeights& w,
                                 const float* x_batch,
                                 const int32_t* topk_ids,
                                 const float* topk_weights,
                                 int n_tokens,
                                 float* out_batch) {
    const int nb_embd = n_embd_ / 256;
    for (int t = 0; t < n_tokens; ++t) {
        quantize_row_q8_K_avx512(x_batch + static_cast<size_t>(t) * n_embd_,
                                 x_q8_.data() + static_cast<size_t>(t) * nb_embd,
                                 n_embd_);
    }
    execute_active(w, x_q8_.data(), topk_ids, topk_weights, n_tokens, out_batch);
}

void CpuMoeExecutor::compute_moe_q8(const CpuLayerMoeWeights& w,
                                    const BlockQ8K* x_q8_batch,
                                    const int32_t* topk_ids,
                                    const float* topk_weights,
                                    int n_tokens,
                                    float* out_batch) {
    execute_active(w, x_q8_batch, topk_ids, topk_weights, n_tokens, out_batch);
}
