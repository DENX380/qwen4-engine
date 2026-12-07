#include "quant_avx512.h"

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

inline float fp16_to_fp32(uint16_t h) {
    __m128i vh = _mm_cvtsi32_si128(static_cast<int>(h));
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

inline float fast_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline int32_t hsum_epi32_256(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline float hmax_ps_256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

inline void unpack_q4_k_scales_mins(const uint8_t* sc, uint8_t scales[8], uint8_t mins[8]) {
    scales[0] = sc[0] & 63;
    scales[1] = sc[1] & 63;
    scales[2] = sc[2] & 63;
    scales[3] = sc[3] & 63;
    mins[0]   = sc[4] & 63;
    mins[1]   = sc[5] & 63;
    mins[2]   = sc[6] & 63;
    mins[3]   = sc[7] & 63;
    scales[4] = (sc[8]  & 0xF) | ((sc[0] >> 6) << 4);
    scales[5] = (sc[9]  & 0xF) | ((sc[1] >> 6) << 4);
    scales[6] = (sc[10] & 0xF) | ((sc[2] >> 6) << 4);
    scales[7] = (sc[11] & 0xF) | ((sc[3] >> 6) << 4);
    mins[4]   = (sc[8]  >> 4)  | ((sc[4] >> 6) << 4);
    mins[5]   = (sc[9]  >> 4)  | ((sc[5] >> 6) << 4);
    mins[6]   = (sc[10] >> 4)  | ((sc[6] >> 6) << 4);
    mins[7]   = (sc[11] >> 4)  | ((sc[7] >> 6) << 4);
}

inline __m256i make_scale_pair_256(int s0, int s1) {
    __m128i a = _mm_set1_epi32(s0);
    __m128i b = _mm_set1_epi32(s1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

__forceinline float dot_q4k_q8k_inline(int nb, const BlockQ4K* __restrict x, const BlockQ8K* __restrict y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const float dmin = y[i].d * fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        unpack_q4_k_scales_mins(x[i].scales, sc, mn);

        int32_t sum_mins = 0;
        const int16_t* bs = y[i].bsums;
        for (int j = 0; j < 8; ++j) {
            sum_mins += static_cast<int32_t>(mn[j]) *
                        (static_cast<int32_t>(bs[2 * j]) + static_cast<int32_t>(bs[2 * j + 1]));
        }

        __m256i acc = _mm256_setzero_si256();
        const uint8_t* q = x[i].qs;
        const int8_t* q8 = y[i].qs;

        for (int c = 0; c < 4; ++c) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64));
            __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8 + c * 64 + 32));
            __m256i plo = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo), ones);
            __m256i phi = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi), ones);
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(plo, _mm256_set1_epi32(sc[2 * c])));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(phi, _mm256_set1_epi32(sc[2 * c + 1])));
        }
        sumf += d * static_cast<float>(hsum_epi32_256(acc)) - dmin * static_cast<float>(sum_mins);
    }
    return sumf;
}

__forceinline float dot_q6k_q8k_inline(int nb, const BlockQ6K* __restrict x, const BlockQ8K* __restrict y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m2 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* sc = x[i].scales;
        const int8_t* q8 = y[i].qs;

        int32_t sum_bsums = 0;
        const int16_t* bs = y[i].bsums;
        for (int g = 0; g < 16; ++g) sum_bsums += static_cast<int32_t>(sc[g]) * static_cast<int32_t>(bs[g]);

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

            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), ones);
            __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), ones);
            __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), ones);
            __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), ones);

            const int8_t* sh = sc + h * 8;
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p1, make_scale_pair_256(sh[0], sh[1])));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p2, make_scale_pair_256(sh[2], sh[3])));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p3, make_scale_pair_256(sh[4], sh[5])));
            acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p4, make_scale_pair_256(sh[6], sh[7])));
        }
        sumf += d * static_cast<float>(hsum_epi32_256(acc) - 32 * sum_bsums);
    }
    return sumf;
}

__forceinline void dot_q4k_q8k_m2_inline(int nb, const BlockQ4K* __restrict x,
                                         const BlockQ8K* __restrict y0,
                                         const BlockQ8K* __restrict y1,
                                         float& out0, float& out1) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    float sum0 = 0.0f, sum1 = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float dx = fp16_to_fp32(x[i].d);
        const float dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        unpack_q4_k_scales_mins(x[i].scales, sc, mn);

        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const uint8_t* q = x[i].qs;
        const int8_t* q80 = y0[i].qs;
        const int8_t* q81 = y1[i].qs;

        for (int c = 0; c < 4; ++c) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            __m256i slo = _mm256_set1_epi32(sc[2 * c]);
            __m256i shi = _mm256_set1_epi32(sc[2 * c + 1]);

            __m256i ylo0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + c * 64));
            __m256i yhi0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + c * 64 + 32));
            __m256i plo0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo0), ones);
            __m256i phi0 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi0), ones);
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(plo0, slo));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(phi0, shi));

            __m256i ylo1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + c * 64));
            __m256i yhi1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + c * 64 + 32));
            __m256i plo1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo1), ones);
            __m256i phi1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi1), ones);
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(plo1, slo));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(phi1, shi));
        }

        int32_t sm0 = 0, sm1 = 0;
        const int16_t* bs0 = y0[i].bsums;
        const int16_t* bs1 = y1[i].bsums;
        for (int j = 0; j < 8; ++j) {
            int32_t mnj = static_cast<int32_t>(mn[j]);
            sm0 += mnj * (static_cast<int32_t>(bs0[2 * j]) + static_cast<int32_t>(bs0[2 * j + 1]));
            sm1 += mnj * (static_cast<int32_t>(bs1[2 * j]) + static_cast<int32_t>(bs1[2 * j + 1]));
        }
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
    const __m256i ones = _mm256_set1_epi16(1);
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
            __m256i s1 = make_scale_pair_256(sh[0], sh[1]);
            __m256i s2 = make_scale_pair_256(sh[2], sh[3]);
            __m256i s3 = make_scale_pair_256(sh[4], sh[5]);
            __m256i s4 = make_scale_pair_256(sh[6], sh[7]);

            const int8_t* q80 = y0[i].qs + h * 128;
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 0))), ones), s1));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 32))), ones), s2));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 64))), ones), s3));
            acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q80 + 96))), ones), s4));

            const int8_t* q81 = y1[i].qs + h * 128;
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 0))), ones), s1));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 32))), ones), s2));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 64))), ones), s3));
            acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q81 + 96))), ones), s4));
        }

        int32_t sb0 = 0, sb1 = 0;
        const int16_t* bs0 = y0[i].bsums;
        const int16_t* bs1 = y1[i].bsums;
        for (int g = 0; g < 16; ++g) {
            int32_t sg = static_cast<int32_t>(sc[g]);
            sb0 += sg * static_cast<int32_t>(bs0[g]);
            sb1 += sg * static_cast<int32_t>(bs1[g]);
        }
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
        uint8_t sc[8], mn[8];
        unpack_q4_k_scales_mins(x[i].scales, sc, mn);

        __m256i accs[8];
        for (int k = 0; k < m; ++k) accs[k] = _mm256_setzero_si256();

        const uint8_t* q = x[i].qs;
        for (int c = 0; c < 4; ++c) {
            __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + c * 32));
            __m256i qlo = _mm256_and_si256(raw, m4);
            __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
            __m256i slo = _mm256_set1_epi32(sc[2 * c]);
            __m256i shi = _mm256_set1_epi32(sc[2 * c + 1]);

            for (int k = 0; k < m; ++k) {
                __m256i ylo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + c * 64));
                __m256i yhi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + c * 64 + 32));
                __m256i plo = _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, ylo), ones);
                __m256i phi = _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, yhi), ones);
                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(plo, slo));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(phi, shi));
            }
        }

        for (int k = 0; k < m; ++k) {
            int32_t sum_mins = 0;
            const int16_t* bs = ys[k][i].bsums;
            for (int j = 0; j < 8; ++j) {
                sum_mins += static_cast<int32_t>(mn[j]) *
                            (static_cast<int32_t>(bs[2 * j]) + static_cast<int32_t>(bs[2 * j + 1]));
            }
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
            __m256i s1 = make_scale_pair_256(sh[0], sh[1]);
            __m256i s2 = make_scale_pair_256(sh[2], sh[3]);
            __m256i s3 = make_scale_pair_256(sh[4], sh[5]);
            __m256i s4 = make_scale_pair_256(sh[6], sh[7]);

            for (int k = 0; k < m; ++k) {
                __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 0));
                __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 32));
                __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 64));
                __m256i y4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[k][i].qs + h * 128 + 96));

                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, y1), ones);
                __m256i p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2, y2), ones);
                __m256i p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3, y3), ones);
                __m256i p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, y4), ones);

                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(p1, s1));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(p2, s2));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(p3, s3));
                accs[k] = _mm256_add_epi32(accs[k], _mm256_mullo_epi32(p4, s4));
            }
        }

        for (int k = 0; k < m; ++k) {
            int32_t sum_bsums = 0;
            const int16_t* bs = ys[k][i].bsums;
            for (int g = 0; g < 16; ++g) {
                sum_bsums += static_cast<int32_t>(sc[g]) * static_cast<int32_t>(bs[g]);
            }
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
    const bool pin_physical = (n_threads_ <= n_logical / 2) && (n_logical >= 4);

    if (pin_physical) {
        SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << 0));
    }

    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t, pin_physical, n_logical]() {
            if (pin_physical) {
                int core = (t * 2) % n_logical;
                SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << core));
            }
            worker_loop(t);
        });
    }
}

void CpuMoeExecutor::shutdown() {
    if (workers_.empty()) return;
    stop_.store(true, std::memory_order_release);
    job_gen_.fetch_add(1, std::memory_order_acq_rel);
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
    const int nb_embd = n_embd_ / 256;
    const int nb_ff = n_ff_exp_ / 256;

    if (cur_job_.phase == 0) {
        constexpr int ROWS_PER_TASK = 32;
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
                const BlockQ8K* y0 = x_q8_.data() + static_cast<size_t>(exp_tok_indices_[ae.offset]) * nb_embd;
                float* dst = inter_fp32_.data() + static_cast<size_t>(ae.offset) * n_ff_exp_;
                for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                    const uint8_t* gp = gate_e + static_cast<uint64_t>(r) * w.gate_row_bytes;
                    const uint8_t* up = up_e   + static_cast<uint64_t>(r) * w.up_row_bytes;
                    if (r + 1 < r0 + ROWS_PER_TASK) {
                        _mm_prefetch(reinterpret_cast<const char*>(gp + w.gate_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(gp + w.gate_row_bytes + 512), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up + w.up_row_bytes), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(up + w.up_row_bytes + 512), _MM_HINT_T0);
                    }
                    float gv = dot_q4k_q8k_inline(nb_embd, reinterpret_cast<const BlockQ4K*>(gp), y0);
                    float uv = dot_q4k_q8k_inline(nb_embd, reinterpret_cast<const BlockQ4K*>(up), y0);
                    dst[r] = fast_silu(gv) * uv;
                }
            } else {
                for (int base = 0; base < ae.count; base += MAX_MULTI) {
                    const int m = std::min(MAX_MULTI, ae.count - base);
                    const BlockQ8K* yptrs[MAX_MULTI];
                    for (int k = 0; k < m; ++k) {
                        int tok = exp_tok_indices_[ae.offset + base + k];
                        yptrs[k] = x_q8_.data() + static_cast<size_t>(tok) * nb_embd;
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
        constexpr int ROWS_PER_TASK = 64;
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
                        for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                            const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            if (r + 3 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 3 * w.down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 3 * w.down_row_bytes + 256), _MM_HINT_T0);
                            }
                            dst[r] += wt * dot_q6k_q8k_inline(nb_ff, reinterpret_cast<const BlockQ6K*>(dp), y0);
                        }
                    } else {
                        for (int r = r0; r < r0 + ROWS_PER_TASK; ++r) {
                            const uint8_t* dp = down_e + static_cast<uint64_t>(r) * w.down_row_bytes;
                            if (r + 4 < r0 + ROWS_PER_TASK) {
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 4 * w.down_row_bytes), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(dp + 4 * w.down_row_bytes + 192), _MM_HINT_T0);
                            }
                            dst[r] += wt * dot_q4k_q8k_inline(nb_ff, reinterpret_cast<const BlockQ4K*>(dp), y0);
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

void CpuMoeExecutor::compute_moe(const CpuLayerMoeWeights& w,
                                 const float* x_batch,
                                 const int32_t* topk_ids,
                                 const float* topk_weights,
                                 int n_tokens,
                                 float* out_batch) {
    const int nb_embd = n_embd_ / 256;
    std::memset(exp_bucket_head_, -1, sizeof(exp_bucket_head_));
    int n_nodes = 0;
    int touched[256];
    int n_touched = 0;

    for (int t = 0; t < n_tokens; ++t) {
        bool any_cpu = false;
        for (int k = 0; k < n_expert_used_; ++k) {
            int e = topk_ids[t * n_expert_used_ + k];
            if (e < 0 || e >= 256 || w.gpu_mask[e]) continue;
            any_cpu = true;
            if (exp_bucket_head_[e] == -1) {
                touched[n_touched++] = e;
            }
            exp_bucket_tok_[n_nodes] = t;
            exp_bucket_w_[n_nodes] = topk_weights[t * n_expert_used_ + k];
            exp_bucket_next_[n_nodes] = exp_bucket_head_[e];
            exp_bucket_head_[e] = n_nodes++;
        }
        if (any_cpu) {
            quantize_row_q8_K_avx512(x_batch + static_cast<size_t>(t) * n_embd_,
                                     x_q8_.data() + static_cast<size_t>(t) * nb_embd,
                                     n_embd_);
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
