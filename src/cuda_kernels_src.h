#pragma once

static const char* kCudaKernelsPart1 = R"CUDA(
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

struct alignas(16) GpuQ8K {
    int8_t qs[256];
    int16_t bsums[16];
    float d;
    uint32_t pad[3];
};

__device__ __forceinline__ float half_to_float(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ uint16_t float_to_half(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float bf16_to_float(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ int dp4a_u8s8(uint32_t a, int b, int c) {
    int d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int32_t ld_sys_acquire_i32(const volatile int32_t* p) {
    int32_t v;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_cv_f32(const float* p) {
    float v;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_align2(const uint8_t* p) {
    uint16_t lo = __ldg((const uint16_t*)(p));
    uint16_t hi = __ldg((const uint16_t*)(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ void unpack_q4k_hdr(
    uint4 hdr,
    int chunk,
    int l16,
    float& dw,
    float& dminw,
    int& sc_lo,
    int& sc_hi,
    int& mn_lane)
{
    dw = half_to_float((uint16_t)(hdr.x & 0xFFFFu));
    dminw = half_to_float((uint16_t)(hdr.x >> 16));
    uint32_t u0 = hdr.y;
    uint32_t u1 = hdr.z;
    uint32_t u2 = hdr.w;
    uint32_t sc03 = u0 & 0x3F3F3F3Fu;
    uint32_t sc47 = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
    uint32_t sc_w = (chunk < 2) ? sc03 : sc47;
    int sh = (chunk & 1) << 4;
    sc_lo = (int)((sc_w >> sh) & 0xFFu);
    sc_hi = (int)((sc_w >> (sh + 8)) & 0xFFu);
    mn_lane = 0;
    if (l16 < 8) {
        uint32_t mn03 = u1 & 0x3F3F3F3Fu;
        uint32_t mn47 = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
        uint32_t mn_w = (l16 < 4) ? mn03 : mn47;
        mn_lane = (int)((mn_w >> ((l16 & 3) << 3)) & 0xFFu);
    }
}

__device__ __forceinline__ void unpack_q4k_fast(
    const uint8_t* __restrict__ sc_ptr,
    int chunk,
    int l16,
    int& sc_lo,
    int& sc_hi,
    int& mn_lane)
{
    uint32_t u0 = __ldg((const uint32_t*)(sc_ptr));
    uint32_t u1 = __ldg((const uint32_t*)(sc_ptr + 4));
    uint32_t u2 = __ldg((const uint32_t*)(sc_ptr + 8));
    uint32_t sc03 = u0 & 0x3F3F3F3Fu;
    uint32_t sc47 = (u2 & 0x0F0F0F0Fu) | ((u0 & 0xC0C0C0C0u) >> 2);
    uint32_t sc_w = (chunk < 2) ? sc03 : sc47;
    int sh = (chunk & 1) << 4;
    sc_lo = (int)((sc_w >> sh) & 0xFFu);
    sc_hi = (int)((sc_w >> (sh + 8)) & 0xFFu);
    mn_lane = 0;
    if (l16 < 8) {
        uint32_t mn03 = u1 & 0x3F3F3F3Fu;
        uint32_t mn47 = ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 & 0xC0C0C0C0u) >> 2);
        uint32_t mn_w = (l16 < 4) ? mn03 : mn47;
        mn_lane = (int)((mn_w >> ((l16 & 3) << 3)) & 0xFFu);
    }
}

__device__ __forceinline__ void unpack_q4k_sc_mn(const uint8_t* sc_ptr, int sb, int& sc, int& mn) {
    if (sb < 4) {
        sc = sc_ptr[sb] & 63;
        mn = sc_ptr[sb + 4] & 63;
    } else {
        sc = (sc_ptr[sb + 4] & 0xF) | ((sc_ptr[sb - 4] >> 6) << 4);
        mn = (sc_ptr[sb + 4] >> 4)  | ((sc_ptr[sb] >> 6) << 4);
    }
}

__device__ __forceinline__ void quant_block_256(float val, int t, GpuQ8K* dst) {
    float aval = fabsf(val);
    __shared__ float smax[8];
    float wmax = warp_reduce_max(aval);
    if ((t & 31) == 0) smax[t >> 5] = wmax;
    __syncthreads();

    float amax = 0.0f;
    if (t < 8) amax = smax[t];
    if (t < 32) {
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 1));
        if (t == 0) smax[0] = amax;
    }
    __syncthreads();
    amax = smax[0];

    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    dst->qs[t] = (int8_t)q;

    int s16 = q;
    s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 8);
    s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 4);
    s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 2);
    s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 1);
    if ((t & 15) == 0) dst->bsums[t >> 4] = (int16_t)s16;
    if (t == 0) dst->d = d;
    __syncthreads();
}

extern "C" __global__ void gpu_wait_cpu_kernel(
    const volatile int32_t* __restrict__ h_flag,
    int target)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (ld_sys_acquire_i32(h_flag) < target) {
            asm volatile("nanosleep.u32 256;");
        }
    }
}

extern "C" __global__ void quantize_q8k_kernel(
    const float* __restrict__ x,
    GpuQ8K* __restrict__ out,
    int K,
    int x_stride,
    int B,
    int use_cv)
{
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int t = threadIdx.x;
    int nb = K >> 8;
    const float* xp = x + ((size_t)b * x_stride + (blk << 8) + t);
    float val = use_cv ? ld_cv_f32(xp) : *xp;
    quant_block_256(val, t, out + ((size_t)b * nb + blk));
}

__device__ __forceinline__ float q4k_row_dot_b1_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X,
    int nb,
    int l16)
{
    int chunk = l16 >> 2;
    int pair = l16 & 3;
    int y_lo2 = chunk * 8 + pair;
    int y_hi2 = chunk * 8 + 4 + pair;
    float acc = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = w_row + (size_t)ib * 144;
        uint4 hdr = __ldg((const uint4*)blk);
        float dw, dminw;
        int sc_lo, sc_hi, mn_lane;
        unpack_q4k_hdr(hdr, chunk, l16, dw, dminw, sc_lo, sc_hi, mn_lane);

        uint2 q2 = __ldg(((const uint2*)(blk + 16)) + l16);
        uint32_t lo0 = q2.x & 0x0F0F0F0Fu;
        uint32_t lo1 = q2.y & 0x0F0F0F0Fu;
        uint32_t hi0 = (q2.x >> 4) & 0x0F0F0F0Fu;
        uint32_t hi1 = (q2.y >> 4) & 0x0F0F0F0Fu;

        const GpuQ8K* xb = X + ib;
        const int2* y2 = (const int2*)xb->qs;
        int2 yl = y2[y_lo2];
        int2 yh = y2[y_hi2];

        int p0 = dp4a_u8s8(lo0, yl.x, dp4a_u8s8(lo1, yl.y, 0));
        int p1 = dp4a_u8s8(hi0, yh.x, dp4a_u8s8(hi1, yh.y, 0));
        int sum_sc = p0 * sc_lo + p1 * sc_hi;
        int sum_mn = 0;
        if (l16 < 8) {
            sum_mn = mn_lane * ((int)xb->bsums[2 * l16] + (int)xb->bsums[2 * l16 + 1]);
        }
        float yd = xb->d;
        acc = fmaf(dw * yd, (float)sum_sc, fmaf(-dminw * yd, (float)sum_mn, acc));
    }
    return acc;
}

__device__ __forceinline__ void q4k_row_dot_2_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X0,
    const GpuQ8K* __restrict__ X1,
    int nb,
    int l16,
    float& acc0,
    float& acc1)
{
    int chunk = l16 >> 2;
    int pair = l16 & 3;
    int y_lo2 = chunk * 8 + pair;
    int y_hi2 = chunk * 8 + 4 + pair;

    acc0 = 0.0f;
    acc1 = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = w_row + (size_t)ib * 144;
        uint4 hdr = __ldg((const uint4*)blk);
        float dw, dminw;
        int sc_lo, sc_hi, mn_lane;
        unpack_q4k_hdr(hdr, chunk, l16, dw, dminw, sc_lo, sc_hi, mn_lane);

        uint2 q2 = __ldg(((const uint2*)(blk + 16)) + l16);
        uint32_t lo0 = q2.x & 0x0F0F0F0Fu;
        uint32_t lo1 = q2.y & 0x0F0F0F0Fu;
        uint32_t hi0 = (q2.x >> 4) & 0x0F0F0F0Fu;
        uint32_t hi1 = (q2.y >> 4) & 0x0F0F0F0Fu;

        const GpuQ8K* xb0 = X0 + ib;
        const int2* y20 = (const int2*)xb0->qs;
        int2 yl0 = y20[y_lo2];
        int2 yh0 = y20[y_hi2];
        int p00 = dp4a_u8s8(lo0, yl0.x, dp4a_u8s8(lo1, yl0.y, 0));
        int p10 = dp4a_u8s8(hi0, yh0.x, dp4a_u8s8(hi1, yh0.y, 0));
        int sum_sc0 = p00 * sc_lo + p10 * sc_hi;
        int sum_mn0 = 0;
        if (l16 < 8) sum_mn0 = mn_lane * ((int)xb0->bsums[2 * l16] + (int)xb0->bsums[2 * l16 + 1]);
        float yd0 = xb0->d;
        acc0 = fmaf(dw * yd0, (float)sum_sc0, fmaf(-dminw * yd0, (float)sum_mn0, acc0));

        const GpuQ8K* xb1 = X1 + ib;
        const int2* y21 = (const int2*)xb1->qs;
        int2 yl1 = y21[y_lo2];
        int2 yh1 = y21[y_hi2];
        int p01 = dp4a_u8s8(lo0, yl1.x, dp4a_u8s8(lo1, yl1.y, 0));
        int p11 = dp4a_u8s8(hi0, yh1.x, dp4a_u8s8(hi1, yh1.y, 0));
        int sum_sc1 = p01 * sc_lo + p11 * sc_hi;
        int sum_mn1 = 0;
        if (l16 < 8) sum_mn1 = mn_lane * ((int)xb1->bsums[2 * l16] + (int)xb1->bsums[2 * l16 + 1]);
        float yd1 = xb1->d;
        acc1 = fmaf(dw * yd1, (float)sum_sc1, fmaf(-dminw * yd1, (float)sum_mn1, acc1));
    }
}

template <int BS>
__device__ __forceinline__ void q4k_row_dot_bs_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X,
    int nb,
    int l16,
    float (&acc)[BS])
{
    int chunk = l16 >> 2;
    int pair = l16 & 3;
    int sb_lo = chunk * 2;
    int sb_hi = chunk * 2 + 1;
    int y_lo2 = chunk * 8 + pair;
    int y_hi2 = chunk * 8 + 4 + pair;

    #pragma unroll
    for (int b = 0; b < BS; ++b) acc[b] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = w_row + (size_t)ib * 144;
        uint32_t dm = *(const uint32_t*)blk;
        float dw = half_to_float((uint16_t)(dm & 0xFFFFu));
        float dminw = half_to_float((uint16_t)(dm >> 16));

        const uint8_t* sc_ptr = blk + 4;
        int sc_lo, mn_lo, sc_hi, mn_hi;
        unpack_q4k_sc_mn(sc_ptr, sb_lo, sc_lo, mn_lo);
        unpack_q4k_sc_mn(sc_ptr, sb_hi, sc_hi, mn_hi);
        int mn_lane = 0;
        if (l16 < 8) {
            int dummy;
            unpack_q4k_sc_mn(sc_ptr, l16, dummy, mn_lane);
        }

        uint2 q2 = ((const uint2*)(blk + 16))[l16];
        uint32_t lo0 = q2.x & 0x0F0F0F0Fu;
        uint32_t lo1 = q2.y & 0x0F0F0F0Fu;
        uint32_t hi0 = (q2.x >> 4) & 0x0F0F0F0Fu;
        uint32_t hi1 = (q2.y >> 4) & 0x0F0F0F0Fu;

        #pragma unroll
        for (int b = 0; b < BS; ++b) {
            const GpuQ8K* xb = X + (size_t)b * nb + ib;
            const int2* y2 = (const int2*)xb->qs;
            int2 yl = y2[y_lo2];
            int2 yh = y2[y_hi2];
            int p0 = dp4a_u8s8(lo0, yl.x, dp4a_u8s8(lo1, yl.y, 0));
            int p1 = dp4a_u8s8(hi0, yh.x, dp4a_u8s8(hi1, yh.y, 0));
            int sum_sc = p0 * sc_lo + p1 * sc_hi;
            int sum_mn = 0;
            if (l16 < 8) sum_mn = mn_lane * ((int)xb->bsums[2 * l16] + (int)xb->bsums[2 * l16 + 1]);
            float yd = xb->d;
            acc[b] = fmaf(dw * yd, (float)sum_sc, fmaf(-dminw * yd, (float)sum_mn, acc[b]));
        }
    }
}

template <int ALIGNED4>
__device__ __forceinline__ float q6k_block_dot_b1_16_t(
    const uint8_t* __restrict__ blk,
    const GpuQ8K* __restrict__ xb,
    int h, int l_grp, int is, int l16)
{
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = (const int8_t*)(blk + 192);
    float dw = half_to_float(__ldg((const uint16_t*)(blk + 208)));

    uint32_t ql_a, ql_b, qh_w;
    if (ALIGNED4) {
        ql_a = __ldg((const uint32_t*)(ql + h * 64 + l_grp * 4));
        ql_b = __ldg((const uint32_t*)(ql + h * 64 + 32 + l_grp * 4));
        qh_w = __ldg((const uint32_t*)(qh + h * 32 + l_grp * 4));
    } else {
        ql_a = load_u32_align2(ql + h * 64 + l_grp * 4);
        ql_b = load_u32_align2(ql + h * 64 + 32 + l_grp * 4);
        qh_w = load_u32_align2(qh + h * 32 + l_grp * 4);
    }

    uint32_t q1 = (ql_a & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4);
    uint32_t q2 = (ql_b & 0x0F0F0F0Fu) | (((qh_w >> 2) & 0x03030303u) << 4);
    uint32_t q3 = ((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 4) & 0x03030303u) << 4);
    uint32_t q4 = ((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 6) & 0x03030303u) << 4);

    const int8_t* sh = sc + h * 8 + is;
    const int* y32 = (const int*)xb->qs + h * 32 + l_grp;

    int s = dp4a_u8s8(q1, y32[0], 0)  * (int)sh[0] +
            dp4a_u8s8(q2, y32[8], 0)  * (int)sh[2] +
            dp4a_u8s8(q3, y32[16], 0) * (int)sh[4] +
            dp4a_u8s8(q4, y32[24], 0) * (int)sh[6] -
            32 * (int)sc[l16] * (int)xb->bsums[l16];
    return (dw * xb->d) * (float)s;
}

__device__ __forceinline__ float q6k_row_dot_b1_16_even(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X,
    int nb,
    int l16)
{
    int h = l16 >> 3;
    int l_grp = l16 & 7;
    int is = (l_grp >= 4) ? 1 : 0;
    float acc = 0.0f;
    for (int ib = 0; ib < nb; ib += 2) {
        acc += q6k_block_dot_b1_16_t<1>(w_row + (size_t)ib * 210, X + ib, h, l_grp, is, l16);
        acc += q6k_block_dot_b1_16_t<0>(w_row + (size_t)(ib + 1) * 210, X + ib + 1, h, l_grp, is, l16);
    }
    return acc;
}

__device__ __forceinline__ float q6k_row_dot_b1_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X,
    int nb,
    int l16)
{
    int h = l16 >> 3;
    int l_grp = l16 & 7;
    int is = (l_grp >= 4) ? 1 : 0;
    float acc = 0.0f;
    if (((uint64_t)w_row & 3ULL) == 0ULL) {
        for (int ib = 0; ib < nb; ib += 2) {
            acc += q6k_block_dot_b1_16_t<1>(w_row + (size_t)ib * 210, X + ib, h, l_grp, is, l16);
            if (ib + 1 < nb) {
                acc += q6k_block_dot_b1_16_t<0>(w_row + (size_t)(ib + 1) * 210, X + ib + 1, h, l_grp, is, l16);
            }
        }
    } else {
        for (int ib = 0; ib < nb; ib += 2) {
            acc += q6k_block_dot_b1_16_t<0>(w_row + (size_t)ib * 210, X + ib, h, l_grp, is, l16);
            if (ib + 1 < nb) {
                acc += q6k_block_dot_b1_16_t<1>(w_row + (size_t)(ib + 1) * 210, X + ib + 1, h, l_grp, is, l16);
            }
        }
    }
    return acc;
}

template <int ALIGNED4>
__device__ __forceinline__ void q6k_block_dot_2_16_t(
    const uint8_t* __restrict__ blk,
    const GpuQ8K* __restrict__ xb0,
    const GpuQ8K* __restrict__ xb1,
    int h, int l_grp, int is, int l16,
    float& acc0, float& acc1)
{
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = (const int8_t*)(blk + 192);
    float dw = half_to_float(__ldg((const uint16_t*)(blk + 208)));

    uint32_t ql_a, ql_b, qh_w;
    if (ALIGNED4) {
        ql_a = __ldg((const uint32_t*)(ql + h * 64 + l_grp * 4));
        ql_b = __ldg((const uint32_t*)(ql + h * 64 + 32 + l_grp * 4));
        qh_w = __ldg((const uint32_t*)(qh + h * 32 + l_grp * 4));
    } else {
        ql_a = load_u32_align2(ql + h * 64 + l_grp * 4);
        ql_b = load_u32_align2(ql + h * 64 + 32 + l_grp * 4);
        qh_w = load_u32_align2(qh + h * 32 + l_grp * 4);
    }

    uint32_t q1 = (ql_a & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4);
    uint32_t q2 = (ql_b & 0x0F0F0F0Fu) | (((qh_w >> 2) & 0x03030303u) << 4);
    uint32_t q3 = ((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 4) & 0x03030303u) << 4);
    uint32_t q4 = ((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 6) & 0x03030303u) << 4);

    const int8_t* sh = sc + h * 8 + is;
    int s0 = sh[0], s2 = sh[2], s4 = sh[4], s6 = sh[6];
    int sc_l = sc[l16];

    const int* y0 = (const int*)xb0->qs + h * 32 + l_grp;
    int r0 = dp4a_u8s8(q1, y0[0], 0)  * s0 +
             dp4a_u8s8(q2, y0[8], 0)  * s2 +
             dp4a_u8s8(q3, y0[16], 0) * s4 +
             dp4a_u8s8(q4, y0[24], 0) * s6 -
             32 * sc_l * (int)xb0->bsums[l16];
    acc0 = fmaf(dw * xb0->d, (float)r0, acc0);

    const int* y1 = (const int*)xb1->qs + h * 32 + l_grp;
    int r1 = dp4a_u8s8(q1, y1[0], 0)  * s0 +
             dp4a_u8s8(q2, y1[8], 0)  * s2 +
             dp4a_u8s8(q3, y1[16], 0) * s4 +
             dp4a_u8s8(q4, y1[24], 0) * s6 -
             32 * sc_l * (int)xb1->bsums[l16];
    acc1 = fmaf(dw * xb1->d, (float)r1, acc1);
}

__device__ __forceinline__ void q6k_row_dot_2_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X0,
    const GpuQ8K* __restrict__ X1,
    int nb,
    int l16,
    float& acc0,
    float& acc1)
{
    int h = l16 >> 3;
    int l_grp = l16 & 7;
    int is = (l_grp >= 4) ? 1 : 0;
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (((uint64_t)w_row & 3ULL) == 0ULL) {
        for (int ib = 0; ib < nb; ib += 2) {
            q6k_block_dot_2_16_t<1>(w_row + (size_t)ib * 210, X0 + ib, X1 + ib, h, l_grp, is, l16, acc0, acc1);
            if (ib + 1 < nb) {
                q6k_block_dot_2_16_t<0>(w_row + (size_t)(ib + 1) * 210, X0 + ib + 1, X1 + ib + 1, h, l_grp, is, l16, acc0, acc1);
            }
        }
    } else {
        for (int ib = 0; ib < nb; ib += 2) {
            q6k_block_dot_2_16_t<0>(w_row + (size_t)ib * 210, X0 + ib, X1 + ib, h, l_grp, is, l16, acc0, acc1);
            if (ib + 1 < nb) {
                q6k_block_dot_2_16_t<1>(w_row + (size_t)(ib + 1) * 210, X0 + ib + 1, X1 + ib + 1, h, l_grp, is, l16, acc0, acc1);
            }
        }
    }
}

__device__ __forceinline__ void q6k_row_dot_2_16_even(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X0,
    const GpuQ8K* __restrict__ X1,
    int nb,
    int l16,
    float& acc0,
    float& acc1)
{
    int h = l16 >> 3;
    int l_grp = l16 & 7;
    int is = (l_grp >= 4) ? 1 : 0;
    acc0 = 0.0f;
    acc1 = 0.0f;
    for (int ib = 0; ib < nb; ib += 2) {
        q6k_block_dot_2_16_t<1>(w_row + (size_t)ib * 210, X0 + ib, X1 + ib, h, l_grp, is, l16, acc0, acc1);
        q6k_block_dot_2_16_t<0>(w_row + (size_t)(ib + 1) * 210, X0 + ib + 1, X1 + ib + 1, h, l_grp, is, l16, acc0, acc1);
    }
}

template <int BS>
__device__ __forceinline__ void q6k_row_dot_bs_16(
    const uint8_t* __restrict__ w_row,
    const GpuQ8K* __restrict__ X,
    int nb,
    int l16,
    float (&acc)[BS])
{
    int h = l16 >> 3;
    int l_grp = l16 & 7;
    int is = (l_grp >= 4) ? 1 : 0;

    #pragma unroll
    for (int b = 0; b < BS; ++b) acc[b] = 0.0f;

    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = w_row + (size_t)ib * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*)(blk + 192);
        float dw = half_to_float(*(const uint16_t*)(blk + 208));

        uint32_t ql_a, ql_b, qh_w;
        if ((ib & 1) == 0) {
            ql_a = *(const uint32_t*)(ql + h * 64 + l_grp * 4);
            ql_b = *(const uint32_t*)(ql + h * 64 + 32 + l_grp * 4);
            qh_w = *(const uint32_t*)(qh + h * 32 + l_grp * 4);
        } else {
            ql_a = load_u32_align2(ql + h * 64 + l_grp * 4);
            ql_b = load_u32_align2(ql + h * 64 + 32 + l_grp * 4);
            qh_w = load_u32_align2(qh + h * 32 + l_grp * 4);
        }

        uint32_t q1 = (ql_a & 0x0F0F0F0Fu) | ((qh_w & 0x03030303u) << 4);
        uint32_t q2 = (ql_b & 0x0F0F0F0Fu) | (((qh_w >> 2) & 0x03030303u) << 4);
        uint32_t q3 = ((ql_a >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 4) & 0x03030303u) << 4);
        uint32_t q4 = ((ql_b >> 4) & 0x0F0F0F0Fu) | (((qh_w >> 6) & 0x03030303u) << 4);

        const int8_t* sh = sc + h * 8 + is;
        int s0 = sh[0], s2 = sh[2], s4 = sh[4], s6 = sh[6];
        int sc_l = sc[l16];

        #pragma unroll
        for (int b = 0; b < BS; ++b) {
            const GpuQ8K* xb = X + (size_t)b * nb + ib;
            const int* y32 = (const int*)xb->qs + h * 32 + l_grp;
            int s = dp4a_u8s8(q1, y32[0], 0)  * s0 +
                    dp4a_u8s8(q2, y32[8], 0)  * s2 +
                    dp4a_u8s8(q3, y32[16], 0) * s4 +
                    dp4a_u8s8(q4, y32[24], 0) * s6 -
                    32 * sc_l * (int)xb->bsums[l16];
            acc[b] = fmaf(dw * xb->d, (float)s, acc[b]);
        }
    }
}

template <int BS>
__device__ __forceinline__ void matvec_q4k_impl(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, float scale_out, int y_stride)
{
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    int nb = K >> 8;
    float acc[BS];
    q4k_row_dot_bs_16<BS>(W + (size_t)row * (size_t)nb * 144, X, nb, l16, acc);
    #pragma unroll
    for (int b = 0; b < BS; ++b) {
        float sum = halfwarp_reduce_sum(acc[b]);
        if (l16 == 0) Y[(size_t)b * y_stride + row] = sum * scale_out;
    }
}

template <int BS>
__device__ __forceinline__ void matvec_q6k_impl(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, float scale_out, int y_stride)
{
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    int nb = K >> 8;
    float acc[BS];
    q6k_row_dot_bs_16<BS>(W + (size_t)row * (size_t)nb * 210, X, nb, l16, acc);
    #pragma unroll
    for (int b = 0; b < BS; ++b) {
        float sum = halfwarp_reduce_sum(acc[b]);
        if (l16 == 0) Y[(size_t)b * y_stride + row] = sum * scale_out;
    }
}

extern "C" __global__ void matvec_q4k_b1_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    (void)y_stride;
    extern __shared__ GpuQ8K s_X[];
    int nb = K >> 8;
    const GpuQ8K* x_src = X;
    if (nb <= 16) {
        int n_u4 = (nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)X;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        x_src = s_X;
    }
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    float v = halfwarp_reduce_sum(q4k_row_dot_b1_16(W + (size_t)row * (size_t)nb * 144, x_src, nb, l16));
    if (l16 == 0) Y[row] = v * scale_out;
}

extern "C" __global__ void matvec_q4k_b2_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    extern __shared__ GpuQ8K s_X[];
    int nb = K >> 8;
    const GpuQ8K* x_src = X;
    if (nb <= 16) {
        int n_u4 = (2 * nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)X;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        x_src = s_X;
    }
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    float a0, a1;
    q4k_row_dot_2_16(W + (size_t)row * (size_t)nb * 144, x_src, x_src + nb, nb, l16, a0, a1);
    float s0 = halfwarp_reduce_sum(a0);
    float s1 = halfwarp_reduce_sum(a1);
    if (l16 == 0) {
        Y[row] = s0 * scale_out;
        Y[(size_t)y_stride + row] = s1 * scale_out;
    }
}

extern "C" __global__ void matvec_q4k_b2_k64_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    int r_loc = threadIdx.x >> 6;
    int l64 = threadIdx.x & 63;
    int grp = l64 >> 4;
    int l16 = l64 & 15;
    int row = blockIdx.x * 4 + r_loc;
    int nb = K >> 8;

    float a0 = 0.0f, a1 = 0.0f;
    if (row < N) {
        const uint8_t* w_row = W + (size_t)row * (size_t)nb * 144;
        int chunk = l16 >> 2;
        int pair = l16 & 3;
        int y_lo2 = chunk * 8 + pair;
        int y_hi2 = chunk * 8 + 4 + pair;
        for (int ib = grp; ib < nb; ib += 4) {
            const uint8_t* blk = w_row + (size_t)ib * 144;
            uint4 hdr = __ldg((const uint4*)blk);
            float dw, dminw;
            int sc_lo, sc_hi, mn_lane;
            unpack_q4k_hdr(hdr, chunk, l16, dw, dminw, sc_lo, sc_hi, mn_lane);
            uint2 q2 = __ldg(((const uint2*)(blk + 16)) + l16);
            uint32_t lo0 = q2.x & 0x0F0F0F0Fu;
            uint32_t lo1 = q2.y & 0x0F0F0F0Fu;
            uint32_t hi0 = (q2.x >> 4) & 0x0F0F0F0Fu;
            uint32_t hi1 = (q2.y >> 4) & 0x0F0F0F0Fu;

            const GpuQ8K* xb0 = X + ib;
            const int2* y20 = (const int2*)xb0->qs;
            int2 yl0 = y20[y_lo2], yh0 = y20[y_hi2];
            int sc0 = dp4a_u8s8(lo0, yl0.x, dp4a_u8s8(lo1, yl0.y, 0)) * sc_lo +
                      dp4a_u8s8(hi0, yh0.x, dp4a_u8s8(hi1, yh0.y, 0)) * sc_hi;
            int mn0 = (l16 < 8) ? (mn_lane * ((int)xb0->bsums[2 * l16] + (int)xb0->bsums[2 * l16 + 1])) : 0;
            float yd0 = xb0->d;
            a0 = fmaf(dw * yd0, (float)sc0, fmaf(-dminw * yd0, (float)mn0, a0));

            const GpuQ8K* xb1 = X + nb + ib;
            const int2* y21 = (const int2*)xb1->qs;
            int2 yl1 = y21[y_lo2], yh1 = y21[y_hi2];
            int sc1 = dp4a_u8s8(lo0, yl1.x, dp4a_u8s8(lo1, yl1.y, 0)) * sc_lo +
                      dp4a_u8s8(hi0, yh1.x, dp4a_u8s8(hi1, yh1.y, 0)) * sc_hi;
            int mn1 = (l16 < 8) ? (mn_lane * ((int)xb1->bsums[2 * l16] + (int)xb1->bsums[2 * l16 + 1])) : 0;
            float yd1 = xb1->d;
            a1 = fmaf(dw * yd1, (float)sc1, fmaf(-dminw * yd1, (float)mn1, a1));
        }
    }
    float s0 = halfwarp_reduce_sum(a0);
    float s1 = halfwarp_reduce_sum(a1);
    __shared__ float s_red[4][4][2];
    if (l16 == 0) {
        s_red[r_loc][grp][0] = s0;
        s_red[r_loc][grp][1] = s1;
    }
    __syncthreads();
    if (l64 == 0 && row < N) {
        float t0 = s_red[r_loc][0][0] + s_red[r_loc][1][0] + s_red[r_loc][2][0] + s_red[r_loc][3][0];
        float t1 = s_red[r_loc][0][1] + s_red[r_loc][1][1] + s_red[r_loc][2][1] + s_red[r_loc][3][1];
        Y[row] = t0 * scale_out;
        Y[(size_t)y_stride + row] = t1 * scale_out;
    }
}

extern "C" __global__ void matvec_q4k_q8k_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    switch (B) {
        case 1: matvec_q4k_impl<1>(W, X, Y, N, K, scale_out, y_stride); break;
        case 2: matvec_q4k_impl<2>(W, X, Y, N, K, scale_out, y_stride); break;
        case 3: matvec_q4k_impl<3>(W, X, Y, N, K, scale_out, y_stride); break;
        case 4: matvec_q4k_impl<4>(W, X, Y, N, K, scale_out, y_stride); break;
        case 5: matvec_q4k_impl<5>(W, X, Y, N, K, scale_out, y_stride); break;
        case 6: matvec_q4k_impl<6>(W, X, Y, N, K, scale_out, y_stride); break;
        case 7: matvec_q4k_impl<7>(W, X, Y, N, K, scale_out, y_stride); break;
        default: matvec_q4k_impl<8>(W, X, Y, N, K, scale_out, y_stride); break;
    }
}

extern "C" __global__ void matvec_q6k_b1_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    (void)y_stride;
    extern __shared__ GpuQ8K s_X[];
    int nb = K >> 8;
    const GpuQ8K* x_src = X;
    if (nb <= 16) {
        int n_u4 = (nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)X;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        x_src = s_X;
    }
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    float v = halfwarp_reduce_sum(q6k_row_dot_b1_16_even(W + (size_t)row * (size_t)nb * 210, x_src, nb, l16));
    if (l16 == 0) Y[row] = v * scale_out;
}

extern "C" __global__ void matvec_q6k_b1_indexed_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    const int32_t* __restrict__ row_ids,
    float* __restrict__ Y,
    int M, int K, float scale_out)
{
    extern __shared__ GpuQ8K s_X[];
    int nb = K >> 8;
    const GpuQ8K* x_src = X;
    if (nb <= 16) {
        int n_u4 = (nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)X;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        x_src = s_X;
    }
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int out_idx = blockIdx.x * 16 + hw;
    if (out_idx >= M) return;
    int row = row_ids[out_idx];
    float v = halfwarp_reduce_sum(q6k_row_dot_b1_16_even(W + (size_t)row * (size_t)nb * 210, x_src, nb, l16));
    if (l16 == 0) Y[out_idx] = v * scale_out;
}

extern "C" __global__ void matvec_q6k_b2_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    extern __shared__ GpuQ8K s_X[];
    int nb = K >> 8;
    const GpuQ8K* x_src = X;
    if (nb <= 16) {
        int n_u4 = (2 * nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)X;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
        __syncthreads();
        x_src = s_X;
    }
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= N) return;
    float a0, a1;
    q6k_row_dot_2_16_even(W + (size_t)row * (size_t)nb * 210, x_src, x_src + nb, nb, l16, a0, a1);
    float s0 = halfwarp_reduce_sum(a0);
    float s1 = halfwarp_reduce_sum(a1);
    if (l16 == 0) {
        Y[row] = s0 * scale_out;
        Y[(size_t)y_stride + row] = s1 * scale_out;
    }
}

extern "C" __global__ void matvec_q6k_b2_k64_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    (void)B;
    int r_loc = threadIdx.x >> 6;
    int l64 = threadIdx.x & 63;
    int grp = l64 >> 4;
    int l16 = l64 & 15;
    int row = blockIdx.x * 4 + r_loc;
    int nb = K >> 8;

    float a0 = 0.0f, a1 = 0.0f;
    if (row < N) {
        const uint8_t* w_row = W + (size_t)row * (size_t)nb * 210;
        int h = l16 >> 3;
        int l_grp = l16 & 7;
        int is = (l_grp >= 4) ? 1 : 0;
        if ((grp & 1) == 0) {
            for (int ib = grp; ib < nb; ib += 4) {
                q6k_block_dot_2_16_t<1>(w_row + (size_t)ib * 210, X + ib, X + nb + ib, h, l_grp, is, l16, a0, a1);
            }
        } else {
            for (int ib = grp; ib < nb; ib += 4) {
                q6k_block_dot_2_16_t<0>(w_row + (size_t)ib * 210, X + ib, X + nb + ib, h, l_grp, is, l16, a0, a1);
            }
        }
    }
    float s0 = halfwarp_reduce_sum(a0);
    float s1 = halfwarp_reduce_sum(a1);
    __shared__ float s_red[4][4][2];
    if (l16 == 0) {
        s_red[r_loc][grp][0] = s0;
        s_red[r_loc][grp][1] = s1;
    }
    __syncthreads();
    if (l64 == 0 && row < N) {
        float t0 = s_red[r_loc][0][0] + s_red[r_loc][1][0] + s_red[r_loc][2][0] + s_red[r_loc][3][0];
        float t1 = s_red[r_loc][0][1] + s_red[r_loc][1][1] + s_red[r_loc][2][1] + s_red[r_loc][3][1];
        Y[row] = t0 * scale_out;
        Y[(size_t)y_stride + row] = t1 * scale_out;
    }
}

extern "C" __global__ void matvec_q6k_q8k_kernel(
    const uint8_t* __restrict__ W,
    const GpuQ8K* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B, float scale_out, int y_stride)
{
    switch (B) {
        case 1: matvec_q6k_impl<1>(W, X, Y, N, K, scale_out, y_stride); break;
        case 2: matvec_q6k_impl<2>(W, X, Y, N, K, scale_out, y_stride); break;
        case 3: matvec_q6k_impl<3>(W, X, Y, N, K, scale_out, y_stride); break;
        case 4: matvec_q6k_impl<4>(W, X, Y, N, K, scale_out, y_stride); break;
        case 5: matvec_q6k_impl<5>(W, X, Y, N, K, scale_out, y_stride); break;
        case 6: matvec_q6k_impl<6>(W, X, Y, N, K, scale_out, y_stride); break;
        case 7: matvec_q6k_impl<7>(W, X, Y, N, K, scale_out, y_stride); break;
        default: matvec_q6k_impl<8>(W, X, Y, N, K, scale_out, y_stride); break;
    }
}

extern "C" __global__ void matvec_f16_f32_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint16_t* wr = W + (size_t)row * K;
    if (B == 1) {
        float acc = 0.0f;
        for (int i = lane * 4; i < K; i += 128) {
            uint2 w4 = __ldg((const uint2*)(wr + i));
            float4 x4 = *(const float4*)(X + i);
            float w0 = half_to_float((uint16_t)(w4.x & 0xFFFFu));
            float w1 = half_to_float((uint16_t)(w4.x >> 16));
            float w2 = half_to_float((uint16_t)(w4.y & 0xFFFFu));
            float w3 = half_to_float((uint16_t)(w4.y >> 16));
            acc = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, acc))));
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[row] = s;
        return;
    }
    if (B == 2) {
        float a0 = 0.0f, a1 = 0.0f;
        const float* x0 = X;
        const float* x1 = X + K;
        for (int i = lane * 4; i < K; i += 128) {
            uint2 w4 = __ldg((const uint2*)(wr + i));
            float w0 = half_to_float((uint16_t)(w4.x & 0xFFFFu));
            float w1 = half_to_float((uint16_t)(w4.x >> 16));
            float w2 = half_to_float((uint16_t)(w4.y & 0xFFFFu));
            float w3 = half_to_float((uint16_t)(w4.y >> 16));
            float4 u0 = *(const float4*)(x0 + i);
            float4 u1 = *(const float4*)(x1 + i);
            a0 = fmaf(w0, u0.x, fmaf(w1, u0.y, fmaf(w2, u0.z, fmaf(w3, u0.w, a0))));
            a1 = fmaf(w0, u1.x, fmaf(w1, u1.y, fmaf(w2, u1.z, fmaf(w3, u1.w, a1))));
        }
        float s0 = warp_reduce_sum(a0);
        float s1 = warp_reduce_sum(a1);
        if (lane == 0) {
            Y[row] = s0;
            Y[N + row] = s1;
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        float acc = 0.0f;
        const float* xb = X + (size_t)b * K;
        for (int i = lane * 4; i < K; i += 128) {
            uint2 w4 = __ldg((const uint2*)(wr + i));
            float4 x4 = *(const float4*)(xb + i);
            float w0 = half_to_float((uint16_t)(w4.x & 0xFFFFu));
            float w1 = half_to_float((uint16_t)(w4.x >> 16));
            float w2 = half_to_float((uint16_t)(w4.y & 0xFFFFu));
            float w3 = half_to_float((uint16_t)(w4.y >> 16));
            acc = fmaf(w0, x4.x, fmaf(w1, x4.y, fmaf(w2, x4.z, fmaf(w3, x4.w, acc))));
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[(size_t)b * N + row] = s;
    }
}

extern "C" __global__ void matvec_bf16_f32_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint16_t* wr = W + (size_t)row * K;
    if (B == 1) {
        float acc = 0.0f;
        for (int i = lane * 4; i < K; i += 128) {
            uint2 w4 = __ldg((const uint2*)(wr + i));
            float4 x4 = *(const float4*)(X + i);
            acc = fmaf(bf16_to_float((uint16_t)(w4.x & 0xFFFFu)), x4.x,
                  fmaf(bf16_to_float((uint16_t)(w4.x >> 16)), x4.y,
                  fmaf(bf16_to_float((uint16_t)(w4.y & 0xFFFFu)), x4.z,
                  fmaf(bf16_to_float((uint16_t)(w4.y >> 16)), x4.w, acc))));
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[row] = s;
        return;
    }
    if (B == 2) {
        float a0 = 0.0f, a1 = 0.0f;
        const float* x0 = X;
        const float* x1 = X + K;
        for (int i = lane * 4; i < K; i += 128) {
            uint2 w4 = __ldg((const uint2*)(wr + i));
            float w0 = bf16_to_float((uint16_t)(w4.x & 0xFFFFu));
            float w1 = bf16_to_float((uint16_t)(w4.x >> 16));
            float w2 = bf16_to_float((uint16_t)(w4.y & 0xFFFFu));
            float w3 = bf16_to_float((uint16_t)(w4.y >> 16));
            float4 u0 = *(const float4*)(x0 + i);
            float4 u1 = *(const float4*)(x1 + i);
            a0 = fmaf(w0, u0.x, fmaf(w1, u0.y, fmaf(w2, u0.z, fmaf(w3, u0.w, a0))));
            a1 = fmaf(w0, u1.x, fmaf(w1, u1.y, fmaf(w2, u1.z, fmaf(w3, u1.w, a1))));
        }
        float s0 = warp_reduce_sum(a0);
        float s1 = warp_reduce_sum(a1);
        if (lane == 0) {
            Y[row] = s0;
            Y[N + row] = s1;
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        float acc = 0.0f;
        const float* xb = X + (size_t)b * K;
        for (int i = lane; i < K; i += 32) acc = fmaf(bf16_to_float(wr[i]), xb[i], acc);
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[(size_t)b * N + row] = s;
    }
}

extern "C" __global__ void matvec_f32_f32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float* wr = W + (size_t)row * K;
    if (B == 1) {
        float acc = 0.0f;
        for (int i = lane * 4; i < K; i += 128) {
            float4 w4 = *(const float4*)(wr + i);
            float4 x4 = *(const float4*)(X + i);
            acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[row] = s;
        return;
    }
    for (int b = 0; b < B; ++b) {
        float acc = 0.0f;
        const float* xb = X + (size_t)b * K;
        for (int i = lane * 4; i < K; i += 128) {
            float4 w4 = *(const float4*)(wr + i);
            float4 x4 = *(const float4*)(xb + i);
            acc = fmaf(w4.x, x4.x, fmaf(w4.y, x4.y, fmaf(w4.z, x4.z, fmaf(w4.w, x4.w, acc))));
        }
        float s = warp_reduce_sum(acc);
        if (lane == 0) Y[(size_t)b * N + row] = s;
    }
}
)CUDA";

static const char* kCudaKernelsPart2 = R"CUDA(
extern "C" __global__ void hc_init_repeat_kernel(
    const float* __restrict__ embd,
    float* __restrict__ res_hc,
    int n_embd,
    int hc,
    int B)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= n_embd) return;
    float v = embd[(size_t)b * n_embd + i];
    for (int c = 0; c < hc; ++c) {
        res_hc[((size_t)b * hc + c) * n_embd + i] = v;
    }
}

extern "C" __global__ void hc_grouped_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    GpuQ8K* __restrict__ xn_q8,
    int n_embd,
    int hc,
    int B,
    float eps)
{
    int c = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    const float* src = x + ((size_t)b * hc + c) * n_embd;
    const float* wn = w_norm + (size_t)c * n_embd;
    float* dst = xn + ((size_t)b * hc + c) * n_embd;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float v = src[i];
        sum = fmaf(v, v, sum);
    }
    __shared__ float ssum[8];
    float ws = warp_reduce_sum(sum);
    if ((tid & 31) == 0) ssum[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float scale = ssum[0];

    int nb_stream = n_embd >> 8;
    int nb_total = nb_stream * hc;
    GpuQ8K* q_base = xn_q8 + (size_t)b * nb_total + (size_t)c * nb_stream;

    for (int blk = 0; blk < nb_stream; ++blk) {
        int idx = (blk << 8) + tid;
        float out_v = src[idx] * scale * wn[idx];
        dst[idx] = out_v;
        quant_block_256(out_v, tid, q_base + blk);
    }
}

extern "C" __global__ void silu_prefix_quant_kernel(
    float* __restrict__ x,
    GpuQ8K* __restrict__ out_q8,
    int n_silu,
    int stride,
    int B)
{
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int i = (blk << 8) + tid;
    float v = fast_silu(x[(size_t)b * stride + i]);
    x[(size_t)b * stride + i] = v;
    int nb = n_silu >> 8;
    quant_block_256(v, tid, out_q8 + (size_t)b * nb + blk);
}

extern "C" __global__ void hc_gate_mean_quant_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    GpuQ8K* __restrict__ mixed_q8,
    int n_embd,
    int hc,
    int B)
{
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int i = (blk << 8) + tid;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        size_t idx = ((size_t)b * hc + c) * n_embd + i;
        sum += xn[idx] * fast_sigmoid(gate[idx]);
    }
    float v = sum * (1.0f / (float)hc);
    mixed[(size_t)b * n_embd + i] = v;
    if (mixed_q8) {
        int nb = n_embd >> 8;
        quant_block_256(v, tid, mixed_q8 + (size_t)b * nb + blk);
    }
}

extern "C" __global__ void hc_combine_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ cpu_add,
    const float* __restrict__ inject,
    int inject_stride,
    int inject_off,
    int n_embd,
    int hc,
    int B,
    int has_cpu_add)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i >= n_embd) return;
    float val = block_out[(size_t)b * n_embd + i];
    if (has_cpu_add == 1) val += cpu_add[(size_t)b * n_embd + i];
    else if (has_cpu_add == 2) val += ld_cv_f32(cpu_add + (size_t)b * n_embd + i);
    const float* inj = inject + (size_t)b * inject_stride + inject_off;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f * fast_sigmoid(inj[c]);
        res_hc[((size_t)b * hc + c) * n_embd + i] += val * w;
    }
}

extern "C" __global__ void hc_combine_rmsnorm_quant_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ cpu_add,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    GpuQ8K* __restrict__ xn_q8,
    int inject_stride,
    int inject_off,
    int n_embd,
    int hc,
    int B,
    int has_cpu_add,
    float eps)
{
    int c = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    float* r_ptr = res_hc + ((size_t)b * hc + c) * n_embd;
    const float* bo_ptr = block_out + (size_t)b * n_embd;
    const float* ca_ptr = cpu_add + (size_t)b * n_embd;
    const float* wn = w_norm + (size_t)c * n_embd;
    float* dst = xn + ((size_t)b * hc + c) * n_embd;
    float inj_w = 2.0f * fast_sigmoid(inject[(size_t)b * inject_stride + inject_off + c]);

    float vals[8];
    float sum = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        int idx = (blk << 8) + tid;
        float bo = bo_ptr[idx];
        if (has_cpu_add == 1) bo += ca_ptr[idx];
        else if (has_cpu_add == 2) bo += ld_cv_f32(ca_ptr + idx);
        float v = fmaf(bo, inj_w, r_ptr[idx]);
        r_ptr[idx] = v;
        vals[blk] = v;
        sum = fmaf(v, v, sum);
    }

    __shared__ float ssum[8];
    float ws = warp_reduce_sum(sum);
    if ((tid & 31) == 0) ssum[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float scale = ssum[0];

    int nb_stream = n_embd >> 8;
    int nb_total = nb_stream * hc;
    GpuQ8K* q_base = xn_q8 + (size_t)b * nb_total + (size_t)c * nb_stream;

    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        int idx = (blk << 8) + tid;
        float out_v = vals[blk] * scale * wn[idx];
        dst[idx] = out_v;
        quant_block_256(out_v, tid, q_base + blk);
    }
}

extern "C" __global__ void hc_combine_rmsnorm_quant_pcie_kernel(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ cpu_add,
    const float* __restrict__ inject,
    const float* __restrict__ w_norm,
    float* __restrict__ xn,
    GpuQ8K* __restrict__ xn_q8,
    int inject_stride,
    int inject_off,
    int n_embd,
    int hc,
    int B,
    float eps)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int c = tid >> 8;
    int t = tid & 255;

    __shared__ float s_val[2048];
    const float* bo_ptr = block_out + (size_t)b * n_embd;
    const float* ca_ptr = cpu_add + (size_t)b * n_embd;
    s_val[tid] = bo_ptr[tid] + ld_cv_f32(ca_ptr + tid);
    s_val[tid + 1024] = bo_ptr[tid + 1024] + ld_cv_f32(ca_ptr + tid + 1024);
    __syncthreads();

    float* r_ptr = res_hc + ((size_t)b * hc + c) * n_embd;
    const float* wn = w_norm + (size_t)c * n_embd;
    float* dst = xn + ((size_t)b * hc + c) * n_embd;
    float inj_w = 2.0f * fast_sigmoid(inject[(size_t)b * inject_stride + inject_off + c]);

    float vals[8];
    float sum = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        int idx = (blk << 8) + t;
        float v = fmaf(s_val[idx], inj_w, r_ptr[idx]);
        r_ptr[idx] = v;
        vals[blk] = v;
        sum = fmaf(v, v, sum);
    }

    __shared__ float ssum[4][8];
    float ws = warp_reduce_sum(sum);
    if ((t & 31) == 0) ssum[c][t >> 5] = ws;
    __syncthreads();
    if (t == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[c][w];
        ssum[c][0] = rsqrtf(tot / (float)n_embd + eps);
    }
    __syncthreads();
    float scale = ssum[c][0];

    int nb_stream = n_embd >> 8;
    int nb_total = nb_stream * hc;
    GpuQ8K* q_base = xn_q8 + (size_t)b * nb_total + (size_t)c * nb_stream;

    __shared__ float smax[4][8];
    for (int blk = 0; blk < 8; ++blk) {
        int idx = (blk << 8) + t;
        float out_v = vals[blk] * scale * wn[idx];
        dst[idx] = out_v;

        float wmax = warp_reduce_max(fabsf(out_v));
        if ((t & 31) == 0) smax[c][t >> 5] = wmax;
        __syncthreads();
        float amax = 0.0f;
        if (t < 8) amax = smax[c][t];
        if (t < 32) {
            amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, 1));
            if (t == 0) smax[c][0] = amax;
        }
        __syncthreads();
        amax = smax[c][0];

        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(out_v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        GpuQ8K* qdst = q_base + blk;
        qdst->qs[t] = (int8_t)q;
        int s16 = q;
        s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 8);
        s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 4);
        s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 2);
        s16 += __shfl_down_sync(0xFFFFFFFFu, s16, 1);
        if ((t & 15) == 0) qdst->bsums[t >> 4] = (int16_t)s16;
        if (t == 0) qdst->d = d;
        __syncthreads();
    }
}

extern "C" __global__ void hc_silu_up_gate_mean_kernel(
    const float* __restrict__ hc_lo_inj,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ xn,
    float* __restrict__ out_mixed,
    int n_embd,
    int hc,
    int lo_stride,
    int is_q6,
    int B)
{
    __shared__ GpuQ8K s_lo[2];
    int tid = threadIdx.x;
    quant_block_256(fast_silu(hc_lo_inj[tid]), tid, &s_lo[0]);
    if (B == 2) {
        quant_block_256(fast_silu(hc_lo_inj[lo_stride + tid]), tid, &s_lo[1]);
    }

    int hw = tid >> 4;
    int l16 = tid & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= n_embd) return;

    size_t row_bytes = is_q6 ? 210 : 144;
    float inv_hc = 1.0f / (float)hc;

    if (B == 1) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const uint8_t* wr = w_up + (size_t)(c * n_embd + row) * row_bytes;
            float g = halfwarp_reduce_sum(is_q6 ? q6k_row_dot_b1_16(wr, &s_lo[0], 1, l16)
                                                : q4k_row_dot_b1_16(wr, &s_lo[0], 1, l16));
            if (l16 == 0) acc += xn[(size_t)c * n_embd + row] * fast_sigmoid(g);
        }
        if (l16 == 0) out_mixed[row] = acc * inv_hc;
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint8_t* wr = w_up + (size_t)(c * n_embd + row) * row_bytes;
        float a0, a1;
        if (is_q6) q6k_row_dot_2_16(wr, &s_lo[0], &s_lo[1], 1, l16, a0, a1);
        else       q4k_row_dot_2_16(wr, &s_lo[0], &s_lo[1], 1, l16, a0, a1);
        float g0 = halfwarp_reduce_sum(a0);
        float g1 = halfwarp_reduce_sum(a1);
        if (l16 == 0) {
            acc0 += xn[(size_t)c * n_embd + row] * fast_sigmoid(g0);
            acc1 += xn[(size_t)(hc + c) * n_embd + row] * fast_sigmoid(g1);
        }
    }
    if (l16 == 0) {
        out_mixed[row] = acc0 * inv_hc;
        out_mixed[n_embd + row] = acc1 * inv_hc;
    }
}

extern "C" __global__ void ple_gate_norm_kernel(
    const float* __restrict__ ple_key,
    const float* __restrict__ ple_val,
    const float* __restrict__ hidden,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    const float* __restrict__ norm_conv,
    float* __restrict__ gated_out,
    float* __restrict__ normed_out,
    int n_embd,
    int hc,
    int B,
    float eps)
{
    int c = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;

    const float* k_src = ple_key + ((size_t)b * hc + c) * n_embd;
    const float* q_src = hidden  + ((size_t)b * hc + c) * n_embd;
    const float* v_src = ple_val + (size_t)b * n_embd;
    const float* wk = norm_key + (size_t)c * n_embd;
    const float* wq = norm_query + (size_t)c * n_embd;
    const float* wc = norm_conv + (size_t)c * n_embd;

    float sk = 0.0f, sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float kv = k_src[i];
        float qv = q_src[i];
        sk = fmaf(kv, kv, sk);
        sq = fmaf(qv, qv, sq);
    }
    __shared__ float buf1[8], buf2[8];
    float wsk = warp_reduce_sum(sk);
    float wsq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) { buf1[tid >> 5] = wsk; buf2[tid >> 5] = wsq; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { tk += buf1[w]; tq += buf2[w]; }
        buf1[0] = rsqrtf(tk / (float)n_embd + eps);
        buf2[0] = rsqrtf(tq / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_k = buf1[0];
    float inv_q = buf2[0];

    float dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float kn = k_src[i] * inv_k * wk[i];
        float qn = q_src[i] * inv_q * wq[i];
        dot = fmaf(kn, qn, dot);
    }
    float wd = warp_reduce_sum(dot);
    if ((tid & 31) == 0) buf1[tid >> 5] = wd;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) td += buf1[w];
        float s = td * rsqrtf((float)n_embd);
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        buf1[0] = fast_sigmoid(sgn * mag);
    }
    __syncthreads();
    float gate = buf1[0];

    float* g_dst = gated_out + ((size_t)b * hc + c) * n_embd;
    float sg = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float gv = v_src[i] * gate;
        g_dst[i] = gv;
        sg = fmaf(gv, gv, sg);
    }
    float wsg = warp_reduce_sum(sg);
    if ((tid & 31) == 0) buf1[tid >> 5] = wsg;
    __syncthreads();
    if (tid == 0) {
        float tg = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tg += buf1[w];
        buf1[0] = rsqrtf(tg / (float)n_embd + eps);
    }
    __syncthreads();
    float inv_g = buf1[0];
    float* n_dst = normed_out + ((size_t)b * hc + c) * n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        n_dst[i] = g_dst[i] * inv_g * wc[i];
    }
}

extern "C" __global__ void ple_dilated_conv_add_kernel(
    float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const uint16_t* __restrict__ conv_w_f16,
    float* __restrict__ conv_state,
    float* __restrict__ conv_state_snap,
    int hc_dim,
    int kern,
    int dil,
    int B,
    int save_snap)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    int hist = (kern - 1) * dil;
    float* st = conv_state + (size_t)ch * hist;

    if (save_snap) {
        float* sn = conv_state_snap + (size_t)ch * hist;
        for (int h = 0; h < hist; ++h) sn[h] = st[h];
    }

    float w[4];
    for (int k = 0; k < kern; ++k) w[k] = half_to_float(conv_w_f16[(size_t)ch * kern + k]);

    float ring[16];
    for (int h = 0; h < hist; ++h) ring[h] = st[h];

    for (int t = 0; t < B; ++t) {
        float x_cur = normed[(size_t)t * hc_dim + ch];
        float acc = w[kern - 1] * x_cur;
        for (int k = 0; k < kern - 1; ++k) {
            int offset = hist - (kern - 1 - k) * dil;
            acc = fmaf(w[k], ring[offset], acc);
        }
        float cout = fast_silu(acc);
        size_t idx = (size_t)t * hc_dim + ch;
        hidden[idx] += gated[idx] + cout;

        for (int h = 0; h < hist - 1; ++h) ring[h] = ring[h + 1];
        ring[hist - 1] = x_cur;
    }

    for (int h = 0; h < hist; ++h) st[h] = ring[h];
}

extern "C" __global__ void ple_conv_rollback_kernel(
    const float* __restrict__ conv_state_snap,
    const float* __restrict__ normed,
    float* __restrict__ conv_state,
    int hc_dim,
    int hist,
    int n_accept)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    const float* sn = conv_state_snap + (size_t)ch * hist;
    float* st = conv_state + (size_t)ch * hist;
    float ring[16];
    for (int h = 0; h < hist; ++h) ring[h] = sn[h];
    for (int t = 0; t < n_accept; ++t) {
        float x_cur = normed[(size_t)t * hc_dim + ch];
        for (int h = 0; h < hist - 1; ++h) ring[h] = ring[h + 1];
        ring[hist - 1] = x_cur;
    }
    for (int h = 0; h < hist; ++h) st[h] = ring[h];
}
)CUDA";

static const char* kCudaKernelsPart3 = R"CUDA(
extern "C" __global__ void gdn_conv_silu_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_state_snap,
    float* __restrict__ qkvz_snap,
    float* __restrict__ qkv_out,
    int qkvz_stride,
    int conv_channels,
    int kern,
    int B,
    int save_snap)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_channels) return;
    int hist = kern - 1;
    float* st = conv_state + (size_t)ch * hist;

    if (save_snap) {
        float* sn = conv_state_snap + (size_t)ch * hist;
        for (int h = 0; h < hist; ++h) sn[h] = st[h];
    }

    float w0 = conv_w[(size_t)ch * 4 + 0];
    float w1 = conv_w[(size_t)ch * 4 + 1];
    float w2 = conv_w[(size_t)ch * 4 + 2];
    float w3 = conv_w[(size_t)ch * 4 + 3];

    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < B; ++t) {
        float x = qkvz[(size_t)t * qkvz_stride + ch];
        if (save_snap) qkvz_snap[(size_t)t * conv_channels + ch] = x;
        float c = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        qkv_out[(size_t)t * conv_channels + ch] = fast_silu(c);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

extern "C" __global__ void gdn_conv_rollback_kernel(
    const float* __restrict__ conv_state_snap,
    const float* __restrict__ qkvz_saved,
    float* __restrict__ conv_state,
    int conv_channels,
    int n_accept)
{
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_channels) return;
    const float* sn = conv_state_snap + (size_t)ch * 3;
    float* st = conv_state + (size_t)ch * 3;
    float s0 = sn[0], s1 = sn[1], s2 = sn[2];
    for (int t = 0; t < n_accept; ++t) {
        float x = qkvz_saved[(size_t)t * conv_channels + ch];
        s0 = s1; s1 = s2; s2 = x;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

extern "C" __global__ void gdn_l2_norm_qk_kernel(
    float* __restrict__ qkv_out,
    int conv_channels,
    int head_dim,
    int n_qk_heads,
    int B,
    float eps)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    float* vec = qkv_out + (size_t)b * conv_channels + (size_t)h * head_dim;

    float v = vec[tid];
    float sq = v * v;
    __shared__ float ssum[4];
    float ws = warp_reduce_sum(sq);
    if ((tid & 31) == 0) ssum[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = ssum[0] + ssum[1] + ssum[2] + ssum[3];
        ssum[0] = 1.0f / fmaxf(sqrtf(tot), eps);
    }
    __syncthreads();
    vec[tid] = v * ssum[0];
}

extern "C" __global__ __launch_bounds__(512, 1) void gdn_delta_recurrence_kernel(
    const float* __restrict__ qkv_normed,
    const float* __restrict__ qkvz_raw,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_all,
    float* __restrict__ state_snap,
    float* __restrict__ replay_kv,
    float* __restrict__ replay_gb,
    float* __restrict__ out_all,
    int conv_channels,
    int qkvz_stride,
    int n_k_heads,
    int n_v_heads,
    int S,
    int B,
    float eps,
    int save_snap)
{
    int hv = blockIdx.x;
    int tid = threadIdx.x;
    int j = tid & 127;
    int p = tid >> 7;
    int i0 = p * 32;
    int hk = hv % n_k_heads;

    float* M = state_all + (size_t)hv * S * S;
    float m[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) m[r] = M[(i0 + r) * 128 + j];

    if (save_snap) {
        float* Msnap = state_snap + (size_t)hv * S * S;
        #pragma unroll
        for (int r = 0; r < 32; ++r) Msnap[(i0 + r) * 128 + j] = m[r];
    }

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_kv[4][128];
    __shared__ float sh_out[4][128];
    __shared__ float sh_red[4];
    __shared__ float sh_gb[2];

    const float scale_q = rsqrtf((float)S);
    const float a_val = ssm_a[hv];
    const float dt_val = ssm_dt[hv];
    const float w_norm = ssm_norm[j];

    for (int t = 0; t < B; ++t) {
        const float* q_ptr = qkv_normed + (size_t)t * conv_channels + (size_t)hk * S;
        const float* k_ptr = qkv_normed + (size_t)t * conv_channels + (size_t)(n_k_heads + hk) * S;
        const float* v_ptr = qkv_normed + (size_t)t * conv_channels + (size_t)(2 * n_k_heads + hv) * S;
        const float* z_ptr = qkvz_raw + (size_t)t * qkvz_stride + conv_channels + (size_t)hv * S;

        if (tid == 0) {
            float beta_raw = ba[(size_t)t * (2 * n_v_heads) + hv];
            float alpha_raw = ba[(size_t)t * (2 * n_v_heads) + n_v_heads + hv];
            float g_e = expf(fast_softplus(alpha_raw + dt_val) * a_val);
            float b_v = fast_sigmoid(beta_raw);
            sh_gb[0] = g_e;
            sh_gb[1] = b_v;
            if (save_snap) {
                replay_gb[((size_t)t * n_v_heads + hv) * 2 + 0] = g_e;
                replay_gb[((size_t)t * n_v_heads + hv) * 2 + 1] = b_v;
            }
        }
        if (p == 0) {
            float qv = q_ptr[j];
            float kv = k_ptr[j];
            float vv = v_ptr[j];
            float wq = warp_reduce_sum(qv * qv);
            float wk = warp_reduce_sum(kv * kv);
            if ((j & 31) == 0) {
                sh_kv[0][j >> 5] = wq;
                sh_kv[1][j >> 5] = wk;
            }
            sh_q[j] = qv;
            sh_k[j] = kv;
            sh_v[j] = vv;
        }
        __syncthreads();

        if (tid == 0) {
            float tq = sh_kv[0][0] + sh_kv[0][1] + sh_kv[0][2] + sh_kv[0][3];
            float tk = sh_kv[1][0] + sh_kv[1][1] + sh_kv[1][2] + sh_kv[1][3];
            sh_red[0] = 1.0f / fmaxf(sqrtf(tq), eps);
            sh_red[1] = 1.0f / fmaxf(sqrtf(tk), eps);
        }
        __syncthreads();

        if (p == 0) {
            float qn = sh_q[j] * sh_red[0];
            float kn = sh_k[j] * sh_red[1];
            sh_q[j] = qn;
            sh_k[j] = kn;
            if (save_snap) {
                replay_kv[((size_t)t * n_v_heads + hv) * (2 * S) + j] = kn;
                replay_kv[((size_t)t * n_v_heads + hv) * (2 * S) + S + j] = sh_v[j];
            }
        }
        __syncthreads();

        float g_exp = sh_gb[0];
        float beta_v = sh_gb[1];

        float kv_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) kv_p = fmaf(m[r], sh_k[i0 + r], kv_p);
        sh_kv[p][j] = kv_p;
        __syncthreads();

        float kv_mem = (sh_kv[0][j] + sh_kv[1][j] + sh_kv[2][j] + sh_kv[3][j]) * g_exp;
        float delta_j = (sh_v[j] - kv_mem) * beta_v;

        float out_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float s_new = fmaf(m[r], g_exp, sh_k[i0 + r] * delta_j);
            m[r] = s_new;
            out_p = fmaf(s_new, sh_q[i0 + r], out_p);
        }
        sh_out[p][j] = out_p;
        __syncthreads();

        float out_j = 0.0f;
        if (p == 0) {
            out_j = (sh_out[0][j] + sh_out[1][j] + sh_out[2][j] + sh_out[3][j]) * scale_q;
            float ws = warp_reduce_sum(out_j * out_j);
            if ((j & 31) == 0) sh_red[j >> 5] = ws;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3];
            sh_red[0] = rsqrtf(tot / (float)S + eps);
        }
        __syncthreads();
        if (p == 0) {
            float normed = out_j * sh_red[0] * w_norm;
            float gated = normed * fast_sigmoid(z_ptr[j]);
            out_all[(size_t)t * (n_v_heads * S) + (size_t)hv * S + j] = gated;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) M[(i0 + r) * 128 + j] = m[r];
}

extern "C" __global__ __launch_bounds__(512, 1) void gdn_rollback_replay_kernel(
    const float* __restrict__ state_snap,
    const float* __restrict__ replay_kv,
    const float* __restrict__ replay_gb,
    float* __restrict__ state_all,
    int n_v_heads,
    int S,
    int n_accept)
{
    int hv = blockIdx.x;
    int tid = threadIdx.x;
    int j = tid & 127;
    int p = tid >> 7;
    int i0 = p * 32;

    const float* Msnap = state_snap + (size_t)hv * S * S;
    float* M = state_all + (size_t)hv * S * S;
    float m[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) m[r] = Msnap[(i0 + r) * 128 + j];

    __shared__ float sh_k[128];
    __shared__ float sh_v[128];
    __shared__ float sh_kv[4][128];

    for (int t = 0; t < n_accept; ++t) {
        const float* kv_ptr = replay_kv + ((size_t)t * n_v_heads + hv) * (2 * S);
        float g_exp = replay_gb[((size_t)t * n_v_heads + hv) * 2 + 0];
        float beta_v = replay_gb[((size_t)t * n_v_heads + hv) * 2 + 1];
        if (p == 0) {
            sh_k[j] = kv_ptr[j];
            sh_v[j] = kv_ptr[S + j];
        }
        __syncthreads();

        float kv_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) kv_p = fmaf(m[r], sh_k[i0 + r], kv_p);
        sh_kv[p][j] = kv_p;
        __syncthreads();

        float kv_mem = (sh_kv[0][j] + sh_kv[1][j] + sh_kv[2][j] + sh_kv[3][j]) * g_exp;
        float delta_j = (sh_v[j] - kv_mem) * beta_v;
        #pragma unroll
        for (int r = 0; r < 32; ++r) m[r] = fmaf(m[r], g_exp, sh_k[i0 + r] * delta_j);
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) M[(i0 + r) * 128 + j] = m[r];
}
)CUDA";

static const char* kCudaKernelsPart4 = R"CUDA(
extern "C" __global__ void attn_q_norm_rope_split_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int n_head,
    int head_dim,
    int rope_dim,
    float freq_base,
    float eps,
    int pos0,
    int B)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;

    const float* q_in = q_full + ((size_t)b * n_head + h) * (2 * head_dim);
    const float* g_in = q_in + head_dim;
    float* g_dst = gate_out + ((size_t)b * n_head + h) * head_dim;
    float* q_dst = q_out + ((size_t)b * n_head + h) * head_dim;

    float v = q_in[tid];
    g_dst[tid] = g_in[tid];

    __shared__ float ssum[8];
    __shared__ float sh_q[256];
    float ws = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) ssum[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    sh_q[tid] = v * ssum[0] * q_norm_w[tid];
    __syncthreads();

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float pos = (float)(pos0 + b);
        float theta = pos * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
        float cs = cosf(theta);
        float sn = sinf(theta);
        float x0 = sh_q[tid];
        float x1 = sh_q[tid + half_r];
        q_dst[tid]          = x0 * cs - x1 * sn;
        q_dst[tid + half_r] = x0 * sn + x1 * cs;
    } else if (tid >= rope_dim) {
        q_dst[tid] = sh_q[tid];
    }
}

extern "C" __global__ void attn_k_norm_rope_store_kv_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int n_head_kv,
    int head_dim,
    int rope_dim,
    float freq_base,
    float eps,
    int pos0,
    int max_ctx,
    int B)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = pos0 + b;
    if (pos >= max_ctx) return;

    const float* ks = k_in + ((size_t)b * n_head_kv + h) * head_dim;
    const float* vs = v_in + ((size_t)b * n_head_kv + h) * head_dim;
    uint16_t* kd = k_cache + ((size_t)pos * n_head_kv + h) * head_dim;
    uint16_t* vd = v_cache + ((size_t)pos * n_head_kv + h) * head_dim;

    vd[tid] = float_to_half(vs[tid]);

    float v = ks[tid];
    __shared__ float ssum[8];
    __shared__ float sh_k[256];
    float ws = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) ssum[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    sh_k[tid] = v * ssum[0] * k_norm_w[tid];
    __syncthreads();

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float fpos = (float)pos;
        float theta = fpos * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
        float cs = cosf(theta);
        float sn = sinf(theta);
        float x0 = sh_k[tid];
        float x1 = sh_k[tid + half_r];
        kd[tid]          = float_to_half(x0 * cs - x1 * sn);
        kd[tid + half_r] = float_to_half(x0 * sn + x1 * cs);
    } else if (tid >= rope_dim) {
        kd[tid] = float_to_half(sh_k[tid]);
    }
}

extern "C" __global__ void qsa_store_idx_k_and_pool_kernel(
    const float* __restrict__ k_raw_in,
    const float* __restrict__ idx_k_norm,
    uint16_t* __restrict__ idx_k_raw_cache,
    uint16_t* __restrict__ idx_k_pool_cache,
    int idx_dim,
    int rope_dim,
    float freq_base,
    float eps,
    int pos0,
    int kpool,
    int B)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos0 + b;

    const float* src = k_raw_in + (size_t)b * idx_dim;
    uint16_t* raw_dst = idx_k_raw_cache + (size_t)pos * idx_dim;
    raw_dst[tid] = float_to_half(src[tid]);
    __threadfence();

    if ((pos % kpool) == (kpool - 1)) {
        int block_id = pos / kpool;
        int first_pos = block_id * kpool;
        float avg = 0.0f;
        for (int m = 0; m < kpool; ++m) {
            int mp = first_pos + m;
            float mv = (mp >= pos0 && mp <= pos)
                ? k_raw_in[(size_t)(mp - pos0) * idx_dim + tid]
                : half_to_float(idx_k_raw_cache[(size_t)mp * idx_dim + tid]);
            avg += mv;
        }
        avg /= (float)kpool;

        __shared__ float ssum[4];
        __shared__ float sh_k[128];
        float ws = warp_reduce_sum(avg * avg);
        if ((tid & 31) == 0) ssum[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = ssum[0] + ssum[1] + ssum[2] + ssum[3];
            ssum[0] = rsqrtf(tot / (float)idx_dim + eps);
        }
        __syncthreads();
        sh_k[tid] = avg * ssum[0] * idx_k_norm[tid];
        __syncthreads();

        uint16_t* pool_dst = idx_k_pool_cache + (size_t)block_id * idx_dim;
        int half_r = rope_dim >> 1;
        if (tid < half_r) {
            float theta = (float)first_pos * powf(freq_base, -2.0f * (float)tid / (float)rope_dim);
            float cs = cosf(theta);
            float sn = sinf(theta);
            float x0 = sh_k[tid];
            float x1 = sh_k[tid + half_r];
            pool_dst[tid]          = float_to_half(x0 * cs - x1 * sn);
            pool_dst[tid + half_r] = float_to_half(x0 * sn + x1 * cs);
        } else if (tid >= rope_dim) {
            pool_dst[tid] = float_to_half(sh_k[tid]);
        }
    }
}

extern "C" __global__ void qsa_score_pools_kernel(
    const float* __restrict__ q_raw,
    const float* __restrict__ q_norm_w,
    const uint16_t* __restrict__ idx_k_pool_cache,
    float* __restrict__ pool_scores,
    int n_idx_head,
    int idx_dim,
    int rope_dim,
    float freq_base,
    float eps,
    int pos0,
    int kpool,
    int max_pools,
    int B)
{
    int p = blockIdx.x * blockDim.y + threadIdx.y;
    int b = blockIdx.y;
    int lane = threadIdx.x;
    int pos = pos0 + b;
    int n_full = (pos + 1) / kpool;
    if (p >= max_pools) return;
    if (p >= n_full) {
        if (lane == 0) pool_scores[(size_t)b * max_pools + p] = -1e30f;
        return;
    }

    const uint16_t* kp = idx_k_pool_cache + (size_t)p * idx_dim;
    float k_reg[4];
    for (int r = 0; r < 4; ++r) k_reg[r] = half_to_float(kp[lane + r * 32]);

    float total_score = 0.0f;
    float inv_sqrt_d = rsqrtf((float)idx_dim);
    int half_r = rope_dim >> 1;

    for (int h = 0; h < n_idx_head; ++h) {
        const float* qs = q_raw + ((size_t)b * n_idx_head + h) * idx_dim;
        float q_reg[4];
        float sq = 0.0f;
        for (int r = 0; r < 4; ++r) {
            float v = qs[lane + r * 32];
            q_reg[r] = v;
            sq = fmaf(v, v, sq);
        }
        float tot = warp_reduce_sum(sq);
        tot = __shfl_sync(0xFFFFFFFFu, tot, 0);
        float inv_rms = rsqrtf(tot / (float)idx_dim + eps);
        for (int r = 0; r < 4; ++r) q_reg[r] = q_reg[r] * inv_rms * q_norm_w[lane + r * 32];
        float theta = (float)pos * powf(freq_base, -2.0f * (float)lane / (float)rope_dim);
        float cs = cosf(theta);
        float sn = sinf(theta);
        float x0 = q_reg[0], x1 = q_reg[1];
        if (lane < half_r) {
            q_reg[0] = x0 * cs - x1 * sn;
            q_reg[1] = x0 * sn + x1 * cs;
        }
        float dot = 0.0f;
        for (int r = 0; r < 4; ++r) dot = fmaf(q_reg[r], k_reg[r], dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) total_score += fmaxf(dot, 0.0f) * inv_sqrt_d;
    }
    if (lane == 0) pool_scores[(size_t)b * max_pools + p] = total_score;
}

extern "C" __global__ void qsa_select_topk_pools_kernel(
    const float* __restrict__ pool_scores,
    uint8_t* __restrict__ pool_keep_mask,
    int max_pools,
    int top_n_pools,
    int pos0,
    int kpool,
    int B)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int pos = pos0 + b;
    int n_full = (pos + 1) / kpool;
    uint8_t* mask = pool_keep_mask + (size_t)b * max_pools;
    const float* scores = pool_scores + (size_t)b * max_pools;

    if (n_full <= top_n_pools) {
        for (int p = tid; p < max_pools; p += blockDim.x) mask[p] = (p < n_full) ? 1 : 0;
        return;
    }

    __shared__ float s_min, s_max;
    float lmin = 1e30f, lmax = -1e30f;
    for (int p = tid; p < n_full; p += blockDim.x) {
        float v = scores[p];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    __shared__ float rmin[8], rmax[8];
    float wmax = warp_reduce_max(lmax);
    float wmin = -warp_reduce_max(-lmin);
    if ((tid & 31) == 0) { rmin[tid >> 5] = wmin; rmax[tid >> 5] = wmax; }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { mn = fminf(mn, rmin[w]); mx = fmaxf(mx, rmax[w]); }
        s_min = mn; s_max = mx;
    }
    __syncthreads();

    float lo = s_min, hi = s_max;
    __shared__ int s_cnt;
    for (int iter = 0; iter < 18; ++iter) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int p = tid; p < n_full; p += blockDim.x) {
            if (scores[p] >= mid) ++cnt;
        }
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        atomicAdd(&s_cnt, cnt);
        __syncthreads();
        if (s_cnt >= top_n_pools) lo = mid;
        else hi = mid;
    }
    float thresh = lo;
    for (int p = tid; p < max_pools; p += blockDim.x) {
        mask[p] = (p < n_full && scores[p] >= thresh) ? 1 : 0;
    }
}

extern "C" __global__ void gqa_attn_gated_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint8_t* __restrict__ pool_keep_mask,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos0,
    int kpool,
    int max_pools,
    int use_qsa_mask,
    int B)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;

    int kv_h = h / (n_head / n_head_kv);
    int seq_len = pos0 + b + 1;
    int n_full_pools = seq_len / kpool;
    int tail_start = n_full_pools * kpool;

    const float* q_ptr = q_in + ((size_t)b * n_head + h) * head_dim;
    const float* g_ptr = gate_in + ((size_t)b * n_head + h) * head_dim;
    const uint8_t* mask = use_qsa_mask ? (pool_keep_mask + (size_t)b * max_pools) : nullptr;

    float q0 = q_ptr[tid];
    float q1 = q_ptr[tid + 128];
    float scale = rsqrtf((float)head_dim);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    __shared__ float s_dot[4];

    for (int p = 0; p < seq_len; ++p) {
        if (use_qsa_mask && p < tail_start) {
            if (!mask[p / kpool]) continue;
        }
        const uint16_t* kp = k_cache + ((size_t)p * n_head_kv + kv_h) * head_dim;
        float k0 = half_to_float(kp[tid]);
        float k1 = half_to_float(kp[tid + 128]);
        float partial = fmaf(q0, k0, q1 * k1);
        float wd = warp_reduce_sum(partial);
        if ((tid & 31) == 0) s_dot[tid >> 5] = wd;
        __syncthreads();
        if (tid == 0) s_dot[0] = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();
        float score = s_dot[0];

        float new_max = fmaxf(m_max, score);
        float alpha = __expf(m_max - new_max);
        float w = __expf(score - new_max);
        l_sum = l_sum * alpha + w;

        const uint16_t* vp = v_cache + ((size_t)p * n_head_kv + kv_h) * head_dim;
        float v0 = half_to_float(vp[tid]);
        float v1 = half_to_float(vp[tid + 128]);
        o0 = fmaf(o0, alpha, w * v0);
        o1 = fmaf(o1, alpha, w * v1);
        m_max = new_max;
    }

    float inv_l = 1.0f / l_sum;
    float* dst = out + ((size_t)b * n_head + h) * head_dim;
    dst[tid]       = (o0 * inv_l) * fast_sigmoid(g_ptr[tid]);
    dst[tid + 128] = (o1 * inv_l) * fast_sigmoid(g_ptr[tid + 128]);
}
)CUDA";

static const char* kCudaKernelsPart5 = R"CUDA(
extern "C" __global__ void moe_router_topk_signal_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ x_cur,
    const GpuQ8K* __restrict__ x_q8,
    const float* __restrict__ shexp_gate_w,
    int32_t* __restrict__ d_topk_ids,
    float* __restrict__ d_topk_w,
    float* __restrict__ d_shexp_gate,
    GpuQ8K* __restrict__ h_xq8_mailbox,
    int32_t* __restrict__ h_ids_mailbox,
    float* __restrict__ h_w_mailbox,
    volatile int32_t* __restrict__ h_flag,
    int n_expert,
    int n_used,
    int n_embd,
    int B,
    int seq_id,
    int signal_host)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;

    const float* xb = x_cur + (size_t)b * n_embd;
    float sg_dot = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        sg_dot = fmaf(xb[i], shexp_gate_w[i], sg_dot);
    }
    if (signal_host) {
        int nb = n_embd >> 8;
        int n_u4 = (nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)(x_q8 + (size_t)b * nb);
        uint4* dst4 = (uint4*)(h_xq8_mailbox + (size_t)b * nb);
        for (int i = tid; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
    }

    __shared__ float s_sg[8];
    __shared__ int s_si[8];
    float wsg = warp_reduce_sum(sg_dot);
    if ((tid & 31) == 0) s_sg[tid >> 5] = wsg;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_sg[w];
        d_shexp_gate[b] = fast_sigmoid(tot);
    }

    const float* lg = router_logits + (size_t)b * n_expert;
    float lv = (tid < n_expert) ? lg[tid] : -1e30f;

    float wmx = warp_reduce_max(lv);
    if ((tid & 31) == 0) s_sg[tid >> 5] = wmx;
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int w = 0; w < 8; ++w) mx = fmaxf(mx, s_sg[w]);
        s_sg[0] = mx;
    }
    __syncthreads();
    float ex = (tid < n_expert) ? expf(lv - s_sg[0]) : 0.0f;
    float wsum = warp_reduce_sum(ex);
    if ((tid & 31) == 0) s_sg[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float sm = 0.0f;
        for (int w = 0; w < 8; ++w) sm += s_sg[w];
        s_sg[0] = 1.0f / sm;
    }
    __syncthreads();

    float p = (tid < n_expert) ? (ex * s_sg[0]) : -2.0f;
    __shared__ int32_t s_top_ids[8];
    __shared__ float s_top_w[8];

    int warp = tid >> 5;
    int lane = tid & 31;
    for (int k = 0; k < n_used; ++k) {
        float bv = p;
        int bi = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_sg[warp] = bv;
            s_si[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -3.0f;
            int gi = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_sg[w] > gv || (s_sg[w] == gv && s_si[w] < gi)) {
                    gv = s_sg[w];
                    gi = s_si[w];
                }
            }
            s_top_ids[k] = gi;
            s_top_w[k] = gv;
        }
        __syncthreads();
        if (tid == s_top_ids[k]) p = -2.0f;
    }

    if (tid == 0) {
        float sum_top = 0.0f;
        for (int k = 0; k < n_used; ++k) sum_top += s_top_w[k];
        float inv_top = 1.0f / fmaxf(sum_top, 1e-20f);
        for (int k = 0; k < n_used; ++k) {
            float nw = s_top_w[k] * inv_top;
            d_topk_ids[b * n_used + k] = s_top_ids[k];
            d_topk_w[b * n_used + k] = nw;
            if (signal_host) {
                h_ids_mailbox[b * n_used + k] = s_top_ids[k];
                h_w_mailbox[b * n_used + k] = nw;
            }
        }
    }

    if (signal_host == 1 && B == 1) {
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            *h_flag = seq_id;
        }
    }
}

extern "C" __global__ void moe_router_signal_only_kernel(
    volatile int32_t* __restrict__ h_flag,
    int seq_id)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *h_flag = seq_id;
    }
}

extern "C" __global__ void gpu_moe_gu_b2_kernel(
    const uint8_t* __restrict__ exp_gate_pool,
    const uint8_t* __restrict__ exp_up_pool,
    const uint8_t* __restrict__ shexp_gate,
    const uint8_t* __restrict__ shexp_up,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const GpuQ8K* __restrict__ x_q8,
    float* __restrict__ inter_out,
    int n_embd,
    int n_ff,
    int n_used)
{
    int k = blockIdx.y;
    int b = blockIdx.z;
    if (k == n_used && b > 0) return;

    int slot = -1;
    int k1_match = -1;
    if (k < n_used) {
        int e = topk_ids[b * n_used + k];
        slot = gpu_slot_map[e];
        if (slot < 0) return;
        if (b == 1) {
            for (int k0 = 0; k0 < n_used; ++k0) {
                if (topk_ids[k0] == e) return;
            }
        } else {
            for (int kk = 0; kk < n_used; ++kk) {
                if (topk_ids[n_used + kk] == e) { k1_match = kk; break; }
            }
        }
    }

    const int nb = n_embd >> 8;
    const int need_both = (k == n_used || k1_match >= 0) ? 1 : 0;
    __shared__ GpuQ8K s_X[16];
    if (need_both) {
        int n_u4 = (2 * nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)x_q8;
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        int n_u4 = (nb * (int)sizeof(GpuQ8K)) >> 4;
        const uint4* src4 = (const uint4*)(x_q8 + (size_t)b * nb);
        uint4* dst4 = (uint4*)s_X;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) dst4[i] = src4[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= n_ff) return;

    const size_t row_bytes = (size_t)nb * 144;
    const size_t exp_stride = (size_t)n_ff * row_bytes;
    const uint8_t* g_row = (k == n_used) ? (shexp_gate + (size_t)row * row_bytes)
                                         : (exp_gate_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes);
    const uint8_t* u_row = (k == n_used) ? (shexp_up + (size_t)row * row_bytes)
                                         : (exp_up_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes);

    if (need_both) {
        float g0, g1, u0, u1;
        q4k_row_dot_2_16(g_row, s_X, s_X + nb, nb, l16, g0, g1);
        q4k_row_dot_2_16(u_row, s_X, s_X + nb, nb, l16, u0, u1);
        float gv0 = halfwarp_reduce_sum(g0), uv0 = halfwarp_reduce_sum(u0);
        float gv1 = halfwarp_reduce_sum(g1), uv1 = halfwarp_reduce_sum(u1);
        if (l16 == 0) {
            int k1_out = (k == n_used) ? n_used : k1_match;
            inter_out[(size_t)k * n_ff + row] = fast_silu(gv0) * uv0;
            inter_out[(size_t)((n_used + 1) + k1_out) * n_ff + row] = fast_silu(gv1) * uv1;
        }
    } else {
        float gv = halfwarp_reduce_sum(q4k_row_dot_b1_16(g_row, s_X, nb, l16));
        float uv = halfwarp_reduce_sum(q4k_row_dot_b1_16(u_row, s_X, nb, l16));
        if (l16 == 0) {
            inter_out[((size_t)b * (n_used + 1) + k) * n_ff + row] = fast_silu(gv) * uv;
        }
    }
}

template <int IS_Q6>
__device__ __forceinline__ void gpu_moe_dn_b2_impl(
    const uint8_t* __restrict__ exp_down_pool,
    const uint8_t* __restrict__ shexp_down,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const GpuQ8K* __restrict__ inter_q8,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int n_used)
{
    __shared__ int s_slot[16];
    __shared__ int s_i0[16];
    __shared__ int s_i1[16];
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ int s_cnt;

    if (threadIdx.x == 0) {
        int cnt = 0;
        for (int k = 0; k < n_used; ++k) {
            int e = topk_ids[k];
            int sl = gpu_slot_map[e];
            if (sl < 0) continue;
            s_slot[cnt] = sl;
            s_i0[cnt] = k;
            s_w0[cnt] = topk_w[k];
            s_i1[cnt] = -1;
            s_w1[cnt] = 0.0f;
            for (int k1 = 0; k1 < n_used; ++k1) {
                if (topk_ids[n_used + k1] == e) {
                    s_i1[cnt] = (n_used + 1) + k1;
                    s_w1[cnt] = topk_w[n_used + k1];
                    break;
                }
            }
            ++cnt;
        }
        for (int k1 = 0; k1 < n_used; ++k1) {
            int e = topk_ids[n_used + k1];
            int sl = gpu_slot_map[e];
            if (sl < 0) continue;
            int dup = 0;
            for (int k0 = 0; k0 < n_used; ++k0) {
                if (topk_ids[k0] == e) { dup = 1; break; }
            }
            if (dup) continue;
            s_slot[cnt] = sl;
            s_i0[cnt] = -1;
            s_w0[cnt] = 0.0f;
            s_i1[cnt] = (n_used + 1) + k1;
            s_w1[cnt] = topk_w[n_used + k1];
            ++cnt;
        }
        s_cnt = cnt;
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 16 + hw;
    if (row >= n_embd) return;

    const int nb = n_ff >> 8;
    const GpuQ8K* iq_src = inter_q8;
    const size_t blk_bytes = IS_Q6 ? 210 : 144;
    const size_t row_bytes = (size_t)nb * blk_bytes;
    const size_t exp_stride = (size_t)n_embd * row_bytes;

    float tot0 = 0.0f, tot1 = 0.0f;
    const uint8_t* sd_row = shexp_down + (size_t)row * row_bytes;
    const GpuQ8K* sh0 = iq_src + (size_t)n_used * nb;
    const GpuQ8K* sh1 = iq_src + (size_t)((n_used + 1) + n_used) * nb;
    float sv0, sv1;
    if (IS_Q6) q6k_row_dot_2_16_even(sd_row, sh0, sh1, nb, l16, sv0, sv1);
    else       q4k_row_dot_2_16(sd_row, sh0, sh1, nb, l16, sv0, sv1);
    tot0 = fmaf(shexp_gate[0], sv0, tot0);
    tot1 = fmaf(shexp_gate[1], sv1, tot1);

    int cnt = s_cnt;
    for (int u = 0; u < cnt; ++u) {
        const uint8_t* d_row = exp_down_pool + (size_t)s_slot[u] * exp_stride + (size_t)row * row_bytes;
        int i0 = s_i0[u];
        int i1 = s_i1[u];
        if (i0 >= 0 && i1 >= 0) {
            float v0, v1;
            if (IS_Q6) q6k_row_dot_2_16_even(d_row, iq_src + (size_t)i0 * nb, iq_src + (size_t)i1 * nb, nb, l16, v0, v1);
            else       q4k_row_dot_2_16(d_row, iq_src + (size_t)i0 * nb, iq_src + (size_t)i1 * nb, nb, l16, v0, v1);
            tot0 = fmaf(s_w0[u], v0, tot0);
            tot1 = fmaf(s_w1[u], v1, tot1);
        } else if (i0 >= 0) {
            float v0 = IS_Q6 ? q6k_row_dot_b1_16_even(d_row, iq_src + (size_t)i0 * nb, nb, l16)
                             : q4k_row_dot_b1_16(d_row, iq_src + (size_t)i0 * nb, nb, l16);
            tot0 = fmaf(s_w0[u], v0, tot0);
        } else {
            float v1 = IS_Q6 ? q6k_row_dot_b1_16_even(d_row, iq_src + (size_t)i1 * nb, nb, l16)
                             : q4k_row_dot_b1_16(d_row, iq_src + (size_t)i1 * nb, nb, l16);
            tot1 = fmaf(s_w1[u], v1, tot1);
        }
    }

    float s0 = halfwarp_reduce_sum(tot0);
    float s1 = halfwarp_reduce_sum(tot1);
    if (l16 == 0) {
        out[row] = s0;
        out[n_embd + row] = s1;
    }
}

extern "C" __global__ void gpu_moe_dn_b2_q4k_kernel(
    const uint8_t* __restrict__ exp_down_pool,
    const uint8_t* __restrict__ shexp_down,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const GpuQ8K* __restrict__ inter_q8,
    float* __restrict__ out,
    int n_embd, int n_ff, int n_used)
{
    gpu_moe_dn_b2_impl<0>(exp_down_pool, shexp_down, gpu_slot_map, topk_ids, topk_w, shexp_gate, inter_q8, out, n_embd, n_ff, n_used);
}

extern "C" __global__ void gpu_moe_dn_b2_q6k_kernel(
    const uint8_t* __restrict__ exp_down_pool,
    const uint8_t* __restrict__ shexp_down,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const GpuQ8K* __restrict__ inter_q8,
    float* __restrict__ out,
    int n_embd, int n_ff, int n_used)
{
    gpu_moe_dn_b2_impl<1>(exp_down_pool, shexp_down, gpu_slot_map, topk_ids, topk_w, shexp_gate, inter_q8, out, n_embd, n_ff, n_used);
}

extern "C" __global__ void gpu_moe_shexp_gate_up_silu_kernel(
    const uint8_t* __restrict__ exp_gate_pool,
    const uint8_t* __restrict__ exp_up_pool,
    const uint8_t* __restrict__ shexp_gate,
    const uint8_t* __restrict__ shexp_up,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const GpuQ8K* __restrict__ x_q8,
    float* __restrict__ inter_out,
    int n_embd,
    int n_ff,
    int n_used,
    int B)
{
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 8 + hw;
    int k = blockIdx.y;
    int b = blockIdx.z;
    if (row >= n_ff) return;

    const int nb = n_embd >> 8;
    const size_t row_bytes = (size_t)nb * 144;
    const size_t exp_stride = (size_t)n_ff * row_bytes;

    if (k == n_used) {
        if (b > 0) return;
        const uint8_t* g_row = shexp_gate + (size_t)row * row_bytes;
        const uint8_t* u_row = shexp_up   + (size_t)row * row_bytes;
        if (B == 1) {
            float gv = halfwarp_reduce_sum(q4k_row_dot_b1_16(g_row, x_q8, nb, l16));
            float uv = halfwarp_reduce_sum(q4k_row_dot_b1_16(u_row, x_q8, nb, l16));
            if (l16 == 0) inter_out[(size_t)n_used * n_ff + row] = fast_silu(gv) * uv;
            return;
        }
        if (B == 2) {
            float ga[2], ua[2];
            q4k_row_dot_bs_16<2>(g_row, x_q8, nb, l16, ga);
            q4k_row_dot_bs_16<2>(u_row, x_q8, nb, l16, ua);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                float gv = halfwarp_reduce_sum(ga[t]);
                float uv = halfwarp_reduce_sum(ua[t]);
                if (l16 == 0) inter_out[((size_t)t * (n_used + 1) + n_used) * n_ff + row] = fast_silu(gv) * uv;
            }
            return;
        }
        if (B == 3) {
            float ga[3], ua[3];
            q4k_row_dot_bs_16<3>(g_row, x_q8, nb, l16, ga);
            q4k_row_dot_bs_16<3>(u_row, x_q8, nb, l16, ua);
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                float gv = halfwarp_reduce_sum(ga[t]);
                float uv = halfwarp_reduce_sum(ua[t]);
                if (l16 == 0) inter_out[((size_t)t * (n_used + 1) + n_used) * n_ff + row] = fast_silu(gv) * uv;
            }
            return;
        }
        if (B == 4) {
            float ga[4], ua[4];
            q4k_row_dot_bs_16<4>(g_row, x_q8, nb, l16, ga);
            q4k_row_dot_bs_16<4>(u_row, x_q8, nb, l16, ua);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float gv = halfwarp_reduce_sum(ga[t]);
                float uv = halfwarp_reduce_sum(ua[t]);
                if (l16 == 0) inter_out[((size_t)t * (n_used + 1) + n_used) * n_ff + row] = fast_silu(gv) * uv;
            }
            return;
        }
        for (int t = 0; t < B; ++t) {
            const GpuQ8K* xb = x_q8 + (size_t)t * nb;
            float gv = halfwarp_reduce_sum(q4k_row_dot_b1_16(g_row, xb, nb, l16));
            float uv = halfwarp_reduce_sum(q4k_row_dot_b1_16(u_row, xb, nb, l16));
            if (l16 == 0) inter_out[((size_t)t * (n_used + 1) + n_used) * n_ff + row] = fast_silu(gv) * uv;
        }
        return;
    }

    int e = topk_ids[b * n_used + k];
    int slot = gpu_slot_map[e];
    if (slot < 0) return;

    if (B == 2) {
        if (b == 1) {
            for (int k0 = 0; k0 < n_used; ++k0) {
                if (topk_ids[k0] == e) return;
            }
        } else {
            int k1 = -1;
            for (int kk = 0; kk < n_used; ++kk) {
                if (topk_ids[n_used + kk] == e) { k1 = kk; break; }
            }
            if (k1 >= 0) {
                const uint8_t* g_row = exp_gate_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes;
                const uint8_t* u_row = exp_up_pool   + (size_t)slot * exp_stride + (size_t)row * row_bytes;
                float ga[2], ua[2];
                q4k_row_dot_bs_16<2>(g_row, x_q8, nb, l16, ga);
                q4k_row_dot_bs_16<2>(u_row, x_q8, nb, l16, ua);
                float gv0 = halfwarp_reduce_sum(ga[0]), uv0 = halfwarp_reduce_sum(ua[0]);
                float gv1 = halfwarp_reduce_sum(ga[1]), uv1 = halfwarp_reduce_sum(ua[1]);
                if (l16 == 0) {
                    inter_out[(size_t)k * n_ff + row] = fast_silu(gv0) * uv0;
                    inter_out[(size_t)((n_used + 1) + k1) * n_ff + row] = fast_silu(gv1) * uv1;
                }
                return;
            }
        }
    }

    const uint8_t* g_row = exp_gate_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes;
    const uint8_t* u_row = exp_up_pool   + (size_t)slot * exp_stride + (size_t)row * row_bytes;
    const GpuQ8K* xb = x_q8 + (size_t)b * nb;
    float gv = halfwarp_reduce_sum(q4k_row_dot_b1_16(g_row, xb, nb, l16));
    float uv = halfwarp_reduce_sum(q4k_row_dot_b1_16(u_row, xb, nb, l16));
    if (l16 == 0) {
        inter_out[((size_t)b * (n_used + 1) + k) * n_ff + row] = fast_silu(gv) * uv;
    }
}

extern "C" __global__ void gpu_moe_quant_active_kernel(
    const float* __restrict__ inter_in,
    GpuQ8K* __restrict__ inter_q8,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    int n_ff,
    int n_used)
{
    int blk = blockIdx.x;
    int k = blockIdx.y;
    int b = blockIdx.z;
    if (k < n_used && gpu_slot_map[topk_ids[b * n_used + k]] < 0) return;
    int t = threadIdx.x;
    int nb = n_ff >> 8;
    int slot_idx = b * (n_used + 1) + k;
    float val = inter_in[(size_t)slot_idx * n_ff + (blk << 8) + t];
    quant_block_256(val, t, inter_q8 + (size_t)slot_idx * nb + blk);
}

extern "C" __global__ void gpu_moe_shexp_down_kernel(
    const uint8_t* __restrict__ exp_down_pool,
    const uint8_t* __restrict__ shexp_down,
    const int32_t* __restrict__ gpu_slot_map,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const GpuQ8K* __restrict__ inter_q8,
    float* __restrict__ out,
    int n_embd,
    int n_ff,
    int n_used,
    int is_q6,
    int B)
{
    int hw = threadIdx.x >> 4;
    int l16 = threadIdx.x & 15;
    int row = blockIdx.x * 8 + hw;
    int b = blockIdx.y;
    if (row >= n_embd) return;

    const int nb = n_ff >> 8;
    const size_t blk_bytes = is_q6 ? 210 : 144;
    const size_t row_bytes = (size_t)nb * blk_bytes;
    const size_t exp_stride = (size_t)n_embd * row_bytes;

    if (B == 2) {
        if (b > 0) return;
        float tot0 = 0.0f, tot1 = 0.0f;
        const uint8_t* sd_row = shexp_down + (size_t)row * row_bytes;
        const GpuQ8K* sh0 = inter_q8 + (size_t)n_used * nb;
        const GpuQ8K* sh1 = inter_q8 + (size_t)((n_used + 1) + n_used) * nb;
        float sv0, sv1;
        if (is_q6) q6k_row_dot_2_16(sd_row, sh0, sh1, nb, l16, sv0, sv1);
        else       q4k_row_dot_2_16(sd_row, sh0, sh1, nb, l16, sv0, sv1);
        tot0 = fmaf(shexp_gate[0], sv0, tot0);
        tot1 = fmaf(shexp_gate[1], sv1, tot1);

        for (int k = 0; k < n_used; ++k) {
            int e = topk_ids[k];
            int slot = gpu_slot_map[e];
            if (slot < 0) continue;
            const uint8_t* d_row = exp_down_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes;
            const GpuQ8K* xb0 = inter_q8 + (size_t)k * nb;
            int k1_match = -1;
            for (int k1 = 0; k1 < n_used; ++k1) {
                if (topk_ids[n_used + k1] == e) { k1_match = k1; break; }
            }
            if (k1_match >= 0) {
                const GpuQ8K* xb1 = inter_q8 + (size_t)((n_used + 1) + k1_match) * nb;
                float v0, v1;
                if (is_q6) q6k_row_dot_2_16(d_row, xb0, xb1, nb, l16, v0, v1);
                else       q4k_row_dot_2_16(d_row, xb0, xb1, nb, l16, v0, v1);
                tot0 = fmaf(topk_w[k], v0, tot0);
                tot1 = fmaf(topk_w[n_used + k1_match], v1, tot1);
            } else {
                float v0 = is_q6 ? q6k_row_dot_b1_16(d_row, xb0, nb, l16) : q4k_row_dot_b1_16(d_row, xb0, nb, l16);
                tot0 = fmaf(topk_w[k], v0, tot0);
            }
        }
        for (int k1 = 0; k1 < n_used; ++k1) {
            int e = topk_ids[n_used + k1];
            int slot = gpu_slot_map[e];
            if (slot < 0) continue;
            int dup = 0;
            for (int k0 = 0; k0 < n_used; ++k0) {
                if (topk_ids[k0] == e) { dup = 1; break; }
            }
            if (dup) continue;
            const uint8_t* d_row = exp_down_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes;
            const GpuQ8K* xb1 = inter_q8 + (size_t)((n_used + 1) + k1) * nb;
            float v1 = is_q6 ? q6k_row_dot_b1_16(d_row, xb1, nb, l16) : q4k_row_dot_b1_16(d_row, xb1, nb, l16);
            tot1 = fmaf(topk_w[n_used + k1], v1, tot1);
        }
        float s0 = halfwarp_reduce_sum(tot0);
        float s1 = halfwarp_reduce_sum(tot1);
        if (l16 == 0) {
            out[row] = s0;
            out[n_embd + row] = s1;
        }
        return;
    }

    float total = 0.0f;
    for (int k = 0; k <= n_used; ++k) {
        const uint8_t* d_row = nullptr;
        float wt = 0.0f;
        if (k < n_used) {
            int e = topk_ids[b * n_used + k];
            int slot = gpu_slot_map[e];
            if (slot < 0) continue;
            d_row = exp_down_pool + (size_t)slot * exp_stride + (size_t)row * row_bytes;
            wt = topk_w[b * n_used + k];
        } else {
            d_row = shexp_down + (size_t)row * row_bytes;
            wt = shexp_gate[b];
        }
        const GpuQ8K* xb = inter_q8 + ((size_t)b * (n_used + 1) + k) * nb;
        float v = is_q6 ? q6k_row_dot_b1_16(d_row, xb, nb, l16)
                        : q4k_row_dot_b1_16(d_row, xb, nb, l16);
        total = fmaf(wt, v, total);
    }

    float sum = halfwarp_reduce_sum(total);
    if (l16 == 0) out[(size_t)b * n_embd + row] = sum;
}

extern "C" __global__ void mtp_fuse_eh_kernel(
    const float* __restrict__ tok_embd,
    const float* __restrict__ h_trunk,
    const float* __restrict__ enorm_w,
    const float* __restrict__ hnorm_w,
    float* __restrict__ eh_out,
    int n_embd,
    int hc,
    int B,
    float eps)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int hc_dim = n_embd * hc;

    const float* e_src = tok_embd + (size_t)b * n_embd;
    const float* h_src = h_trunk + (size_t)b * hc_dim;

    float se = 0.0f, sh = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float ev = e_src[i];
        se = fmaf(ev, ev, se);
    }
    for (int i = tid; i < hc_dim; i += blockDim.x) {
        float hv = h_src[i];
        sh = fmaf(hv, hv, sh);
    }

    __shared__ float s1[8], s2[8];
    float wse = warp_reduce_sum(se);
    float wsh = warp_reduce_sum(sh);
    if ((tid & 31) == 0) { s1[tid >> 5] = wse; s2[tid >> 5] = wsh; }
    __syncthreads();
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) { te += s1[w]; th += s2[w]; }
        s1[0] = rsqrtf(te / (float)n_embd + eps);
        s2[0] = rsqrtf(th / (float)hc_dim + eps);
    }
    __syncthreads();
    float inv_e = s1[0];
    float inv_h = s2[0];

    for (int c = 0; c < hc; ++c) {
        float* dst = eh_out + ((size_t)b * hc + c) * (2 * n_embd);
        for (int i = tid; i < n_embd; i += blockDim.x) {
            dst[i] = e_src[i] * inv_e * enorm_w[i];
            int hi = c * n_embd + i;
            dst[n_embd + i] = h_src[hi] * inv_h * hnorm_w[hi];
        }
    }
}

extern "C" __global__ void argmax_f32_p1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs,
    int vocab)
{
    int chunk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int n_chunks = gridDim.x;
    const float* lg = logits + (size_t)b * vocab;
    int v4 = vocab >> 2;
    const float4* lg4 = (const float4*)lg;

    float best_v = -1e30f;
    int best_i = 0;
    int stride = n_chunks * blockDim.x;
    for (int i4 = chunk * blockDim.x + tid; i4 < v4; i4 += stride) {
        float4 f = lg4[i4];
        int base = i4 << 2;
        if (f.x > best_v) { best_v = f.x; best_i = base; }
        if (f.y > best_v) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v) { best_v = f.w; best_i = base + 3; }
    }
    if (chunk == 0) {
        for (int i = (v4 << 2) + tid; i < vocab; i += blockDim.x) {
            float v = lg[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_vals[(size_t)b * n_chunks + chunk] = sv[0];
        part_idxs[(size_t)b * n_chunks + chunk] = si[0];
    }
}

extern "C" __global__ void argmax_f32_p2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ out_ids,
    volatile int32_t* __restrict__ done_flag,
    int n_chunks,
    int B,
    int done_seq)
{
    int b = blockIdx.x;
    int lane = threadIdx.x;
    float v = (lane < n_chunks) ? part_vals[(size_t)b * n_chunks + lane] : -1e30f;
    int idx = (lane < n_chunks) ? part_idxs[(size_t)b * n_chunks + lane] : 0;

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
        if (ov > v) { v = ov; idx = oi; }
    }
    if (lane == 0) {
        out_ids[b] = idx;
        if (done_flag && B == 1) {
            __threadfence_system();
            *done_flag = done_seq;
        }
    }
}

extern "C" __global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    volatile int32_t* __restrict__ done_flag,
    int vocab,
    int B,
    int done_seq)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* lg = logits + (size_t)b * vocab;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = lg[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (sv[tid + stride] > sv[tid]) {
                sv[tid] = sv[tid + stride];
                si[tid] = si[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[b] = si[0];
        if (done_flag && B == 1) {
            __threadfence_system();
            *done_flag = done_seq;
        }
    }
}
)CUDA";
