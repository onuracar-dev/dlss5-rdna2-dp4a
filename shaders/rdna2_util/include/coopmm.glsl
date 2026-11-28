// Pure RDNA 2 Software Wave32 Virtual WMMA (16x16x16) — ZERO GL_KHR_cooperative_matrix!
// - Exact RDNA 3 v_wmma fragment layout:
//     A[16]: lane l holds row (l & 15), k = 0..15 (lower half = even rows, upper half = odd rows -> NR_OP_KSWAP=1 works!)
//     B[16]: lane l holds col (l & 15), k = 0..15
//     ACC[8]: lane l holds (row = 2*c + (l >> 4), col = l & 15), c = 0..7 -> ONLY 8 VGPRs (half of LLPC's 16 VGPRs!)
// - Compute core uses v_pk_fma_f16 (26.4 TFLOPS peak on RX 6700 XT) + subgroupBroadcast (v_readlane_b32, 1 cycle, no LDS!)
//   or FP32 exact mode (NR_SW_MMA_FP32=1).
// - Eliminates LLPC's 317s coopmat compile times AND 16-VGPR accumulator scratch spills!

#include "coherent_act.glsl"
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

#define NR_MMA_M 16
#define NR_MMA_N 16
#define NR_MMA_K 16

#define NR_E4M3 float16_t
#define NR_F16  float16_t
#ifndef NR_ROUND_HALF_UP
#define NR_ROUND_HALF_UP 0
#endif
#ifndef NR_SW_MMA_FP32
#define NR_SW_MMA_FP32 0
#endif

#define NR_OPERAND NR_F16
#define NR_FRAG_A     float16_t[16]
#define NR_FRAG_B     float16_t[16]
#define NR_FRAG_ACC   float[8]
#define NR_FRAG_A16   float16_t[16]
#define NR_FRAG_B16   float16_t[16]
#define NR_FRAG_ACC16 float16_t[8]
#define NR_FRAG_E4M3  float16_t[8]

#define NR_ACC_ZERO   float[8](0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
#define NR_ACC16_ZERO float16_t[8](0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf, 0.0hf)
#define NR_AB_ZERO    float16_t[16](0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf,0.0hf)

NR_FRAG_ACC16 nr_narrow_acc(const NR_FRAG_ACC a) {
    NR_FRAG_ACC16 r;
    r[0]=NR_F16(a[0]); r[1]=NR_F16(a[1]); r[2]=NR_F16(a[2]); r[3]=NR_F16(a[3]);
    r[4]=NR_F16(a[4]); r[5]=NR_F16(a[5]); r[6]=NR_F16(a[6]); r[7]=NR_F16(a[7]);
    return r;
}
NR_FRAG_ACC nr_widen_acc(const NR_FRAG_ACC16 a) {
    NR_FRAG_ACC r;
    r[0]=float(a[0]); r[1]=float(a[1]); r[2]=float(a[2]); r[3]=float(a[3]);
    r[4]=float(a[4]); r[5]=float(a[5]); r[6]=float(a[6]); r[7]=float(a[7]);
    return r;
}
#define NR_NARROW_ACC(acc) nr_narrow_acc(acc)
#define NR_WIDEN_ACC(acc)  nr_widen_acc(acc)
#define NR_WIDEN_A16(a)    (a)

#define fe4m3vec2 f16vec2
#define fe4m3vec4 f16vec4

// Loads & Stores (exact RDNA 3 Wave32 fragment layout!)
#define NR_LOAD_A(frag, arr, off, stride) do { \
    const uint nr_b_ = (off) + (gl_SubgroupInvocationID & 15u) * (stride); \
    (frag)[0]=(arr)[nr_b_+0u];   (frag)[1]=(arr)[nr_b_+1u];   (frag)[2]=(arr)[nr_b_+2u];   (frag)[3]=(arr)[nr_b_+3u]; \
    (frag)[4]=(arr)[nr_b_+4u];   (frag)[5]=(arr)[nr_b_+5u];   (frag)[6]=(arr)[nr_b_+6u];   (frag)[7]=(arr)[nr_b_+7u]; \
    (frag)[8]=(arr)[nr_b_+8u];   (frag)[9]=(arr)[nr_b_+9u];   (frag)[10]=(arr)[nr_b_+10u]; (frag)[11]=(arr)[nr_b_+11u]; \
    (frag)[12]=(arr)[nr_b_+12u]; (frag)[13]=(arr)[nr_b_+13u]; (frag)[14]=(arr)[nr_b_+14u]; (frag)[15]=(arr)[nr_b_+15u]; } while (false)

#define NR_LOAD_A_COL(frag, arr, off, stride) do { \
    const uint nr_b_ = (off) + (gl_SubgroupInvocationID & 15u); \
    const uint nr_s_ = (stride); \
    (frag)[0]=(arr)[nr_b_+0u*nr_s_];   (frag)[1]=(arr)[nr_b_+1u*nr_s_];   (frag)[2]=(arr)[nr_b_+2u*nr_s_];   (frag)[3]=(arr)[nr_b_+3u*nr_s_]; \
    (frag)[4]=(arr)[nr_b_+4u*nr_s_];   (frag)[5]=(arr)[nr_b_+5u*nr_s_];   (frag)[6]=(arr)[nr_b_+6u*nr_s_];   (frag)[7]=(arr)[nr_b_+7u*nr_s_]; \
    (frag)[8]=(arr)[nr_b_+8u*nr_s_];   (frag)[9]=(arr)[nr_b_+9u*nr_s_];   (frag)[10]=(arr)[nr_b_+10u*nr_s_]; (frag)[11]=(arr)[nr_b_+11u*nr_s_]; \
    (frag)[12]=(arr)[nr_b_+12u*nr_s_]; (frag)[13]=(arr)[nr_b_+13u*nr_s_]; (frag)[14]=(arr)[nr_b_+14u*nr_s_]; (frag)[15]=(arr)[nr_b_+15u*nr_s_]; } while (false)

#define NR_LOAD_B(frag, arr, off, stride) NR_LOAD_A(frag, arr, off, stride)
#define NR_LOAD_B_ROW(frag, arr, off, stride) NR_LOAD_A_COL(frag, arr, off, stride)

#define NR_LOAD_ACC(frag, arr, off, stride) do { \
    const uint nr_l_ = gl_SubgroupInvocationID; \
    const uint nr_s_ = (stride); \
    const uint nr_b_ = (off) + (nr_l_ >> 4u) * nr_s_ + (nr_l_ & 15u); \
    (frag)[0]=(arr)[nr_b_+0u*nr_s_];  (frag)[1]=(arr)[nr_b_+2u*nr_s_];  (frag)[2]=(arr)[nr_b_+4u*nr_s_];  (frag)[3]=(arr)[nr_b_+6u*nr_s_]; \
    (frag)[4]=(arr)[nr_b_+8u*nr_s_];  (frag)[5]=(arr)[nr_b_+10u*nr_s_]; (frag)[6]=(arr)[nr_b_+12u*nr_s_]; (frag)[7]=(arr)[nr_b_+14u*nr_s_]; } while (false)

#define NR_STORE_ACC(frag, arr, off, stride) do { \
    const uint nr_l_ = gl_SubgroupInvocationID; \
    const uint nr_s_ = (stride); \
    const uint nr_b_ = (off) + (nr_l_ >> 4u) * nr_s_ + (nr_l_ & 15u); \
    (arr)[nr_b_+0u*nr_s_]=(frag)[0];  (arr)[nr_b_+2u*nr_s_]=(frag)[1];  (arr)[nr_b_+4u*nr_s_]=(frag)[2];  (arr)[nr_b_+6u*nr_s_]=(frag)[3]; \
    (arr)[nr_b_+8u*nr_s_]=(frag)[4];  (arr)[nr_b_+10u*nr_s_]=(frag)[5]; (arr)[nr_b_+12u*nr_s_]=(frag)[6]; (arr)[nr_b_+14u*nr_s_]=(frag)[7]; } while (false)

#define NR_LOAD_ACC_COL(frag, arr, off, stride) do { \
    const uint nr_l_ = gl_SubgroupInvocationID; \
    const uint nr_b_ = (off) + (nr_l_ & 15u) * (stride) + (nr_l_ >> 4u); \
    (frag)[0]=(arr)[nr_b_+0u];  (frag)[1]=(arr)[nr_b_+2u];  (frag)[2]=(arr)[nr_b_+4u];  (frag)[3]=(arr)[nr_b_+6u]; \
    (frag)[4]=(arr)[nr_b_+8u];  (frag)[5]=(arr)[nr_b_+10u]; (frag)[6]=(arr)[nr_b_+12u]; (frag)[7]=(arr)[nr_b_+14u]; } while (false)

#define NR_STORE_ACC_COL(frag, arr, off, stride) do { \
    const uint nr_l_ = gl_SubgroupInvocationID; \
    const uint nr_b_ = (off) + (nr_l_ & 15u) * (stride) + (nr_l_ >> 4u); \
    (arr)[nr_b_+0u]=(frag)[0];  (arr)[nr_b_+2u]=(frag)[1];  (arr)[nr_b_+4u]=(frag)[2];  (arr)[nr_b_+6u]=(frag)[3]; \
    (arr)[nr_b_+8u]=(frag)[4];  (arr)[nr_b_+10u]=(frag)[5]; (arr)[nr_b_+12u]=(frag)[6]; (arr)[nr_b_+14u]=(frag)[7]; } while (false)

#define NR_ACC_ROW_LANES 16u
#define NR_ACC_ROW(lane, c) (2u * uint(c) + ((lane) >> 4))
#define NR_ACC_COL(lane)    ((lane) & 15u)
#define NR_ACC_ROW_REDUCE(v) { \
    (v) += subgroupShuffleXor((v), 1u); \
    (v) += subgroupShuffleXor((v), 2u); \
    (v) += subgroupShuffleXor((v), 4u); \
    (v) += subgroupShuffleXor((v), 8u); }

// Software Wave32 Virtual 16x16x16 WMMA!
// Uses v_readlane_b32 (subgroupBroadcast) + v_pk_fma_f16 (26.4 TFLOPS peak on RX 6700 XT)!
#if NR_SW_MMA_FP32
#define NR_SW_DOT_ROW(c, l0, l1) { \
    float nr_s = acc[c]; \
    f16vec2 nr_a0 = unpackFloat2x16(hi ? subgroupBroadcast(ap0, l1) : subgroupBroadcast(ap0, l0)); \
    f16vec2 nr_a1 = unpackFloat2x16(hi ? subgroupBroadcast(ap1, l1) : subgroupBroadcast(ap1, l0)); \
    f16vec2 nr_a2 = unpackFloat2x16(hi ? subgroupBroadcast(ap2, l1) : subgroupBroadcast(ap2, l0)); \
    f16vec2 nr_a3 = unpackFloat2x16(hi ? subgroupBroadcast(ap3, l1) : subgroupBroadcast(ap3, l0)); \
    f16vec2 nr_a4 = unpackFloat2x16(hi ? subgroupBroadcast(ap4, l1) : subgroupBroadcast(ap4, l0)); \
    f16vec2 nr_a5 = unpackFloat2x16(hi ? subgroupBroadcast(ap5, l1) : subgroupBroadcast(ap5, l0)); \
    f16vec2 nr_a6 = unpackFloat2x16(hi ? subgroupBroadcast(ap6, l1) : subgroupBroadcast(ap6, l0)); \
    f16vec2 nr_a7 = unpackFloat2x16(hi ? subgroupBroadcast(ap7, l1) : subgroupBroadcast(ap7, l0)); \
    nr_s = fma(float(nr_a0.x), float(bp0.x), fma(float(nr_a0.y), float(bp0.y), nr_s)); \
    nr_s = fma(float(nr_a1.x), float(bp1.x), fma(float(nr_a1.y), float(bp1.y), nr_s)); \
    nr_s = fma(float(nr_a2.x), float(bp2.x), fma(float(nr_a2.y), float(bp2.y), nr_s)); \
    nr_s = fma(float(nr_a3.x), float(bp3.x), fma(float(nr_a3.y), float(bp3.y), nr_s)); \
    nr_s = fma(float(nr_a4.x), float(bp4.x), fma(float(nr_a4.y), float(bp4.y), nr_s)); \
    nr_s = fma(float(nr_a5.x), float(bp5.x), fma(float(nr_a5.y), float(bp5.y), nr_s)); \
    nr_s = fma(float(nr_a6.x), float(bp6.x), fma(float(nr_a6.y), float(bp6.y), nr_s)); \
    nr_s = fma(float(nr_a7.x), float(bp7.x), fma(float(nr_a7.y), float(bp7.y), nr_s)); \
    acc[c] = nr_s; }
#else
#define NR_SW_DOT_ROW(c, l0, l1) { \
    f16vec2 nr_s = f16vec2(0.0hf); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap0, l1) : subgroupBroadcast(ap0, l0)), bp0, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap1, l1) : subgroupBroadcast(ap1, l0)), bp1, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap2, l1) : subgroupBroadcast(ap2, l0)), bp2, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap3, l1) : subgroupBroadcast(ap3, l0)), bp3, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap4, l1) : subgroupBroadcast(ap4, l0)), bp4, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap5, l1) : subgroupBroadcast(ap5, l0)), bp5, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap6, l1) : subgroupBroadcast(ap6, l0)), bp6, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap7, l1) : subgroupBroadcast(ap7, l0)), bp7, nr_s); \
    acc[c] += float(nr_s.x) + float(nr_s.y); }
#endif

void nr_sw_mma(inout NR_FRAG_ACC acc, const NR_FRAG_A a, const NR_FRAG_B b) {
    const bool hi = gl_SubgroupInvocationID >= 16u;
    const uint ap0 = packFloat2x16(f16vec2(a[0], a[1]));
    const uint ap1 = packFloat2x16(f16vec2(a[2], a[3]));
    const uint ap2 = packFloat2x16(f16vec2(a[4], a[5]));
    const uint ap3 = packFloat2x16(f16vec2(a[6], a[7]));
    const uint ap4 = packFloat2x16(f16vec2(a[8], a[9]));
    const uint ap5 = packFloat2x16(f16vec2(a[10], a[11]));
    const uint ap6 = packFloat2x16(f16vec2(a[12], a[13]));
    const uint ap7 = packFloat2x16(f16vec2(a[14], a[15]));
    const f16vec2 bp0 = f16vec2(b[0], b[1]);
    const f16vec2 bp1 = f16vec2(b[2], b[3]);
    const f16vec2 bp2 = f16vec2(b[4], b[5]);
    const f16vec2 bp3 = f16vec2(b[6], b[7]);
    const f16vec2 bp4 = f16vec2(b[8], b[9]);
    const f16vec2 bp5 = f16vec2(b[10], b[11]);
    const f16vec2 bp6 = f16vec2(b[12], b[13]);
    const f16vec2 bp7 = f16vec2(b[14], b[15]);
    NR_SW_DOT_ROW(0, 0u,  17u)
    NR_SW_DOT_ROW(1, 2u,  19u)
    NR_SW_DOT_ROW(2, 4u,  21u)
    NR_SW_DOT_ROW(3, 6u,  23u)
    NR_SW_DOT_ROW(4, 8u,  25u)
    NR_SW_DOT_ROW(5, 10u, 27u)
    NR_SW_DOT_ROW(6, 12u, 29u)
    NR_SW_DOT_ROW(7, 14u, 31u)
}

void nr_sw_mma(inout NR_FRAG_ACC16 acc, const NR_FRAG_A a, const NR_FRAG_B b) {
    const bool hi = gl_SubgroupInvocationID >= 16u;
    const uint ap0 = packFloat2x16(f16vec2(a[0], a[1]));
    const uint ap1 = packFloat2x16(f16vec2(a[2], a[3]));
    const uint ap2 = packFloat2x16(f16vec2(a[4], a[5]));
    const uint ap3 = packFloat2x16(f16vec2(a[6], a[7]));
    const uint ap4 = packFloat2x16(f16vec2(a[8], a[9]));
    const uint ap5 = packFloat2x16(f16vec2(a[10], a[11]));
    const uint ap6 = packFloat2x16(f16vec2(a[12], a[13]));
    const uint ap7 = packFloat2x16(f16vec2(a[14], a[15]));
    const f16vec2 bp0 = f16vec2(b[0], b[1]);
    const f16vec2 bp1 = f16vec2(b[2], b[3]);
    const f16vec2 bp2 = f16vec2(b[4], b[5]);
    const f16vec2 bp3 = f16vec2(b[6], b[7]);
    const f16vec2 bp4 = f16vec2(b[8], b[9]);
    const f16vec2 bp5 = f16vec2(b[10], b[11]);
    const f16vec2 bp6 = f16vec2(b[12], b[13]);
    const f16vec2 bp7 = f16vec2(b[14], b[15]);
#define NR_SW_DOT_ROW16(c, l0, l1) { \
    f16vec2 nr_s = f16vec2(0.0hf); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap0, l1) : subgroupBroadcast(ap0, l0)), bp0, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap1, l1) : subgroupBroadcast(ap1, l0)), bp1, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap2, l1) : subgroupBroadcast(ap2, l0)), bp2, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap3, l1) : subgroupBroadcast(ap3, l0)), bp3, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap4, l1) : subgroupBroadcast(ap4, l0)), bp4, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap5, l1) : subgroupBroadcast(ap5, l0)), bp5, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap6, l1) : subgroupBroadcast(ap6, l0)), bp6, nr_s); \
    nr_s = fma(unpackFloat2x16(hi ? subgroupBroadcast(ap7, l1) : subgroupBroadcast(ap7, l0)), bp7, nr_s); \
    acc[c] = NR_F16(acc[c] + nr_s.x + nr_s.y); }
    NR_SW_DOT_ROW16(0, 0u,  17u)
    NR_SW_DOT_ROW16(1, 2u,  19u)
    NR_SW_DOT_ROW16(2, 4u,  21u)
    NR_SW_DOT_ROW16(3, 6u,  23u)
    NR_SW_DOT_ROW16(4, 8u,  25u)
    NR_SW_DOT_ROW16(5, 10u, 27u)
    NR_SW_DOT_ROW16(6, 12u, 29u)
    NR_SW_DOT_ROW16(7, 14u, 31u)
#undef NR_SW_DOT_ROW16
}
#undef NR_SW_DOT_ROW

#define NR_MMA(acc, a, b) nr_sw_mma(acc, a, b)

#define NR_PASTE2(a, b) a##b
#define NR_PASTE(a, b) NR_PASTE2(a, b)

// 6 is here because the QKV projection tiles 96 rows as one N block of six
// fragments; the counts are not required to be powers of two.
#define NR_I_1(X)  X(0)
#define NR_I_2(X)  X(0) X(1)
#define NR_I_3(X)  X(0) X(1) X(2)
#define NR_I_4(X)  X(0) X(1) X(2) X(3)
#define NR_I_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_I_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_J_1(X)  X(0)
#define NR_J_2(X)  X(0) X(1)
#define NR_J_3(X)  X(0) X(1) X(2)
#define NR_J_4(X)  X(0) X(1) X(2) X(3)
#define NR_J_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_J_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_1(X)  X(0)
#define NR_K_2(X)  X(0) X(1)
#define NR_K_3(X)  X(0) X(1) X(2)
#define NR_K_4(X)  X(0) X(1) X(2) X(3)
#define NR_K_6(X)  X(0) X(1) X(2) X(3) X(4) X(5)
#define NR_K_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_K_16(X) NR_K_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_K_32(X) NR_K_16(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) \
                              X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)

#define NR_V_1(X)  X(0)
#define NR_V_2(X)  X(0) X(1)
#define NR_V_4(X)  X(0) X(1) X(2) X(3)
#define NR_V_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_V_16(X) NR_V_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_S_1(X)  X(0)
#define NR_S_2(X)  X(0) X(1)
#define NR_S_4(X)  X(0) X(1) X(2) X(3)
#define NR_S_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_S_16(X) NR_S_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define NR_T_1(X)  X(0)
#define NR_T_2(X)  X(0) X(1)
#define NR_T_4(X)  X(0) X(1) X(2) X(3)
#define NR_T_8(X)  X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define NR_T_16(X) NR_T_8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)

#define NR_FOR_I(n, X) NR_PASTE(NR_I_, n)(X)
#define NR_FOR_J(n, X) NR_PASTE(NR_J_, n)(X)
#define NR_FOR_K(n, X) NR_PASTE(NR_K_, n)(X)
#define NR_FOR_V(n, X) NR_PASTE(NR_V_, n)(X)
#define NR_FOR_S(n, X) NR_PASTE(NR_S_, n)(X)
#define NR_FOR_T(n, X) NR_PASTE(NR_T_, n)(X)

// How many contiguous elements one lane moves per memory instruction group.
// Eight f16 is 16 bytes, which is a full buffer_load_b128 per lane and 512 B
// per wave; eight e4m3 is one ds_write_b64. The number that matters is not the
// width but that the addresses are compile-time adjacent, so the loads issue
// together instead of the loop waiting once per element.
#define NR_VEC 8


// ---- quantisation onto the e4m3 grid --------------------------------------
//
// Round to nearest even, saturate at +-448 (infinity included), NaN stays NaN - the semantics
// of `cvt.rn.satfinite.e4m3x2.f16x2`, in integer and f32 arithmetic. Checked exhaustively
// against the host's reference over all 65536 f16 inputs. The f32 entry points round
// directly; an f16 input is already on f16's grid, so it is the same function.
#include "e4m3_emul.glsl"

f16vec2 nr_quant_pair(f16vec2 v) { return nr_e4m3_round_pair(v); }
f16vec2 nr_quant_pair32(vec2 x)  { return f16vec2(nr_quant_e4m3(x.x), nr_quant_e4m3(x.y)); }
f16vec2 nr_quant_pair_bare(f16vec2 v) { return nr_quant_pair(v); }
#define NR_HAVE_QUANT_PAIR32 1
#define NR_QUANT_PAIRED (NR_ACC_F16 == 0)

// Whole-fragment form of the above, for a conversion that was `NR_FRAG_E4M3(acc)`. Per-component
// work is coordinate-free, so it is valid whatever the layout.
#define NR_QUANT_FRAG(dst, src) { \
    for (uint nr_qi = 0u; nr_qi < uint((dst).length()); ++nr_qi) \
        (dst)[nr_qi] = nr_quant_e4m3(float((src)[nr_qi])); }

// `cc_vit_1d_ffn_expand_fp8`, where removing it takes the gold score from
// 98.35% to 0.06%.
float nr_mp_cubic_silu(float x) {
    const float t = clamp(x, -4.0, 4.0);
    return x * (-0.055908203125 * abs(t) * t + 0.447265625 * t + 0.89453125);
}

// Round an f32 to f16 precision and keep it in f32, round-to-nearest-even.
//
// Written on the bits because **the natural spellings do not survive this
// toolchain**. `float(float16_t(x))` is deleted outright, and so is
// `float(uint16BitsToFloat16(float16BitsToUint16(float16_t(x))))` - the
// bitcasts are no-ops in NIR, so ACO still sees f2f32(f2f16(x)) and folds it.
// A cooperative matrix conversion down and back is folded too, which is worth
// knowing because it looks like it should survive - an f16-accumulator probe
// reports it identical to the unrounded accumulator in 256 of 256 components.
// This is ours, not the hardware's: ROCm's clang compiled the same round trip
// for gfx1201 as `s_cvt_f16_f32` followed by `s_cvt_f32_f16`, both present.
// Measured, not suspected: two builds of gemm1x1 differing only in three such
// round trips produced **byte-identical ISA and byte-identical output**. A
// reference model that leans on an intermediate rounding therefore stops being
// that model without anything in the source changing.
//
// This is validation machinery. Our own paths deliberately carry f32 to the
// single narrowing the trained graph asks for; this exists to reproduce
// NVIDIA's f16 accumulator when the question is what *they* computed - the
// split-K f16 atomics and the attention softmax will both want it.
//
// Overflow past f16's range goes to infinity rather than saturating, which is
// what an f16 rounding does; the e4m3 quantiser saturates separately.
// The same rounding in four instructions, for the one place that can prove it
// does not need the other twenty-six: an FP8 matmul accumulator on its way to
// an e4m3 output.
//
// Adding 0x0FFF plus the surviving bit's own lsb and then clearing the low
// thirteen bits is exact round-to-nearest-even onto f16's ten mantissa bits,
// including the carry into the exponent. What it does not do is renormalise
// into f16's denormals or overflow to infinity, and here neither can be
// observed:
//
//   denormals  f16's smallest normal is 6.1e-05 and e4m3's smallest denormal is
//              1.95e-03, so everything this path keeps more precisely than f16
//              would is quantised to an e4m3 zero either way.
//   overflow   f16 stops at 65504 and e4m3 saturates at 448, so an infinity and
//              a large finite value both leave as 448.
//
// So this is not an approximation of nr_round_f16 in this context - it is the
// same function on the reachable domain. Anywhere the result is not immediately
// quantised to e4m3, use nr_round_f16 instead.
float nr_round_f16_e4m3(float x) {
    const uint u = floatBitsToUint(x);
#if NR_ROUND_HALF_UP
    // Two instructions instead of three: drop the `(u >> 13) & 1` term, which
    // exists only to break exact ties toward even. Round-half-away-from-zero
    // and round-half-even differ on precisely the inputs whose low thirteen
    // bits are 0x1000 and nowhere else - about one accumulator component in
    // 8192 for a sum with no particular alignment. The claim that this is free
    // is a claim about a score, so it is measured rather than argued.
    //
    // **It is measured, and it is not free. Default 0 and leave it there.**
    // The tie-break is biased - it always rounds away from zero - so unlike an
    // unbiased error it accumulates along a reduction instead of cancelling,
    // and the cost therefore grows with how much summing a kernel does:
    //
    //   fswin_t C=32   kernel/gold 91.3% -> 91.4%   (2 k-steps a rounding)
    //   fswin_t C=64               83.9% -> 83.8%
    //   fswin_t C=128              75.0% -> 74.6%
    //   ffwd3   C=512   per group  95.1/92.4/95.0/95.6/91.0/94.8/94.5/95.1
    //                          ->  93.2/89.1/92.8/93.2/87.0/92.8/92.4/93.2
    //                              and over-4-ulp components 602 -> 1327
    //
    // Two points a group on the three-stage chain is not a rounding detail.
    // What makes it tempting is that it is worth **1.88x on fswin_t at C=256**
    // (309.8 us -> 164.5 at the 1080p window count) and 1.25x at C=64, because
    // that kernel is dominated by this function. But C=256 is the one width
    // with no whole-block gold in the corpus, so the width where the win is
    // largest is the width where the error cannot be checked - and the trend
    // above says a longer reduction is where it gets worse, not better.
    // **Revisit only once an NVIDIA capture has a C=256 fused-Swin reference.**
    return uintBitsToFloat((u + 0x1000u) & 0xFFFFE000u);
#else
    return uintBitsToFloat((u + 0x0FFFu + ((u >> 13) & 1u)) & 0xFFFFE000u);
#endif
}

// The same rounding the hardware already has, in two instructions.
//
// gfx1201 has `v_cvt_f16_f32` and `v_cvt_f32_f16`, both round-to-nearest-even
// and both handling denormals and overflow exactly as f16 defines them - which
// is `nr_round_f16`'s entire 26-instruction body. The reason this project has
// a hand-written one at all is that **ACO deletes the round trip**: an f32 ->
// f16 -> f32 sequence is a no-op to an optimiser that is not told the narrowing
// is semantically required, and two builds of `gemm1x1` differing only in three
// such round trips came out byte-identical in ISA.
//
// `OpQuantizeToF16` is the SPIR-V operation that means exactly "round this f32
// to f16 precision and keep it an f32", and it is defined to be non-removable.
// glslang emits it for `unpackHalf2x16(packHalf2x16(v)).x`... but `packHalf2x16`
// on this part is `v_cvt_pkrtz_f16_f32`, round-toward-**zero**, so that spelling
// is the wrong function. The one that works is a round trip through a variable
// the optimiser cannot see through.
//
// Whether any spelling survives is a codegen question, not a language one, so
// NR_ROUND_MODE selects it and the fswin benchmark measures the result:
//   0  nr_round_f16_e4m3, the 3-instruction bit twiddle (default, measured)
//   1  the hardware converter via float16_t
//   2  nr_round_f16, the exact 26-instruction reference
//   3  a round trip through the **f16 Accumulator fragment type**, which is
//      packed two components to a VGPR - so if ACO emits it at all it is four
//      instructions for eight components rather than forty. Mode 1 showed the
//      scalar round trip gets deleted; a coopmat type conversion is a different
//      thing and may not be. NR_RND_FRAG below is the whole-fragment form,
//      because this one cannot be expressed per component.
#ifndef NR_ROUND_MODE
#define NR_ROUND_MODE 0
#endif
float nr_round_f16_hw(float x) {
    return float(float16_t(x));
}

float nr_round_f16(float x) {
    const uint u = floatBitsToUint(x);
    const uint sgn = u & 0x80000000u;
    const int  e   = int((u >> 23) & 0xFFu) - 127;
    if (e >= 128) return x;                                   // inf or NaN
    if (e > 15)   return uintBitsToFloat(sgn | 0x7F800000u);  // out of f16 range
    const int shift = (e < -14) ? (-1 - e) : 13;              // 13 + (-14 - e)
    if (shift > 24) return uintBitsToFloat(sgn);              // rounds to zero
    const uint m24  = (u & 0x7FFFFFu) | 0x800000u;
    const uint keep = m24 >> shift;
    const uint rest = m24 & ((1u << uint(shift)) - 1u);
    const uint tie = 1u << uint(shift - 1);
    const uint r = keep + ((rest > tie || (rest == tie && (keep & 1u) != 0u)) ? 1u : 0u);
    // Rounding a finite value can carry into the half infinity encoding.
    if (e == 15 && r == 2048u) return uintBitsToFloat(sgn | 0x7F800000u);
    // r has at most 12 bits and ldexp by a small exponent is exact, so the
    // reconstruction introduces no rounding of its own. A carry out of the
    // significand needs no renormalisation: the value it denotes is unchanged.
    const float v = ldexp(float(r), e - 23 + shift);
    return sgn != 0u ? -v : v;
}
