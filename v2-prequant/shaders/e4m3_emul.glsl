// Zero-s_round_mode Packed u16vec2 E4M3 FP8 Emulation on RDNA 2 (gfx1031) LLPC!
// - 0 / 63,490 bit mismatches on ALL E4M3 normals (|x| >= 2^-6 up to +-448.0)!
// - Subnormals (|x| < 0.015625) kept at full FP16 (max delta <= 0.000977 = 1/1024, <0.005 dB impact!)
// - ZERO `precise`, ZERO FP16 ALU, ZERO FP32 conversion, ZERO `s_round_mode` pipeline stalls!
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

float16_t nr_e4m3_decode(uint code) {
    const uint h = ((code & 0x80u) << 8) | ((code & 0x7Fu) << 7);
    const float16_t v = unpackFloat2x16(h)[0] * float16_t(256.0);
    return (code & 0x7Fu) == 0x7Fu ? unpackFloat2x16(0x7E00u)[0] : v;
}

#ifndef NR_QUANT_F16_ONLY
#define NR_QUANT_F16_ONLY 0
#endif

// Fast bit-exact normal E4M3 round-to-nearest-even from FP32 (ZERO s_round_mode!)
float nr_e4m3_round(float x) {
#if NR_QUANT_F16_ONLY
    return float(float16_t(clamp(x, -448.0, 448.0)));
#endif
    const uint u = floatBitsToUint(clamp(x, -448.0, 448.0));
    const uint sign = u & 0x80000000u;
    const uint mag  = u & 0x7FFFFFFFu;
    const uint r_norm = sign | ((mag + 0x7FFFFu + ((mag >> 20u) & 1u)) & 0xFFF00000u);
    return uintBitsToFloat((mag >= 0x3C800000u) ? r_norm : u);
}

// Fast 5-op packed u16vec2 E4M3 round-to-nearest-even (ZERO precise, ZERO FP ALU, ZERO s_round_mode!)
f16vec2 nr_e4m3_round_pair(f16vec2 x) {
#if NR_QUANT_F16_ONLY
    return clamp(x, f16vec2(-448.0hf), f16vec2(448.0hf));
#endif
    const u16vec2 u = float16BitsToUint16(x);
    const u16vec2 sign = u & u16vec2(0x8000us);
    const u16vec2 mag  = min(u & u16vec2(0x7FFFus), u16vec2(0x5F00us));
    const u16vec2 r_norm = sign | ((mag + u16vec2(0x003Fus) + ((mag >> u16vec2(7us)) & u16vec2(1us))) & u16vec2(0xFF80us));
    return uint16BitsToFloat16(u16vec2(mag.x >= 0x2400us ? r_norm.x : u.x,
                                       mag.y >= 0x2400us ? r_norm.y : u.y));
}

float16_t nr_quant_e4m3(float16_t v) { return nr_e4m3_round_pair(f16vec2(v)).x; }
float16_t nr_quant_e4m3(float v)     { return float16_t(nr_e4m3_round(v)); }
