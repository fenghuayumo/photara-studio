StructuredBuffer<uint> weight_bits : register(t0);
RWStructuredBuffer<float> scores : register(u1);
struct Push {
    uint count, seed_lo, seed_hi;
    uint weight_offset, score_offset;
};
[[vk::push_constant]] Push pc;

// Low/high words of a product modulo 2^64. This keeps CUDA's SplitMix64
// counter sequence on devices that do not support shaderInt64.
uint2 mul64(uint2 a, uint2 b) {
    uint a0 = a.x & 65535u, a1 = a.x >> 16;
    uint b0 = b.x & 65535u, b1 = b.x >> 16;
    uint middle = a1 * b0 + ((a0 * b0) >> 16);
    uint high = a1 * b1 + (middle >> 16) + (((middle & 65535u) + a0 * b1) >> 16);
    return uint2(a.x * b.x, high + a.x * b.y + a.y * b.x);
}

uint2 xor_shift(uint2 x, uint shift) {
    return x ^ uint2((x.x >> shift) | (x.y << (32u - shift)), x.y >> shift);
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint i = (group.y * 65535u + group.x) * 256u + lane;
    if (i >= pc.count)
        return;
    uint bits = weight_bits[pc.weight_offset + i];
    if (bits == 0 || bits >= 0x7f800000u) {
        scores[pc.score_offset + i] = asfloat(0xff800000u);
        return;
    }

    uint2 x = mul64(uint2(i + 1u, 0), uint2(0x7f4a7c15u, 0x9e3779b9u));
    x.x += pc.seed_lo;
    x.y += pc.seed_hi + uint(x.x < pc.seed_lo);
    x = mul64(xor_shift(x, 30), uint2(0x1ce4e5b9u, 0xbf58476du));
    x = mul64(xor_shift(x, 27), uint2(0x133111ebu, 0x94d049bbu));
    x = xor_shift(x, 31);
    float u = clamp((float(x.y >> 9) + 0.5f) / 8388608.0f, 1e-7f, 1.0f - 1e-7f);
    // Preserve positive subnormals even when the driver flushes float inputs.
    float log_weight = bits < 0x00800000u
        ? log(float(bits)) - 149.0f * 0.6931471805599453f : log(asfloat(bits));
    scores[pc.score_offset + i] = log_weight - log(-log(u));
}
