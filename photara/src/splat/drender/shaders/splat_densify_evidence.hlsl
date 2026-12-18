#include "splat_math.hlsli"

StructuredBuffer<uint> ranges : register(t0);
StructuredBuffer<uint> instances : register(t1);
StructuredBuffer<float4> gauss_f : register(t2);
StructuredBuffer<float> out_f : register(t3);
StructuredBuffer<uint> out_u : register(t4);
StructuredBuffer<float> camera : register(t5);
StructuredBuffer<float> error_map : register(t6);
RWStructuredBuffer<uint> sums : register(u7);
RWStructuredBuffer<uint> keys : register(u8);
#include "splat_gut_ray.hlsli"
#include "splat_gut_response.hlsli"

void add_sum(uint index, float value) {
    if (value == 0)
        return;
    uint old = sums[index];
    [loop] for (;;) {
        uint observed;
        InterlockedCompareExchange(sums[index], old, asuint(asfloat(old) + value), observed);
        if (observed == old)
            return;
        old = observed;
    }
}

// Replay the recorded contributors of each pixel. On hardware with subgroup
// arithmetic the lanes of a tile combine their updates to the same Gaussian.
[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID) {
    uint2 xy = group.xy * 16 + local.xy;
    if (xy.x >= pc.u0 || xy.y >= pc.u1)
        return;
    uint pixel = xy.y * pc.u0 + xy.x;
    uint tile = group.y * pc.u2 + group.x;
    uint begin = ranges[2 * tile], last = out_u[pc.u5 + pixel];
    float T = 1, error = error_map[pc.u7 + pixel];
    bool gut = pc.u14 != 0, resolve = pc.u15 == 2;
    float3 ray = 0, offset = 0;
    if (gut) {
        ray = float3(out_f[7 * pc.u6 + pixel], out_f[8 * pc.u6 + pixel], out_f[9 * pc.u6 + pixel]);
        if (pc.u3 == kModeOrtho)
            offset = gut_world_direction(float3(
                (float(xy.x) - asfloat(pc.u11)) / asfloat(pc.u9),
                (float(xy.y) - asfloat(pc.u12)) / asfloat(pc.u10), 0));
    }
    for (uint j = 0; j < last; ++j) {
        uint g = instances[begin + j], base = g * pc.u19;
        float alpha = 0;
        if (gut) {
            float3 o, d, q;
            float peak, dd, w;
            if (!response(g, ray, offset, o, d, q, peak, dd, w, alpha))
                alpha = 0;
        } else {
            float2 delta = gauss_f[base].xy - float2(xy);
            delta.x = wrap_dx(delta.x, int(pc.u4), pc.u3);
            float4 conic = gauss_f[base + 1];
            float power = gaussian_power(conic, delta.x, delta.y);
            alpha = power <= 0 ? min(kAlphaClip, conic.w * exp(power)) : 0;
            if (alpha < kAlphaFloor)
                alpha = 0;
        }
        float weight = T * alpha, evidence = weight * error;
        T *= 1 - alpha;
        // Two ordered passes implement the lexicographic 64-bit maximum on
        // devices with only 32-bit atomics. Ties prefer the larger pixel ID.
        uint score = evidence > 0 && isfinite(evidence) ? asuint(evidence) : 0;
        if (resolve) {
            uint id = score != 0 && score == keys[2 * g + 1] ? pixel : 0;
#ifdef DENSIFY_SUBGROUP
            id = WaveActiveMax(id);
            if (WaveIsFirstLane() && id)
#else
            if (id)
#endif
                InterlockedMax(keys[2 * g], id);
        } else {
#ifdef DENSIFY_SUBGROUP
            weight = WaveActiveSum(weight);
            evidence = WaveActiveSum(evidence);
            score = WaveActiveMax(score);
            if (WaveIsFirstLane())
#endif
            {
                add_sum(g, evidence);
                add_sum(pc.u5 + g, weight);
                if (pc.u15 && score)
                    InterlockedMax(keys[2 * g + 1], score);
            }
        }
    }
}
