StructuredBuffer<int> indices : register(t0);
StructuredBuffer<float> axes : register(t1);
StructuredBuffer<float> rotation : register(t2);
RWStructuredBuffer<float> means : register(u3);
RWStructuredBuffer<float> scales : register(u4);
RWStructuredBuffer<float> logits : register(u5);
RWStructuredBuffer<float> child_means : register(u6);
RWStructuredBuffer<float> child_scales : register(u7);
RWStructuredBuffer<float> child_logits : register(u8);
struct Push {
    uint count, has_axes;
    float min_opacity;
    uint indices0, axes0, rotation0, means0, scales0, logits0, cm0, cs0, cl0;
};
[[vk::push_constant]] Push pc;

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint i = (group.y * 65535u + group.x) * 256u + lane;
    if (i >= pc.count)
        return;
    uint p = indices[pc.indices0 + i];
    uint s = pc.scales0 + 3 * p;
    uint axis = scales[s + 1] > scales[s] ? 1 : 0;
    if (scales[s + 2] > scales[s + axis])
        axis = 2;
    if (pc.has_axes) {
        float hint = axes[pc.axes0 + i];
        if (hint == 1 || hint == 2 || hint == 3)
            axis = uint(hint) - 1;
    }
    float3 displacement = 0;
    displacement[axis] = 0.8660254f * exp(scales[s + axis]);
    uint r = pc.rotation0 + 4 * p;
    float4 q = float4(rotation[r], rotation[r + 1], rotation[r + 2], rotation[r + 3]);
    q *= rsqrt(max(dot(q, q), 1e-20f));
    float3 t = 2 * cross(q.yzw, displacement);
    displacement += q.x * t + cross(q.yzw, t);
    [unroll] for (uint k = 0; k < 3; ++k) {
        uint j = pc.means0 + 3 * p + k;
        float center = means[j];
        means[j] = center - displacement[k];
        child_means[pc.cm0 + 3 * i + k] = center + displacement[k];
    }
    float sigma = scales[s + axis] + log(0.5f);
    scales[s + axis] = sigma;
    child_scales[pc.cs0 + 3 * i + axis] = sigma;
    float opacity = 1 / (1 + exp(-logits[pc.logits0 + p]));
    float revised = clamp(1 - sqrt(max(1 - opacity, 0)), pc.min_opacity, 1 - pc.min_opacity);
    float logit = log(revised / (1 - revised));
    logits[pc.logits0 + p] = logit;
    child_logits[pc.cl0 + i] = logit;
}
