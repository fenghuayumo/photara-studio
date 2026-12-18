StructuredBuffer<float> means : register(t0);
StructuredBuffer<float> numerator : register(t1);
StructuredBuffer<float> denominator : register(t2);
RWStructuredBuffer<float> peaks : register(u3);
RWStructuredBuffer<float> pairs : register(u4);
RWStructuredBuffer<float> anchors : register(u5);
RWStructuredBuffer<float> axes : register(u6);
RWStructuredBuffer<float> max_mass : register(u7);
StructuredBuffer<uint> keys : register(t8);
StructuredBuffer<float> scales : register(t9);
StructuredBuffer<float> rotations : register(t10);
StructuredBuffer<float> prediction : register(t11);
StructuredBuffer<float> target : register(t12);
StructuredBuffer<float> camera : register(t13);
struct Push {
    uint count, width, height, flags;
    float x, y, z;
    uint means0, num0, den0, peak0, pair0, anchor0, axis0, mass0;
    uint key0, scale0, rotation0, pred0, target0, cam0;
};
[[vk::push_constant]] Push pc;

float residual(uint p) {
    uint n = pc.width * pc.height, i = pc.pred0 + p, j = pc.target0 + p;
    return dot(
        float3(
            prediction[i] - target[j], prediction[i + n] - target[j + n],
            prediction[i + 2 * n] - target[j + 2 * n]),
        float3(.299f, .587f, .114f));
}
float3 camera_vector(float3 v) {
    uint m = pc.cam0;
    return v.x * float3(camera[m], camera[m + 1], camera[m + 2]) +
           v.y * float3(camera[m + 4], camera[m + 5], camera[m + 6]) +
           v.z * float3(camera[m + 8], camera[m + 9], camera[m + 10]);
}
float2 projected_axis(uint axis, float4 q, float2 ray, float2 focal, float scale) {
    float3 v = 0;
    v[axis] = 1;
    float3 t = 2 * cross(q.yzw, v);
    float3 d = camera_vector(v + q.x * t + cross(q.yzw, t));
    return focal * (d.xy - ray * d.z) * scale;
}

// Intersect the winning ray with the two widest local axes and identify
// the signed axis along which the luminance residual changes most.
bool detail_anchor(
    uint i,
    float3 center,
    out float4 anchor,
    out float2 a,
    out float2 b,
    out uint u,
    out uint v,
    inout float score) {
    anchor = 0;
    a = b = 0;
    u = v = 0;
    uint pid = keys[pc.key0 + 2 * i];
    float evidence = asfloat(keys[pc.key0 + 2 * i + 1]);
    if (!(evidence > .001f) || !isfinite(evidence) || pid >= pc.width * pc.height)
        return false;
    uint2 pixel = uint2(pid % pc.width, pid / pc.width);
    if (any(pixel == 0) || any(pixel + 1 >= uint2(pc.width, pc.height)))
        return false;
    float2 grad = .5f * float2(
                            residual(pid + 1) - residual(pid - 1),
                            residual(pid + pc.width) - residual(pid - pc.width));
    float contrast = length(grad);
    if (!(contrast > 1.f / 255) || !isfinite(contrast))
        return false;
    uint s = pc.scale0 + 3 * i, r = pc.rotation0 + 4 * i, m = pc.cam0;
    float3 logs = float3(scales[s], scales[s + 1], scales[s + 2]);
    uint normal = logs.y < logs.z ? 1 : 2;
    if (logs.x < logs[normal])
        normal = 0;
    u = (normal + 1) % 3;
    v = (normal + 2) % 3;
    float3 p = camera_vector(center) + float3(camera[m + 12], camera[m + 13], camera[m + 14]);
    if (!(p.z > 1e-6f))
        return false;
    float2 focal = float2(camera[m + 16], camera[m + 17]);
    float2 ray = (float2(pixel) - float2(camera[m + 18], camera[m + 19])) / focal;
    float2 delta = focal * (ray - p.xy / p.z);
    float4 q = float4(rotations[r], rotations[r + 1], rotations[r + 2], rotations[r + 3]);
    q *= rsqrt(max(dot(q, q), 1e-20f));
    a = projected_axis(u, q, ray, focal, camera[m + 20] * exp(logs[u]) / p.z);
    b = projected_axis(v, q, ray, focal, camera[m + 20] * exp(logs[v]) / p.z);
    float det = a.x * b.y - a.y * b.x;
    float la = length(a), lb = length(b);
    if (!(abs(det) > .2f * la * lb))
        return false;
    float2 local = float2(b.y * delta.x - b.x * delta.y, a.x * delta.y - a.y * delta.x) / det;
    if (!(dot(local, local) <= 6.25f))
        return false;
    float gu = dot(a, grad) / max(la, 1), gv = dot(b, grad) / max(lb, 1);
    bool first = abs(gu) > abs(gv);
    float dominant = first ? gu : gv;
    if (abs(dominant) < .65f * contrast || abs(dominant) < 1.25f * abs(first ? gv : gu))
        return false;
    anchor[u] = local.x;
    anchor[v] = local.y;
    anchor.w = sign(dominant) * float(1 + (first ? u : v));
    score = sqrt(min(evidence, 1) * min(abs(dominant), 1));
    return true;
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    uint i = (group.y * 65535u + group.x) * 256u + lane;
    if (i >= pc.count)
        return;
    bool exchange = (pc.flags & 1) != 0, footprint = (pc.flags & 2) != 0;
    bool has_anchor = (pc.flags & 4) != 0;
    float mass = denominator[pc.den0 + i], num = numerator[pc.num0 + i];
    if (exchange && mass > max_mass[pc.mass0 + i])
        max_mass[pc.mass0 + i] = mass;
    if (!(mass > 0) || !isfinite(mass) || !isfinite(num))
        return;
    float score = min(num / max(mass, exchange ? .5f * (1 + mass) : 1), 1);
    uint m = pc.means0 + 3 * i, p = pc.peak0 + 4 * i, h = pc.anchor0 + 4 * i;
    float3 center = float3(means[m], means[m + 1], means[m + 2]);
    float4 anchor = 0;
    float2 a = 0, b = 0;
    uint u = 0, v = 0;
    if (footprint && !detail_anchor(i, center, anchor, a, b, u, v, score))
        return;
    if (score <= .03f)
        return;
    float3 position = float3(pc.x, pc.y, pc.z);
    float4 peak = float4(peaks[p], peaks[p + 1], peaks[p + 2], peaks[p + 3]);
    float3 prev = peak.xyz - center, curr = position - center;
    float ab = dot(prev, curr), supported = min(score, peak.w);
    bool match = peak.w > 0 && any(position != peak.xyz) && ab > 0 &&
                 ab <= .9781476f * sqrt(dot(prev, prev) * dot(curr, curr)) &&
                 supported > pairs[pc.pair0 + i];
    if (match && has_anchor) {
        match = anchors[h + 3] == anchor.w;
        if (match && footprint) {
            float3 d = anchor.xyz - float3(anchors[h], anchors[h + 1], anchors[h + 2]);
            match = dot(d, d) <= .65f * .65f && length(a * d[u] + b * d[v]) <= 1.25f;
        }
    }
    if (match) {
        pairs[pc.pair0 + i] = supported;
        if (has_anchor)
            axes[pc.axis0 + i] = abs(anchor.w);
    }
    if (score > peak.w) {
        peaks[p] = pc.x;
        peaks[p + 1] = pc.y;
        peaks[p + 2] = pc.z;
        peaks[p + 3] = score;
        if (has_anchor) {
            anchors[h] = anchor.x;
            anchors[h + 1] = anchor.y;
            anchors[h + 2] = anchor.z;
            anchors[h + 3] = anchor.w;
        }
    }
}
