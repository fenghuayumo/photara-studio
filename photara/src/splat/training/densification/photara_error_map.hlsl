// Planar RGB, using the same five valid samples and soft contrast knee as CUDA.
StructuredBuffer<float> prediction : register(t0);
StructuredBuffer<float> target : register(t1);
StructuredBuffer<float> mask : register(t2);
RWStructuredBuffer<float> error_map : register(u3);
struct Push {
    uint count, width, height, masked, edge;
    float power;
    uint pred0, target0, mask0, out0;
};
[[vk::push_constant]] Push pc;

float valid(int i) {
    return pc.masked ? mask[pc.mask0 + i] : 1;
}
float3 rgb(bool pred, int i) {
    uint n = pc.count;
    if (pred) {
        i += pc.pred0;
        return float3(prediction[i], prediction[i + n], prediction[i + 2 * n]);
    }
    i += pc.target0;
    return float3(target[i], target[i + n], target[i + 2 * n]);
}
float luma(bool pred, int i) {
    return dot(rgb(pred, i), float3(.299f, .587f, .114f));
}

float edge_score(int i, int2 xy) {
    float best = 0;
    [unroll] for (int k = 0; k < 2; ++k) {
        int stride = k == 0 ? 1 : pc.width;
        int extent = k == 0 ? pc.width : pc.height;
        [unroll] for (int side = -1; side <= 1; side += 2) {
            if (xy[k] + side < 0 || xy[k] + side >= extent)
                continue;
            int j = i + side * stride;
            float3 gt = rgb(false, i) - rgb(false, j);
            float3 missing = gt - (rgb(true, i) - rgb(true, j));
            float score = dot(gt, missing) / (sqrt(3 * dot(gt, gt)) + .06f);
            float weight = min(valid(i), valid(j));
            if (isfinite(score) && weight > 0)
                best = max(best, weight * min(1, 4 * score));
        }
        if (xy[k] < 2 || xy[k] + 2 >= extent)
            continue;
        float weight =
            min(valid(i), min(min(valid(i - stride), valid(i + stride)),
                              min(valid(i - 2 * stride), valid(i + 2 * stride))));
        float gt = luma(false, i), pred = luma(true, i);
        float a = gt - luma(false, i - 2 * stride), b = gt - luma(false, i + 2 * stride);
        if (weight <= 0 || a * b <= 0)
            continue;
        float contrast = min(abs(a), abs(b));
        float left = a - (pred - luma(true, i - 2 * stride));
        float right = b - (pred - luma(true, i + 2 * stride));
        float deficit = min(contrast, min(sign(a) * left, sign(a) * right));
        float score = 8 * deficit * contrast / (contrast + .02f);
        if (isfinite(score))
            best = max(best, weight * min(1, score));
    }
    return best;
}

static const float weights[11] = {.0010283801f, .0075987582f, .036000773f, .109360687f,
                                  .213005528f,  .266011715f,  .213005528f, .109360687f,
                                  .036000773f,  .0075987582f, .0010283801f};

// One workgroup stages the two luminance planes and the five-pixel halo.
groupshared float2 luma_tile[26][26];

float cs_error(uint i, uint2 local) {
    float2 mean = 0, squares = 0;
    float product = 0;
    for (int y = -5; y <= 5; ++y) {
        for (int x = -5; x <= 5; ++x) {
            float2 sample = luma_tile[int(local.y) + y + 5][int(local.x) + x + 5];
            float w = weights[y + 5] * weights[x + 5];
            mean += w * sample;
            squares += w * sample * sample;
            product += w * sample.x * sample.y;
        }
    }
    float2 variance = max(squares - mean * mean, 0);
    float cs = (2 * (product - mean.x * mean.y) + .0009f) / (variance.x + variance.y + .0009f);
    float raw = max(1 - cs, 0) * valid(i);
    return pc.power == 1 ? raw : pow(raw, pc.power);
}

[numthreads(16, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    uint tile = group.y * 65535u + group.x;
    uint tiles_x = (pc.width + 15u) / 16u;
    if (tile >= tiles_x * ((pc.height + 15u) / 16u))
        return;
    int2 origin = int2(tile % tiles_x, tile / tiles_x) * 16;
    int2 xy = origin + int2(thread.xy);
    bool small = pc.width < 11 || pc.height < 11;
    if (!pc.edge && !small) {
        for (uint k = lane; k < 26 * 26; k += 256) {
            int2 p = origin + int2(k % 26, k / 26) - 5;
            float2 sample = 0;
            if (all(p >= 0) && all(p < int2(pc.width, pc.height))) {
                uint j = p.y * pc.width + p.x;
                sample = float2(luma(true, j), luma(false, j)) * valid(j);
            }
            luma_tile[k / 26][k % 26] = sample;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (any(xy >= int2(pc.width, pc.height)))
        return;
    uint i = xy.y * pc.width + xy.x;
    float error;
    if (pc.edge)
        error = edge_score(i, xy);
    else if (small)
        error = dot(abs(rgb(true, i) - rgb(false, i)), float3(1, 1, 1)) * valid(i) / 3;
    else
        error = cs_error(i, thread.xy);
    error_map[pc.out0 + i] = error;
}
