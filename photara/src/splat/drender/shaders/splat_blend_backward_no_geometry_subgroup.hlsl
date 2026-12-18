#include "splat_math.hlsli"

[[vk::binding(0, 0)]] StructuredBuffer<uint> ranges;
[[vk::binding(1, 0)]] StructuredBuffer<uint> instances;
[[vk::binding(2, 0)]] StructuredBuffer<float4> gauss_f;
[[vk::binding(3, 0)]] StructuredBuffer<float> out_f;
[[vk::binding(4, 0)]] StructuredBuffer<uint> out_u;
[[vk::binding(5, 0)]] StructuredBuffer<uint> bucket_offset;
[[vk::binding(6, 0)]] StructuredBuffer<float4> snap;
[[vk::binding(7, 0)]] StructuredBuffer<float> loss_color;
[[vk::binding(8, 0)]] StructuredBuffer<float> loss_alpha;
[[vk::binding(9, 0)]] StructuredBuffer<float> loss_normal;
[[vk::binding(10, 0)]] StructuredBuffer<float2> median_state;
#ifdef SPLAT_RGB_NATIVE_ATOMIC
[[vk::binding(11, 0)]] RWStructuredBuffer<float> grad_values;

// OpAtomicFAddEXT (SPV_EXT_shader_atomic_float_add): one hardware float
// atomic instead of the CAS retry loop, which under the per-Gaussian commit
// contention of a large scene dominates the whole backward. The extension and
// its shaderBufferFloat32AtomicAdd feature must be enabled on the device; the
// rasterizer selects this variant only then.
[[vk::ext_extension("SPV_EXT_shader_atomic_float_add")]]
[[vk::ext_capability(6033)]]  // AtomicFloat32AddEXT
[[vk::ext_instruction(6035)]] // OpAtomicFAddEXT
float op_atomic_f_add(
    [[vk::ext_reference]] float destination,
    uint scope,
    uint semantics,
    float value);

static const uint kDeviceScope = 1u;
static const uint kRelaxed = 0u;
#else
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> grad_values;
#endif

void atomic_add_f32(uint index, float value) {
    if (value == 0.0f || isnan(value) || isinf(value))
        return;
#ifdef SPLAT_RGB_NATIVE_ATOMIC
    op_atomic_f_add(grad_values[index], kDeviceScope, kRelaxed, value);
#else
    uint expected = grad_values[index];
    [loop] for (;;) {
        uint observed;
        InterlockedCompareExchange(grad_values[index], expected, asuint(asfloat(expected) + value), observed);
        if (observed == expected) return;
        expected = observed;
    }
#endif
}

void commit_gradient(uint gaussian, uint count, float3 acc_mean, float4 acc_conic, float3 acc_color,
                     float acc_refine) {
    uint mean_base = gaussian * 3u;
    uint conic_base = count * 3u + gaussian * 4u;
    uint color_base = count * 7u + gaussian * 3u;
    uint refine_base = count * 17u + gaussian;
    atomic_add_f32(mean_base, acc_mean.x);
    atomic_add_f32(mean_base + 1u, acc_mean.y);
    atomic_add_f32(mean_base + 2u, acc_mean.z);
    [unroll] for (uint i = 0u; i < 4u; ++i) atomic_add_f32(conic_base + i, acc_conic[i]);
    [unroll] for (uint c = 0u; c < 3u; ++c) atomic_add_f32(color_base + c, acc_color[c]);
    atomic_add_f32(refine_base, acc_refine);
}

// No-geometry training path. A logical 32-lane team owns one snapshot bucket. The
// Gaussian inputs stay in the owning lane's registers. Subgroup prefix
// operations communicate the per-pixel contributions; no other lane reads
// these Gaussian inputs, so staging them in group memory only added traffic
// and a workgroup barrier.
[numthreads(256, 1, 1)]
void main(uint3 group_id : SV_GroupID, uint group_thread : SV_GroupIndex) {
    uint lane = group_thread & 31u;
    uint bucket_idx = group_id.x * 8u + (group_thread >> 5u);
    uint bucket_limit = pc.u8;
    uint width = pc.u0, height = pc.u1, tiles_x = pc.u2, mode = pc.u3;
    int wrap_width = int(pc.u4);
    uint count = pc.u5, pixel_count = pc.u6, tile_count = pc.u7;
    float3 background = float3(asfloat(pc.u9), asfloat(pc.u10), asfloat(pc.u11));

    uint tile_id = 0;
    uint range_begin = 0, range_end = 0;
    uint tile_bucket = 0, tile_n = 0;
    uint pos = 0;
    bool bucket_active = bucket_idx < bucket_limit;
    if (bucket_active) {
        tile_id = out_u[count + pixel_count + tile_count + bucket_idx];
        bucket_active = tile_id < tile_count;
    }
    if (bucket_active) {
        range_begin = ranges[tile_id * 2u];
        range_end = ranges[tile_id * 2u + 1u];
        uint tile_first = tile_id == 0u ? 0u : bucket_offset[tile_id - 1u];
        bucket_active = bucket_idx >= tile_first;
        if (bucket_active) {
            tile_bucket = bucket_idx - tile_first;
            uint tile_max = out_u[count + pixel_count + tile_id];
            bucket_active = tile_bucket * 32u < tile_max;
        }
    }
    if (bucket_active) {
        tile_n = range_end - range_begin;
        pos = tile_bucket * 32u + lane;
    }

    if (!bucket_active) return;
    const bool entry_valid = pos < tile_n;
    uint gaussian = 0;
    float2 mean = 0.0f;
    float4 conic = 0.0f;
    float3 color = 0.0f;
    uint4 bounds = 0u;
    if (entry_valid) {
        gaussian = instances[range_begin + pos];
        mean = gauss_f[gaussian * 5u].xy;
        conic = gauss_f[gaussian * 5u + 1u];
        color = gauss_f[gaussian * 5u + 2u].xyz;
        bounds = asuint(gauss_f[gaussian * 5u + 3u]);
    }
    const uint pix_min_x = (tile_id % tiles_x) * 16u;
    const uint pix_min_y = (tile_id / tiles_x) * 16u;
    const uint qbase = tile_bucket * 32u;

#ifdef SPLAT_RGB_SKIP_INACTIVE_PIXELS
    // The union is a conservative bound for every Gaussian in this bucket.
    // Horizontally wrapped footprints still use the full tile.
    const uint min_x = WaveActiveMin(entry_valid ? bounds.x : 0xffffffffu);
    const uint max_x = WaveActiveMax(bounds.y);
    const uint min_y = WaveActiveMin(entry_valid ? bounds.z : 0xffffffffu);
    const uint max_y = WaveActiveMax(bounds.w);
#endif

    float3 acc_color = 0.0f, acc_mean = 0.0f;
    float4 acc_conic = 0.0f;
    float acc_refine = 0.0f;

    // The tile's 256 pixels are staged 32 at a time, one per lane, instead of
    // one pixel per iteration with lane 0 loading and the subgroup broadcasting.
    // The per-pixel tail of the loop is memory-latency bound: a lane 0 load
    // followed by six broadcasts pays a full round trip for every pixel, while
    // 32 parallel lane loads pay one (and coalesce: the pixels of a lane group
    // are adjacent, so the reads of out_u/out_f/loss_color are contiguous).
    [loop] for (uint base = 0u; base < 256u; base += 32u) {
        const uint staged_local = base + lane;
        const uint staged_px = pix_min_x + (staged_local & 15u);
        const uint staged_py = pix_min_y + (staged_local >> 4u);
        const uint staged_pixel = staged_py * width + staged_px;
        const bool staged_in_image = staged_px < width && staged_py < height;
        uint stage_last = 0;
        float stage_alpha = 0.0f;
        // Two staged float4s carry exactly what the subgroup needs per pixel:
        // the color-after-bucket init folded with the snapshot transmittance,
        // and the pixel gradient folded with the final-transmittance gradient.
        // Folding at staging replaces seven separate broadcasts (final color,
        // snapshot color, loss alpha) with per-lane arithmetic at load time.
        float4 stage_after0_t = float4(0.0f, 0.0f, 0.0f, 1.0f);
        float4 stage_grad_dfin = 0.0f;
        bool load_pixel = staged_in_image;
#ifdef SPLAT_RGB_SKIP_INACTIVE_PIXELS
        load_pixel = load_pixel && (wrap_width != 0 ||
            (staged_px >= min_x && staged_px < max_x &&
             staged_py >= min_y && staged_py < max_y));
        if (load_pixel) {
            stage_last = out_u[count + staged_pixel];
            load_pixel = stage_last > qbase;
        }
#endif
        if (load_pixel) {
#ifndef SPLAT_RGB_SKIP_INACTIVE_PIXELS
            stage_last = out_u[count + staged_pixel];
#endif
            const float4 stage_snap = snap[bucket_idx * 256u + staged_local];
            const float3 stage_final = float3(out_f[4u * pixel_count + staged_pixel],
                                              out_f[5u * pixel_count + staged_pixel],
                                              out_f[6u * pixel_count + staged_pixel]);
            stage_alpha = out_f[3u * pixel_count + staged_pixel];
            const float3 stage_grad =
                float3(loss_color[staged_pixel], loss_color[pixel_count + staged_pixel],
                       loss_color[2u * pixel_count + staged_pixel]);
            const float stage_loss_alpha = (pc.u13 & 1u) != 0u ? loss_alpha[staged_pixel] : 0.0f;
            stage_after0_t = float4(stage_final - stage_snap.xyz, stage_snap.w);
            stage_grad_dfin = float4(stage_grad, dot(background, stage_grad) - stage_loss_alpha);
        }

#ifdef SPLAT_RGB_SKIP_INACTIVE_PIXELS
        // Every lane visits the same pixels in the same order. A cleared
        // bit means no lane would contribute, so the prefix scans can also
        // be skipped.
        [loop] for (uint pixels = WaveActiveBallot(load_pixel).x;
                    pixels != 0u; pixels &= pixels - 1u) {
            const uint j = firstbitlow(pixels);
#else
        [loop] for (uint j = 0u; j < 32u; ++j) {
#endif
            const uint local = base + j;
            const uint px = pix_min_x + (local & 15u);
            const uint py = pix_min_y + (local >> 4u);
            const uint last = WaveReadLaneAt(stage_last, j);
            const float4 after0_t = WaveReadLaneAt(stage_after0_t, j);
            const float alpha_final = WaveReadLaneAt(stage_alpha, j);
            const float4 grad_dfin = WaveReadLaneAt(stage_grad_dfin, j);
            const float3 pixel_grad = grad_dfin.xyz;

            const bool pixel_active = entry_valid && px < width && py < height && pos < last &&
                                      (wrap_width != 0 || (px >= bounds.x && px < bounds.y &&
                                                           py >= bounds.z && py < bounds.w));
            float2 qdelta = float2(wrap_dx(mean.x - float(px), wrap_width, mode),
                                   mean.y - float(py));
            float power = gaussian_power(conic, qdelta.x, qdelta.y);
            float qG = power <= 0.0f ? exp(power) : 0.0f;
            float qalpha =
                pixel_active && qG > 0.0f ? min(kAlphaClip, conic.w * qG) : 0.0f;
            qalpha = qalpha >= kAlphaFloor ? qalpha : 0.0f;

            const float transmittance = after0_t.w * WavePrefixProduct(1.0f - qalpha);
            const float blend_weight = qalpha * transmittance;
            // The prefix color only ever reaches the gradient projected onto the
            // pixel gradient, so the channel-wise prefix sum folds into one scalar
            // prefix over the projected contributions.
            const float color_after_dot =
                dot(after0_t.xyz - blend_weight * color, pixel_grad) -
                WavePrefixSum(blend_weight * dot(color, pixel_grad));
            if (!pixel_active || qalpha == 0.0f)
                continue;

            const float final_t = 1.0f - alpha_final;
            const float d_final_t_render = grad_dfin.w;
            const float inv_1ma = 1.0f / (1.0f - qalpha);
            float d_opacity_render =
                transmittance * dot(color, pixel_grad) - color_after_dot * inv_1ma;
            float d_opacity = d_opacity_render;
            d_opacity_render -= final_t * inv_1ma * d_final_t_render;
            d_opacity -= final_t * inv_1ma * d_final_t_render;
            if (mode == kModeFisheye && conic.w * qG >= kAlphaClip) {
                d_opacity = 0.0f;
                d_opacity_render = 0.0f;
            }

            acc_color += blend_weight * pixel_grad;
            const float dG = conic.w * d_opacity;
            const float dG_render = conic.w * d_opacity_render;
            const float gdx = qG * qdelta.x, gdy = qG * qdelta.y;
            const float d_del_x = dG * (-gdx * conic.x - gdy * conic.y);
            const float d_del_y = dG * (-gdy * conic.z - gdx * conic.y);
            acc_mean += float3(d_del_x, d_del_y, abs(d_del_x) + abs(d_del_y));
            if ((pc.u13 & 2u) == 0u) {
                const float refine_x = dG_render * (-gdx * conic.x - gdy * conic.y) * float(width);
                const float refine_y = dG_render * (-gdy * conic.z - gdx * conic.y) * float(height);
                acc_refine += length(float2(refine_x, refine_y)) / max(alpha_final, 1.0e-5f);
            }
            acc_conic += float4(-0.5f * gdx * qdelta.x * dG, -0.5f * gdx * qdelta.y * dG,
                                -0.5f * gdy * qdelta.y * dG, qG * d_opacity);
        }
    }

    if (entry_valid)
        commit_gradient(gaussian, count, acc_mean, acc_conic, acc_color, acc_refine);
}
