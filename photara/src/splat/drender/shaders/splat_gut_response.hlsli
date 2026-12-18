bool response(uint id, float3 direction, float3 offset, out float3 origin, out float3 ray,
              out float3 closest, out float peak, out float dd, out float weight, out float alpha) {
    uint base = id * pc.u19;
    float4 a = gauss_f[base + 3u], b = gauss_f[base + 4u], c = gauss_f[base + 5u];
    origin = float3(a.w, b.w, c.w) +
             float3(gut_dot(a.xyz, offset), gut_dot(b.xyz, offset), gut_dot(c.xyz, offset));
    ray = float3(gut_dot(a.xyz, direction), gut_dot(b.xyz, direction), gut_dot(c.xyz, direction));
    dd = gut_dot(ray, ray);
    peak = gut_div(-gut_dot(origin, ray), dd);
    closest = float3(gut_fma(peak, ray.x, origin.x), gut_fma(peak, ray.y, origin.y),
                     gut_fma(peak, ray.z, origin.z));
    weight = gut_gaussian(closest);
    alpha = min(kAlphaClip, gauss_f[base + 2u].w * weight);
    return dd > 0.0f && peak > 0.0f && alpha >= kAlphaFloor;
}
