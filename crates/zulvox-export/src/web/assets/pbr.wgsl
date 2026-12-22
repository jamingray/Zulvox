struct FrameUniforms {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    ambient_color: vec4<f32>,     // rgb = ambient linear, w = ambient intensity
    sky_color: vec4<f32>,         // rgb = sky top linear, w = ibl intensity
    horizon_color: vec4<f32>,     // rgb = horizon/ground linear, w = exposure
    fog_color_density: vec4<f32>, // rgb = fog linear, w = density
    shadow_params: vec4<f32>,     // x = enabled(0/1), y = bias, z = texel_step, w = strength
    light_count_time: vec4<f32>,  // x = light count, y = time_s, z = gamma_out(1), w = reserved
    light_pos_kind: array<vec4<f32>, 8>,  // xyz = pos or dir-from-origin, w = kind (0=dir,1=point,2=spot)
    light_dir_range: array<vec4<f32>, 8>, // xyz = normalized dir (light travel), w = range
    light_color_int: array<vec4<f32>, 8>, // rgb = linear color, w = intensity
};

struct DrawUniforms {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,      // linear rgba
    pbr_flags: vec4<f32>,       // x = metallic, y = roughness, z = unlit_2d, w = use_texture
    emissive_factor: vec4<f32>, // rgb = linear emissive * emissiveStrength, w = receive_shadow
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var shadow_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var<uniform> draw: DrawUniforms;
@group(1) @binding(1) var albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var albedo_sampler: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) light_clip: vec4<f32>,
};

const PI: f32 = 3.14159265359;

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var out: VsOut;
    let wp = draw.model * vec4<f32>(v.pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_normal = normalize((draw.normal_mat * vec4<f32>(v.normal, 0.0)).xyz);
    out.uv = v.uv;
    out.clip_pos = frame.view_proj * wp;
    out.light_clip = frame.light_view_proj * wp;
    return out;
}

fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geometry_schlick_ggx(ndotx: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotx / max(ndotx * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let t = clamp(1.0 - cos_theta, 0.0, 1.0);
    let t2 = t * t;
    return f0 + (vec3<f32>(1.0) - f0) * (t2 * t2 * t);
}

fn aces_tonemap(color: vec3<f32>) -> vec3<f32> {
    let c = max(color, vec3<f32>(0.0));
    let num = c * (2.51 * c + vec3<f32>(0.03));
    let den = c * (2.43 * c + vec3<f32>(0.59)) + vec3<f32>(0.14);
    return clamp(num / den, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_shadow_pcf(light_clip: vec4<f32>, ndotl: f32) -> f32 {
    let inv_w = 1.0 / max(abs(light_clip.w), 0.0001);
    let ndc = light_clip.xyz * inv_w;
    let uv_raw = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let in_bounds = light_clip.w > 0.0
        && uv_raw.x >= 0.0 && uv_raw.x <= 1.0
        && uv_raw.y >= 0.0 && uv_raw.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;

    let bias = frame.shadow_params.y * (1.0 + 1.5 * (1.0 - clamp(ndotl, 0.0, 1.0)));
    let cmp_depth = clamp(ndc.z - bias, 0.0, 1.0);
    let step = frame.shadow_params.z;
    let uv_base = clamp(uv_raw, vec2<f32>(0.001), vec2<f32>(0.999));

    // Unconditional textureSampleCompare calls keep WebGPU control flow strictly uniform.
    var sum: f32 = 0.0;
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(-step, -step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(0.0, -step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(step, -step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(-step, 0.0), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, uv_base, cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(step, 0.0), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(-step, step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(0.0, step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    sum = sum + textureSampleCompare(shadow_tex, shadow_sampler, clamp(uv_base + vec2<f32>(step, step), vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
    let pcf = sum / 9.0;
    let enabled = frame.shadow_params.x > 0.5 && draw.emissive_factor.w > 0.5;
    let factor = select(1.0, pcf, in_bounds && enabled);
    return mix(1.0, factor, clamp(frame.shadow_params.w, 0.0, 1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex_sample = textureSample(albedo_tex, albedo_sampler, in.uv);
    let tex_lin = select(vec4<f32>(1.0), vec4<f32>(pow(max(tex_sample.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)), tex_sample.a), draw.pbr_flags.w > 0.5);
    let albedo = draw.base_color.rgb * tex_lin.rgb;
    let alpha = draw.base_color.a * tex_lin.a;

    // 2D unlit sprite/tilemap fast path (still runs after uniform texture/shadow setup below).
    let n = normalize(in.world_normal);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 0.001);
    let metallic = clamp(draw.pbr_flags.x, 0.0, 1.0);
    let roughness = clamp(draw.pbr_flags.y, 0.05, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    let first_l = normalize(-frame.light_dir_range[0].xyz);
    let shadow_vis = sample_shadow_pcf(in.light_clip, max(dot(n, first_l), 0.0));

    let count = i32(clamp(frame.light_count_time.x, 0.0, 8.0));
    var lo = vec3<f32>(0.0);

    for (var i: i32 = 0; i < 8; i = i + 1) {
        if (i >= count) {
            break;
        }
        let kind = frame.light_pos_kind[i].w;
        var l_dir = normalize(-frame.light_dir_range[i].xyz);
        var atten = 1.0;

        if (kind > 0.5) {
            let to_light = frame.light_pos_kind[i].xyz - in.world_pos;
            let dist = max(length(to_light), 0.001);
            l_dir = to_light / dist;
            let range = max(frame.light_dir_range[i].w, 0.5);
            let ratio = clamp(dist / range, 0.0, 1.0);
            let window = max(1.0 - ratio * ratio * ratio * ratio, 0.0);
            atten = (window * window) / (1.0 + dist * dist * 0.25);
        }

        let ndotl = max(dot(n, l_dir), 0.0);
        if (ndotl <= 0.0) {
            continue;
        }
        let h = normalize(v + l_dir);
        let ndoth = max(dot(n, h), 0.0);
        let vdoth = max(dot(v, h), 0.0);

        let d = distribution_ggx(ndoth, roughness);
        let g = geometry_smith(ndotv, ndotl, roughness);
        let f = fresnel_schlick(vdoth, f0);
        let spec = (d * g * f) / max(4.0 * ndotv * ndotl, 0.001);

        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
        let diff = kd * albedo / PI;
        let radiance = frame.light_color_int[i].rgb * frame.light_color_int[i].w * atten;
        let vis = select(1.0, shadow_vis, i == 0 && kind < 0.5);
        lo = lo + (diff + spec) * radiance * ndotl * vis;
    }

    // Studio IBL hemisphere diffuse + glossy sky reflection approximation.
    let hemi = n.y * 0.5 + 0.5;
    let env_diff = mix(frame.horizon_color.rgb * 0.55, frame.sky_color.rgb, hemi) * frame.sky_color.w;
    let r = reflect(-v, n);
    let r_hemi = clamp(r.y * 0.5 + 0.5, 0.0, 1.0);
    let env_spec_col = mix(frame.horizon_color.rgb * 0.45, frame.sky_color.rgb * 1.4, r_hemi) * frame.sky_color.w;
    let f_env = fresnel_schlick(ndotv, f0);
    let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
    let ambient = (frame.ambient_color.rgb * frame.ambient_color.w + env_diff) * kd_env * albedo;
    let spec_ibl = env_spec_col * f_env * (1.0 - roughness * 0.85);

    var hdr = ambient + spec_ibl + lo + draw.emissive_factor.rgb;

    // Exponential atmospheric fog.
    let dist = length(frame.camera_pos.xyz - in.world_pos);
    let fog_d = max(frame.fog_color_density.w, 0.0);
    let fog_factor = clamp(1.0 - exp(-dist * fog_d), 0.0, 1.0);
    hdr = mix(hdr, frame.fog_color_density.rgb, fog_factor);

    let exposure = max(frame.horizon_color.w, 0.1);
    let mapped = aces_tonemap(hdr * exposure);
    let lit_srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    let unlit_srgb = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    let out_rgb = select(lit_srgb, unlit_srgb, draw.pbr_flags.z > 0.5);
    return vec4<f32>(out_rgb, alpha);
}
