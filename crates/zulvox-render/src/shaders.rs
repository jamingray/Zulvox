pub const PBR_SHADER_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    ambient: vec4<f32>,
    fog_color_density: vec4<f32>,
    light_count_pad: vec4<u32>,
    time_params: vec4<f32>,
    lights: array<GpuLight, 8>,
    light_view_proj: mat4x4<f32>,
    shadow_params: vec4<f32>,
    shadow_extra: vec4<f32>,
}

struct DrawUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var<storage, read> draws: array<DrawUniform>;

@group(2) @binding(0)
var t_albedo: texture_2d<f32>;
@group(2) @binding(1)
var s_albedo: sampler;

@group(3) @binding(0)
var t_shadow: texture_depth_2d;
@group(3) @binding(1)
var s_shadow: sampler_comparison;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) @interpolate(flat) draw_idx: u32,
}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    let wn = normalize((d.normal_mat * vec4<f32>(in.normal, 0.0)).xyz);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = wn;
    out.uv = in.uv;
    out.vert_color = in.color;
    out.draw_idx = instance_idx;
    return out;
}

const PI: f32 = 3.14159265359;

fn dist_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 0.0001);
}

fn geom_schlick(n_dot_v: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    return n_dot_v / max(n_dot_v * (1.0 - k) + k, 0.0001);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_shadow_pcf(world_pos: vec3<f32>, world_normal: vec3<f32>, l_dir: vec3<f32>) -> f32 {
    let enabled = frame.shadow_params.x > 0.5;
    let bias = frame.shadow_params.y;
    let normal_bias = frame.shadow_params.z;
    let step = frame.shadow_params.w;
    let ndotl = max(dot(world_normal, l_dir), 0.0);
    let biased_pos = world_pos + world_normal * (normal_bias * (1.0 - 0.5 * ndotl));
    let light_clip = frame.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let inv_w = select(1.0, 1.0 / light_clip.w, abs(light_clip.w) > 1e-6);
    let ndc = light_clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth_bias = bias + bias * 1.5 * (1.0 - ndotl);
    let safe_z = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let in_bounds = enabled
        && light_clip.w > 0.0
        && uv.x >= 0.0 && uv.x <= 1.0
        && uv.y >= 0.0 && uv.y <= 1.0
        && ndc.z >= 0.0 && ndc.z <= 1.0;

    var sum = 0.0;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let offset = vec2<f32>(f32(ox), f32(oy)) * step;
            let tap_uv = clamp(uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
            sum = sum + textureSampleCompare(t_shadow, s_shadow, tap_uv, safe_z);
        }
    }
    return select(1.0, sum / 9.0, in_bounds);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let d = draws[in.draw_idx];
    // Sample albedo and shadow PCF unconditionally before any non-uniform branch or discard.
    let tex_sample = textureSample(t_albedo, s_albedo, in.uv);
    let count = frame.light_count_pad.x;
    let shadow_light_idx = min(
        min(u32(max(frame.shadow_extra.y, 0.0)), select(0u, count - 1u, count > 0u)),
        7u,
    );
    let raw_shadow_l = -frame.lights[shadow_light_idx].dir_range.xyz;
    let raw_shadow_len = length(raw_shadow_l);
    let shadow_l_dir = select(
        vec3<f32>(0.0, 1.0, 0.0),
        raw_shadow_l / max(raw_shadow_len, 1e-6),
        raw_shadow_len > 1e-5,
    );
    let n = normalize(in.world_normal);
    let pcf_shadow = sample_shadow_pcf(in.world_pos, n, shadow_l_dir);

    let use_tex = d.pbr_flags.w;
    let albedo_rgba = mix(vec4<f32>(1.0), tex_sample, use_tex) * d.base_color * in.vert_color;

    if (d.pbr_flags.z >= 0.5) {
        if (albedo_rgba.a < 0.01) {
            discard;
        }
        return vec4<f32>(albedo_rgba.rgb, albedo_rgba.a);
    }

    let metallic = clamp(d.pbr_flags.x, 0.0, 1.0);
    let roughness = clamp(d.pbr_flags.y, 0.05, 1.0);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let f0 = mix(vec3<f32>(0.04), albedo_rgba.rgb, metallic);
    let shadow_strength = clamp(frame.shadow_extra.x, 0.0, 1.0);
    let receive_shadow = (d.entity_id_pad.y != 0u) && (frame.shadow_params.x > 0.5);

    var lo = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let light = frame.lights[i];
        let kind = light.pos_kind.w;
        var l_dir = normalize(-light.dir_range.xyz);
        var atten = 1.0;

        if (kind > 0.5) {
            let to_light = light.pos_kind.xyz - in.world_pos;
            let dist = max(length(to_light), 0.001);
            l_dir = to_light / dist;
            let range = max(light.dir_range.w, 1.0);
            let falloff = clamp(1.0 - dist / range, 0.0, 1.0);
            atten = (falloff * falloff) / (1.0 + 0.09 * dist + 0.032 * dist * dist);
            if (kind > 1.5) {
                let spot_cos = dot(-l_dir, normalize(light.dir_range.xyz));
                let outer = light.spot_pad.x;
                let inner = min(outer + 0.15, 0.999);
                atten = atten * clamp((spot_cos - outer) / max(inner - outer, 0.001), 0.0, 1.0);
            }
        }

        let radiance = light.color_intensity.rgb * light.color_intensity.a * atten;
        let h = normalize(v + l_dir);
        let n_dot_l = max(dot(n, l_dir), 0.0);
        let n_dot_v = max(dot(n, v), 0.0);
        let n_dot_h = max(dot(n, h), 0.0);

        let ndf = dist_ggx(n_dot_h, roughness);
        let g = geom_schlick(n_dot_v, roughness) * geom_schlick(n_dot_l, roughness);
        let f = fresnel_schlick(max(dot(h, v), 0.0), f0);

        let spec = (ndf * g * f) / max(4.0 * n_dot_v * n_dot_l, 0.001);
        let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
        let is_shadow_light = receive_shadow && (i == shadow_light_idx) && (kind < 0.5);
        let light_shadow = select(1.0, mix(1.0 - shadow_strength, 1.0, pcf_shadow), is_shadow_light);
        lo = lo + (kd * albedo_rgba.rgb / PI + spec) * radiance * n_dot_l * light_shadow;
    }

    // Hemisphere ambient fill keeps shadowed faces legible
    let hemi = n.y * 0.5 + 0.5;
    let ambient_col = frame.ambient.rgb * frame.ambient.a * mix(0.45, 1.15, hemi);
    var color = ambient_col * albedo_rgba.rgb + lo;

    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {
        let dist = length(frame.camera_pos.xyz - in.world_pos);
        let fog_factor = 1.0 - exp(-fog_density * dist);
        color = mix(color, frame.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }

    if (frame.shadow_extra.z > 0.5) {
        return vec4<f32>(color, albedo_rgba.a);
    }
    return vec4<f32>(aces_tonemap(color), albedo_rgba.a);
}
"#;

pub const ID_DEPTH_SHADER_WGSL: &str = r#"
struct GpuLight {
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    ambient: vec4<f32>,
    fog_color_density: vec4<f32>,
    light_count_pad: vec4<u32>,
    time_params: vec4<f32>,
    lights: array<GpuLight, 8>,
    light_view_proj: mat4x4<f32>,
    shadow_params: vec4<f32>,
    shadow_extra: vec4<f32>,
}

struct DrawUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var<storage, read> draws: array<DrawUniform>;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_depth_m: f32,
    @location(1) @interpolate(flat) entity_id: u32,
}

struct IdDepthOut {
    @location(0) id: u32,
    @location(1) depth_m: f32,
}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {
    let d = draws[instance_idx];
    let wp = d.model * vec4<f32>(in.pos, 1.0);
    var out: VertexOut;
    out.clip_pos = frame.view_proj * wp;
    out.view_depth_m = dot(wp.xyz - frame.camera_pos.xyz, frame.camera_fwd.xyz);
    out.entity_id = d.entity_id_pad.x;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> IdDepthOut {
    var out: IdDepthOut;
    out.id = in.entity_id;
    out.depth_m = in.view_depth_m;
    return out;
}
"#;
