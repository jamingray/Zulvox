//! Canonical custom WGSL surface shader contract, composition wrapper, templates,
//! and parameter packing for Zulvox M7.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::Serialize;

/// Canonical WGSL `SurfaceInput` struct definition passed to user `shade_surface`.
pub const SURFACE_INPUT_WGSL: &str = r#"struct SurfaceInput {
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    view_dir: vec3<f32>,
    uv: vec2<f32>,
    base_color: vec4<f32>,
    albedo_tex: vec4<f32>,
    time_s: f32,
    metallic: f32,
    roughness: f32,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
}"#;

/// Wraps a user WGSL snippet defining `fn shade_surface(in: SurfaceInput) -> vec4<f32>`
/// inside the canonical Zulvox PBR frame/draw bindings, vertex stage, fog, and ACES tonemap.
///
/// Exact 16-byte-aligned uniform/storage layout:
/// - `GpuLight` (64 bytes, align 16):
///   - `0..16`:  `pos_kind: vec4<f32>`
///   - `16..32`: `dir_range: vec4<f32>`
///   - `32..48`: `color_intensity: vec4<f32>`
///   - `48..64`: `spot_pad: vec4<f32>`
/// - `FrameUniforms` (672 bytes, align 16):
///   - `0..64`:    `view_proj: mat4x4<f32>`
///   - `64..80`:   `camera_pos: vec4<f32>`
///   - `80..96`:   `camera_fwd: vec4<f32>`
///   - `96..112`:  `ambient: vec4<f32>`
///   - `112..128`: `fog_color_density: vec4<f32>`
///   - `128..144`: `light_count_pad: vec4<u32>`
///   - `144..160`: `time_params: vec4<f32>` (`x = time_s`, `y = dt_s`, `z = tick`, `w = reserved`)
///   - `160..672`: `lights: array<GpuLight, 8>` (8 * 64 = 512 bytes)
/// - `DrawUniform` (240 bytes, align 16):
///   - `0..64`:    `model: mat4x4<f32>`
///   - `64..128`:  `normal_mat: mat4x4<f32>`
///   - `128..144`: `base_color: vec4<f32>`
///   - `144..160`: `pbr_flags: vec4<f32>` (`x = metallic`, `y = roughness`, `z = unlit_2d`, `w = use_texture`)
///   - `160..176`: `entity_id_pad: vec4<u32>`
///   - `176..240`: `custom_params: array<vec4<f32>, 4>` (4 * 16 = 64 bytes)
pub fn compose_custom_pbr_wgsl(user_wgsl: &str) -> String {
    format!(
        r#"
struct GpuLight {{
    pos_kind: vec4<f32>,
    dir_range: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_pad: vec4<f32>,
}}

struct FrameUniforms {{
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_fwd: vec4<f32>,
    ambient: vec4<f32>,
    fog_color_density: vec4<f32>,
    light_count_pad: vec4<u32>,
    time_params: vec4<f32>,
    lights: array<GpuLight, 8>,
}}

struct DrawUniform {{
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_flags: vec4<f32>,
    entity_id_pad: vec4<u32>,
    custom_params: array<vec4<f32>, 4>,
}}

@group(0) @binding(0)
var<uniform> frame: FrameUniforms;

@group(1) @binding(0)
var<storage, read> draws: array<DrawUniform>;

@group(2) @binding(0)
var t_albedo: texture_2d<f32>;
@group(2) @binding(1)
var s_albedo: sampler;

struct VertexIn {{
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
}}

struct VertexOut {{
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) vert_color: vec4<f32>,
    @location(4) @interpolate(flat) draw_idx: u32,
}}

{SURFACE_INPUT_WGSL}

@vertex
fn vs_main(in: VertexIn, @builtin(instance_index) instance_idx: u32) -> VertexOut {{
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
}}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {{
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}}

// --- Begin user surface shader ---
{user_wgsl}
// --- End user surface shader ---

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {{
    let d = draws[in.draw_idx];
    let tex_sample = textureSample(t_albedo, s_albedo, in.uv);
    let use_tex = d.pbr_flags.w;
    var surf: SurfaceInput;
    surf.world_pos = in.world_pos;
    surf.world_normal = normalize(in.world_normal);
    surf.view_dir = normalize(frame.camera_pos.xyz - in.world_pos);
    surf.uv = in.uv;
    surf.base_color = d.base_color * in.vert_color;
    surf.albedo_tex = mix(vec4<f32>(1.0), tex_sample, use_tex);
    surf.time_s = frame.time_params.x;
    surf.metallic = clamp(d.pbr_flags.x, 0.0, 1.0);
    surf.roughness = clamp(d.pbr_flags.y, 0.05, 1.0);
    surf.p0 = d.custom_params[0];
    surf.p1 = d.custom_params[1];
    surf.p2 = d.custom_params[2];
    surf.p3 = d.custom_params[3];

    let shaded = shade_surface(surf);
    var color = shaded.rgb;

    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {{
        let dist = length(frame.camera_pos.xyz - in.world_pos);
        let fog_factor = 1.0 - exp(-fog_density * dist);
        color = mix(color, frame.fog_color_density.rgb, clamp(fog_factor, 0.0, 1.0));
    }}

    return vec4<f32>(aces_tonemap(color), clamp(shaded.a, 0.0, 1.0));
}}
"#
    )
}

/// Metadata describing a built-in sandboxed custom WGSL shader template.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ShaderTemplateMeta {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [&'static str],
}

static SHADER_TEMPLATES: &[ShaderTemplateMeta] = &[
    ShaderTemplateMeta {
        name: "crystal_pulse",
        summary: "Faceted Fresnel crystal glow with pulsing emissive wave.",
        params: &["p0: pulse RGBA", "p1: [speed, fresnelPower, glow, _]"],
    },
    ShaderTemplateMeta {
        name: "hologram_scan",
        summary: "Translucent hologram with scrolling scanlines and rim highlight.",
        params: &[
            "p0: tint RGBA",
            "p1: [scanDensity, scanSpeed, rimPower, opacity]",
        ],
    },
    ShaderTemplateMeta {
        name: "lava_flow",
        summary: "Animated molten rock crust with flowing magma cracks.",
        params: &[
            "p0: hot RGBA",
            "p1: crust RGBA",
            "p2: [flowSpeed, scale, sharpness, glow]",
        ],
    },
    ShaderTemplateMeta {
        name: "toon_rim",
        summary: "Cel-shaded stepped diffuse lighting with crisp Fresnel rim.",
        params: &[
            "p0: rim RGBA",
            "p1: [bands, rimPower, rimStrength, ambientFill]",
        ],
    },
];

const TEMPLATE_CRYSTAL_PULSE: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let speed = select(in.p1.x, 2.2, in.p1.x == 0.0);
    let power = select(in.p1.y, 3.0, in.p1.y <= 0.0);
    let glow = select(in.p1.z, 1.6, in.p1.z <= 0.0);
    let pulse_col = select(in.p0.rgb, vec3<f32>(0.35, 0.85, 1.0), length(in.p0.rgb) < 0.001);
    let rim = pow(max(1.0 - ndotv, 0.0), power);
    let wave = 0.5 + 0.5 * sin(in.time_s * speed + in.world_pos.y * 2.5);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let key_dir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let diff = max(dot(n, key_dir), 0.0) * 0.65 + 0.25;
    let rgb = base * diff + pulse_col * (rim * glow + wave * 0.35 * glow);
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

const TEMPLATE_HOLOGRAM_SCAN: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let tint = select(in.p0.rgb, vec3<f32>(0.18, 0.92, 0.98), length(in.p0.rgb) < 0.001);
    let density = select(in.p1.x, 24.0, in.p1.x <= 0.0);
    let speed = select(in.p1.y, 3.0, in.p1.y == 0.0);
    let rim_power = select(in.p1.z, 2.2, in.p1.z <= 0.0);
    let opacity = select(in.p1.w, 0.72, in.p1.w <= 0.0);
    let scan = 0.5 + 0.5 * sin(in.world_pos.y * density - in.time_s * speed);
    let stripe = smoothstep(0.35, 0.95, scan);
    let rim = pow(max(1.0 - ndotv, 0.0), rim_power);
    let flicker = 0.92 + 0.08 * sin(in.time_s * 17.0);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let rgb = mix(base * 0.25, tint, 0.75) * (0.45 + 0.75 * stripe + rim * 1.4) * flicker;
    let alpha = clamp((0.35 + 0.65 * max(rim, stripe * 0.6)) * opacity, 0.1, 1.0);
    return vec4<f32>(rgb, alpha);
}
"#;

const TEMPLATE_LAVA_FLOW: &str = r#"fn lava_wave(p: vec2<f32>, t: f32) -> f32 {
    var acc = 0.0;
    var freq = 1.0;
    var amp = 0.55;
    for (var i = 0; i < 3; i = i + 1) {
        let sx = sin(p.x * freq + t * (0.6 + f32(i) * 0.25));
        let sy = cos(p.y * freq - t * (0.45 + f32(i) * 0.2));
        acc = acc + (sx * sy) * amp;
        freq = freq * 2.05;
        amp = amp * 0.5;
    }
    return acc * 0.5 + 0.5;
}

fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let hot = select(in.p0.rgb, vec3<f32>(1.0, 0.42, 0.06), length(in.p0.rgb) < 0.001);
    let crust = select(in.p1.rgb, vec3<f32>(0.11, 0.07, 0.06), length(in.p1.rgb) < 0.001);
    let speed = select(in.p2.x, 1.0, in.p2.x == 0.0);
    let scale = select(in.p2.y, 1.6, in.p2.y <= 0.0);
    let sharpness = select(in.p2.z, 2.2, in.p2.z <= 0.0);
    let glow = select(in.p2.w, 1.8, in.p2.w <= 0.0);
    let flow_p = in.world_pos.xz * scale + in.uv * 0.5;
    let n = normalize(in.world_normal);
    let h = lava_wave(flow_p, in.time_s * speed);
    let crack = pow(clamp(h, 0.0, 1.0), sharpness);
    let key_dir = normalize(vec3<f32>(0.4, 0.9, 0.2));
    let rock_lit = crust * (0.45 + 0.55 * max(dot(n, key_dir), 0.0));
    let rgb = mix(rock_lit, hot * glow, crack);
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

const TEMPLATE_TOON_RIM: &str = r#"fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let rim_col = select(in.p0.rgb, vec3<f32>(0.95, 0.97, 1.0), length(in.p0.rgb) < 0.001);
    let bands = select(in.p1.x, 3.0, in.p1.x < 1.0);
    let rim_power = select(in.p1.y, 3.5, in.p1.y <= 0.0);
    let rim_strength = select(in.p1.z, 0.75, in.p1.z <= 0.0);
    let ambient = select(in.p1.w, 0.28, in.p1.w <= 0.0);
    let key_dir = normalize(vec3<f32>(0.45, 0.85, 0.35));
    let ndotl = max(dot(n, key_dir), 0.0);
    let stepped = floor(ndotl * bands + 0.001) / max(bands, 1.0);
    let rim = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), rim_power);
    let rim_mask = smoothstep(0.4, 0.6, rim);
    let base = in.base_color.rgb * in.albedo_tex.rgb;
    let rgb = base * (ambient + (1.0 - ambient) * stepped) + rim_col * rim_mask * rim_strength;
    return vec4<f32>(rgb, in.base_color.a * in.albedo_tex.a);
}
"#;

/// Lists all built-in custom WGSL shader templates.
pub fn list_shader_templates() -> Vec<ShaderTemplateMeta> {
    SHADER_TEMPLATES.to_vec()
}

/// Returns the WGSL surface shader source for a built-in template name.
pub fn shader_template_source(name: &str) -> Option<&'static str> {
    match name {
        "crystal_pulse" => Some(TEMPLATE_CRYSTAL_PULSE),
        "hologram_scan" => Some(TEMPLATE_HOLOGRAM_SCAN),
        "lava_flow" => Some(TEMPLATE_LAVA_FLOW),
        "toon_rim" => Some(TEMPLATE_TOON_RIM),
        _ => None,
    }
}

/// Packs up to 4 custom shader parameters into `DrawUniform.custom_params`.
///
/// Explicit keys `"p0"`, `"p1"`, `"p2"`, and `"p3"` bind directly to slots `0..=3`.
/// Remaining keys fill unset slots deterministically in sorted `BTreeMap` order.
pub fn pack_shader_params(params: &BTreeMap<String, [f32; 4]>) -> [[f32; 4]; 4] {
    const RESERVED: [&str; 4] = ["p0", "p1", "p2", "p3"];
    let mut out = [[0.0; 4]; 4];
    let mut filled = [false; 4];

    for (idx, key) in RESERVED.iter().enumerate() {
        if let Some(val) = params.get(*key) {
            out[idx] = *val;
            filled[idx] = true;
        }
    }

    for (key, val) in params {
        if RESERVED.contains(&key.as_str()) {
            continue;
        }
        let Some(slot) = filled.iter().position(|&used| !used) else {
            break;
        };
        out[slot] = *val;
        filled[slot] = true;
    }

    out
}

/// Renders documentation for `zulvox://docs/shader-wgsl`.
pub fn render_shader_wgsl_docs() -> String {
    let mut out = String::new();
    out.push_str("# Zulvox Custom WGSL Surface Shaders\n\n");
    out.push_str(
        "Attach a custom surface shader to any 3D mesh via `mesh.shader` (project-relative `.wgsl` path) \
and optional `mesh.shaderParams` (`Record<string, [number, number, number, number]>`). \
Zulvox wraps your snippet with the canonical PBR vertex stage, `FrameUniforms`, `DrawUniform`, fog, and ACES tonemapping.\n\n",
    );
    out.push_str("## Entry Point Contract\n\n");
    out.push_str("Define:\n\n```wgsl\nfn shade_surface(in: SurfaceInput) -> vec4<f32>\n```\n\n");
    out.push_str("`SurfaceInput` definition:\n\n```wgsl\n");
    out.push_str(SURFACE_INPUT_WGSL);
    out.push_str("\n```\n\n");
    out.push_str("## Parameter Packing\n\n");
    out.push_str(
        "Keys `p0`..`p3` map directly to `in.p0`..`in.p3` (`DrawUniform.custom_params[0..4]`). \
Any additional keys fill remaining unset slots in deterministic sorted key order (up to 4 vec4 slots total).\n\n",
    );
    out.push_str("## Sandbox Restrictions\n\n");
    out.push_str(
        "User surface shaders are validated offline with `naga` (`wgsl-in`) and must NOT declare:\n\
- `@compute`, `@vertex`, `@fragment`\n\
- `@group`, `@binding`\n\
- `var<storage`, `var<uniform`, `var<workgroup`\n\
- `texture_storage_`, `atomic<`\n\
- unbounded raw `loop {` (use bounded `for (...)` loops instead)\n\n",
    );
    out.push_str("## Built-in Templates\n\n");
    for tpl in SHADER_TEMPLATES {
        out.push_str(&format!(
            "- `{}` — {} Params: {}\n",
            tpl.name,
            tpl.summary,
            tpl.params.join(", ")
        ));
    }
    out
}
