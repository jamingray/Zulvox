struct SkyUniforms {
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sky_top: vec4<f32>,     // rgb = linear zenith, w = sun intensity
    horizon: vec4<f32>,     // rgb = linear horizon
    ground: vec4<f32>,      // rgb = linear nadir
    sun_dir: vec4<f32>,     // xyz = direction toward sun
};

@group(0) @binding(0) var<uniform> sky: SkyUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) idx: u32) -> VsOut {
    var verts = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    let p = verts[idx];
    out.pos = vec4<f32>(p, 0.9999, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: VsOut) -> @location(0) vec4<f32> {
    let far_clip = vec4<f32>(in.ndc, 1.0, 1.0);
    let world_far = sky.inv_view_proj * far_clip;
    let dir = normalize(world_far.xyz / max(abs(world_far.w), 0.0001) - sky.camera_pos.xyz);

    let up_t = smoothstep(0.0, 0.65, max(dir.y, 0.0));
    let down_t = smoothstep(0.0, 0.45, max(-dir.y, 0.0));
    var col = mix(sky.horizon.rgb, sky.sky_top.rgb, up_t);
    col = mix(col, sky.ground.rgb, down_t);

    let sun_d = max(dot(dir, normalize(sky.sun_dir.xyz)), 0.0);
    let sun_glow = pow(sun_d, 64.0) * 0.45 * sky.sky_top.w;
    let sun_disc = smoothstep(0.9985, 0.9996, sun_d) * 3.0 * sky.sky_top.w;
    col = col + vec3<f32>(1.0, 0.95, 0.85) * (sun_glow + sun_disc);

    let mapped = clamp((col * (2.51 * col + vec3<f32>(0.03))) / (col * (2.43 * col + vec3<f32>(0.59)) + vec3<f32>(0.14)), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
