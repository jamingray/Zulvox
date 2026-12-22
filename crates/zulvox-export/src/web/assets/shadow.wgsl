struct ShadowPassUniforms {
    light_view_proj: mat4x4<f32>,
};

struct ShadowDrawUniforms {
    model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_frame: ShadowPassUniforms;
@group(1) @binding(0) var<uniform> shadow_draw: ShadowDrawUniforms;

@vertex
fn vs_shadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return shadow_frame.light_view_proj * shadow_draw.model * vec4<f32>(pos, 1.0);
}
