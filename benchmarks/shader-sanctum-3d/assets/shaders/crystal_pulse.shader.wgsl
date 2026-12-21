fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    let cyan_col = select(in.p0.rgb, vec3<f32>(0.16, 0.88, 0.98), length(in.p0.rgb) < 0.001);
    let violet_col = select(in.p1.rgb, vec3<f32>(0.68, 0.34, 1.0), length(in.p1.rgb) < 0.001);

    let key_dir = normalize(vec3<f32>(0.42, 0.82, 0.40));
    let h = normalize(key_dir + v);
    let diff = max(dot(n, key_dir), 0.0) * 0.55 + 0.30;
    let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.72;

    // Strong Fresnel rim glow so the crystal reads unmistakably at time_s = 0 and in motion.
    let rim = pow(max(1.0 - ndotv, 0.0), 2.05);

    // Faceted vertical energy bands sweeping upward around the crystal core.
    let band_phase = in.world_pos.y * 5.2 - in.time_s * 2.4;
    let band_wave = 0.5 + 0.5 * sin(band_phase);
    let band = smoothstep(0.55, 0.98, band_wave);

    let swirl_phase = atan2(in.world_pos.x, in.world_pos.z + 2.0) * 3.0 + in.world_pos.y * 2.8 - in.time_s * 1.7;
    let swirl = 0.5 + 0.5 * sin(swirl_phase);
    let accent_mix = clamp(0.32 + 0.45 * swirl + 0.23 * (0.5 + 0.5 * sin(in.time_s * 1.9)), 0.0, 1.0);
    let glow_col = mix(cyan_col, violet_col, accent_mix);

    let facet_tint = mix(cyan_col * 0.32, violet_col * 0.46, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    let base_lit = mix(in.base_color.rgb * 0.32, facet_tint, 0.75) * diff;
    let pulse = 0.86 + 0.22 * (0.5 + 0.5 * sin(in.time_s * 3.1 + in.world_pos.y * 1.8));
    let energy = rim * 1.40 + band * 0.65 * pulse + 0.16;

    let rgb = base_lit + glow_col * energy + vec3<f32>(0.90, 0.97, 1.0) * spec;
    return vec4<f32>(rgb, 1.0);
}
