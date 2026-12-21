fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    let amber = select(in.p0.rgb, vec3<f32>(1.0, 0.72, 0.14), length(in.p0.rgb) < 0.001);
    let cyan = select(in.p1.rgb, vec3<f32>(0.14, 0.92, 1.0), length(in.p1.rgb) < 0.001);

    let key_dir = normalize(vec3<f32>(0.38, 0.84, 0.39));
    let h = normalize(key_dir + v);
    let diff = max(dot(n, key_dir), 0.0) * 0.58 + 0.34;
    let spec = pow(max(dot(n, h), 0.0), 42.0) * 0.85;

    // Bright Fresnel rim glow so the crystal pops at t=0 and in motion.
    let rim = pow(max(1.0 - ndotv, 0.0), 1.85);

    // Ascending vertical energy bands.
    let band_phase = in.world_pos.y * 5.6 - in.time_s * 2.8;
    let band_wave = 0.5 + 0.5 * sin(band_phase);
    let band = smoothstep(0.48, 0.96, band_wave);

    // Angular facet swirl between amber and cyan.
    let swirl_angle = atan2(in.world_pos.x, in.world_pos.z + 2.5) * 3.0;
    let swirl = 0.5 + 0.5 * sin(swirl_angle + in.world_pos.y * 2.6 - in.time_s * 1.9);
    let blend_t = clamp(0.28 + 0.48 * swirl + 0.24 * (0.5 + 0.5 * sin(in.time_s * 2.1)), 0.0, 1.0);
    let glow_color = mix(amber, cyan, blend_t);

    let core_tint = mix(amber * 0.45, cyan * 0.55, clamp(n.y * 0.5 + 0.5, 0.0, 1.0));
    let base_lit = mix(in.base_color.rgb * 0.4, core_tint, 0.78) * diff;
    let pulse = 0.90 + 0.24 * (0.5 + 0.5 * sin(in.time_s * 3.4 + in.world_pos.y * 2.0));
    let energy = rim * 1.55 + band * 0.78 * pulse + 0.24;

    let rgb = base_lit + glow_color * energy + vec3<f32>(0.96, 0.98, 1.0) * spec;
    return vec4<f32>(rgb, 1.0);
}
