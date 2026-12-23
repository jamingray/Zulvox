fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let ndotv = clamp(dot(n, v), 0.0, 1.0);

    let gold = select(in.p0.rgb, vec3<f32>(1.0, 0.72, 0.22), length(in.p0.rgb) < 0.001);
    let cyan = select(in.p1.rgb, vec3<f32>(0.20, 0.86, 1.0), length(in.p1.rgb) < 0.001);

    let sun_dir = normalize(vec3<f32>(0.42, 0.82, 0.38));
    let half_vec = normalize(sun_dir + v);
    let diff = max(dot(n, sun_dir), 0.0) * 0.55 + 0.36;
    let spec = pow(max(dot(n, half_vec), 0.0), 48.0) * 0.90;

    let rim = pow(max(1.0 - ndotv, 0.0), 1.9);
    let wave = 0.5 + 0.5 * sin(in.world_pos.y * 5.2 - in.time_s * 2.6);
    let band = smoothstep(0.42, 0.94, wave);

    let facet_angle = atan2(in.world_pos.x, in.world_pos.z + 0.5) * 3.0;
    let swirl = 0.5 + 0.5 * sin(facet_angle + in.world_pos.y * 2.4 - in.time_s * 1.7);
    let glow_tint = mix(gold, cyan, clamp(0.32 + 0.52 * swirl, 0.0, 1.0));

    let base = mix(in.base_color.rgb * 0.45, cyan * 0.60, clamp(n.y * 0.5 + 0.5, 0.0, 1.0)) * diff;
    let pulse = 0.92 + 0.18 * sin(in.time_s * 3.0 + in.world_pos.y * 2.2);
    let energy = rim * 1.35 + band * 0.68 * pulse + 0.22;

    let rgb = base + glow_tint * energy + vec3<f32>(0.98, 0.98, 1.0) * spec;
    return vec4<f32>(rgb, 1.0);
}
