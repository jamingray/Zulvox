fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let sun_dir = normalize(vec3<f32>(0.36, 0.88, 0.32));
    let diff = max(dot(n, sun_dir), 0.0) * 0.40 + 0.62;

    let rel = in.world_pos.xz;
    let dist = length(rel);
    let angle = atan2(rel.y, rel.x);

    // Sunlit ivory observatory marble tiles with subtle slate veining.
    let tile_uv = fract(in.world_pos.xz * 0.5);
    let seam_x = min(tile_uv.x, 1.0 - tile_uv.x);
    let seam_z = min(tile_uv.y, 1.0 - tile_uv.y);
    let seam = 1.0 - smoothstep(0.015, 0.045, min(seam_x, seam_z));
    let checker = (floor(in.world_pos.x * 0.5) + floor(in.world_pos.z * 0.5)) * 0.5;
    let alt = step(0.25, fract(checker));

    let marble_a = vec3<f32>(0.76, 0.78, 0.82);
    let marble_b = vec3<f32>(0.64, 0.68, 0.75);
    let vein = 0.5 + 0.5 * sin(in.world_pos.x * 1.4 + sin(in.world_pos.z * 1.1) * 1.8);
    let stone = mix(marble_a, marble_b, alt * 0.65 + vein * 0.25) * diff;

    // Brass and azure astrolabe star-chart inlays.
    let brass = select(in.p0.rgb, vec3<f32>(0.92, 0.72, 0.28), length(in.p0.rgb) < 0.001);
    let azure = select(in.p1.rgb, vec3<f32>(0.24, 0.78, 0.96), length(in.p1.rgb) < 0.001);

    let ring1 = 1.0 - smoothstep(0.04, 0.13, abs(dist - 2.4));
    let ring2 = 1.0 - smoothstep(0.04, 0.13, abs(dist - 4.8));
    let ring3 = 1.0 - smoothstep(0.05, 0.15, abs(dist - 7.4));
    let ring4 = 1.0 - smoothstep(0.05, 0.16, abs(dist - 9.4));

    let spoke_wave = abs(sin(angle * 4.0));
    let spokes = (1.0 - smoothstep(0.02, 0.065, spoke_wave))
        * smoothstep(2.2, 2.5, dist)
        * (1.0 - smoothstep(7.2, 7.6, dist));

    let tick_band = smoothstep(3.2, 3.4, dist) * (1.0 - smoothstep(3.8, 4.0, dist));
    let ticks = step(0.45, sin(angle * 16.0)) * tick_band;

    let pulse = 0.88 + 0.14 * sin(in.time_s * 1.8 - dist * 0.6);
    let brass_mask = clamp(ring1 * 0.95 + ring3 * 0.90 + spokes * 0.75 + ticks * 0.70, 0.0, 1.2);
    let azure_mask = clamp(ring2 * 0.85 + ring4 * 0.65, 0.0, 1.0);
    let fres = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), 3.0) * 0.12;

    let rgb = stone * (1.0 - seam * 0.22 - brass_mask * 0.35)
        + brass * (brass_mask * 0.85)
        + azure * (azure_mask * pulse * 0.75)
        + vec3<f32>(0.55, 0.72, 0.92) * fres;

    return vec4<f32>(rgb, 1.0);
}
