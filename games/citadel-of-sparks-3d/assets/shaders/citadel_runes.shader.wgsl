fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let key_dir = normalize(vec3<f32>(0.28, 0.90, 0.34));
    let diff = max(dot(n, key_dir), 0.0) * 0.42 + 0.64;

    let center = vec2<f32>(0.0, 0.5);
    let rel = in.world_pos.xz - center;
    let dist = length(rel);
    let angle = atan2(rel.y, rel.x);

    // Bright carved temple slate with crisp stone tile seams.
    let tile_uv = fract(in.world_pos.xz * 0.5);
    let seam_x = min(tile_uv.x, 1.0 - tile_uv.x);
    let seam_z = min(tile_uv.y, 1.0 - tile_uv.y);
    let seam = 1.0 - smoothstep(0.015, 0.048, min(seam_x, seam_z));
    let checker = (floor(in.world_pos.x * 0.5) + floor(in.world_pos.z * 0.5)) * 0.5;
    let alt = step(0.25, fract(checker));
    let slate_a = vec3<f32>(0.22, 0.26, 0.35);
    let slate_b = vec3<f32>(0.17, 0.21, 0.29);
    let stone = mix(slate_a, slate_b, alt) * diff;

    // Luminous cyan and gold concentric citadel runes.
    let gold = select(in.p0.rgb, vec3<f32>(1.0, 0.78, 0.22), length(in.p0.rgb) < 0.001);
    let cyan = select(in.p1.rgb, vec3<f32>(0.18, 0.88, 1.0), length(in.p1.rgb) < 0.001);

    let ring1 = 1.0 - smoothstep(0.04, 0.14, abs(dist - 1.8));
    let ring2 = 1.0 - smoothstep(0.04, 0.14, abs(dist - 3.6));
    let ring3 = 1.0 - smoothstep(0.05, 0.16, abs(dist - 5.4));
    let ring4 = 1.0 - smoothstep(0.05, 0.18, abs(dist - 7.1));

    let spoke_wave = abs(sin(angle * 4.0));
    let spokes = (1.0 - smoothstep(0.025, 0.075, spoke_wave))
        * smoothstep(1.7, 1.95, dist)
        * (1.0 - smoothstep(5.3, 5.6, dist));

    let tick_band = smoothstep(2.35, 2.55, dist) * (1.0 - smoothstep(3.05, 3.25, dist));
    let ticks = step(0.45, sin(angle * 16.0 + floor(dist * 2.0) * 0.7)) * tick_band;

    let pulse = 0.86 + 0.22 * sin(in.time_s * 2.0 - dist * 0.8);
    let cyan_mask = clamp(ring1 * 1.15 + ring3 * 0.95 + spokes * 0.85, 0.0, 1.35);
    let gold_mask = clamp(ring2 * 1.1 + ring4 * 0.72 + ticks * 0.8, 0.0, 1.35);
    let center_glow = exp(-dist * 0.45) * 0.40;
    let seam_glow = seam * exp(-dist * 0.12) * 0.26;
    let fres = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), 3.0) * 0.10;

    let rgb = stone * (1.0 - seam * 0.28)
        + cyan * (cyan_mask * pulse * 0.92 + center_glow + seam_glow)
        + gold * (gold_mask * pulse * 0.95)
        + vec3<f32>(0.35, 0.50, 0.72) * fres;

    return vec4<f32>(rgb, 1.0);
}
