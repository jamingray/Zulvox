fn shade_surface(in: SurfaceInput) -> vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(in.view_dir);
    let key_dir = normalize(vec3<f32>(0.25, 0.92, 0.30));
    let diff = max(dot(n, key_dir), 0.0) * 0.45 + 0.55;

    let altar_center = vec2<f32>(0.0, -2.0);
    let rel = in.world_pos.xz - altar_center;
    let dist = length(rel);
    let angle = atan2(rel.y, rel.x);

    // Obsidian slate floor with subtle stone tile seams.
    let tile_coord = fract(in.world_pos.xz * 0.5);
    let seam_x = min(tile_coord.x, 1.0 - tile_coord.x);
    let seam_z = min(tile_coord.y, 1.0 - tile_coord.y);
    let seam_mask = 1.0 - smoothstep(0.015, 0.045, min(seam_x, seam_z));
    let checker = (floor(in.world_pos.x * 0.5) + floor(in.world_pos.z * 0.5)) * 0.5;
    let alt = step(0.25, fract(checker));
    let stone_a = vec3<f32>(0.075, 0.088, 0.125);
    let stone_b = vec3<f32>(0.055, 0.064, 0.095);
    let stone = mix(stone_a, stone_b, alt) * diff;

    // Glowing gold concentric geometric rune rings radiating from (0, 0, -2).
    let gold = select(in.p0.rgb, vec3<f32>(1.0, 0.74, 0.24), length(in.p0.rgb) < 0.001);
    let cyan_hint = select(in.p1.rgb, vec3<f32>(0.22, 0.80, 0.96), length(in.p1.rgb) < 0.001);

    let ring_r1 = 1.0 - smoothstep(0.03, 0.11, abs(dist - 1.95));
    let ring_r2 = 1.0 - smoothstep(0.03, 0.10, abs(dist - 3.65));
    let ring_r3 = 1.0 - smoothstep(0.04, 0.12, abs(dist - 5.45));
    let ring_r4 = 1.0 - smoothstep(0.04, 0.14, abs(dist - 7.15));

    // Radial rune rays and notched glyphs between rings.
    let spoke_wave = abs(sin(angle * 4.0));
    let spokes = (1.0 - smoothstep(0.02, 0.065, spoke_wave))
        * smoothstep(1.85, 2.05, dist)
        * (1.0 - smoothstep(5.35, 5.65, dist));

    let glyph_band = smoothstep(2.4, 2.55, dist) * (1.0 - smoothstep(3.15, 3.3, dist));
    let glyph_ticks = step(0.55, sin(angle * 16.0 + floor(dist * 2.0) * 0.8)) * glyph_band;

    let pulse = 0.82 + 0.22 * sin(in.time_s * 1.8 - dist * 0.9);
    let inner_glow = exp(-dist * 0.52) * 0.34;
    let grid_rune = seam_mask * exp(-dist * 0.16) * 0.28;

    let rune_mask = clamp(ring_r1 * 1.15 + ring_r2 * 0.95 + ring_r3 * 0.8 + ring_r4 * 0.5 + spokes * 0.9 + glyph_ticks * 0.7, 0.0, 1.4);
    let fres = pow(max(1.0 - clamp(dot(n, v), 0.0, 1.0), 0.0), 3.0) * 0.08;

    let rgb = stone * (1.0 - seam_mask * 0.35)
        + gold * (rune_mask * pulse * 1.05 + grid_rune)
        + cyan_hint * inner_glow * (0.85 + 0.15 * sin(in.time_s * 2.6))
        + vec3<f32>(0.22, 0.28, 0.42) * fres;

    return vec4<f32>(rgb, 1.0);
}
