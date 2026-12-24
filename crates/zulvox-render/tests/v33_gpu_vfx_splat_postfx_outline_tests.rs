use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, GpuParticlePreset, GpuParticlesComponent,
    MeshComponent, OutlineConfig, PostFxVolumeComponent, PostFxVolumeShape, SpriteComponent,
    TerrainComponent, TerrainSplatBrushOp, TerrainSplatLayer, parse_scene_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_render::lut3d::{identity_lut_3d, parse_cube_lut};
use zulvox_sim::World;

fn render_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> image::RgbaImage {
    let req = RenderFrameRequest {
        width: Some(w),
        height: Some(h),
        alpha: Some(1.0),
        camera: None,
        save_path: None,
        include_base64: Some(false),
        ui_scale: None,
        render_width: None,
        render_height: None,
        split_screen: None,
    };
    let frame = renderer.render_png(world, &req).expect("render_png");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

fn mean_abs_diff(a: &image::RgbaImage, b: &image::RgbaImage) -> f64 {
    let (w, h) = a.dimensions();
    let mut sum = 0.0f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            sum += (i32::from(pa[c]) - i32::from(pb[c])).abs() as f64;
        }
    }
    sum / ((w * h * 3) as f64)
}

fn make_cube_text(size: u32, tint: [f32; 3]) -> String {
    let mut out = format!("TITLE \"Zulvox Test\"\nLUT_3D_SIZE {size}\n");
    let denom = (size - 1) as f32;
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let rr = (r as f32 / denom * tint[0]).clamp(0.0, 1.0);
                let gg = (g as f32 / denom * tint[1]).clamp(0.0, 1.0);
                let bb = (b as f32 / denom * tint[2]).clamp(0.0, 1.0);
                out.push_str(&format!("{rr:.5} {gg:.5} {bb:.5}\n"));
            }
        }
    }
    out
}

#[test]
fn v33_cube_lut_parser_positive_and_negative() {
    let lut2 = parse_cube_lut(&make_cube_text(2, [1.0, 1.0, 1.0])).expect("2x2x2 cube");
    assert_eq!(lut2.size, 2);
    assert_eq!(lut2.rgba.len(), 2 * 2 * 2 * 4);
    assert_eq!(identity_lut_3d(2).rgba, lut2.rgba);

    let lut17 = parse_cube_lut(&make_cube_text(17, [0.95, 1.0, 1.05])).expect("17x17x17 cube");
    assert_eq!(lut17.size, 17);
    assert_eq!(lut17.rgba.len(), 17 * 17 * 17 * 4);

    assert!(
        parse_cube_lut("0.0 0.0 0.0\n").is_err(),
        "missing LUT_3D_SIZE"
    );
    assert!(
        parse_cube_lut("LUT_3D_SIZE 2\n0.0 0.0 0.0\n").is_err(),
        "entry count mismatch"
    );
    assert!(
        parse_cube_lut("LUT_3D_SIZE 1\n0.0 0.0 0.0\n").is_err(),
        "out-of-range size 1"
    );
    assert!(
        parse_cube_lut("LUT_3D_SIZE 66\n").is_err(),
        "out-of-range size 66"
    );
}

#[test]
fn v33_gpu_particles_splat_postfx_and_outlines_render_outside_digest() {
    let dir = std::env::temp_dir().join("zulvox_v33_render_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/luts")).unwrap();
    let warm_cube = make_cube_text(17, [1.0, 0.55, 0.35]);
    std::fs::write(dir.join("assets/luts/warm.cube"), &warm_cube).unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };

    // --- 3D HDR Scene ---
    let mut scene_3d = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "V33Render3D",
                "space": "3d",
                "environment": {
                    "skyColor": "#1d2738",
                    "ambientIntensity": 0.45,
                    "postFx": { "exposure": 1.0, "bloom": { "enabled": true, "intensity": 0.2 } }
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 3.2, 8.5], "rotation": [-0.14, 0.0, 0.0, 0.99] },
                    "components": { "camera": { "kind": "fixed", "primary": true } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [6.0, 10.0, 5.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff5e0", "intensity": 2.8 } }
                }
            ]
        }"##,
    )
    .unwrap();
    scene_3d.assets.insert(
        "lut_warm".to_string(),
        AssetDecl {
            kind: AssetKind::Lut,
            path: "assets/luts/warm.cube".to_string(),
        },
    );
    let mut hero = EntityDoc::new("hero", "Hero");
    hero.transform.position = [0.0, 1.0, 0.0];
    hero.transform.scale = [1.8, 1.8, 1.8];
    hero = hero.with_component(Component::Mesh(MeshComponent {
        asset: "builtin:box".to_string(),
        color: Some("#4b78a8".to_string()),
        ..Default::default()
    }));
    scene_3d.entities.push(hero);

    let mut terr = EntityDoc::new("terr", "Terrain");
    terr.transform.position = [0.0, -1.0, 0.0];
    terr = terr.with_component(Component::Terrain(TerrainComponent {
        width: 24,
        depth: 24,
        size: [16.0, 16.0],
        height_scale: 3.0,
        seed: 7,
        ..Default::default()
    }));
    scene_3d.entities.push(terr);

    let world_base = World::from_scene(scene_3d.clone(), None, 1);
    let digest_base = world_base.digest().overall;
    let img_base = render_rgba(&mut renderer, &world_base, 320, 180);

    // 1. Add 4-layer splat + triplanar + brush op terrain.
    let mut scene_splat = scene_3d.clone();
    if let Some(Component::Terrain(tc)) = scene_splat
        .entities
        .iter_mut()
        .find(|e| e.id == "terr")
        .and_then(|e| e.components.0.get_mut("terrain"))
    {
        tc.splat_layers = vec![
            TerrainSplatLayer {
                name: "moss".to_string(),
                color: "#2ea844".to_string(),
                roughness: 0.9,
                metallic: 0.02,
                uv_scale: 6.0,
                albedo_map: None,
                normal_map: None,
                min_height: None,
                max_height: Some(0.45),
                min_slope_deg: None,
                max_slope_deg: Some(30.0),
            },
            TerrainSplatLayer {
                name: "slate".to_string(),
                color: "#8048c8".to_string(),
                roughness: 0.78,
                metallic: 0.08,
                uv_scale: 4.0,
                albedo_map: None,
                normal_map: None,
                min_height: None,
                max_height: None,
                min_slope_deg: Some(25.0),
                max_slope_deg: None,
            },
            TerrainSplatLayer {
                name: "snow".to_string(),
                color: "#eef4ff".to_string(),
                roughness: 0.65,
                metallic: 0.0,
                uv_scale: 5.0,
                albedo_map: None,
                normal_map: None,
                min_height: Some(0.75),
                max_height: None,
                min_slope_deg: None,
                max_slope_deg: None,
            },
            TerrainSplatLayer {
                name: "sand".to_string(),
                color: "#e6b850".to_string(),
                roughness: 0.85,
                metallic: 0.0,
                uv_scale: 6.0,
                albedo_map: None,
                normal_map: None,
                min_height: None,
                max_height: None,
                min_slope_deg: None,
                max_slope_deg: None,
            },
        ];
        tc.triplanar_enabled = true;
        tc.triplanar_slope_threshold_deg = 28.0;
        tc.splat_ops = vec![TerrainSplatBrushOp {
            x: 0.0,
            z: 0.0,
            radius: 5.0,
            layer: 3,
            strength: 0.9,
            falloff: 1.5,
        }];
    }
    let world_splat = World::from_scene(scene_splat.clone(), None, 1);
    let img_splat = render_rgba(&mut renderer, &world_splat, 320, 180);
    assert!(
        mean_abs_diff(&img_base, &img_splat) > 1.5,
        "4-layer triplanar splat terrain should differ visibly from flat terrain (diff={})",
        mean_abs_diff(&img_base, &img_splat)
    );

    // 2. Add 16,384 GPU particles emitter.
    let mut scene_gp = scene_splat.clone();
    let mut em = EntityDoc::new("embers", "Embers");
    em.transform.position = [0.0, 2.0, 2.0];
    em = em.with_component(Component::GpuParticles(GpuParticlesComponent {
        enabled: true,
        preset: GpuParticlePreset::Embers,
        count: 16_384,
        bounds_extents: [6.0, 3.0, 4.0],
        gravity: 0.25,
        velocity: [0.0, 0.6, 0.0],
        turbulence_strength: 1.0,
        turbulence_frequency: 0.4,
        size_range: [0.09, 0.22],
        lifetime_range: [2.0, 5.0],
        color_start: "#ffdf66".to_string(),
        color_end: "#ff5a1a".to_string(),
        texture: None,
        flipbook_grid: None,
        soft_depth_fade: 0.5,
        depth_collision: false,
        collision_bounce: 0.3,
        seed: 11,
    }));
    scene_gp.entities.push(em);
    let world_gp = World::from_scene(scene_gp.clone(), None, 1);
    let img_gp = render_rgba(&mut renderer, &world_gp, 320, 180);
    assert!(
        mean_abs_diff(&img_splat, &img_gp) > 1.0,
        "16,384 GPU particles should render visibly (diff={})",
        mean_abs_diff(&img_splat, &img_gp)
    );

    // 3. Add postFxVolume + .cube LUT.
    let mut scene_pfx = scene_gp.clone();
    scene_pfx
        .entities
        .push(
            EntityDoc::new("grade", "Grade").with_component(Component::PostFxVolume(
                PostFxVolumeComponent {
                    enabled: true,
                    shape: PostFxVolumeShape::Box,
                    global: true,
                    extents: [10.0, 10.0, 10.0],
                    radius: 10.0,
                    blend_distance: 2.0,
                    priority: 1,
                    exposure: Some(1.05),
                    bloom_intensity: None,
                    vignette: Some(0.15),
                    saturation: Some(1.1),
                    contrast: Some(1.08),
                    temperature: Some(0.35),
                    tint: Some(0.05),
                    lut_asset: Some("lut_warm".to_string()),
                    lut_intensity: 0.9,
                },
            )),
        );
    let world_pfx = World::from_scene(scene_pfx.clone(), None, 1);
    let img_pfx = render_rgba(&mut renderer, &world_pfx, 320, 180);
    assert!(
        mean_abs_diff(&img_gp, &img_pfx) > 4.0,
        "postFxVolume + warm .cube LUT should shift image tone (diff={})",
        mean_abs_diff(&img_gp, &img_pfx)
    );

    // 4. Add 3D mesh silhouette outline.
    let mut scene_out = scene_pfx.clone();
    if let Some(Component::Mesh(mc)) = scene_out
        .entities
        .iter_mut()
        .find(|e| e.id == "hero")
        .and_then(|e| e.components.0.get_mut("mesh"))
    {
        mc.outline = Some(OutlineConfig {
            enabled: true,
            color: "#ffdd33".to_string(),
            width_px: 4.0,
        });
    }
    let world_out = World::from_scene(scene_out, None, 1);
    let img_out = render_rgba(&mut renderer, &world_out, 320, 180);
    assert!(
        mean_abs_diff(&img_pfx, &img_out) > 0.3,
        "3D silhouette outline should draw distinct edge pixels (diff={})",
        mean_abs_diff(&img_pfx, &img_out)
    );

    // 5. Digest invariance check (note adding terrain splat/outline keeps entity count unchanged
    //    when toggled in-place on existing entities).
    let mut world_toggle = World::from_scene(scene_3d.clone(), None, 1);
    if let Some(ent) = world_toggle.entities.get_mut("hero")
        && let Some(Component::Mesh(mc)) = ent.components.get_mut("mesh")
    {
        mc.outline = Some(OutlineConfig {
            enabled: true,
            color: "#00ffee".to_string(),
            width_px: 3.0,
        });
    }
    if let Some(ent) = world_toggle.entities.get_mut("terr")
        && let Some(Component::Terrain(tc)) = ent.components.get_mut("terrain")
    {
        tc.triplanar_enabled = true;
        tc.splat_layers.push(TerrainSplatLayer {
            name: "rock".to_string(),
            albedo_map: None,
            normal_map: None,
            color: "#6b7280".to_string(),
            roughness: 0.85,
            metallic: 0.04,
            uv_scale: 4.0,
            min_height: None,
            max_height: None,
            min_slope_deg: None,
            max_slope_deg: None,
        });
        tc.splat_ops.push(TerrainSplatBrushOp {
            x: 0.0,
            z: 0.0,
            radius: 4.0,
            layer: 0,
            strength: 0.5,
            falloff: 1.5,
        });
    }
    assert_eq!(
        digest_base,
        world_toggle.digest().overall,
        "outline and terrain splat/triplanar fields must stay strictly outside StateDigest"
    );

    // --- 2D SDR Scene ---
    let mut scene_2d = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "V33Render2D", "space": "2d", "environment": { "skyColor": "#142028" } },
            "entities": [
                {
                    "id": "cam2d",
                    "name": "Cam2D",
                    "transform": { "position": [0.0, 0.0, 10.0] },
                    "components": { "camera": { "kind": "ortho-2d", "orthoSize": 6.0, "primary": true } }
                }
            ]
        }"##,
    )
    .unwrap();
    scene_2d.assets.insert(
        "lut_warm".to_string(),
        AssetDecl {
            kind: AssetKind::Lut,
            path: "assets/luts/warm.cube".to_string(),
        },
    );
    scene_2d.entities.push(
        EntityDoc::new("gem", "Gem").with_component(Component::Sprite(SpriteComponent {
            color: Some("#48c090".to_string()),
            size: [2.5, 2.5],
            ..Default::default()
        })),
    );
    let world_2d_base = World::from_scene(scene_2d.clone(), None, 1);
    let img_2d_base = render_rgba(&mut renderer, &world_2d_base, 320, 180);

    let mut scene_2d_fx = scene_2d.clone();
    if let Some(Component::Sprite(sc)) = scene_2d_fx
        .entities
        .iter_mut()
        .find(|e| e.id == "gem")
        .and_then(|e| e.components.0.get_mut("sprite"))
    {
        sc.outline = Some(OutlineConfig {
            enabled: true,
            color: "#ffee55".to_string(),
            width_px: 4.0,
        });
    }
    scene_2d_fx
        .entities
        .push(
            EntityDoc::new("spores", "Spores").with_component(Component::GpuParticles(
                GpuParticlesComponent {
                    enabled: true,
                    preset: GpuParticlePreset::Spores,
                    count: 2048,
                    bounds_extents: [6.0, 4.0, 1.0],
                    gravity: 0.0,
                    velocity: [0.2, 0.3, 0.0],
                    turbulence_strength: 0.9,
                    turbulence_frequency: 0.5,
                    size_range: [0.15, 0.3],
                    lifetime_range: [2.0, 4.0],
                    color_start: "#9effbb".to_string(),
                    color_end: "#22aa66".to_string(),
                    texture: None,
                    flipbook_grid: None,
                    soft_depth_fade: 0.5,
                    depth_collision: false,
                    collision_bounce: 0.2,
                    seed: 5,
                },
            )),
        );
    scene_2d_fx
        .entities
        .push(
            EntityDoc::new("grade2d", "Grade2D").with_component(Component::PostFxVolume(
                PostFxVolumeComponent {
                    enabled: true,
                    shape: PostFxVolumeShape::Box,
                    global: true,
                    extents: [10.0, 10.0, 10.0],
                    radius: 10.0,
                    blend_distance: 1.0,
                    priority: 1,
                    exposure: Some(1.05),
                    bloom_intensity: None,
                    vignette: Some(0.1),
                    saturation: Some(1.05),
                    contrast: Some(1.05),
                    temperature: Some(0.25),
                    tint: None,
                    lut_asset: Some("lut_warm".to_string()),
                    lut_intensity: 0.85,
                },
            )),
        );
    let world_2d_fx = World::from_scene(scene_2d_fx, None, 1);
    let img_2d_fx = render_rgba(&mut renderer, &world_2d_fx, 320, 180);
    assert!(
        mean_abs_diff(&img_2d_base, &img_2d_fx) > 2.0,
        "2D GPU spores + SDR LUT grade + sprite outline should differ visibly (diff={})",
        mean_abs_diff(&img_2d_base, &img_2d_fx)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
