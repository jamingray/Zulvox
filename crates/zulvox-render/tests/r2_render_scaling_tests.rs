use std::fs;
use std::path::{Path, PathBuf};

use image::{Rgba, RgbaImage};
use zulvox_contract::{
    AssetDecl, AssetKind, CameraComponent, CameraKind, CameraProjection, Component, EntityDoc,
    EnvironmentConfig, LightComponent, LightKind, MeshComponent, MultiplayerConfig, SceneDocument,
    SceneMeta, SceneSpace, SplitScreenConfig, SplitScreenLayout, TerrainComponent, TerrainOp,
    TerrainSplatLayer,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::{WgpuRenderer, compute_split_viewports};
use zulvox_sim::{World, terrain_sync};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(dir.join("assets")).expect("create temp assets dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_solid_png(path: &Path, rgba: [u8; 4], w: u32, h: u32) {
    let img = RgbaImage::from_pixel(w, h, Rgba(rgba));
    img.save(path).expect("save png");
}

fn make_splitscreen_parity_scene(with_terrain: bool) -> SceneDocument {
    let colors = ["#38bdf8", "#fb7185", "#34d399", "#fbbf24"];
    let mut entities = vec![
        EntityDoc::new("sun", "Sun")
            .with_position([6.0, 12.0, 6.0])
            .with_component(Component::Light(LightComponent {
                kind: LightKind::Directional,
                color: "#fff8e8".to_string(),
                intensity: 2.4,
                range: None,
                angle_deg: None,
                cast_shadow: true,
            })),
    ];
    if with_terrain {
        entities.push(
            EntityDoc::new("terrain", "Terrain").with_component(Component::Terrain(
                TerrainComponent {
                    width: 65,
                    depth: 65,
                    size: [140.0, 140.0],
                    height_scale: 1.0,
                    seed: 17,
                    ops: vec![TerrainOp::Fbm {
                        octaves: 3,
                        frequency: 0.05,
                        amplitude: 1.2,
                        lacunarity: 2.0,
                        gain: 0.5,
                    }],
                    ..TerrainComponent::default()
                },
            )),
        );
    }
    for (i, hex) in colors.iter().enumerate() {
        let base_x = (i as f32) * 30.0 - 45.0;
        entities.push(
            EntityDoc::new(format!("target_{i}"), format!("Target {i}"))
                .with_position([base_x, 2.5, 0.0])
                .with_component(Component::Mesh(MeshComponent {
                    asset: "builtin:box".to_string(),
                    color: Some((*hex).to_string()),
                    metallic: Some(0.15),
                    roughness: Some(0.45),
                    cast_shadow: true,
                    receive_shadow: true,
                    ..Default::default()
                })),
        );
        entities.push(
            EntityDoc::new(format!("cam_{i}"), format!("Cam {i}"))
                .with_position([base_x, 4.0, 4.5])
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::Follow,
                    projection: CameraProjection::Perspective,
                    fov: Some(55.0),
                    ortho_size: None,
                    pixels_per_unit: None,
                    pixel_snap: None,
                    primary: i == 0,
                    target: Some(format!("target_{i}")),
                    distance: Some(4.0),
                    near: Some(0.1),
                    far: Some(120.0),
                    player_index: Some(i as u8),
                    target_offset: None,
                    collision_pullback: None,
                    collision_margin: None,
                    mouse_sensitivity: None,
                    min_pitch_deg: None,
                    max_pitch_deg: None,
                    orbit_yaw_deg: None,
                    orbit_pitch_deg: None,
                    lock_cursor: None,
                })),
        );
    }
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "R2SplitParity".to_string(),
            space: SceneSpace::ThreeD,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: Some(EnvironmentConfig {
                sky_color: Some("#0b1220".to_string()),
                ambient_color: Some("#94a3b8".to_string()),
                ambient_intensity: Some(0.55),
                ..EnvironmentConfig::default()
            }),
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: 4,
                split_screen: Some(SplitScreenConfig {
                    enabled: true,
                    players: 4,
                    layout: SplitScreenLayout::Grid,
                    divider_width_px: 4,
                    divider_color: "#0f172a".to_string(),
                    show_player_badges: false,
                }),
                ..MultiplayerConfig::default()
            }),
            scene_kind: Default::default(),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

fn make_terrain_edit_scene(with_splat: bool) -> (SceneDocument, TerrainComponent) {
    let mut tc = TerrainComponent {
        width: 129,
        depth: 129,
        size: [64.0, 64.0],
        height_scale: 1.0,
        seed: 42,
        ops: vec![
            TerrainOp::Fbm {
                octaves: 3,
                frequency: 0.08,
                amplitude: 2.0,
                lacunarity: 2.0,
                gain: 0.5,
            },
            // Anchor min and max outside the edit area so partial valley edits preserve min_max.
            TerrainOp::RaiseLower {
                x: -24.0,
                z: -24.0,
                radius: 4.0,
                delta: 8.0,
                falloff: 1.0,
            },
            TerrainOp::RaiseLower {
                x: 24.0,
                z: 24.0,
                radius: 4.0,
                delta: -8.0,
                falloff: 1.0,
            },
        ],
        ..TerrainComponent::default()
    };
    if with_splat {
        tc.triplanar_enabled = true;
        tc.splat_layers = vec![
            TerrainSplatLayer {
                name: "grass".to_string(),
                albedo_map: None,
                normal_map: None,
                color: "#3f6b3c".to_string(),
                roughness: 0.85,
                metallic: 0.0,
                uv_scale: 8.0,
                min_height: None,
                max_height: None,
                min_slope_deg: None,
                max_slope_deg: None,
            },
            TerrainSplatLayer {
                name: "rock".to_string(),
                albedo_map: None,
                normal_map: None,
                color: "#64748b".to_string(),
                roughness: 0.75,
                metallic: 0.0,
                uv_scale: 6.0,
                min_height: None,
                max_height: None,
                min_slope_deg: Some(20.0),
                max_slope_deg: None,
            },
        ];
    }
    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "R2TerrainRevision".to_string(),
            space: SceneSpace::ThreeD,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: Some(EnvironmentConfig {
                sky_color: Some("#0b1220".to_string()),
                ambient_color: Some("#cbd5e1".to_string()),
                ambient_intensity: Some(0.65),
                ..EnvironmentConfig::default()
            }),
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: None,
            scene_kind: Default::default(),
        },
        assets: Default::default(),
        entities: vec![
            EntityDoc::new("sun", "Sun")
                .with_position([4.0, 12.0, 4.0])
                .with_component(Component::Light(LightComponent {
                    kind: LightKind::Directional,
                    color: "#ffffff".to_string(),
                    intensity: 2.2,
                    range: None,
                    angle_deg: None,
                    cast_shadow: false,
                })),
            EntityDoc::new("terrain", "Terrain").with_component(Component::Terrain(tc.clone())),
            EntityDoc::new("mover", "Mover")
                .with_position([0.0, 4.0, 0.0])
                .with_component(Component::Mesh(MeshComponent {
                    asset: "builtin:box".to_string(),
                    color: Some("#38bdf8".to_string()),
                    ..Default::default()
                })),
            EntityDoc::new("cam", "Cam")
                .with_position([0.0, 16.0, 26.0])
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::Fixed,
                    projection: CameraProjection::Perspective,
                    fov: Some(55.0),
                    ortho_size: None,
                    pixels_per_unit: None,
                    pixel_snap: None,
                    primary: true,
                    target: None,
                    distance: None,
                    near: Some(0.1),
                    far: Some(200.0),
                    player_index: None,
                    target_offset: None,
                    collision_pullback: None,
                    collision_margin: None,
                    mouse_sensitivity: None,
                    min_pitch_deg: None,
                    max_pitch_deg: None,
                    orbit_yaw_deg: None,
                    orbit_pitch_deg: None,
                    lock_cursor: None,
                })),
        ],
        ui: None,
    };
    (scene, tc)
}

fn render_rgba(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    split_screen: Option<SplitScreenConfig>,
) -> RgbaImage {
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
        split_screen,
    };
    let frame = renderer.render_png(world, &req).expect("render_png");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

#[test]
fn r2_5_4view_splitscreen_pixel_parity_and_isolated_view_state() {
    let Ok(mut split_renderer) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let scene = make_splitscreen_parity_scene(true);
    let mut world = World::from_scene(scene.clone(), None, 1);

    let split_cfg = SplitScreenConfig {
        enabled: true,
        players: 4,
        layout: SplitScreenLayout::Grid,
        divider_width_px: 4,
        divider_color: "#0f172a".to_string(),
        show_player_badges: false,
    };
    let w = 640;
    let h = 360;
    let viewports = compute_split_viewports(w, h, &split_cfg);
    assert_eq!(viewports.len(), 4);

    // Render 3 frames in 4-view splitscreen (moving targets so cameras & temporal state change).
    for step in 0..3 {
        if step > 0 {
            for i in 0..4 {
                let id = format!("target_{i}");
                let _ = world.set_entity_position(
                    &id,
                    [(i as f32) * 30.0 - 45.0, 2.5 + step as f32 * 0.25, 0.0],
                );
            }
            world.step_tick();
        }
        let _ = render_rgba(&mut split_renderer, &world, w, h, Some(split_cfg.clone()));
    }

    let split_img = render_rgba(&mut split_renderer, &world, w, h, Some(split_cfg.clone()));

    // Verify per-view FrameSamples and single terrain build across all 4 views!
    let samples = split_renderer.frame_samples();
    let tail = &samples[samples.len() - 4..];
    for (idx, s) in tail.iter().enumerate() {
        assert_eq!(s.view_id, idx as u32);
        assert!(s.draw_count > 0);
        assert!(s.resident_cpu_bytes > 0);
        assert!(s.resident_gpu_bytes > 0);
    }
    let tstats = split_renderer
        .terrain_gpu_stats("terrain")
        .expect("terrain stats present");
    assert_eq!(
        tstats.rebuild_count, 1,
        "4-view splitscreen must build terrain once, not per view"
    );
    assert_eq!(
        tstats.last_uploaded_vertex_bytes, 0,
        "steady frame terrain must upload 0 vertex bytes"
    );

    // Render each player's camera in a fresh solo renderer at exact tile dimensions and compare pixels!
    for (idx, vp) in viewports.iter().enumerate() {
        let mut solo_renderer = WgpuRenderer::new_offscreen(None).expect("solo renderer");
        let mut solo_scene = make_splitscreen_parity_scene(true);
        solo_scene.meta.multiplayer = None;
        for entity in &mut solo_scene.entities {
            for comp in entity.components.0.values_mut() {
                if let Component::Camera(cam) = comp {
                    cam.primary = cam.player_index == Some(idx as u8);
                    cam.player_index = None;
                }
            }
        }
        let mut solo_world = World::from_scene(solo_scene, None, 1);
        for step in 1..3 {
            for i in 0..4 {
                let id = format!("target_{i}");
                let _ = solo_world.set_entity_position(
                    &id,
                    [(i as f32) * 30.0 - 45.0, 2.5 + step as f32 * 0.25, 0.0],
                );
            }
            solo_world.step_tick();
        }

        let solo_frame = solo_renderer
            .render_png(
                &solo_world,
                &RenderFrameRequest {
                    width: Some(vp.width),
                    height: Some(vp.height),
                    alpha: Some(1.0),
                    camera: None,
                    split_screen: Some(SplitScreenConfig {
                        enabled: false,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            )
            .expect("solo render");
        let solo_img = image::load_from_memory(&solo_frame.png_bytes)
            .expect("decode solo")
            .to_rgba8();

        // Compare interior region of each viewport (excluding 2px bilinear edge from blit).
        let mut max_channel_diff = 0i32;
        let mut diff_pixels = 0usize;
        for y in 2..(vp.height - 2) {
            for x in 2..(vp.width - 2) {
                let sp = split_img.get_pixel(vp.x + x, vp.y + y).0;
                let rp = solo_img.get_pixel(x, y).0;
                let d = (sp[0] as i32 - rp[0] as i32)
                    .abs()
                    .max((sp[1] as i32 - rp[1] as i32).abs())
                    .max((sp[2] as i32 - rp[2] as i32).abs());
                max_channel_diff = max_channel_diff.max(d);
                if d > 2 {
                    diff_pixels += 1;
                }
            }
        }
        assert!(
            diff_pixels == 0 && max_channel_diff <= 2,
            "viewport {idx} diverged from isolated solo camera render: diff_pixels={diff_pixels}, max_diff={max_channel_diff}"
        );
    }
}

#[test]
fn r2_5_terrain_zero_steady_rebuilds_and_changed_range_partial_upload() {
    let Ok(mut renderer) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let (scene, mut tc) = make_terrain_edit_scene(false);
    let mut world = World::from_scene(scene, None, 1);

    // Frame 1: initial terrain build.
    let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    let s1 = renderer
        .terrain_gpu_stats("terrain")
        .expect("terrain stats after frame 1");
    assert_eq!(s1.terrain_revision, 1);
    assert_eq!(s1.rebuild_count, 1);
    assert_eq!(s1.partial_upload_count, 0);
    assert_eq!(s1.last_uploaded_vertex_bytes, s1.total_vertex_bytes);
    assert_eq!(s1.last_uploaded_index_bytes, s1.total_index_bytes);
    assert!(s1.total_vertex_bytes > 0);
    assert!(s1.total_index_bytes > 0);

    // Frames 2..=6: mover entity moves (`state_revision` increments), terrain untouched -> 0 rebuilds, 0 uploads!
    for step in 1..=5 {
        let _ = world.set_entity_position("mover", [step as f32 * 0.4, 4.0, 0.0]);
        world.step_tick();
        let _ = render_rgba(&mut renderer, &world, 320, 180, None);
        let sk = renderer
            .terrain_gpu_stats("terrain")
            .expect("terrain stats on steady frame");
        assert_eq!(sk.terrain_revision, 1);
        assert_eq!(sk.rebuild_count, 1);
        assert_eq!(sk.partial_upload_count, 0);
        assert_eq!(
            sk.last_uploaded_vertex_bytes, 0,
            "steady frame {step} must upload 0 vertex bytes"
        );
        assert_eq!(
            sk.last_uploaded_index_bytes, 0,
            "steady frame {step} must upload 0 index bytes"
        );
        assert_eq!(sk.dirty_tiles, 0);
    }

    // Apply a localized partial height edit in the interior (preserving min/max and topology).
    tc.ops.push(TerrainOp::RaiseLower {
        x: 0.0,
        z: 0.0,
        radius: 6.0,
        delta: 2.5,
        falloff: 1.5,
    });
    let tx = world.entities["terrain"].world_transform;
    let _ = terrain_sync::prepare_terrain_entity(&mut world, "terrain", &tx, &tc);
    if let Some(ent) = world.entities.get_mut("terrain") {
        ent.components
            .insert("terrain".to_string(), Component::Terrain(tc.clone()));
    }
    let edited_img = render_rgba(&mut renderer, &world, 320, 180, None);
    let s_edit = renderer
        .terrain_gpu_stats("terrain")
        .expect("terrain stats after partial edit");
    assert_eq!(s_edit.terrain_revision, 2);
    assert_eq!(
        s_edit.rebuild_count, 1,
        "partial height edit must reuse GPU buffers without full rebuild"
    );
    assert_eq!(s_edit.partial_upload_count, 1);
    assert_eq!(
        s_edit.last_uploaded_index_bytes, 0,
        "partial height edit must upload 0 index bytes"
    );
    assert!(
        s_edit.last_uploaded_vertex_bytes > 0
            && s_edit.last_uploaded_vertex_bytes < s_edit.total_vertex_bytes / 2,
        "expected partial vertex upload << total ({} vs {})",
        s_edit.last_uploaded_vertex_bytes,
        s_edit.total_vertex_bytes
    );
    assert!(
        s_edit.dirty_tiles > 0 && s_edit.dirty_tiles < s_edit.total_tiles,
        "expected only affected tiles dirty ({} / {})",
        s_edit.dirty_tiles,
        s_edit.total_tiles
    );

    // Pixel parity check against a brand-new renderer doing a full build of the edited terrain.
    let mut fresh_renderer = WgpuRenderer::new_offscreen(None).expect("fresh renderer");
    let fresh_img = render_rgba(&mut fresh_renderer, &world, 320, 180, None);
    assert_eq!(
        edited_img.as_raw(),
        fresh_img.as_raw(),
        "incremental dirty-range terrain upload must produce pixel-identical output to full rebuild"
    );

    // Splat terrain steady-frame check as well.
    let (splat_scene, _) = make_terrain_edit_scene(true);
    let mut splat_world = World::from_scene(splat_scene, None, 1);
    let mut splat_renderer = WgpuRenderer::new_offscreen(None).expect("splat renderer");
    let _ = render_rgba(&mut splat_renderer, &splat_world, 256, 144, None);
    splat_world.step_tick();
    let _ = render_rgba(&mut splat_renderer, &splat_world, 256, 144, None);
    let ss = splat_renderer
        .terrain_gpu_stats("terrain")
        .expect("splat terrain stats");
    assert_eq!(ss.rebuild_count, 1);
    assert_eq!(ss.last_uploaded_vertex_bytes, 0);
    assert_eq!(ss.last_uploaded_index_bytes, 0);
}

#[test]
fn r2_5_residency_budget_evicts_lru_assets_and_reports_frame_sample() {
    let dir = TempDir::new("zulvox-r2-residency");
    write_solid_png(
        &dir.path().join("assets/t0.png"),
        [240, 20, 20, 255],
        64,
        64,
    );
    write_solid_png(
        &dir.path().join("assets/t1.png"),
        [20, 240, 20, 255],
        64,
        64,
    );
    write_solid_png(
        &dir.path().join("assets/t2.png"),
        [20, 20, 240, 255],
        64,
        64,
    );

    let Ok(mut renderer) = WgpuRenderer::new_offscreen(Some(dir.path().to_path_buf())) else {
        return;
    };
    // Each 64x64 RGBA8 texture is 16,384 CPU bytes and 16,384 GPU bytes.
    // Set budget to 40,000 bytes so at most 2 textures fit concurrently; adding a 3rd evicts LRU!
    renderer.set_residency_budget_bytes(40_000, 40_000);
    assert_eq!(renderer.residency_budget().max_cpu_bytes, 40_000);
    assert_eq!(renderer.residency_budget().max_gpu_bytes, 40_000);

    let make_tex_world = |tex_rel: &str| {
        let mut scene = SceneDocument {
            schema_version: 1,
            meta: SceneMeta {
                name: "ResidencyScene".to_string(),
                space: SceneSpace::ThreeD,
                tick_rate: Some(60),
                bounds: None,
                gravity: None,
                environment: None,
                strings: Default::default(),
                input: None,
                budgets: None,
                multiplayer: None,
                scene_kind: Default::default(),
            },
            assets: Default::default(),
            entities: vec![
                EntityDoc::new("cam", "Cam")
                    .with_position([0.0, 0.0, 4.0])
                    .with_component(Component::Camera(CameraComponent {
                        kind: CameraKind::Fixed,
                        projection: CameraProjection::Perspective,
                        fov: Some(50.0),
                        ortho_size: None,
                        pixels_per_unit: None,
                        pixel_snap: None,
                        primary: true,
                        target: None,
                        distance: None,
                        near: Some(0.1),
                        far: Some(100.0),
                        player_index: None,
                        target_offset: None,
                        collision_pullback: None,
                        collision_margin: None,
                        mouse_sensitivity: None,
                        min_pitch_deg: None,
                        max_pitch_deg: None,
                        orbit_yaw_deg: None,
                        orbit_pitch_deg: None,
                        lock_cursor: None,
                    })),
                EntityDoc::new("box", "Box").with_component(Component::Mesh(MeshComponent {
                    asset: "builtin:box".to_string(),
                    albedo_map: Some("tex".to_string()),
                    ..Default::default()
                })),
            ],
            ui: None,
        };
        scene.assets.insert(
            "tex".to_string(),
            AssetDecl {
                kind: AssetKind::Texture,
                path: tex_rel.to_string(),
            },
        );
        World::from_scene(scene, None, 1)
    };

    let w0 = make_tex_world("assets/t0.png");
    let w1 = make_tex_world("assets/t1.png");
    let w2 = make_tex_world("assets/t2.png");

    let _ = render_rgba(&mut renderer, &w0, 96, 64, None);
    let _ = render_rgba(&mut renderer, &w1, 96, 64, None);
    let st_before = renderer.asset_cache_stats();
    assert_eq!(st_before.resident_count, 2);
    assert_eq!(st_before.total_cpu_bytes, 32_768);
    assert_eq!(st_before.total_gpu_bytes, 32_768);
    assert_eq!(st_before.evicted_count, 0);

    // Touch t0 again so t1 becomes the LRU asset, then render w2 (loads t2 -> 49,152 > 40,000 -> evicts t1).
    let _ = render_rgba(&mut renderer, &w0, 96, 64, None);
    let _ = render_rgba(&mut renderer, &w2, 96, 64, None);

    let st_after = renderer.asset_cache_stats();
    assert!(
        st_after.total_cpu_bytes <= 40_000 && st_after.total_gpu_bytes <= 40_000,
        "residency exceeded budget: {st_after:?}"
    );
    assert_eq!(st_after.resident_count, 2);
    assert_eq!(st_after.evicted_count, 1);
    assert_eq!(st_after.evicted_cpu_bytes, 16_384);
    assert_eq!(st_after.evicted_gpu_bytes, 16_384);

    let fs = renderer
        .last_frame_sample()
        .expect("last_frame_sample present");
    assert_eq!(fs.resident_cpu_bytes, 32_768);
    assert_eq!(fs.resident_gpu_bytes, 32_768);
}
