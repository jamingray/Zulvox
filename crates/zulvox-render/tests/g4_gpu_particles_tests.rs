use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, EnvironmentConfig,
    GpuParticlePreset, GpuParticlesComponent, LightComponent, LightKind, MeshComponent,
    MultiplayerConfig, SceneDocument, SceneMeta, SceneSpace, SplitScreenConfig, SplitScreenLayout,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::gpu_particles::{GpuParticleCameraUniforms, GpuParticleSystem};
use zulvox_render::{WgpuRenderer, create_wgpu_instance};
use zulvox_sim::World;

fn make_particle_test_scene(split_players: Option<u8>) -> SceneDocument {
    let mut entities = vec![
        EntityDoc::new("sun", "Sun")
            .with_position([4.0, 10.0, 4.0])
            .with_component(Component::Light(LightComponent {
                kind: LightKind::Directional,
                color: "#fff8e8".to_string(),
                intensity: 2.5,
                range: None,
                angle_deg: None,
                cast_shadow: false,
            })),
        EntityDoc::new("anchor", "Anchor")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Mesh(MeshComponent {
                asset: "builtin:box".to_string(),
                color: Some("#334155".to_string()),
                ..Default::default()
            })),
        EntityDoc::new("embers", "Embers")
            .with_position([0.0, 1.5, 0.0])
            .with_component(Component::GpuParticles(GpuParticlesComponent {
                enabled: true,
                preset: GpuParticlePreset::Embers,
                count: 1024,
                bounds_extents: [3.0, 2.0, 3.0],
                gravity: 0.35,
                velocity: [0.2, 0.8, 0.1],
                turbulence_strength: 1.2,
                turbulence_frequency: 0.5,
                size_range: [0.16, 0.32],
                lifetime_range: [1.5, 3.5],
                color_start: "#ffdf66".to_string(),
                color_end: "#ff5a1a".to_string(),
                texture: None,
                flipbook_grid: None,
                soft_depth_fade: 0.5,
                depth_collision: false,
                collision_bounce: 0.3,
                seed: 42,
            })),
    ];

    let cam_offsets = [
        [0.0, 2.5, 7.5],
        [7.5, 2.5, 0.0],
        [0.0, 2.5, -7.5],
        [-7.5, 2.5, 0.0],
    ];
    for (idx, pos) in cam_offsets.iter().enumerate() {
        entities.push(
            EntityDoc::new(format!("cam_{idx}"), format!("Cam {idx}"))
                .with_position(*pos)
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::Follow,
                    projection: CameraProjection::Perspective,
                    fov: Some(55.0),
                    ortho_size: None,
                    pixels_per_unit: None,
                    pixel_snap: None,
                    primary: idx == 0,
                    target: Some("anchor".to_string()),
                    distance: Some(7.5),
                    near: Some(0.1),
                    far: Some(100.0),
                    player_index: Some(idx as u8),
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

    let multiplayer = split_players.map(|players| MultiplayerConfig {
        max_players: players.max(2),
        split_screen: Some(SplitScreenConfig {
            enabled: true,
            players,
            layout: SplitScreenLayout::Grid,
            divider_width_px: 4,
            divider_color: "#0f172a".to_string(),
            show_player_badges: false,
        }),
        ..MultiplayerConfig::default()
    });

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "G4GpuParticlesTest".to_string(),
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
            multiplayer,
            scene_kind: Default::default(),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

fn render_rgba(
    renderer: &mut WgpuRenderer,
    world: &World,
    w: u32,
    h: u32,
    split_screen: Option<SplitScreenConfig>,
) -> image::RgbaImage {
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

fn create_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = create_wgpu_instance();
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

#[test]
fn g4_single_update_across_1view_4view_and_repeated_captures() {
    let Ok(mut r_1view) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let Ok(mut r_4view) = WgpuRenderer::new_offscreen(None) else {
        return;
    };

    let split4 = Some(SplitScreenConfig {
        enabled: true,
        players: 4,
        layout: SplitScreenLayout::Grid,
        divider_width_px: 4,
        divider_color: "#0f172a".to_string(),
        show_player_badges: false,
    });

    let mut world = World::from_scene(make_particle_test_scene(None), None, 1);

    // Tick 0: initial frame initializes particle buffer with 0 compute dispatches.
    let _img0_1v = render_rgba(&mut r_1view, &world, 320, 180, None);
    let _img0_4v = render_rgba(&mut r_4view, &world, 320, 180, split4.clone());
    assert_eq!(r_1view.gpu_particles().total_compute_dispatches(), 0);
    assert_eq!(r_4view.gpu_particles().total_compute_dispatches(), 0);
    let buf0_1v = r_1view
        .readback_gpu_particle_bytes("embers")
        .expect("embers buffer 1v");
    let buf0_4v = r_4view
        .readback_gpu_particle_bytes("embers")
        .expect("embers buffer 4v");
    assert_eq!(buf0_1v, buf0_4v, "initial buffer must match across views");

    // Step 5 ticks, rendering both 1-view and 4-view after each tick.
    for tick in 1..=5 {
        world.step_tick();
        let _ = render_rgba(&mut r_1view, &world, 320, 180, None);
        let _ = render_rgba(&mut r_4view, &world, 320, 180, split4.clone());
        assert_eq!(
            r_1view.gpu_particles().last_frame_compute_dispatches(),
            1,
            "1-view should dispatch compute once at tick {tick}"
        );
        assert_eq!(
            r_4view.gpu_particles().last_frame_compute_dispatches(),
            1,
            "4-view splitscreen must dispatch compute once (not 4x) at tick {tick}"
        );
    }
    assert_eq!(r_1view.gpu_particles().total_compute_dispatches(), 5);
    assert_eq!(r_4view.gpu_particles().total_compute_dispatches(), 5);

    let buf5_1v = r_1view
        .readback_gpu_particle_bytes("embers")
        .expect("embers buffer 1v at tick 5");
    let buf5_4v = r_4view
        .readback_gpu_particle_bytes("embers")
        .expect("embers buffer 4v at tick 5");
    assert_ne!(buf5_1v, buf0_1v, "particles must advance across sim ticks");
    assert_eq!(
        buf5_1v, buf5_4v,
        "1-view and 4-view splitscreen must produce byte-for-byte identical GPU particle buffers"
    );

    // Repeated captures at fixed tick 5 must perform 0 compute dispatches and yield identical pixels.
    let img_cap_a_1v = render_rgba(&mut r_1view, &world, 320, 180, None);
    assert_eq!(r_1view.gpu_particles().last_frame_compute_dispatches(), 0);
    let img_cap_b_1v = render_rgba(&mut r_1view, &world, 320, 180, None);
    assert_eq!(r_1view.gpu_particles().last_frame_compute_dispatches(), 0);
    assert_eq!(r_1view.gpu_particles().total_compute_dispatches(), 5);
    assert_eq!(
        img_cap_a_1v.as_raw(),
        img_cap_b_1v.as_raw(),
        "repeated 1-view captures at fixed tick must be pixel-identical"
    );

    let img_cap_a_4v = render_rgba(&mut r_4view, &world, 320, 180, split4.clone());
    assert_eq!(r_4view.gpu_particles().last_frame_compute_dispatches(), 0);
    let img_cap_b_4v = render_rgba(&mut r_4view, &world, 320, 180, split4);
    assert_eq!(r_4view.gpu_particles().last_frame_compute_dispatches(), 0);
    assert_eq!(r_4view.gpu_particles().total_compute_dispatches(), 5);
    assert_eq!(
        img_cap_a_4v.as_raw(),
        img_cap_b_4v.as_raw(),
        "repeated 4-view captures at fixed tick must be pixel-identical"
    );
    assert_eq!(
        r_4view
            .readback_gpu_particle_bytes("embers")
            .expect("embers 4v after repeated captures"),
        buf5_1v,
        "repeated captures must not mutate particle buffer"
    );
}

#[test]
fn g4_zero_dt_paused_simulation_is_true_noop() {
    let Ok(mut renderer) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let mut world = World::from_scene(make_particle_test_scene(None), None, 1);

    // Initialize at tick 0, then step 3 active ticks.
    let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    for _ in 0..3 {
        world.step_tick();
        let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    }
    assert_eq!(renderer.gpu_particles().total_compute_dispatches(), 3);
    let buf_before_pause = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("embers before pause");
    let img_before_pause = render_rgba(&mut renderer, &world, 320, 180, None);
    assert_eq!(renderer.gpu_particles().last_frame_compute_dispatches(), 0);

    // Pause simulation and advance 10 paused ticks (`tick` advances, `sim_time` stays frozen).
    world.set_simulation_paused(true);
    for _ in 0..10 {
        world.step_tick();
        let img_paused = render_rgba(&mut renderer, &world, 320, 180, None);
        assert_eq!(
            renderer.gpu_particles().last_frame_compute_dispatches(),
            0,
            "paused redraws must perform 0 compute dispatches"
        );
        assert_eq!(
            img_paused.as_raw(),
            img_before_pause.as_raw(),
            "paused simulation must produce pixel-identical particle output"
        );
    }
    assert_eq!(renderer.gpu_particles().total_compute_dispatches(), 3);
    assert_eq!(
        renderer
            .readback_gpu_particle_bytes("embers")
            .expect("embers after pause"),
        buf_before_pause,
        "paused redraws must leave GPU particle storage buffer byte-identical"
    );

    // Direct unit check on GpuParticleSystem for sub-threshold raw_dt <= 1e-7.
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut sys = GpuParticleSystem::new(&device);
    let cfg = GpuParticlesComponent {
        enabled: true,
        preset: GpuParticlePreset::Embers,
        count: 128,
        seed: 9,
        ..Default::default()
    };
    let items = [("p", [0.0, 1.0, 0.0], &cfg)];

    let mut enc0 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sys.prepare_and_update(&device, &queue, &mut enc0, &items, 1.0, 1);
    queue.submit(std::iter::once(enc0.finish()));
    assert_eq!(sys.total_compute_dispatches(), 0);
    let b0 = sys
        .readback_emitter_bytes(&device, &queue, "p")
        .expect("b0");

    let mut enc1 = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sys.prepare_and_update(&device, &queue, &mut enc1, &items, 1.0 + 5e-8, 1);
    queue.submit(std::iter::once(enc1.finish()));
    assert_eq!(sys.last_frame_compute_dispatches(), 0);
    assert_eq!(sys.total_compute_dispatches(), 0);
    let b1 = sys
        .readback_emitter_bytes(&device, &queue, "p")
        .expect("b1");
    assert_eq!(b0, b1, "raw_dt <= 1e-7 must be a true zero-dt no-op");
}

#[test]
fn g4_rewind_and_scene_revision_reset_deterministically() {
    let Ok(mut renderer) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let mut world = World::from_scene(make_particle_test_scene(None), None, 1);
    let snap_t0 = world.snapshot().expect("snapshot t0");

    let img_t0 = render_rgba(&mut renderer, &world, 320, 180, None);
    let buf_t0 = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("buf_t0");

    // Step to tick 1 and capture reference forward buffer.
    world.step_tick();
    let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    let buf_t1 = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("buf_t1");
    assert_ne!(buf_t1, buf_t0);

    // Advance further to tick 8.
    for _ in 2..=8 {
        world.step_tick();
        let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    }
    let buf_t8 = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("buf_t8");
    assert_ne!(buf_t8, buf_t1);

    // Rewind simulation time back to 0.0 via snapshot restore.
    world.restore(&snap_t0).expect("restore snap_t0");
    let img_rewound = render_rgba(&mut renderer, &world, 320, 180, None);
    assert_eq!(
        renderer.gpu_particles().last_frame_compute_dispatches(),
        0,
        "rewind reset frame must re-initialize without advancing compute"
    );
    let buf_rewound = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("buf_rewound");
    assert_eq!(
        buf_rewound, buf_t0,
        "rewind to sim_time=0.0 must deterministically reset GPU particle buffer"
    );
    assert_eq!(
        img_rewound.as_raw(),
        img_t0.as_raw(),
        "rewind to sim_time=0.0 must match initial rendered frame pixel-for-pixel"
    );

    // Step 1 tick forward after rewind and assert deterministic replay parity.
    world.step_tick();
    let _ = render_rgba(&mut renderer, &world, 320, 180, None);
    let buf_replay_t1 = renderer
        .readback_gpu_particle_bytes("embers")
        .expect("buf_replay_t1");
    assert_eq!(
        buf_replay_t1, buf_t1,
        "stepping forward after rewind must match original forward simulation byte-for-byte"
    );

    // Also test scene_revision change reset + draw_for_camera separation directly.
    let Some((device, queue)) = create_headless_device() else {
        return;
    };
    let mut sys = GpuParticleSystem::new(&device);
    let cfg = GpuParticlesComponent {
        enabled: true,
        preset: GpuParticlePreset::Embers,
        count: 256,
        seed: 77,
        ..Default::default()
    };
    let items = [("embers", [0.0, 1.5, 0.0], &cfg)];

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sys.prepare_and_update(&device, &queue, &mut enc, &items, 0.0, 1);
    queue.submit(std::iter::once(enc.finish()));
    let init_bytes = sys
        .readback_emitter_bytes(&device, &queue, "embers")
        .expect("init_bytes");

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sys.prepare_and_update(&device, &queue, &mut enc, &items, 0.016, 1);
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(sys.last_frame_compute_dispatches(), 1);
    let stepped_bytes = sys
        .readback_emitter_bytes(&device, &queue, "embers")
        .expect("stepped_bytes");
    assert_ne!(stepped_bytes, init_bytes);

    // Change scene_revision from 1 -> 2 at same sim_time 0.016 -> deterministic reset!
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    sys.prepare_and_update(&device, &queue, &mut enc, &items, 0.016, 2);
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(sys.last_frame_compute_dispatches(), 0);
    let rev_reset_bytes = sys
        .readback_emitter_bytes(&device, &queue, "embers")
        .expect("rev_reset_bytes");
    assert_eq!(
        rev_reset_bytes, init_bytes,
        "scene_revision change must deterministically reset emitter buffer"
    );

    // Verify draw_for_camera works with &sys across multiple views without touching compute.
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4-test-color"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4-test-depth"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let white_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g4-test-white"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &white_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[255, 255, 255, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let white_view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let cam = GpuParticleCameraUniforms {
        view_proj: glam::Mat4::IDENTITY,
        cam_right: [1.0, 0.0, 0.0],
        cam_up: [0.0, 1.0, 0.0],
        width: 64,
        height: 64,
        near: 0.1,
        far: 100.0,
        camera_ortho: false,
    };
    let draw_items = [("embers", [0.0, 1.5, 0.0], &cfg, &white_view)];
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    sys.draw_for_camera(
        &device,
        &queue,
        &mut enc,
        &draw_items,
        &cam,
        &color_view,
        &depth_view,
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    queue.submit(std::iter::once(enc.finish()));
    assert_eq!(sys.total_compute_dispatches(), 1);
}

#[test]
fn g4_gpu_particles_stay_outside_sim_state_digest() {
    let scene_a = make_particle_test_scene(None);
    let mut scene_b = scene_a.clone();
    if let Some(Component::GpuParticles(gp)) = scene_b
        .entities
        .iter_mut()
        .find(|e| e.id == "embers")
        .and_then(|e| e.components.0.get_mut("gpuParticles"))
    {
        gp.enabled = false;
        gp.count = 65_536;
        gp.seed = 9999;
        gp.gravity = -9.81;
    }

    let mut world_a = World::from_scene(scene_a, None, 1);
    let mut world_b = World::from_scene(scene_b, None, 1);
    assert_eq!(world_a.digest().overall, world_b.digest().overall);

    for _ in 0..5 {
        world_a.step_tick();
        world_b.step_tick();
    }
    assert_eq!(
        world_a.digest().overall,
        world_b.digest().overall,
        "GPU particle configuration must remain strictly outside StateDigest"
    );
}
