use std::collections::BTreeMap;

use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, EnvironmentConfig,
    GpuParticlePreset, GpuParticlesComponent, LightComponent, LightKind, MeshComponent,
    SCHEMA_VERSION, SceneDocument, SceneMeta, SceneSpace, SplitScreenConfig, SplitScreenLayout,
    UiDocument, UiNode, UiNodeKind, UiStyle,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::{
    UiPass, UiTextInputManager, WgpuRenderer, create_wgpu_instance, ime_event_from_winit,
};
use zulvox_sim::World;
use zulvox_ui::{ImeEvent, TextEditState, UiLayoutOptions, layout_ui_with_options};

fn init_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = create_wgpu_instance();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("wave3-challenger-render-device"),
        ..Default::default()
    }))
    .ok()
}

fn render_ui_pass_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ui_pass: &mut UiPass,
    width: u32,
    height: u32,
    doc: &UiDocument,
) -> Vec<[u8; 4]> {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ch-a4-ui-color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ch-a4-ui-enc"),
    });
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ch-a4-ui-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.01,
                        g: 0.015,
                        b: 0.03,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    let empty = BTreeMap::new();
    ui_pass.encode_document(
        device,
        queue,
        &mut encoder,
        &view,
        format,
        width,
        height,
        doc,
        &empty,
        &empty,
        None,
        None,
    );

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ch-a4-ui-readback"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range().unwrap();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let row = &data[(y * bytes_per_row) as usize..(y * bytes_per_row + width * 4) as usize];
        for &px in row.as_chunks::<4>().0 {
            pixels.push(px);
        }
    }
    drop(data);
    buf.unmap();
    pixels
}

fn count_bright_pixels(
    pixels: &[[u8; 4]],
    img_w: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    min_luma: u8,
) -> usize {
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixels[(y * img_w + x) as usize];
            if p[0] >= min_luma || p[1] >= min_luma || p[2] >= min_luma {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn challenger_a4_uipass_disable_os_fonts_all_scripts_and_ime_and_rtl_caret() {
    let Some((device, queue)) = init_headless_device() else {
        eprintln!("no GPU adapter available; skipping challenger_a4_uipass test");
        return;
    };
    let mut ui_pass = UiPass::new(&device, &queue);
    ui_pass.set_disable_os_fonts(true);
    ui_pass.active_text_input_id = Some("ti_rtl".to_string());

    let mut mgr = UiTextInputManager::new();
    let mut rtl_state = TextEditState::new("مرحبا 123 عالم");
    rtl_state.move_home(false);
    mgr.set_state("ti_rtl", rtl_state);
    mgr.handle_ime_event(
        "ti_rtl",
        "مرحبا 123 عالم",
        ime_event_from_winit(&winit::event::Ime::Preedit(
            "你好".to_string(),
            Some((0, 6)),
        )),
        None,
    );
    ui_pass.set_text_edit_state("ti_rtl", mgr.get("ti_rtl").cloned());

    let mut comb_state = TextEditState::new("");
    comb_state.insert_text("e\u{0301} 👨‍👩‍👧‍👦 你好世界", None);
    comb_state.apply_ime_event(ImeEvent::Preedit("abc".to_string(), Some((0, 3))), None);
    comb_state.apply_ime_event(ImeEvent::Commit("世界".to_string()), None);
    assert_eq!(comb_state.text, "e\u{0301} 👨‍👩‍👧‍👦 你好世界世界");
    ui_pass.set_text_edit_state("ti_comb", Some(comb_state));

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "ch_a4_uipass".to_string(),
        name: "Challenger A4".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: "lbl_comb".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("e\u{0301}".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(120.0),
                        height: Some(36.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_zwj".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("👨‍👩‍👧‍👦".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(64.0),
                        width: Some(120.0),
                        height: Some(36.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_rtl".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("مرحبا 123 عالم".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(108.0),
                        width: Some(320.0),
                        height: Some(36.0),
                        font_size: Some(22.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_cjk".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("你好世界".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(152.0),
                        width: Some(240.0),
                        height: Some(36.0),
                        font_size: Some(22.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "ti_rtl".to_string(),
                    kind: UiNodeKind::TextInput,
                    text: Some("مرحبا 123 عالم".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(200.0),
                        width: Some(360.0),
                        height: Some(40.0),
                        font_size: Some(20.0),
                        background: Some("#0f172aff".to_string()),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "ti_comb".to_string(),
                    kind: UiNodeKind::TextInput,
                    text: Some(String::new()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(252.0),
                        width: Some(360.0),
                        height: Some(40.0),
                        font_size: Some(20.0),
                        background: Some("#0f172aff".to_string()),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        },
    };

    let px = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 640, 360, &doc);
    assert!(
        count_bright_pixels(&px, 640, 20, 20, 140, 56, 140) > 10,
        "e\\u{{0301}}"
    );
    assert!(
        count_bright_pixels(&px, 640, 20, 64, 140, 100, 140) > 10,
        "ZWJ family"
    );
    assert!(
        count_bright_pixels(&px, 640, 20, 108, 340, 144, 140) > 40,
        "Arabic+123"
    );
    assert!(
        count_bright_pixels(&px, 640, 20, 152, 260, 188, 140) > 30,
        "CJK"
    );
    assert!(
        count_bright_pixels(&px, 640, 20, 200, 380, 240, 140) > 40,
        "TextInput RTL+Preedit"
    );
    assert!(
        count_bright_pixels(&px, 640, 20, 252, 380, 292, 140) > 40,
        "TextInput comb+ZWJ+CJK"
    );

    // Probe IME cursor area on RTL TextInput vs UiPass RTL text alignment.
    let empty = BTreeMap::new();
    let layout = layout_ui_with_options(
        &doc,
        640.0,
        360.0,
        &empty,
        &empty,
        &UiLayoutOptions::default(),
    )
    .unwrap();
    let ti_rtl_node = layout.nodes.iter().find(|n| n.id == "ti_rtl").unwrap();
    let (ime_pos, _) =
        UiTextInputManager::compute_ime_cursor_area(ti_rtl_node, mgr.get("ti_rtl"), 1.0);
    // Record where compute_ime_cursor_area places IME window for RTL text (we check it's within node bounds).
    assert!(
        ime_pos.x >= ti_rtl_node.x as i32
            && ime_pos.x <= (ti_rtl_node.x + ti_rtl_node.width) as i32,
        "IME cursor area out of node bounds: {ime_pos:?}"
    );
}

fn make_particle_scene() -> SceneDocument {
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
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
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
                count: 512,
                bounds_extents: [2.5, 1.5, 2.5],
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
                depth_collision: true,
                collision_bounce: 0.4,
                seed: 777,
            })),
    ];

    for (idx, pos) in [
        [0.0, 2.5, 7.0],
        [7.0, 2.5, 0.0],
        [0.0, 2.5, -7.0],
        [-7.0, 2.5, 0.0],
    ]
    .iter()
    .enumerate()
    {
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
                    target: Some("floor".to_string()),
                    distance: Some(7.0),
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

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "ChallengerG4".to_string(),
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
            multiplayer: None,
            scene_kind: Default::default(),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

#[test]
fn challenger_g4_1view_vs_4view_and_10x_repeated_zero_dt_captures() {
    let Ok(mut r1) = WgpuRenderer::new_offscreen(None) else {
        return;
    };
    let Ok(mut r4) = WgpuRenderer::new_offscreen(None) else {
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

    let mut world = World::from_scene(make_particle_scene(), None, 1);
    let req1 = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        alpha: Some(1.0),
        camera: None,
        save_path: None,
        include_base64: Some(false),
        ui_scale: None,
        render_width: None,
        render_height: None,
        split_screen: None,
    };
    let req4 = RenderFrameRequest {
        split_screen: split4,
        ..req1.clone()
    };

    // Initial render at tick 0 -> 0 compute dispatches.
    let _ = r1.render_png(&world, &req1).unwrap();
    let _ = r4.render_png(&world, &req4).unwrap();
    assert_eq!(r1.gpu_particles().total_compute_dispatches(), 0);
    assert_eq!(r4.gpu_particles().total_compute_dispatches(), 0);

    // Step 4 ticks -> exactly 4 compute dispatches total on BOTH 1-view and 4-view.
    for _ in 0..4 {
        world.step_tick();
        let _ = r1.render_png(&world, &req1).unwrap();
        let _ = r4.render_png(&world, &req4).unwrap();
        assert_eq!(r1.gpu_particles().last_frame_compute_dispatches(), 1);
        assert_eq!(r4.gpu_particles().last_frame_compute_dispatches(), 1);
    }
    assert_eq!(r1.gpu_particles().total_compute_dispatches(), 4);
    assert_eq!(r4.gpu_particles().total_compute_dispatches(), 4);

    let baseline_buf = r1.readback_gpu_particle_bytes("embers").unwrap();
    assert_eq!(
        r4.readback_gpu_particle_bytes("embers").unwrap(),
        baseline_buf
    );

    let baseline_img1 = r1.render_png(&world, &req1).unwrap().png_bytes;
    let baseline_img4 = r4.render_png(&world, &req4).unwrap().png_bytes;
    assert_eq!(r1.gpu_particles().last_frame_compute_dispatches(), 0);
    assert_eq!(r4.gpu_particles().last_frame_compute_dispatches(), 0);

    // 10x repeated zero-dt captures (both unpaused at fixed tick and paused with stepped world ticks).
    for rep in 0..5 {
        let img1 = r1.render_png(&world, &req1).unwrap().png_bytes;
        let img4 = r4.render_png(&world, &req4).unwrap().png_bytes;
        assert_eq!(
            r1.gpu_particles().last_frame_compute_dispatches(),
            0,
            "1-view capture #{rep} must dispatch 0 compute passes"
        );
        assert_eq!(
            r4.gpu_particles().last_frame_compute_dispatches(),
            0,
            "4-view capture #{rep} must dispatch 0 compute passes"
        );
        assert_eq!(img1, baseline_img1, "1-view PNG diverged at capture #{rep}");
        assert_eq!(img4, baseline_img4, "4-view PNG diverged at capture #{rep}");
        assert_eq!(
            r1.readback_gpu_particle_bytes("embers").unwrap(),
            baseline_buf
        );
        assert_eq!(
            r4.readback_gpu_particle_bytes("embers").unwrap(),
            baseline_buf
        );
    }

    world.set_simulation_paused(true);
    for rep in 5..10 {
        world.step_tick(); // clock.tick advances, sim_time stays frozen
        let img1 = r1.render_png(&world, &req1).unwrap().png_bytes;
        let img4 = r4.render_png(&world, &req4).unwrap().png_bytes;
        assert_eq!(r1.gpu_particles().last_frame_compute_dispatches(), 0);
        assert_eq!(r4.gpu_particles().last_frame_compute_dispatches(), 0);
        assert_eq!(img1, baseline_img1, "paused 1-view PNG diverged at #{rep}");
        assert_eq!(img4, baseline_img4, "paused 4-view PNG diverged at #{rep}");
        assert_eq!(
            r1.readback_gpu_particle_bytes("embers").unwrap(),
            baseline_buf
        );
        assert_eq!(
            r4.readback_gpu_particle_bytes("embers").unwrap(),
            baseline_buf
        );
    }
    assert_eq!(r1.gpu_particles().total_compute_dispatches(), 4);
    assert_eq!(r4.gpu_particles().total_compute_dispatches(), 4);
}
