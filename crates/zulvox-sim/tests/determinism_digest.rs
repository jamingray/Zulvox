use zulvox_contract::{
    AudioAttenuation, AudioBus, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    PresentMode, ProjectKind, ProjectManifest, ProjectTemplate, RayTracingMode, WindowMode,
    generate_template, parse_scene_json,
};
use zulvox_sim::{GraphicsCommand, InputCommand, World, verify_replay};

fn load_bench(rel: &str) -> zulvox_contract::SceneDocument {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join(rel);
    let raw = std::fs::read_to_string(&root).expect("read benchmark scene");
    parse_scene_json(&raw).expect("parse benchmark scene")
}

#[test]
fn physics_drop_3d_and_2d_are_bit_exact_and_snapshot_equivalent() {
    for rel in [
        "benchmarks/physics-drop-3d/scenes/main.scene.json",
        "benchmarks/physics-drop-2d/scenes/main.scene.json",
    ] {
        let scene = load_bench(rel);
        let mut w1 = World::from_scene(scene.clone(), None, 42);
        let mut w2 = World::from_scene(scene.clone(), None, 42);

        let mut snap_at_180 = None;
        for t in 1..=600u64 {
            w1.step_tick();
            w2.step_tick();
            if t % 60 == 0 {
                assert_eq!(w1.digest(), w2.digest(), "{rel} diverged at tick {t}");
            }
            if t == 180 {
                snap_at_180 = Some(w1.snapshot().expect("snapshot succeeds"));
            }
        }

        // Restore tick 180 snapshot and re-run 120 ticks; must match tick 300 exactly.
        let mut w_target = World::from_scene(scene.clone(), None, 42);
        w_target.step_n(300);
        let expected_300 = w_target.digest();

        let mut w_restore = World::from_scene(scene, None, 999);
        w_restore
            .restore(snap_at_180.as_ref().unwrap())
            .expect("restore succeeds");
        w_restore.step_n(120);
        assert_eq!(
            w_restore.digest(),
            expected_300,
            "{rel} snapshot restore diverged!"
        );
    }
}

#[test]
fn configurable_non_60hz_tick_rates_stay_deterministic() {
    let base_3d = generate_template(ProjectTemplate::ThreeDStarter, "Tick Test").scene;
    for rate in [30u32, 60u32, 120u32] {
        let mut scene = base_3d.clone();
        scene.meta.tick_rate = Some(rate);
        let mut w1 = World::from_scene(scene.clone(), None, 7);
        let mut w2 = World::from_scene(scene, None, 7);
        assert_eq!(w1.clock.tick_rate, rate);
        w1.step_n(rate as u64 * 2);
        w2.step_n(rate as u64 * 2);
        assert_eq!(w1.digest(), w2.digest(), "tickRate {rate} diverged");
    }
}

#[test]
fn replay_verification_passes_and_catches_tampering() {
    let scene = load_bench("benchmarks/goal-walk-3d/scenes/main.scene.json");
    let mut w = World::from_scene(scene.clone(), None, 123);
    w.enable_recording(true);
    w.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    w.step_n(120);
    assert!(w.goals_reached.contains("finish"));
    let replay = w.export_replay("goal-walk-3d");

    let ok = verify_replay(scene.clone(), None, &replay);
    assert!(ok.ok, "replay failed: {ok:?}");

    let mut tampered = replay.clone();
    tampered.seed += 1;
    let bad = verify_replay(scene, None, &tampered);
    assert!(!bad.ok);
    assert!(bad.diverged_subsystem.is_some());
}

#[test]
fn profiler_records_step_samples_without_affecting_digest_or_snapshot() {
    let scene = load_bench("benchmarks/physics-drop-3d/scenes/main.scene.json");
    let mut w1 = World::from_scene(scene.clone(), None, 42);
    let mut w2 = World::from_scene(scene, None, 42);

    assert!((w1.profiler.budget_ms() - (1000.0 / w1.clock.tick_rate as f64)).abs() < 1e-6);
    assert!(w1.profiler.is_empty());

    for t in 1..=20u64 {
        w1.step_tick();
        w2.step_tick();
        if t % 5 == 0 {
            w2.reset_profiler();
        }
    }

    // Profiler recorded all 20 ticks on w1 and was cleared on w2; digests remain bit-exact.
    assert_eq!(w1.profiler.len(), 20);
    assert!(w2.profiler.is_empty());
    assert_eq!(w1.digest(), w2.digest());

    let summary = w1.profile_summary();
    assert_eq!(summary.sample_count, 20);
    assert_eq!(summary.first_tick, Some(1));
    assert_eq!(summary.last_tick, Some(20));
    assert!(summary.avg_entities > 0.0);
    assert_eq!(summary.subsystems.len(), 7);

    let why = w1.profile_why(None);
    assert_eq!(why.sample_count, 20);
    assert!(!why.summary.is_empty());

    let trace = w1.profile_trace();
    let events = trace["traceEvents"].as_array().expect("traceEvents array");
    assert!(
        events
            .iter()
            .any(|e| e["ph"] == "X" && e["name"] == "physics")
    );

    // Profiler must not appear in serialized WorldSnapshot JSON.
    let snap = w1.snapshot().expect("snapshot succeeds");
    let snap_val = serde_json::to_value(&snap).expect("serialize snapshot");
    assert!(snap_val.get("profiler").is_none());

    // Resetting profiler leaves simulation digest identical.
    let before_reset = w1.digest();
    w1.reset_profiler();
    assert!(w1.profiler.is_empty());
    assert_eq!(w1.digest(), before_reset);
}

#[test]
fn graphics_presentation_commands_and_bindings_leave_digest_invariant() {
    let scene = load_bench("benchmarks/physics-drop-3d/scenes/main.scene.json");
    let mut w = World::from_scene(scene, None, 42);
    w.step_n(10);
    let baseline_digest = w.digest();
    let baseline_snap = w.snapshot().expect("snapshot succeeds");

    // Default bindings when capabilities are absent.
    let defaults = w.ui_bindings();
    assert_eq!(defaults["graphics.preset"], "high");
    assert_eq!(defaults["graphics.upscaler"], "tsr");
    assert_eq!(defaults["graphics.upscalerQuality"], "quality");
    assert_eq!(defaults["graphics.rayTracing"], "off");
    assert_eq!(defaults["graphics.shadowQuality"], "high");
    assert_eq!(defaults["graphics.ssao"], "true");
    assert_eq!(defaults["graphics.ssr"], "true");
    assert_eq!(defaults["graphics.bloom"], "true");
    assert_eq!(defaults["graphics.clouds"], "true");
    assert_eq!(defaults["graphics.ocean"], "true");
    assert_eq!(defaults["graphics.dof"], "true");
    assert_eq!(defaults["graphics.motionBlur"], "false");
    assert_eq!(defaults["graphics.lowLatency"], "on");
    assert_eq!(defaults["graphics.frameGen"], "false");
    assert_eq!(defaults["graphics.presentMode"], "mailbox");
    assert_eq!(defaults["graphics.dxrSupported"], "false");
    assert_eq!(defaults["graphics.adapter"], "Unknown");
    assert_eq!(defaults["graphics.activeRayTracing"], "Off");
    assert_eq!(defaults["graphics.activeUpscaler"], "Off");

    let initial = GraphicsSettings {
        present_mode: PresentMode::Immediate,
        ..GraphicsSettings::from_preset(GraphicsQualityPreset::Medium)
    };
    let caps = GraphicsCapabilities {
        adapter: "RTX 4090".to_string(),
        backend: "dx12".to_string(),
        vendor_id: 0x10de,
        vendor_name: "NVIDIA".to_string(),
        is_nvidia: true,
        dxr_inline_rt: true,
        streamline_interposer: false,
        streamline_bridge_compiled: false,
        dlss_sr_available: false,
        dlss_rr_available: false,
        dlss_fg_available: false,
        reflex_sdk_available: false,
        active_upscaler: "tsr".to_string(),
        active_ray_tracing: "rtx_lighting".to_string(),
        active_low_latency: "boost".to_string(),
        active_frame_gen: "off".to_string(),
        notes: vec![],
    };
    w.sync_graphics_presentation(initial.clone(), Some(caps.clone()));
    assert_eq!(w.graphics_settings(), &initial);
    assert_eq!(w.graphics_capabilities(), Some(&caps));
    assert_eq!(w.digest(), baseline_digest);

    // SetPreset preserves current present_mode.
    w.enqueue_graphics_command(GraphicsCommand::SetPreset(GraphicsQualityPreset::Ultra));
    assert_eq!(w.graphics_settings().present_mode, PresentMode::Immediate);
    assert_eq!(
        w.graphics_settings().quality_preset,
        GraphicsQualityPreset::Ultra
    );
    assert_eq!(
        w.graphics_settings().ray_tracing,
        RayTracingMode::RtxLighting
    );
    assert_eq!(w.digest(), baseline_digest);

    let custom = GraphicsSettings {
        quality_preset: GraphicsQualityPreset::Custom,
        ray_tracing: RayTracingMode::PathTracing,
        motion_blur: false,
        present_mode: PresentMode::Vsync,
        ..GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra)
    };
    w.enqueue_graphics_command(GraphicsCommand::Apply(custom.clone()));
    w.enqueue_graphics_command(GraphicsCommand::Save);
    w.enqueue_graphics_command(GraphicsCommand::OpenOverlay);
    w.enqueue_graphics_command(GraphicsCommand::CloseOverlay);
    let b = w.ui_bindings();
    assert_eq!(b["graphics.preset"], "custom");
    assert_eq!(b["graphics.rayTracing"], "path_tracing");
    assert_eq!(b["graphics.motionBlur"], "false");
    assert_eq!(b["graphics.presentMode"], "vsync");
    assert_eq!(b["graphics.dxrSupported"], "true");
    assert_eq!(b["graphics.adapter"], "RTX 4090");
    assert_eq!(b["graphics.activeRayTracing"], "rtx_lighting");
    assert_eq!(b["graphics.activeUpscaler"], "tsr");
    assert_eq!(w.digest(), baseline_digest);

    w.enqueue_graphics_command(GraphicsCommand::Reset);
    assert_eq!(w.graphics_settings(), &GraphicsSettings::default());
    assert_eq!(w.digest(), baseline_digest);

    let drained = w.drain_graphics_commands();
    assert_eq!(
        drained,
        vec![
            GraphicsCommand::SetPreset(GraphicsQualityPreset::Ultra),
            GraphicsCommand::Apply(custom),
            GraphicsCommand::Save,
            GraphicsCommand::OpenOverlay,
            GraphicsCommand::CloseOverlay,
            GraphicsCommand::Reset,
        ]
    );
    assert!(w.drain_graphics_commands().is_empty());

    // Snapshot excludes graphics fields and restores cleanly.
    let snap_val = serde_json::to_value(&baseline_snap).expect("serialize snapshot");
    assert!(snap_val.get("graphicsState").is_none());
    assert!(snap_val.get("graphicsCapabilities").is_none());
    assert!(snap_val.get("pendingGraphicsCommands").is_none());
    w.restore(&baseline_snap).expect("restore succeeds");
    assert_eq!(w.digest(), baseline_digest);
}

#[test]
fn display_presentation_ui_clicks_bindings_and_audio_cues_leave_digest_invariant() {
    let scene = load_bench("benchmarks/physics-drop-3d/scenes/main.scene.json");
    let mut manifest =
        ProjectManifest::new("DisplayTest", ProjectKind::ThreeD, "scenes/main.scene.json");
    manifest.window.window_mode = WindowMode::WindowedFullscreen;
    manifest.window.width = 1600;
    manifest.window.height = 900;
    manifest.window.render_width = Some(1280);
    manifest.window.render_height = Some(720);

    let mut w_baseline = World::from_scene(scene.clone(), None, 42);
    w_baseline.step_n(10);
    let baseline_digest = w_baseline.digest();

    let mut w = World::from_scene(scene, Some(&manifest), 42);
    assert_eq!(w.window_mode, WindowMode::WindowedFullscreen);
    assert_eq!(w.window_width, 1600);
    assert_eq!(w.window_height, 900);
    assert_eq!(w.manifest_render_width, Some(1280));
    assert_eq!(w.manifest_render_height, Some(720));

    let init_b = w.ui_bindings();
    assert_eq!(init_b["graphics.windowMode"], "windowed_fullscreen");
    assert_eq!(init_b["graphics.windowWidth"], "1600");
    assert_eq!(init_b["graphics.windowHeight"], "900");
    assert_eq!(init_b["graphics.renderWidth"], "1280");
    assert_eq!(init_b["graphics.renderHeight"], "720");
    assert_eq!(init_b["graphics.renderResolution"], "1280x720");

    w.step_n(10);
    assert_eq!(w.digest(), baseline_digest);

    // Valid UI clicks update World display state & bindings synchronously.
    let o_mode = w.dispatch_ui_click("btn_fs", Some("ui-graphics-window-mode:fullscreen"));
    assert!(o_mode.builtin_handled);
    assert_eq!(w.window_mode, WindowMode::Fullscreen);

    let o_borderless = w.dispatch_ui_click(
        "btn_bf",
        Some("ui-graphics-window-mode:borderless_fullscreen"),
    );
    assert!(o_borderless.builtin_handled);
    assert_eq!(w.window_mode, WindowMode::WindowedFullscreen);

    let o_res = w.dispatch_ui_click("btn_res", Some("ui-graphics-resolution:2560x1440"));
    assert!(o_res.builtin_handled);
    assert_eq!((w.window_width, w.window_height), (2560, 1440));

    let o_rres = w.dispatch_ui_click("btn_rres", Some("ui-graphics-render-res:1920x1080"));
    assert!(o_rres.builtin_handled);
    assert_eq!(
        (
            w.graphics_settings().render_width,
            w.graphics_settings().render_height
        ),
        (Some(1920), Some(1080))
    );
    assert_eq!(
        w.graphics_settings().quality_preset,
        GraphicsQualityPreset::Custom
    );

    let b = w.ui_bindings();
    assert_eq!(b["graphics.windowMode"], "windowed_fullscreen");
    assert_eq!(b["graphics.windowWidth"], "2560");
    assert_eq!(b["graphics.windowHeight"], "1440");
    assert_eq!(b["graphics.renderWidth"], "1920");
    assert_eq!(b["graphics.renderHeight"], "1080");
    assert_eq!(b["graphics.renderResolution"], "1920x1080");

    // Switching render-res back to auto clears graphics_state fixed dims and falls back to manifest.
    let o_auto = w.dispatch_ui_click("btn_auto", Some("ui-graphics-render-res:auto"));
    assert!(o_auto.builtin_handled);
    assert_eq!(
        (
            w.graphics_settings().render_width,
            w.graphics_settings().render_height
        ),
        (None, None)
    );
    assert_eq!(
        w.graphics_settings().quality_preset,
        GraphicsQualityPreset::High
    );
    assert_eq!(w.ui_bindings()["graphics.renderResolution"], "1280x720");

    // Without manifest render dims, auto reports "auto".
    w.manifest_render_width = None;
    w.manifest_render_height = None;
    let b_auto = w.ui_bindings();
    assert_eq!(b_auto["graphics.renderWidth"], "auto");
    assert_eq!(b_auto["graphics.renderHeight"], "auto");
    assert_eq!(b_auto["graphics.renderResolution"], "auto");

    // Invalid / out-of-bounds strings remain unhandled (`builtin_handled == false`).
    for bad_action in [
        "ui-graphics-window-mode:cinema",
        "ui-graphics-resolution:1280x0",
        "ui-graphics-resolution:1280 x 720",
        "ui-graphics-resolution:9999x1080",
        "ui-graphics-resolution:32x32",
        "ui-graphics-render-res:1280x720 ",
        "ui-graphics-render-res:invalid",
    ] {
        let out = w.dispatch_ui_click("btn_bad", Some(bad_action));
        assert!(
            !out.builtin_handled,
            "expected '{bad_action}' to be unhandled"
        );
    }

    w.sync_display_presentation(WindowMode::Windowed, 1280, 720);
    assert_eq!(w.window_mode, WindowMode::Windowed);
    assert_eq!((w.window_width, w.window_height), (1280, 720));

    let drained = w.drain_graphics_commands();
    assert_eq!(
        drained,
        vec![
            GraphicsCommand::SetWindowMode(WindowMode::Fullscreen),
            GraphicsCommand::SetWindowMode(WindowMode::WindowedFullscreen),
            GraphicsCommand::SetWindowResolution {
                width: 2560,
                height: 1440
            },
            GraphicsCommand::SetRenderResolution {
                width: Some(1920),
                height: Some(1080)
            },
            GraphicsCommand::SetRenderResolution {
                width: None,
                height: None
            },
        ]
    );

    // audio-play event parsing for bus, attenuation, refDistance, rolloff.
    w.emit_event(
        "audio-play",
        Some("shrine".to_string()),
        None,
        serde_json::json!({
            "asset": "ambient_hum",
            "position": [1.0, 2.0, -3.0],
            "volume": 0.65,
            "spatial": true,
            "loop": true,
            "bus": "ambient",
            "attenuation": "inverse",
            "refDistance": 2.5,
            "rolloff": 1.8
        }),
    );
    w.emit_event(
        "audio-play",
        None,
        None,
        serde_json::json!({
            "asset": "ui_blip",
            "bus": "ui"
        }),
    );
    let cues = w.drain_audio_cues();
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].asset, "ambient_hum");
    assert_eq!(cues[0].bus, AudioBus::Ambient);
    assert_eq!(cues[0].attenuation, AudioAttenuation::Inverse);
    assert_eq!(cues[0].ref_distance, Some(2.5));
    assert_eq!(cues[0].rolloff, Some(1.8));
    assert!(cues[0].spatial && cues[0].looped);

    assert_eq!(cues[1].asset, "ui_blip");
    assert_eq!(cues[1].bus, AudioBus::Ui);
    assert_eq!(cues[1].attenuation, AudioAttenuation::Linear);
    assert_eq!(cues[1].ref_distance, None);
    assert_eq!(cues[1].rolloff, None);

    // Digest remains bit-exact after all display & audio operations!
    assert_eq!(w.digest(), baseline_digest);
}

#[test]
fn v22_joints_and_layers_determinism_snapshot_and_digest_isolation() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, Component, EntityDoc, JointComponent, JointKind,
        RigidBodyComponent, RigidBodyKind,
    };

    let mut scene = generate_template(ProjectTemplate::ThreeDEmpty, "DetJoints").scene;
    scene.entities.push(
        EntityDoc::new("post", "Post")
            .with_position([0.0, 2.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            })),
    );
    scene.entities.push(
        EntityDoc::new("wing", "Wing")
            .with_position([1.0, 2.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(2.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 0.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([2.0, 1.0, 0.2]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 4,
                collision_mask: 4,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "post".to_string(),
                local_anchor_a: [-1.0, 0.0, 0.0],
                local_anchor_b: [0.0; 3],
                axis: Some([0.0, 1.0, 0.0]),
                limits: Some([0.0, 1.55]),
                motor_target_velocity: None,
                motor_target_position: Some(1.2),
                motor_stiffness: Some(40.0),
                motor_damping: Some(6.0),
                motor_max_force: Some(120.0),
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            })),
    );

    let mut w1 = World::from_scene(scene.clone(), None, 7);
    let mut w2 = World::from_scene(scene.clone(), None, 7);
    w1.step_n(30);
    let snap = w1.snapshot().expect("snapshot succeeds");
    w1.step_n(60);
    w2.step_n(90);
    assert_eq!(w1.digest(), w2.digest());

    let mut w3 = World::from_scene(scene, None, 999);
    w3.restore(&snap).expect("restore succeeds");
    w3.step_n(60);
    assert_eq!(w3.digest(), w1.digest());

    // Disabling joint updates StateDigest deterministically.
    let before = w1.digest();
    assert!(w1.set_joint_enabled("wing", false));
    let after = w1.digest();
    assert_ne!(before.physics, after.physics);
}

#[test]
fn v23_anim_graph_events_and_ik_determinism() {
    use zulvox_contract::{
        AnimatorComponent, Component, EntityDoc, IkChainSpec, parse_anim_graph_json,
    };

    let graph_json = r#"{
        "schemaVersion": 1,
        "id": "hero_loco",
        "defaultState": "locomotion",
        "parameters": {
            "speed": { "type": "float", "default": 0.0 },
            "grounded": { "type": "bool", "default": true }
        },
        "states": {
            "locomotion": {
                "blendTree": {
                    "kind": "1d",
                    "param": "speed",
                    "children": [
                        { "clip": "idle", "threshold": 0.0 },
                        { "clip": "walk", "threshold": 2.0 }
                    ]
                },
                "loop": true,
                "events": [
                    { "name": "footstep", "timeNorm": 0.25, "data": { "foot": "left" } },
                    { "name": "footstep", "timeNorm": 0.75, "data": { "foot": "right" } }
                ]
            },
            "jump": { "clip": "jump", "loop": false }
        },
        "transitions": [
            {
                "from": "locomotion",
                "to": "jump",
                "crossfadeS": 0.1,
                "conditions": [{ "param": "grounded", "op": "eq", "boolValue": false }]
            }
        ]
    }"#;
    let graph = parse_anim_graph_json(graph_json).unwrap();

    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Anim Graph Det").scene;
    scene.entities.push(
        EntityDoc::new("actor", "Actor").with_component(Component::Animator(AnimatorComponent {
            clip: "idle".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: 0.15,
            auto_locomotion: false,
            run_speed_threshold: None,
            graph: Some("hero_loco".to_string()),
            ik_chains: vec![IkChainSpec {
                name: "foot_l".to_string(),
                root_joint: "leg_l".to_string(),
                mid_joint: None,
                tip_joint: "leg_l".to_string(),
                tip_offset: Some([0.0, -0.8, 0.0]),
                pole_vector: None,
                target: None,
                weight: 0.8,
                enabled: true,
            }],
        })),
    );

    let mut w1 = World::from_scene(scene.clone(), None, 5);
    w1.register_anim_graph("hero_loco", graph.clone());
    assert!(w1.set_anim_param_float("actor", "speed", 1.5));
    assert!(w1.set_ik_target("actor", "foot_l", [0.0, 0.2, 0.3], Some(0.9)));

    let mut w2 = World::from_scene(scene.clone(), None, 5);
    w2.register_anim_graph("hero_loco", graph.clone());
    assert!(w2.set_anim_param_float("actor", "speed", 1.5));
    assert!(w2.set_ik_target("actor", "foot_l", [0.0, 0.2, 0.3], Some(0.9)));

    w1.step_n(30);
    let snap = w1.snapshot().unwrap();
    w1.step_n(60);
    w2.step_n(90);
    assert_eq!(w1.digest(), w2.digest());

    let steps = w1
        .events_since(0, None, 100)
        .iter()
        .filter(|e| e.name == "footstep")
        .count();
    assert!(steps >= 2, "expected >= 2 footstep events, got {steps}");

    let mut w3 = World::from_scene(scene, None, 99);
    w3.register_anim_graph("hero_loco", graph);
    w3.restore(&snap).unwrap();
    w3.step_n(60);
    assert_eq!(w3.digest(), w1.digest());

    // Changing IK target or anim param changes StateDigest deterministically.
    let d_before = w1.digest();
    assert!(w1.set_ik_target("actor", "foot_l", [0.2, 0.4, 0.5], Some(0.9)));
    assert_ne!(w1.digest().scripts, d_before.scripts);
    let d_ik = w1.digest();
    assert!(w1.set_anim_param_bool("actor", "grounded", false));
    assert_ne!(w1.digest().scripts, d_ik.scripts);
    w1.step_n(2);
    assert_eq!(w1.anim_state_name("actor").as_deref(), Some("jump"));
}

#[test]
fn v24_sequencer_and_moving_platform_carry_3d_and_2d() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind,
        EntityDoc, RigidBodyComponent, RigidBodyKind, SequencerComponent, parse_sequence_json,
    };

    // 3D horizontal moving platform carrying a grounded character3d passenger.
    let seq_3d = parse_sequence_json(
        r#"{
            "schemaVersion": 1,
            "id": "plat_3d",
            "durationS": 2.0,
            "loop": true,
            "tracks": [{
                "targetEntity": "lift",
                "property": "position",
                "keyframes": [
                    { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" },
                    { "timeS": 1.0, "vec3": [4.0, 0.0, 0.0], "easing": "linear" },
                    { "timeS": 2.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" }
                ]
            }],
            "events": [{ "timeS": 0.5, "name": "halfway" }]
        }"#,
    )
    .unwrap();

    let mut s3 = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Carry3D", "space": "3d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    s3.entities.push(
        EntityDoc::new("lift", "Lift")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Kinematic,
                mass: None,
                gravity_scale: 0.0,
                friction: Some(0.8),
                restitution: Some(0.0),
                ccd: false,
                lock_axes: Default::default(),
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([4.0, 0.5, 4.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Sequencer(SequencerComponent {
                sequence: "plat_3d".to_string(),
                playing: true,
                looped: true,
                speed: 1.0,
                start_time_s: 0.0,
            })),
    );
    s3.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 0.77, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Capsule,
                size: None,
                radius: Some(0.35),
                height: Some(1.0),
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 5.0,
                jump: 6.0,
                ..Default::default()
            })),
    );

    let mut w1 = World::from_scene(s3.clone(), None, 7);
    w1.register_sequence("plat_3d".to_string(), seq_3d.clone());
    w1.step_n(20);
    let snap = w1.snapshot().unwrap();
    w1.step_n(30);

    let lift_x = w1.entities["lift"].transform.position[0];
    let hero_x = w1.entities["hero"].transform.position[0];
    assert!(lift_x > 2.5, "expected lift moved > 2.5m, got {lift_x}");
    assert!(
        (hero_x - lift_x).abs() < 0.25,
        "expected hero carried with lift (lift_x={lift_x}, hero_x={hero_x})"
    );
    assert!(
        w1.events_since(0, None, 100)
            .iter()
            .any(|e| e.name == "halfway"),
        "expected 'halfway' sequence marker event"
    );

    // Mid-ride snapshot/restore produces bit-exact StateDigest.
    let mut w2 = World::from_scene(s3, None, 7);
    w2.register_sequence("plat_3d".to_string(), seq_3d);
    w2.restore(&snap).unwrap();
    w2.step_n(30);
    assert_eq!(w1.digest(), w2.digest());

    // 2D horizontal moving platform carry.
    let seq_2d = parse_sequence_json(
        r#"{
            "schemaVersion": 1,
            "id": "plat_2d",
            "durationS": 2.0,
            "loop": true,
            "tracks": [{
                "targetEntity": "lift2d",
                "property": "position",
                "keyframes": [
                    { "timeS": 0.0, "vec3": [0.0, 0.0, 0.0], "easing": "linear" },
                    { "timeS": 1.0, "vec3": [3.0, 0.0, 0.0], "easing": "linear" }
                ]
            }]
        }"#,
    )
    .unwrap();
    let mut s2 = zulvox_contract::parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": { "name": "Carry2D", "space": "2d", "tickRate": 60 },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    s2.entities.push(
        EntityDoc::new("lift2d", "Lift2D")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Kinematic,
                mass: None,
                gravity_scale: 0.0,
                friction: Some(0.8),
                restitution: Some(0.0),
                ccd: false,
                lock_axes: Default::default(),
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([4.0, 0.5, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Sequencer(SequencerComponent {
                sequence: "plat_2d".to_string(),
                playing: true,
                looped: true,
                speed: 1.0,
                start_time_s: 0.0,
            })),
    );
    s2.entities.push(
        EntityDoc::new("hero2d", "Hero2D")
            .with_position([0.0, 0.76, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.6, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character2d,
                speed: 5.0,
                jump: 6.0,
                ..Default::default()
            })),
    );
    let mut w2d = World::from_scene(s2, None, 11);
    w2d.register_sequence("plat_2d".to_string(), seq_2d);
    w2d.step_n(45);
    let lx2 = w2d.entities["lift2d"].transform.position[0];
    let hx2 = w2d.entities["hero2d"].transform.position[0];
    assert!(lx2 > 1.8, "expected 2D lift moved > 1.8m, got {lx2}");
    assert!(
        (hx2 - lx2).abs() < 0.25,
        "expected 2D hero carried with lift (lift={lx2}, hero={hx2})"
    );
}

#[test]
fn v27_behavior_tree_navlinks_and_spline_determinism() {
    use zulvox_contract::{
        BehaviorComponent, BlackboardValue, ColliderComponent, ColliderShape, Component, EntityDoc,
        NavLinkComponent, NavObstacleComponent, RigidBodyComponent, RigidBodyKind,
        SequenceDocument, SequenceEasing, SequenceKeyframe, SequenceTrack, SequencerComponent,
        SplineComponent, SplineKind, parse_behavior_tree_json,
    };

    let mut scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "V27Sim",
                "space": "3d",
                "bounds": { "min": [-8, -2, -8], "max": [8, 4, 8] }
            },
            "assets": {},
            "entities": []
        }"##,
    )
    .unwrap();
    scene.entities.push(
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                gravity_scale: 1.0,
                friction: None,
                restitution: None,
                lock_axes: None,
                ccd: false,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([16.0, 1.0, 16.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    scene.entities.push(
        EntityDoc::new("rail", "Rail").with_component(Component::Spline(SplineComponent {
            kind: SplineKind::CatmullRom,
            points: vec![[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0]],
            closed: false,
            world_space: false,
            samples_per_segment: 12,
        })),
    );
    scene.entities.push(
        EntityDoc::new("cart", "Cart")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Sequencer(SequencerComponent {
                sequence: "rail_seq".to_string(),
                playing: true,
                looped: false,
                speed: 1.0,
                start_time_s: 0.0,
            })),
    );
    scene.entities.push(
        EntityDoc::new("wall_obs", "WallObs")
            .with_position([0.0, 0.5, 0.0])
            .with_component(Component::NavObstacle(NavObstacleComponent {
                extents: [0.4, 2.0, 8.0],
                carve: true,
                enabled: true,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("jump_lnk", "JumpLnk").with_component(Component::NavLink(
            NavLinkComponent {
                start: [-2.0, 0.0, 0.0],
                end: [2.0, 0.0, 0.0],
                bidirectional: true,
                cost: 1.0,
                enabled: false,
                ..Default::default()
            },
        )),
    );
    scene.entities.push(
        EntityDoc::new("guard", "Guard")
            .with_position([-4.0, 0.0, 0.0])
            .with_component(Component::Behavior(BehaviorComponent {
                tree: "guard_bt".to_string(),
                enabled: true,
                tick_interval_ticks: 1,
                blackboard_overrides: Default::default(),
            })),
    );

    let bt_doc = parse_behavior_tree_json(
        r##"{
            "schemaVersion": 1,
            "id": "guard_bt",
            "name": "Guard BT",
            "initialBlackboard": { "pings": 0.0 },
            "root": {
                "kind": "sequence",
                "id": "seq",
                "children": [
                    { "kind": "wait", "id": "wait_a", "durationS": 0.25 },
                    { "kind": "set-blackboard", "id": "flag", "key": "alerted", "value": true },
                    { "kind": "emit-event", "id": "ev", "event": "guard-alert" }
                ]
            }
        }"##,
    )
    .unwrap();
    let seq_doc = SequenceDocument {
        schema_version: 1,
        id: "rail_seq".to_string(),
        duration_s: 1.0,
        looped: false,
        tracks: vec![SequenceTrack {
            target_entity: "cart".to_string(),
            property: "splineProgress".to_string(),
            spline_entity: Some("rail".to_string()),
            keyframes: vec![
                SequenceKeyframe {
                    time_s: 0.0,
                    vec3: None,
                    quat: None,
                    float: Some(0.0),
                    bool_value: None,
                    easing: SequenceEasing::Linear,
                },
                SequenceKeyframe {
                    time_s: 1.0,
                    vec3: None,
                    quat: None,
                    float: Some(1.0),
                    bool_value: None,
                    easing: SequenceEasing::Linear,
                },
            ],
        }],
        events: vec![],
    };

    let mut w1 = World::from_scene(scene.clone(), None, 7);
    w1.register_behavior_tree("guard_bt".to_string(), bt_doc.clone());
    w1.register_sequence("rail_seq".to_string(), seq_doc.clone());
    w1.step_n(10);
    let snap = w1.snapshot().unwrap();
    w1.step_n(20);

    let mut w2 = World::from_scene(scene, None, 7);
    w2.register_behavior_tree("guard_bt".to_string(), bt_doc);
    w2.register_sequence("rail_seq".to_string(), seq_doc);
    w2.restore(&snap).unwrap();
    w2.step_n(20);

    assert_eq!(
        w1.digest(),
        w2.digest(),
        "BT + spline snapshot/restore must be bit-exact"
    );
    assert_eq!(
        w1.ai_get_blackboard("guard", "alerted"),
        Some(BlackboardValue::Bool(true))
    );
    assert!(w1.entities["cart"].transform.position[0] > 1.5);

    // Dynamic obstacle & navLink toggling: blocked -> link enabled -> unblocked.
    assert!(
        !w1.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.3)
            .found
    );
    assert!(w1.set_nav_link_enabled("jump_lnk", true));
    assert!(
        w1.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.3)
            .found
    );
    assert!(w1.set_nav_link_enabled("jump_lnk", false));
    assert!(w1.set_nav_obstacle_enabled("wall_obs", false));
    assert!(
        w1.find_nav_path([-4.0, 0.0, 0.0], [4.0, 0.0, 0.0], 0.3)
            .found
    );
}

#[test]
fn v30_dialogue_hit_reaction_and_vcam_digest_isolation() {
    use zulvox_contract::{Component, EntityDoc, VirtualCameraComponent, parse_dialogue_json};

    let scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "V30Sim",
                "space": "3d",
                "strings": {
                    "s": "Sentinel",
                    "g": "Greetings",
                    "c": "Accept",
                    "d": "Farewell"
                }
            },
            "assets": {},
            "entities": [
                {
                    "id": "hero",
                    "name": "Hero",
                    "transform": { "position": [0.0, 0.0, 0.0] },
                    "components": {}
                }
            ]
        }"##,
    )
    .unwrap();
    let mut s = scene;
    s.entities.push(
        EntityDoc::new("vcam_a", "VCamA").with_component(Component::VirtualCamera(
            VirtualCameraComponent {
                priority: 10,
                enabled: true,
                target: Some("hero".to_string()),
                ..Default::default()
            },
        )),
    );
    s.entities.push(
        EntityDoc::new("vcam_b", "VCamB").with_component(Component::VirtualCamera(
            VirtualCameraComponent {
                priority: 20,
                enabled: false,
                target: Some("hero".to_string()),
                offset: [3.0, 4.0, 5.0],
                ..Default::default()
            },
        )),
    );
    let dlg = parse_dialogue_json(
        r##"{
            "schemaVersion": 1,
            "id": "quest_dlg",
            "name": "Quest",
            "entryNode": "greet",
            "nodes": [
                {
                    "id": "greet",
                    "speakerKey": "@s",
                    "lineKey": "@g",
                    "choices": [
                        {
                            "id": "accept",
                            "textKey": "@c",
                            "next": "done",
                            "effects": [
                                { "op": "set-flag", "key": "accepted", "value": true },
                                { "op": "add-counter", "key": "shards", "delta": 3 }
                            ]
                        }
                    ]
                },
                {
                    "id": "done",
                    "speakerKey": "@s",
                    "lineKey": "@d",
                    "end": true
                }
            ]
        }"##,
    )
    .unwrap();

    let mut w1 = World::from_scene(s.clone(), None, 19);
    let mut w2 = World::from_scene(s, None, 19);
    w1.register_dialogue("quest_dlg".to_string(), dlg.clone());
    w2.register_dialogue("quest_dlg".to_string(), dlg);

    assert!(w1.dialogue_start("quest_dlg"));
    assert!(w2.dialogue_start("quest_dlg"));
    assert_eq!(w1.digest(), w2.digest());

    let snap = w1.snapshot().unwrap();
    assert!(w1.dialogue_choose(0));
    assert!(w1.dialogue_flag("accepted"));
    assert_eq!(w1.dialogue_counter("shards"), 3);
    assert!(w1.trigger_hit_reaction("hero", [0.0, 0.0, -1.0], 0.4));
    w1.step_n(5);

    w2.restore(&snap).unwrap();
    assert!(w2.dialogue_choose(0));
    assert!(w2.trigger_hit_reaction("hero", [0.0, 0.0, -1.0], 0.4));
    w2.step_n(5);
    assert_eq!(
        w1.digest(),
        w2.digest(),
        "dialogue + hitReaction must stay bit-exact"
    );

    // VirtualCamera activation and shake MUST stay strictly outside StateDigest!
    let digest_before = w1.digest();
    assert!(w1.camera_activate("vcam_b"));
    assert!(w1.camera_shake(0.75, 0.5));
    assert_eq!(
        w1.digest(),
        digest_before,
        "camera rig must not alter StateDigest"
    );
    assert_eq!(w1.active_virtual_camera_id(), Some("vcam_b"));
}

#[test]
fn v31_multiscene_stream_spritesheet_and_coyote_determinism() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, Component, ControllerComponent, ControllerKind,
        EntityDoc, InputActionDecl, InputActionKind, InputActionTrigger, InputMapConfig,
        InputTriggerKind, SpriteAnimatorComponent, StreamVolumeComponent, StreamVolumeShape,
        parse_spritesheet_json,
    };
    use zulvox_sim::InputCommand;

    // 1. Multi-scene transition + persistent carryover + additive sub-scene + StreamVolume.
    let mut s1 = zulvox_contract::parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Scene One", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    let mut input_cfg = InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts: std::collections::BTreeMap::new(),
        action_triggers: std::collections::BTreeMap::new(),
    };
    let mut gp = std::collections::BTreeMap::new();
    gp.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            gamepad: None,
            mouse: None,
        },
    );
    gp.insert(
        "sprint".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["ShiftLeft".to_string()],
            gamepad: None,
            mouse: None,
        },
    );
    input_cfg.contexts.insert("gameplay".to_string(), gp);
    input_cfg.action_triggers.insert(
        "hold_jump".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(0.05),
            window_s: None,
            chord_with: None,
        },
    );
    input_cfg.action_triggers.insert(
        "dash_tap".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::DoubleTap,
            hold_s: None,
            window_s: Some(0.25),
            chord_with: None,
        },
    );
    input_cfg.action_triggers.insert(
        "super_jump".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Chord,
            hold_s: None,
            window_s: None,
            chord_with: Some("sprint".to_string()),
        },
    );
    s1.meta.input = Some(input_cfg);
    // Remap triggers to existing actions for simple testing.
    if let Some(ref mut ic) = s1.meta.input {
        ic.action_triggers.clear();
        ic.action_triggers.insert(
            "jump".to_string(),
            InputActionTrigger {
                kind: InputTriggerKind::Hold,
                hold_s: Some(0.05),
                window_s: None,
                chord_with: None,
            },
        );
        ic.action_triggers.insert(
            "sprint".to_string(),
            InputActionTrigger {
                kind: InputTriggerKind::DoubleTap,
                hold_s: None,
                window_s: Some(0.25),
                chord_with: None,
            },
        );
    }

    let mut hero = EntityDoc::new("hero", "Hero")
        .with_position([0.0, 0.15, 0.0])
        .with_tag("player")
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Circle2d,
            size: None,
            radius: Some(0.4),
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: Some(0.0),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Controller(ControllerComponent {
            kind: ControllerKind::Character2d,
            speed: 5.0,
            jump: 6.0,
            coyote_time_s: 0.15,
            jump_buffer_s: 0.15,
            ..ControllerComponent::default()
        }))
        .with_component(Component::SpriteAnimator(SpriteAnimatorComponent {
            sheet: "hero_sheet".to_string(),
            clip: "idle".to_string(),
            speed: 1.0,
            playing: true,
            looped: true,
            auto_locomotion: true,
            flip_x_from_velocity: true,
            idle_clip: Some("idle".to_string()),
            walk_clip: Some("walk".to_string()),
            jump_clip: Some("jump".to_string()),
        }));
    hero.persistent = true;
    s1.entities.push(hero);

    s1.entities.push(
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Rect2d,
                size: Some([4.0, 0.5, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.0),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    s1.entities.push(
        EntityDoc::new("stream_zone", "Stream Zone")
            .with_position([0.0, 0.5, 0.0])
            .with_component(Component::StreamVolume(StreamVolumeComponent {
                shape: StreamVolumeShape::Sphere,
                extents: [2.0, 2.0, 2.0],
                radius: 1.0,
                sub_scene: "scenes/chunk.scene.json".to_string(),
                prefix: "chunk".to_string(),
                load_radius: 2.0,
                unload_radius: 5.0,
                auto_stream: true,
                enabled: true,
            })),
    );

    let mut chunk = zulvox_contract::parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Chunk", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    chunk
        .entities
        .push(EntityDoc::new("crate", "Crate").with_position([2.0, 0.0, 0.0]));

    let mut s2 = zulvox_contract::parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Scene Two", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    s2.entities
        .push(EntityDoc::new("hero", "Hero").with_position([1.0, 1.0, 0.0]));

    let sheet = parse_spritesheet_json(
        r#"{
            "schemaVersion": 1,
            "id": "hero_sheet",
            "name": "Hero Sheet",
            "texture": "assets/hero.png",
            "sheetWidth": 64,
            "sheetHeight": 16,
            "frameWidth": 16,
            "frameHeight": 16,
            "columns": 4,
            "rows": 1,
            "clips": [
                { "name": "idle", "frames": [0, 1], "fps": 10.0, "loop": true, "events": [ { "frame": 1, "event": "blink" } ] },
                { "name": "walk", "frames": [2], "fps": 10.0, "loop": true },
                { "name": "jump", "frames": [3], "fps": 10.0, "loop": false }
            ]
        }"#,
    )
    .unwrap();

    let mut w1 = World::from_scene(s1.clone(), None, 42);
    let mut w2 = World::from_scene(s1, None, 42);
    for w in [&mut w1, &mut w2] {
        w.register_spritesheet("hero_sheet".to_string(), sheet.clone());
        w.register_scene("scenes/chunk.scene.json", chunk.clone());
        w.register_scene("scenes/two.scene.json", s2.clone());
    }

    w1.step_n(2);
    assert!(
        w1.entities.contains_key("chunk::crate"),
        "streamVolume auto-loads chunk"
    );
    let snap = w1.snapshot().unwrap();

    // Let hero settle and run idle clip for 10 ticks (10 fps -> frame 1 fires 'blink' at tick 6).
    let d_before = w1.digest();
    w1.step_n(10);
    let d_after = w1.digest();
    assert_ne!(
        d_before.scripts, d_after.scripts,
        "0xA7 spriteAnimator must mix into scripts digest"
    );
    let evs = w1.events_since(0, None, 100);
    assert!(
        evs.iter().any(|e| e.name == "blink"),
        "expected sprite frame event 'blink'; got {evs:?}"
    );

    // Test Hold trigger for 6 ticks.
    w1.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(6),
    });
    w1.step_n(6);
    assert!(
        w1.input_is_triggered(0, "jump"),
        "Hold trigger should activate after 0.05s"
    );

    // Replay from snapshot deterministically.
    w2.step_n(2);
    w2.restore(&snap).unwrap();
    w2.step_n(10);
    w2.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(6),
    });
    w2.step_n(6);
    assert_eq!(
        w1.digest(),
        w2.digest(),
        "v3.1.0 world must be bit-exact across snapshot/restore"
    );

    // Rumble is strictly presentation-only (outside StateDigest).
    let pre_rumble = w1.digest();
    w1.queue_rumble(0, 0.8, 0.4, 150);
    assert_eq!(w1.digest(), pre_rumble);
    assert_eq!(w1.drain_rumble_commands().len(), 1);
    assert!(w1.drain_rumble_commands().is_empty());

    // Multi-scene transition carries persistent script_state and increments scene_generation.
    w1.entities
        .get_mut("hero")
        .unwrap()
        .script_state
        .insert("coins".to_string(), serde_json::json!(7));
    assert!(w1.queue_scene_transition("scenes/two.scene.json", 0.2));
    w1.step_n(1);
    assert_eq!(w1.scene_generation, 1);
    assert_eq!(
        w1.active_scene_path.as_deref(),
        Some("scenes/two.scene.json")
    );
    assert_eq!(
        w1.entities["hero"].script_state.get("coins"),
        Some(&serde_json::json!(7)),
        "persistent entity script_state must carry across scene transition"
    );
    assert!(w1.loaded_sub_scenes.is_empty());

    // Manual sub-scene load & unload.
    assert_eq!(
        w1.load_sub_scene("scenes/chunk.scene.json", "extra")
            .unwrap(),
        1
    );
    assert!(w1.entities.contains_key("extra::crate"));
    assert_eq!(w1.unload_sub_scene("extra"), 1);
    assert!(!w1.entities.contains_key("extra::crate"));

    // Coyote time & jump buffer check: walking off floor edge with coyote_time_s > 0 still jumps.
    let mut feel_scene = zulvox_contract::parse_scene_json(
        r#"{ "schemaVersion": 1, "meta": { "name": "Feel", "space": "2d" }, "entities": [] }"#,
    )
    .unwrap();
    feel_scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 0.4, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Circle2d,
                size: None,
                radius: Some(0.4),
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.0),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character2d,
                speed: 8.0,
                jump: 7.0,
                coyote_time_s: 0.2,
                jump_buffer_s: 0.2,
                ..ControllerComponent::default()
            })),
    );
    feel_scene.entities.push(
        EntityDoc::new("ledge", "Ledge")
            .with_position([0.0, -0.25, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Rect2d,
                size: Some([1.0, 0.5, 1.0]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: false,
                friction: Some(0.0),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    let mut wf = World::from_scene(feel_scene, None, 3);
    wf.step_n(5);
    assert!(wf.entities["hero"].grounded);
    // Run right off the ledge.
    wf.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(12),
    });
    wf.step_n(8);
    assert!(!wf.entities["hero"].grounded);
    assert!(
        wf.entities["hero"].coyote_timer_s > 0.0,
        "coyote timer should stay active after leaving ledge"
    );
    wf.apply_input(InputCommand {
        action: "jump".to_string(),
        pressed: Some(true),
        axis: None,
        frames: Some(1),
    });
    wf.step_n(1);
    assert!(
        wf.entities["hero"].linear_velocity[1] > 3.0,
        "coyote jump must launch player upward"
    );
}

#[test]
fn v32_combat_inventory_force_vehicle_destructible_determinism() {
    use zulvox_contract::{
        ColliderComponent, ColliderShape, Component, DestructibleComponent, EntityDoc,
        ForceVolumeComponent, ForceVolumeKind, HitboxComponent, HurtboxComponent,
        InventoryComponent, InventoryStack, RigidBodyComponent, RigidBodyKind, StatsComponent,
        StatusEffectOp, StatusEffectSpec, VehicleComponent, parse_dialogue_json, parse_items_json,
    };

    let mut scene = parse_scene_json(
        r#"{
            "schemaVersion": 1,
            "meta": {
                "name": "V32Sim",
                "space": "3d",
                "bounds": { "min": [-20, -4, -20], "max": [20, 20, 20] }
            },
            "assets": {},
            "entities": []
        }"#,
    )
    .unwrap();
    let static_rb = || RigidBodyComponent {
        kind: RigidBodyKind::Static,
        mass: None,
        friction: None,
        restitution: None,
        ccd: false,
        lock_axes: None,
        gravity_scale: 1.0,
    };
    let box_col = |size: [f32; 3]| ColliderComponent {
        shape: ColliderShape::Box,
        size: Some(size),
        radius: None,
        height: None,
        center: [0.0; 3],
        is_trigger: false,
        friction: None,
        restitution: None,
        collision_layer: 1,
        collision_mask: u32::MAX,
    };
    scene.entities.push(
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_component(Component::RigidBody(static_rb()))
            .with_component(Component::Collider(box_col([30.0, 1.0, 30.0]))),
    );
    scene.entities.push(
        EntityDoc::new("player", "Player")
            .with_position([0.0, 0.8, 0.0])
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                team: "player".to_string(),
                active_effects: vec![StatusEffectSpec {
                    id: "regen_buff".to_string(),
                    stat: "hp".to_string(),
                    op: StatusEffectOp::Regen,
                    value: 2.0,
                    duration_s: 1.0,
                    tick_interval_s: Some(0.2),
                }],
                ..Default::default()
            }))
            .with_component(Component::Hurtbox(HurtboxComponent {
                team: "player".to_string(),
                i_frames_s: 0.35,
                ..Default::default()
            }))
            .with_component(Component::Inventory(InventoryComponent {
                database: "items".to_string(),
                items: vec![InventoryStack {
                    item: "shard".to_string(),
                    count: 2,
                }],
                equipped: [("hand_r".to_string(), "lantern".to_string())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("hazard", "Hazard")
            .with_position([0.0, 0.8, 0.0])
            .with_component(Component::Hitbox(HitboxComponent {
                team: "enemy".to_string(),
                damage: 15.0,
                hit_id: Some("slash_1".to_string()),
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("updraft", "Updraft")
            .with_position([5.0, 1.0, 0.0])
            .with_component(Component::ForceVolume(ForceVolumeComponent {
                kind: ForceVolumeKind::Wind,
                extents: [2.0, 2.0, 2.0],
                force: [0.0, 18.0, 0.0],
                drag: 0.1,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("crate_body", "Crate")
            .with_position([5.0, 0.8, 0.0])
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 0.2,
            }))
            .with_component(Component::Collider(box_col([0.6, 0.6, 0.6]))),
    );
    scene.entities.push(
        EntityDoc::new("skiff", "Skiff")
            .with_position([-4.0, 0.8, 0.0])
            .with_component(Component::Vehicle(VehicleComponent {
                driver_controlled: false,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("urn", "Urn")
            .with_position([3.0, 0.5, 0.0])
            .with_component(Component::Destructible(DestructibleComponent {
                hp: 10.0,
                max_hp: 10.0,
                shard_count: 4,
                loot_database: Some("items".to_string()),
                loot_table: Some("urn_loot".to_string()),
                seed: 42,
                ..Default::default()
            })),
    );
    let db = parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "items",
            "name": "Items",
            "items": [
                { "id": "lantern", "nameKey": "@l", "equipSlot": "hand_r", "meshAsset": "builtin:sphere", "statModifiers": { "defense": 4 } },
                { "id": "shard", "nameKey": "@s", "stackable": true, "maxStack": 10 }
            ],
            "lootTables": [
                { "id": "urn_loot", "rolls": 1, "entries": [{ "item": "shard", "weight": 1.0, "minCount": 1, "maxCount": 2 }] }
            ]
        }"##,
    )
    .unwrap();
    let dlg = parse_dialogue_json(
        r##"{
            "schemaVersion": 1,
            "id": "trade",
            "name": "Trade",
            "entryNode": "ask",
            "nodes": [{
                "id": "ask",
                "speakerKey": "@s",
                "lineKey": "@l",
                "choices": [{
                    "id": "give",
                    "textKey": "@t",
                    "condition": { "item": "shard", "minCount": 2 },
                    "effects": [{ "op": "take-item", "item": "shard", "count": 1 }]
                }]
            }]
        }"##,
    )
    .unwrap();

    let mut w1 = World::from_scene(scene.clone(), None, 77);
    let mut w2 = World::from_scene(scene, None, 77);
    w1.register_item_database("items".to_string(), db.clone());
    w2.register_item_database("items".to_string(), db);
    w1.register_dialogue("trade".to_string(), dlg.clone());
    w2.register_dialogue("trade".to_string(), dlg);

    assert!(w1.entities.contains_key("player::equip_hand_r"));
    assert!(w1.vehicle_set_controls("skiff", 1.0, 0.25, 0.0));
    assert!(w2.vehicle_set_controls("skiff", 1.0, 0.25, 0.0));
    w1.step_n(5);
    let snap = w1.snapshot().unwrap();
    w1.step_n(20);
    w2.restore(&snap).unwrap();
    w2.step_n(20);
    assert_eq!(
        w1.digest(),
        w2.digest(),
        "v3.2.0 systems must be snapshot/restore bit-exact"
    );

    // Verify combat hit occurred once (dedupe + i-frames), dialogue item op worked, wind lifted crate, vehicle moved, destructible shattered.
    let hp = w1.combat_get_stat("player", "hp").unwrap();
    assert!(
        hp < 100.0 && hp >= 85.0,
        "expected single deduped hit, got hp={hp}"
    );
    assert!(w1.dialogue_start("trade") && w1.dialogue_choose(0));
    assert_eq!(w1.inventory_count("player", "shard"), 1);
    assert!(w1.entities["crate_body"].transform.position[1] > 0.9);
    assert!(w1.entities["skiff"].transform.position[2].abs() > 0.05);
    assert!(w1.destructible_damage("urn", 15.0));
    assert!(
        w1.entities["urn"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken
    );
    assert!(w1.entities.keys().any(|k| k.starts_with("urn::shard_")));
}
