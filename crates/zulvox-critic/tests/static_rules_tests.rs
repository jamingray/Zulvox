use std::collections::BTreeMap;

use zulvox_contract::{
    AssetDecl, AssetKind, CameraComponent, CameraKind, CameraProjection, ColliderComponent,
    ColliderShape, Component, ControllerComponent, ControllerKind, EntityDoc, GoalComponent,
    HudComponent, InputActionDecl, InputActionKind, InputMapConfig, ProjectTemplate,
    RigidBodyComponent, RigidBodyKind, SceneDocument, ScriptComponent, TriggerComponent,
    generate_template,
};
use zulvox_critic::{validate_scene, validate_scene_json};

fn base_3d() -> SceneDocument {
    generate_template(ProjectTemplate::ThreeDStarter, "Test 3D").scene
}

fn base_2d() -> SceneDocument {
    generate_template(ProjectTemplate::TwoDStarter, "Test 2D").scene
}

#[test]
fn starter_templates_pass_validation_cleanly() {
    for name in ProjectTemplate::all() {
        let tpl = ProjectTemplate::parse(name).unwrap();
        let generated = generate_template(tpl, "Clean");
        let rep = validate_scene(&generated.scene, None, Some(&generated.manifest));
        assert!(rep.ok, "template {name} failed: {:?}", rep.findings);
        assert_eq!(
            rep.warnings, 0,
            "template {name} warned: {:?}",
            rep.findings
        );
    }
}

#[test]
fn schema_shape_rule() {
    let rep = validate_scene_json(r#"{"schemaVersion":1,"bad":true}"#, None, None);
    assert!(rep.has_code("schema-shape"));
}

#[test]
fn empty_and_duplicate_entity_id_rules() {
    let mut s = base_3d();
    s.entities.push(EntityDoc::new("   ", "Blank"));
    let rep = validate_scene(&s, None, None);
    assert!(rep.has_code("empty-entity-id"));

    let mut s2 = base_3d();
    s2.entities.push(EntityDoc::new("player", "Duplicate"));
    let rep2 = validate_scene(&s2, None, None);
    assert!(rep2.has_code("duplicate-entity-id"));
}

#[test]
fn parent_dangling_and_cycle_rules() {
    let mut s = base_3d();
    s.entities[3].parent = Some("ghost".to_string());
    assert!(validate_scene(&s, None, None).has_code("dangling-parent"));

    let mut s2 = base_3d();
    let mut a = EntityDoc::new("a", "A");
    a.parent = Some("b".to_string());
    let mut b = EntityDoc::new("b", "B");
    b.parent = Some("a".to_string());
    s2.entities.push(a);
    s2.entities.push(b);
    assert!(validate_scene(&s2, None, None).has_code("parent-cycle"));
}

#[test]
fn asset_rules_cover_dangling_relative_builtin_and_missing() {
    let mut s = base_3d();
    s.entities
        .push(EntityDoc::new("m1", "M1").with_component(Component::Mesh(
            zulvox_contract::MeshComponent {
                asset: "missing_key".to_string(),
                material: None,
                color: None,
                cast_shadow: true,
                receive_shadow: true,
                shader: None,
                shader_params: BTreeMap::new(),
                albedo_map: None,
                normal_map: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                metallic: None,
                roughness: None,
                normal_scale: None,
                emissive: None,
                emissive_strength: None,
                alpha_mode: None,
                alpha_cutoff: None,
                opacity: None,
                transmission: None,
                ior: None,
                double_sided: None,
                outline: None,
            },
        )));
    assert!(validate_scene(&s, None, None).has_code("dangling-asset"));

    let mut s2 = base_3d();
    s2.entities
        .push(EntityDoc::new("m2", "M2").with_component(Component::Mesh(
            zulvox_contract::MeshComponent {
                asset: "builtin:teapot".to_string(),
                material: None,
                color: None,
                cast_shadow: true,
                receive_shadow: true,
                shader: None,
                shader_params: BTreeMap::new(),
                albedo_map: None,
                normal_map: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                metallic: None,
                roughness: None,
                normal_scale: None,
                emissive: None,
                emissive_strength: None,
                alpha_mode: None,
                alpha_cutoff: None,
                opacity: None,
                transmission: None,
                ior: None,
                double_sided: None,
                outline: None,
            },
        )));
    assert!(validate_scene(&s2, None, None).has_code("asset-builtin-unknown"));

    let mut s3 = base_3d();
    s3.assets.insert(
        "escape".to_string(),
        AssetDecl {
            kind: AssetKind::Mesh,
            path: "../outside.glb".to_string(),
        },
    );
    assert!(validate_scene(&s3, None, None).has_code("asset-path-not-relative"));

    let mut s4 = base_3d();
    s4.assets.insert(
        "model".to_string(),
        AssetDecl {
            kind: AssetKind::Mesh,
            path: "assets/nope.glb".to_string(),
        },
    );
    let tmp = std::env::temp_dir();
    assert!(validate_scene(&s4, Some(&tmp), None).has_code("asset-file-missing"));
}

#[test]
fn transform_and_bounds_rules() {
    let mut s = base_3d();
    s.entities[3].transform.position[0] = f32::NAN;
    assert!(validate_scene(&s, None, None).has_code("transform-not-finite"));

    let mut s2 = base_3d();
    s2.entities[3].transform.scale[1] = 0.0;
    assert!(validate_scene(&s2, None, None).has_code("scale-zero"));

    let mut s3 = base_3d();
    s3.entities[3].transform.rotation = [0.0, 0.0, 0.0, 2.0];
    assert!(validate_scene(&s3, None, None).has_code("rotation-not-unit"));

    let mut s4 = base_3d();
    s4.entities[3].transform.position = [999.0, 0.0, 0.0];
    assert!(validate_scene(&s4, None, None).has_code("out-of-bounds"));
}

#[test]
fn camera_and_spawn_rules() {
    let mut s = base_3d();
    s.entities.retain(|e| e.id != "main_camera");
    assert!(validate_scene(&s, None, None).has_code("primary-camera"));

    let mut s2 = base_3d();
    s2.entities.push(
        EntityDoc::new("cam2", "Cam2").with_component(Component::Camera(CameraComponent {
            kind: CameraKind::Fixed,
            projection: CameraProjection::Perspective,
            fov: Some(250.0),
            ortho_size: None,
            pixels_per_unit: None,
            pixel_snap: None,
            primary: false,
            target: Some("nobody".to_string()),
            distance: None,
            near: Some(10.0),
            far: Some(5.0),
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
    );
    let rep = validate_scene(&s2, None, None);
    assert!(rep.has_code("dangling-target"));
    assert!(rep.has_code("camera-projection-invalid"));

    let mut s3 = base_3d();
    s3.entities.retain(|e| e.id != "player");
    assert!(validate_scene(&s3, None, None).has_code("player-spawn"));
}

#[test]
fn physics_dimension_and_trigger_rules() {
    let mut s = base_3d();
    s.entities.push(
        EntityDoc::new("dyn", "Dyn").with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(1.0),
            friction: None,
            restitution: None,
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        })),
    );
    assert!(validate_scene(&s, None, None).has_code("missing-collider"));

    let mut s2 = base_3d();
    s2.entities.push(
        EntityDoc::new("trig", "Trig")
            .with_component(Component::Trigger(TriggerComponent {
                event: "hit".to_string(),
                once: false,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([1.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            })),
    );
    assert!(validate_scene(&s2, None, None).has_code("trigger-needs-trigger-collider"));

    let mut s3 = base_3d();
    s3.entities.push(
        EntityDoc::new("bad2d", "Bad2D").with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Rect2d,
            size: Some([1.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        })),
    );
    assert!(validate_scene(&s3, None, None).has_code("collider-dimension-mismatch"));

    let mut s4 = base_2d();
    s4.entities.push(
        EntityDoc::new("bad3d", "Bad3D").with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([-1.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        })),
    );
    let rep = validate_scene(&s4, None, None);
    assert!(rep.has_code("collider-dimension-mismatch"));
    assert!(rep.has_code("collider-shape-invalid"));
}

#[test]
fn controller_goal_tick_input_string_script_and_unlit_rules() {
    let mut s = base_3d();
    s.entities.push(
        EntityDoc::new("c2d", "C2D").with_component(Component::Controller(ControllerComponent {
            kind: ControllerKind::Character2d,
            speed: -1.0,
            jump: -2.0,
            gravity: None,
            max_fall_speed: None,
            accel: None,
            decel: None,
            step_height: None,
            slope_limit_deg: None,
            player_index: None,
            turn_speed_deg: None,
            face_movement: None,
            movement_space: None,
            carry_on_moving_platforms: true,
            coyote_time_s: 0.0,
            jump_buffer_s: 0.0,
        })),
    );
    s.entities.push(
        EntityDoc::new("g2", "G2").with_component(Component::Goal(GoalComponent {
            id: "g2".to_string(),
            label_key: "missing.key".to_string(),
            order: Some(3),
        })),
    );
    s.entities.push(
        EntityDoc::new("h1", "H1").with_component(Component::Hud(HudComponent {
            element: "score".to_string(),
            text_key: Some("hud.missing".to_string()),
        })),
    );
    s.entities
        .push(
            EntityDoc::new("sc", "SC").with_component(Component::Script(ScriptComponent {
                module: "scripts/does_not_exist.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
        );
    s.entities.retain(|e| e.id != "sun");
    s.meta.tick_rate = Some(0);

    let mut actions = BTreeMap::new();
    actions.insert(
        "a".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    actions.insert(
        "b".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["space".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), actions);
    s.meta.input = Some(InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
        action_triggers: BTreeMap::new(),
    });

    let rep = validate_scene(&s, Some(&std::env::temp_dir()), None);
    assert!(rep.has_code("controller-invalid"));
    assert!(rep.has_code("goal-order"));
    assert!(rep.has_code("missing-string"));
    assert!(rep.has_code("script-module-missing"));
    assert!(rep.has_code("tick-rate-invalid"));
    assert!(rep.has_code("input-conflict"));
    assert!(rep.has_code("unlit"));

    // Low tick rate warning
    let mut s_low = base_3d();
    s_low.meta.tick_rate = Some(10);
    let rep_low = validate_scene(&s_low, None, None);
    assert!(rep_low.ok);
    assert!(rep_low.has_code("tick-rate-low"));
}

#[test]
fn m5_animator_rules_positive_and_negative() {
    use zulvox_contract::AnimatorComponent;

    let mut ok_scene = base_3d();
    ok_scene
        .entities
        .push(
            EntityDoc::new("hero_anim", "Hero").with_component(Component::Animator(
                AnimatorComponent {
                    clip: "idle".to_string(),
                    playing: true,
                    looped: true,
                    speed: 1.0,
                    blend_s: 0.15,
                    auto_locomotion: true,
                    run_speed_threshold: None,
                    graph: None,
                    ik_chains: Vec::new(),
                },
            )),
        );
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid animator failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("animator-invalid"));

    let mut bad_clip = base_3d();
    bad_clip.entities.push(
        EntityDoc::new("a1", "A1").with_component(Component::Animator(AnimatorComponent {
            clip: "   ".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: 0.0,
            auto_locomotion: false,
            run_speed_threshold: None,
            graph: None,
            ik_chains: Vec::new(),
        })),
    );
    assert!(validate_scene(&bad_clip, None, None).has_code("animator-invalid"));

    let mut bad_speed = base_3d();
    bad_speed.entities.push(
        EntityDoc::new("a2", "A2").with_component(Component::Animator(AnimatorComponent {
            clip: "walk".to_string(),
            playing: true,
            looped: true,
            speed: 0.0,
            blend_s: 0.1,
            auto_locomotion: true,
            run_speed_threshold: None,
            graph: None,
            ik_chains: Vec::new(),
        })),
    );
    assert!(validate_scene(&bad_speed, None, None).has_code("animator-invalid"));

    let mut bad_blend = base_3d();
    bad_blend.entities.push(
        EntityDoc::new("a3", "A3").with_component(Component::Animator(AnimatorComponent {
            clip: "walk".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: -0.05,
            auto_locomotion: true,
            run_speed_threshold: None,
            graph: None,
            ik_chains: Vec::new(),
        })),
    );
    assert!(validate_scene(&bad_blend, None, None).has_code("animator-invalid"));

    let mut bad_nan = base_3d();
    bad_nan.entities.push(
        EntityDoc::new("a4", "A4").with_component(Component::Animator(AnimatorComponent {
            clip: "run".to_string(),
            playing: true,
            looped: true,
            speed: f32::NAN,
            blend_s: f32::INFINITY,
            auto_locomotion: true,
            run_speed_threshold: None,
            graph: None,
            ik_chains: Vec::new(),
        })),
    );
    assert!(validate_scene(&bad_nan, None, None).has_code("animator-invalid"));
}

#[test]
fn m5_nav_agent_rules_positive_and_negative() {
    use zulvox_contract::{NavAgentComponent, NavAgentMode};

    let mut ok_scene = base_3d();
    ok_scene.entities.push(
        EntityDoc::new("guard", "Guard").with_component(Component::NavAgent(NavAgentComponent {
            mode: NavAgentMode::Patrol,
            speed: 3.5,
            radius: 0.45,
            target: Some("player".to_string()),
            waypoints: vec![[0.0, 0.0, 0.0], [4.0, 0.0, -4.0]],
            aggro_range: Some(12.0),
            stop_distance: 0.6,
            loop_patrol: true,
        })),
    );
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid navAgent failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("nav-agent-invalid"));

    let mut bad_patrol = base_3d();
    bad_patrol.entities.push(
        EntityDoc::new("n1", "N1").with_component(Component::NavAgent(NavAgentComponent {
            mode: NavAgentMode::Patrol,
            speed: 3.0,
            radius: 0.45,
            target: None,
            waypoints: vec![],
            aggro_range: None,
            stop_distance: 0.5,
            loop_patrol: true,
        })),
    );
    assert!(validate_scene(&bad_patrol, None, None).has_code("nav-agent-invalid"));

    let mut bad_target = base_3d();
    bad_target.entities.push(
        EntityDoc::new("n2", "N2").with_component(Component::NavAgent(NavAgentComponent {
            mode: NavAgentMode::Chase,
            speed: 3.0,
            radius: 0.45,
            target: Some("missing_target".to_string()),
            waypoints: vec![],
            aggro_range: Some(10.0),
            stop_distance: 0.5,
            loop_patrol: true,
        })),
    );
    assert!(validate_scene(&bad_target, None, None).has_code("nav-agent-invalid"));

    let mut bad_nums = base_3d();
    bad_nums.entities.push(
        EntityDoc::new("n3", "N3").with_component(Component::NavAgent(NavAgentComponent {
            mode: NavAgentMode::Idle,
            speed: -1.0,
            radius: 0.0,
            target: None,
            waypoints: vec![[f32::NAN, 0.0, 0.0]],
            aggro_range: Some(0.0),
            stop_distance: -0.2,
            loop_patrol: false,
        })),
    );
    let rep_nums = validate_scene(&bad_nums, None, None);
    assert!(rep_nums.has_code("nav-agent-invalid"));
    assert!(
        rep_nums
            .findings
            .iter()
            .filter(|f| f.code == "nav-agent-invalid")
            .count()
            >= 5
    );
}

#[test]
fn m5_terrain_rules_positive_and_negative() {
    use zulvox_contract::{TerrainComponent, TerrainOp};

    let valid_terrain = TerrainComponent {
        width: 33,
        depth: 33,
        size: [40.0, 40.0],
        height_scale: 1.0,
        seed: 7,
        ops: vec![
            TerrainOp::Fbm {
                octaves: 4,
                frequency: 0.08,
                amplitude: 2.0,
                lacunarity: 2.0,
                gain: 0.5,
            },
            TerrainOp::RaiseLower {
                x: 0.0,
                z: 0.0,
                radius: 6.0,
                delta: 1.5,
                falloff: 1.0,
            },
            TerrainOp::Flatten {
                x: 5.0,
                z: 5.0,
                radius: 4.0,
                target_height: 0.0,
                blend: 0.8,
            },
            TerrainOp::Smooth {
                iterations: 2,
                x: 0.0,
                z: 0.0,
                radius: 10.0,
            },
            TerrainOp::PathCarve {
                points: vec![[-10.0, 0.0], [10.0, 0.0]],
                width: 3.0,
                target_height: Some(0.2),
                blend: 1.0,
            },
            TerrainOp::Terrace {
                steps: 4,
                blend: 0.3,
            },
            TerrainOp::Clamp {
                min: -2.0,
                max: 5.0,
            },
        ],
        low_color: Some("#4d7c4f".to_string()),
        mid_color: Some("#64748b".to_string()),
        high_color: Some("#cbd5e1".to_string()),
        splat_layers: vec![],
        triplanar_enabled: false,
        triplanar_slope_threshold_deg: 32.0,
        splat_ops: vec![],
    };

    let mut ok_scene = base_3d();
    ok_scene.entities.push(
        EntityDoc::new("ground_t", "Terrain")
            .with_component(Component::Terrain(valid_terrain.clone())),
    );
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid terrain failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("terrain-invalid"));

    // Terrain in 2D scene must fail
    let mut bad_2d = base_2d();
    bad_2d.entities.push(
        EntityDoc::new("t2d", "Terrain").with_component(Component::Terrain(valid_terrain.clone())),
    );
    assert!(validate_scene(&bad_2d, None, None).has_code("terrain-invalid"));

    // Bad dimensions, size, heightScale, color
    let mut bad_dims = base_3d();
    let mut td = valid_terrain.clone();
    td.width = 1;
    td.size = [0.0, -5.0];
    td.height_scale = f32::INFINITY;
    td.low_color = Some("green".to_string());
    bad_dims
        .entities
        .push(EntityDoc::new("t_dims", "Terrain").with_component(Component::Terrain(td)));
    let rep_dims = validate_scene(&bad_dims, None, None);
    assert!(rep_dims.has_code("terrain-invalid"));

    // Bad ops: radius <= 0, width <= 0, octaves == 0, clamp min > max
    let mut bad_ops = base_3d();
    let mut to = valid_terrain;
    to.ops = vec![
        TerrainOp::Fbm {
            octaves: 0,
            frequency: 0.1,
            amplitude: 1.0,
            lacunarity: 2.0,
            gain: 0.5,
        },
        TerrainOp::RaiseLower {
            x: 0.0,
            z: 0.0,
            radius: 0.0,
            delta: 1.0,
            falloff: 1.0,
        },
        TerrainOp::PathCarve {
            points: vec![[0.0, 0.0], [1.0, 1.0]],
            width: -1.0,
            target_height: None,
            blend: 0.5,
        },
        TerrainOp::Clamp { min: 3.0, max: 1.0 },
    ];
    bad_ops
        .entities
        .push(EntityDoc::new("t_ops", "Terrain").with_component(Component::Terrain(to)));
    let rep_ops = validate_scene(&bad_ops, None, None);
    assert_eq!(
        rep_ops
            .findings
            .iter()
            .filter(|f| f.code == "terrain-invalid")
            .count(),
        4
    );
}

#[test]
fn m5_vfx_rules_positive_and_negative() {
    use zulvox_contract::VfxEmitterComponent;

    let valid_vfx = VfxEmitterComponent {
        preset: Some("sparks".to_string()),
        rate: 20.0,
        burst: 10,
        lifetime_s: [0.3, 0.8],
        speed: [1.0, 3.0],
        size: [0.2, 0.05],
        gravity: -4.0,
        spread_deg: 45.0,
        color_start: "#fde047".to_string(),
        color_end: "#f9731600".to_string(),
        max_particles: 256,
        looped: true,
        playing: true,
        seed: 42,
    };

    let mut ok_scene = base_3d();
    ok_scene
        .entities
        .push(EntityDoc::new("fx", "FX").with_component(Component::Vfx(valid_vfx.clone())));
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid vfx failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("vfx-invalid"));

    let mut bad_vfx = base_3d();
    let mut bv = valid_vfx;
    bv.rate = -1.0;
    bv.lifetime_s = [1.0, 0.5];
    bv.speed = [-0.5, 1.0];
    bv.size = [0.2, -0.1];
    bv.max_particles = 5000;
    bv.spread_deg = 200.0;
    bv.color_start = "yellow".to_string();
    bv.color_end = "#zzzzzz".to_string();
    bad_vfx
        .entities
        .push(EntityDoc::new("fx_bad", "FX").with_component(Component::Vfx(bv)));
    let rep_bad = validate_scene(&bad_vfx, None, None);
    assert!(rep_bad.has_code("vfx-invalid"));
    assert_eq!(
        rep_bad
            .findings
            .iter()
            .filter(|f| f.code == "vfx-invalid")
            .count(),
        8
    );

    let mut zero_cap = base_3d();
    let mut zv = VfxEmitterComponent {
        preset: None,
        rate: 0.0,
        burst: 0,
        lifetime_s: [0.0, 1.0],
        speed: [2.0, 1.0],
        size: [0.1, 0.1],
        gravity: 0.0,
        spread_deg: 0.0,
        color_start: "#fff".to_string(),
        color_end: "#000".to_string(),
        max_particles: 0,
        looped: false,
        playing: false,
        seed: 0,
    };
    zv.spread_deg = 180.0;
    zero_cap
        .entities
        .push(EntityDoc::new("fx_zero", "FX").with_component(Component::Vfx(zv)));
    let rep_zero = validate_scene(&zero_cap, None, None);
    assert_eq!(
        rep_zero
            .findings
            .iter()
            .filter(|f| f.code == "vfx-invalid")
            .count(),
        3
    );
}

#[test]
fn v11_shadow_and_postfx_rules_positive_and_negative() {
    use zulvox_contract::{BloomConfig, PostFxConfig, ShadowConfig};

    let mut ok_scene = base_3d();
    let env = ok_scene.meta.environment.as_mut().unwrap();
    env.shadows = Some(ShadowConfig::default());
    env.post_fx = Some(PostFxConfig {
        bloom: Some(BloomConfig::default()),
        ..PostFxConfig::default()
    });
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(
        rep_ok.ok,
        "valid shadow/postFx failed: {:?}",
        rep_ok.findings
    );
    assert!(!rep_ok.has_code("shadow-config-invalid"));
    assert!(!rep_ok.has_code("postfx-config-invalid"));

    // Boundary valid values.
    let mut boundary_scene = base_3d();
    let env = boundary_scene.meta.environment.as_mut().unwrap();
    env.shadows = Some(ShadowConfig {
        enabled: false,
        resolution: 256,
        ortho_extent: 0.1,
        bias: 0.0,
        normal_bias: 0.0,
        softness: 0.0,
        strength: 0.0,
        cascades: 1,
        cascade_lambda: 0.0,
        max_distance: 10.0,
    });
    env.post_fx = Some(PostFxConfig {
        enabled: true,
        exposure: 0.01,
        bloom: Some(BloomConfig {
            enabled: false,
            threshold: 0.0,
            knee: 0.0,
            intensity: 0.0,
            radius: 0.0,
        }),
        vignette: 1.0,
        saturation: 3.0,
        contrast: 0.2,
        chromatic_aberration: 0.05,
        ssao: None,
        ssr: None,
        dof: None,
        motion_blur: None,
    });
    assert!(validate_scene(&boundary_scene, None, None).ok);

    // Invalid shadow settings: non-power-of-two res, orthoExtent <= 0, negative bias/normalBias/softness, strength > 1.
    let mut bad_shadow = base_3d();
    bad_shadow.meta.environment.as_mut().unwrap().shadows = Some(ShadowConfig {
        enabled: true,
        resolution: 1500,
        ortho_extent: 0.0,
        bias: -0.001,
        normal_bias: f32::NAN,
        softness: -0.5,
        strength: 1.5,
        cascades: 3,
        cascade_lambda: 0.65,
        max_distance: 70.0,
    });
    let rep_sh = validate_scene(&bad_shadow, None, None);
    assert!(!rep_sh.ok);
    assert_eq!(
        rep_sh
            .findings
            .iter()
            .filter(|f| f.code == "shadow-config-invalid")
            .count(),
        6
    );

    // Out-of-range power-of-two shadow resolutions.
    for res in [128u32, 8192u32] {
        let mut s = base_3d();
        s.meta.environment.as_mut().unwrap().shadows = Some(ShadowConfig {
            resolution: res,
            ..ShadowConfig::default()
        });
        assert!(validate_scene(&s, None, None).has_code("shadow-config-invalid"));
    }

    // Invalid postFx settings: exposure == 0, bad bloom params, vignette/saturation/contrast/chromaticAberration.
    let mut bad_postfx = base_3d();
    bad_postfx.meta.environment.as_mut().unwrap().post_fx = Some(PostFxConfig {
        enabled: true,
        exposure: 0.0,
        bloom: Some(BloomConfig {
            enabled: true,
            threshold: -0.1,
            knee: f32::INFINITY,
            intensity: -0.5,
            radius: -1.0,
        }),
        vignette: 1.2,
        saturation: -0.1,
        contrast: 0.1,
        chromatic_aberration: 0.06,
        ssao: None,
        ssr: None,
        dof: None,
        motion_blur: None,
    });
    let rep_pf = validate_scene(&bad_postfx, None, None);
    assert!(!rep_pf.ok);
    assert_eq!(
        rep_pf
            .findings
            .iter()
            .filter(|f| f.code == "postfx-config-invalid")
            .count(),
        9
    );
}

#[test]
fn v12_csm_ssao_ssr_and_pbr_material_rules_positive_and_negative() {
    use zulvox_contract::{MeshComponent, PostFxConfig, ShadowConfig, SsaoConfig, SsrConfig};

    // Valid CSM + SSAO + SSR + PBR maps & scalars.
    let mut ok_scene = base_3d();
    for key in ["albedo_t", "normal_t", "mr_t", "em_t", "ao_t"] {
        ok_scene.assets.insert(
            key.to_string(),
            AssetDecl {
                kind: AssetKind::Texture,
                path: format!("assets/{key}.png"),
            },
        );
    }
    let env = ok_scene.meta.environment.as_mut().unwrap();
    env.shadows = Some(ShadowConfig {
        cascades: 3,
        cascade_lambda: 0.65,
        max_distance: 70.0,
        ..ShadowConfig::default()
    });
    env.post_fx = Some(PostFxConfig {
        ssao: Some(SsaoConfig::default()),
        ssr: Some(SsrConfig::default()),
        ..PostFxConfig::default()
    });
    ok_scene.entities.push(
        EntityDoc::new("pbr_ok", "PBR").with_component(Component::Mesh(MeshComponent {
            asset: "builtin:sphere".to_string(),
            material: None,
            color: Some("#ffffff".to_string()),
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: Some("albedo_t".to_string()),
            normal_map: Some("normal_t".to_string()),
            metallic_roughness_map: Some("mr_t".to_string()),
            emissive_map: Some("em_t".to_string()),
            ao_map: Some("ao_t".to_string()),
            metallic: Some(0.0),
            roughness: Some(1.0),
            normal_scale: Some(0.0),
            emissive: Some("#ffaa22".to_string()),
            emissive_strength: Some(0.0),
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        })),
    );
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid v1.2 scene failed: {:?}", rep_ok.findings);

    // Invalid CSM fields (3 findings).
    let mut bad_csm = base_3d();
    bad_csm.meta.environment.as_mut().unwrap().shadows = Some(ShadowConfig {
        cascades: 4,
        cascade_lambda: 1.5,
        max_distance: 0.0,
        ..ShadowConfig::default()
    });
    let rep_csm = validate_scene(&bad_csm, None, None);
    assert_eq!(
        rep_csm
            .findings
            .iter()
            .filter(|f| f.code == "shadow-config-invalid")
            .count(),
        3
    );

    let mut zero_csm = base_3d();
    zero_csm.meta.environment.as_mut().unwrap().shadows = Some(ShadowConfig {
        cascades: 0,
        cascade_lambda: f32::NAN,
        max_distance: -5.0,
        ..ShadowConfig::default()
    });
    assert_eq!(
        validate_scene(&zero_csm, None, None)
            .findings
            .iter()
            .filter(|f| f.code == "shadow-config-invalid")
            .count(),
        3
    );

    // Invalid SSAO (4 findings) and SSR (5 findings) = 9 postfx-config-invalid findings.
    let mut bad_screenfx = base_3d();
    bad_screenfx.meta.environment.as_mut().unwrap().post_fx = Some(PostFxConfig {
        ssao: Some(SsaoConfig {
            enabled: true,
            radius: 0.0,
            bias: -0.01,
            intensity: f32::INFINITY,
            samples: 4,
        }),
        ssr: Some(SsrConfig {
            enabled: true,
            max_steps: 2,
            max_distance: -1.0,
            thickness: 0.0,
            max_roughness: 1.2,
            intensity: -0.5,
        }),
        ..PostFxConfig::default()
    });
    let rep_fx = validate_scene(&bad_screenfx, None, None);
    assert_eq!(
        rep_fx
            .findings
            .iter()
            .filter(|f| f.code == "postfx-config-invalid")
            .count(),
        9
    );

    // Dangling PBR maps (5) + invalid PBR scalars/emissive (5).
    let mut bad_pbr = base_3d();
    bad_pbr.entities.push(
        EntityDoc::new("pbr_bad", "PBR").with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: None,
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: Some("missing_a".to_string()),
            normal_map: Some("missing_n".to_string()),
            metallic_roughness_map: Some("missing_mr".to_string()),
            emissive_map: Some("missing_e".to_string()),
            ao_map: Some("missing_ao".to_string()),
            metallic: Some(1.5),
            roughness: Some(-0.1),
            normal_scale: Some(-0.5),
            emissive: Some("not-hex".to_string()),
            emissive_strength: Some(-2.0),
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
        })),
    );
    let rep_pbr = validate_scene(&bad_pbr, None, None);
    assert_eq!(
        rep_pbr
            .findings
            .iter()
            .filter(|f| f.code == "dangling-asset")
            .count(),
        5
    );
    assert_eq!(
        rep_pbr
            .findings
            .iter()
            .filter(|f| f.code == "pbr-material-invalid")
            .count(),
        5
    );
}

#[test]
fn v13_ibl_dof_and_motion_blur_rules_positive_and_negative() {
    use zulvox_contract::{DofConfig, IblConfig, IblPreset, MotionBlurConfig, PostFxConfig};

    // Valid defaults & equirect with declared texture asset.
    let mut ok_scene = base_3d();
    ok_scene.assets.insert(
        "env_hdri".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/env.png".to_string(),
        },
    );
    let env = ok_scene.meta.environment.as_mut().unwrap();
    env.ibl = Some(IblConfig {
        enabled: true,
        preset: IblPreset::Equirect,
        environment_map: Some("env_hdri".to_string()),
        intensity: 1.5,
        skybox: true,
        rotation_deg: -30.0,
        resolution: 256,
    });
    env.post_fx = Some(PostFxConfig {
        dof: Some(DofConfig::default()),
        motion_blur: Some(MotionBlurConfig::default()),
        ..PostFxConfig::default()
    });
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid v1.3 scene failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("ibl-config-invalid"));
    assert!(!rep_ok.has_code("postfx-config-invalid"));
    assert!(!rep_ok.has_code("dangling-asset"));

    // Valid boundary values.
    let mut boundary = base_3d();
    let env = boundary.meta.environment.as_mut().unwrap();
    env.ibl = Some(IblConfig {
        enabled: false,
        preset: IblPreset::Night,
        environment_map: None,
        intensity: 0.0,
        skybox: false,
        rotation_deg: 360.0,
        resolution: 32,
    });
    env.post_fx = Some(PostFxConfig {
        dof: Some(DofConfig {
            enabled: true,
            focus_distance: 0.01,
            focus_range: 0.01,
            max_blur: 16.0,
            bokeh_samples: 8,
        }),
        motion_blur: Some(MotionBlurConfig {
            enabled: true,
            intensity: 2.0,
            samples: 16,
            max_velocity: 0.25,
        }),
        ..PostFxConfig::default()
    });
    assert!(validate_scene(&boundary, None, None).ok);

    // Invalid IBL fields: negative intensity, non-finite rotationDeg, non-pow2 resolution, equirect without map (4 findings).
    let mut bad_ibl = base_3d();
    bad_ibl.meta.environment.as_mut().unwrap().ibl = Some(IblConfig {
        enabled: true,
        preset: IblPreset::Equirect,
        environment_map: None,
        intensity: -0.2,
        skybox: true,
        rotation_deg: f32::NAN,
        resolution: 100,
    });
    let rep_ibl = validate_scene(&bad_ibl, None, None);
    assert!(!rep_ibl.ok);
    assert_eq!(
        rep_ibl
            .findings
            .iter()
            .filter(|f| f.code == "ibl-config-invalid")
            .count(),
        4
    );

    // Out-of-range power-of-two resolutions & blank equirect map.
    for res in [16u32, 1024u32] {
        let mut s = base_3d();
        s.meta.environment.as_mut().unwrap().ibl = Some(IblConfig {
            resolution: res,
            ..IblConfig::default()
        });
        assert!(validate_scene(&s, None, None).has_code("ibl-config-invalid"));
    }
    let mut blank_equirect = base_3d();
    blank_equirect.meta.environment.as_mut().unwrap().ibl = Some(IblConfig {
        preset: IblPreset::Equirect,
        environment_map: Some("   ".to_string()),
        ..IblConfig::default()
    });
    let rep_blank = validate_scene(&blank_equirect, None, None);
    assert!(rep_blank.has_code("ibl-config-invalid"));
    assert!(!rep_blank.has_code("dangling-asset"));

    // Undeclared environmentMap emits dangling-asset.
    let mut dangling_ibl = base_3d();
    dangling_ibl.meta.environment.as_mut().unwrap().ibl = Some(IblConfig {
        preset: IblPreset::Equirect,
        environment_map: Some("missing_env_map".to_string()),
        ..IblConfig::default()
    });
    let rep_dangling = validate_scene(&dangling_ibl, None, None);
    assert!(!rep_dangling.ok);
    assert!(!rep_dangling.has_code("ibl-config-invalid"));
    assert!(rep_dangling.has_code("dangling-asset"));

    // Invalid DoF (4 findings) + Motion Blur (3 findings) = 7 postfx-config-invalid findings.
    let mut bad_postfx = base_3d();
    bad_postfx.meta.environment.as_mut().unwrap().post_fx = Some(PostFxConfig {
        dof: Some(DofConfig {
            enabled: true,
            focus_distance: 0.0,
            focus_range: -1.0,
            max_blur: 16.5,
            bokeh_samples: 4,
        }),
        motion_blur: Some(MotionBlurConfig {
            enabled: true,
            intensity: 2.5,
            samples: 2,
            max_velocity: 0.3,
        }),
        ..PostFxConfig::default()
    });
    let rep_fx = validate_scene(&bad_postfx, None, None);
    assert!(!rep_fx.ok);
    assert_eq!(
        rep_fx
            .findings
            .iter()
            .filter(|f| f.code == "postfx-config-invalid")
            .count(),
        7
    );

    // Zero/NaN boundary failures for DoF and Motion Blur.
    let mut zero_postfx = base_3d();
    zero_postfx.meta.environment.as_mut().unwrap().post_fx = Some(PostFxConfig {
        dof: Some(DofConfig {
            enabled: true,
            focus_distance: f32::INFINITY,
            focus_range: f32::NAN,
            max_blur: -0.1,
            bokeh_samples: 33,
        }),
        motion_blur: Some(MotionBlurConfig {
            enabled: true,
            intensity: -0.1,
            samples: 17,
            max_velocity: 0.0,
        }),
        ..PostFxConfig::default()
    });
    assert_eq!(
        validate_scene(&zero_postfx, None, None)
            .findings
            .iter()
            .filter(|f| f.code == "postfx-config-invalid")
            .count(),
        7
    );
}

#[test]
fn v14_hd_render_config_invalid_rules_positive_and_negative() {
    use zulvox_contract::{
        DeferredConfig, OceanConfig, RtGiConfig, VirtualGeometryConfig, VolumetricCloudsConfig,
    };

    // Valid defaults with render.profile = "hd".
    let tpl = generate_template(ProjectTemplate::ThreeDStarter, "HD Test");
    let mut manifest = tpl.manifest;
    manifest.render.profile = "hd".to_string();
    let mut ok_scene = tpl.scene;
    let env = ok_scene.meta.environment.as_mut().unwrap();
    env.deferred = Some(DeferredConfig::default());
    env.virtual_geometry = Some(VirtualGeometryConfig::default());
    env.gi = Some(RtGiConfig::default());
    env.clouds = Some(VolumetricCloudsConfig::default());
    env.ocean = Some(OceanConfig::default());
    let rep_ok = validate_scene(&ok_scene, None, Some(&manifest));
    assert!(rep_ok.ok, "valid v1.4 scene failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("hd-render-config-invalid"));

    // Valid lower and upper boundary values across all 5 structs.
    let mut lo_scene = base_3d();
    let lo_env = lo_scene.meta.environment.as_mut().unwrap();
    lo_env.deferred = Some(DeferredConfig {
        enabled: false,
        max_lights: 8,
    });
    lo_env.virtual_geometry = Some(VirtualGeometryConfig {
        enabled: true,
        cluster_size: 16,
        lod_bias: -4.0,
        error_threshold_px: 0.25,
        frustum_cull: false,
        gpu_cull: true,
        hi_z_occlusion: true,
    });
    lo_env.gi = Some(RtGiConfig {
        enabled: true,
        intensity: 0.0,
        max_distance: 1.0,
        rays_per_pixel: 1,
        bounces: 1,
        voxel_resolution: 16,
    });
    lo_env.clouds = Some(VolumetricCloudsConfig {
        enabled: true,
        coverage: 0.0,
        density: 0.0,
        altitude: 10.0,
        thickness: 5.0,
        wind_speed: -100.0,
        wind_dir: [-1.0, 0.0],
        steps: 8,
        sun_scattering: 0.0,
    });
    lo_env.ocean = Some(OceanConfig {
        enabled: true,
        water_level: -50.0,
        extent: 10.0,
        wave_amplitude: 0.0,
        wave_frequency: 0.02,
        choppiness: 0.0,
        wind_speed: 0.0,
        deep_color: "#000".to_string(),
        shallow_color: "#00ff88cc".to_string(),
        foam_strength: 0.0,
        absorption: 0.01,
    });
    assert!(validate_scene(&lo_scene, None, None).ok);

    let mut hi_scene = base_3d();
    let hi_env = hi_scene.meta.environment.as_mut().unwrap();
    hi_env.deferred = Some(DeferredConfig {
        enabled: true,
        max_lights: 64,
    });
    hi_env.virtual_geometry = Some(VirtualGeometryConfig {
        enabled: true,
        cluster_size: 256,
        lod_bias: 4.0,
        error_threshold_px: 16.0,
        frustum_cull: true,
        gpu_cull: true,
        hi_z_occlusion: true,
    });
    hi_env.gi = Some(RtGiConfig {
        enabled: true,
        intensity: 4.0,
        max_distance: 64.0,
        rays_per_pixel: 16,
        bounces: 4,
        voxel_resolution: 64,
    });
    hi_env.clouds = Some(VolumetricCloudsConfig {
        enabled: true,
        coverage: 1.0,
        density: 4.0,
        altitude: 2000.0,
        thickness: 1000.0,
        wind_speed: 100.0,
        wind_dir: [0.0, 2.5],
        steps: 64,
        sun_scattering: 2.0,
    });
    hi_env.ocean = Some(OceanConfig {
        enabled: true,
        water_level: 100.0,
        extent: 2000.0,
        wave_amplitude: 8.0,
        wave_frequency: 4.0,
        choppiness: 1.5,
        wind_speed: 20.0,
        deep_color: "#062844".to_string(),
        shallow_color: "#188996".to_string(),
        foam_strength: 2.0,
        absorption: 4.0,
    });
    assert!(validate_scene(&hi_scene, None, None).ok);

    // Invalid deferred (1), virtualGeometry (3), gi (5), clouds (8), ocean (10) = 27 findings.
    let mut bad_scene = base_3d();
    let bad_env = bad_scene.meta.environment.as_mut().unwrap();
    bad_env.deferred = Some(DeferredConfig {
        enabled: true,
        max_lights: 7,
    });
    bad_env.virtual_geometry = Some(VirtualGeometryConfig {
        enabled: true,
        cluster_size: 15,
        lod_bias: 4.5,
        error_threshold_px: 0.2,
        frustum_cull: true,
        gpu_cull: true,
        hi_z_occlusion: true,
    });
    bad_env.gi = Some(RtGiConfig {
        enabled: true,
        intensity: -0.1,
        max_distance: 65.0,
        rays_per_pixel: 0,
        bounces: 5,
        voxel_resolution: 24,
    });
    bad_env.clouds = Some(VolumetricCloudsConfig {
        enabled: true,
        coverage: 1.1,
        density: f32::NAN,
        altitude: 9.0,
        thickness: 1001.0,
        wind_speed: 101.0,
        wind_dir: [0.0, 0.0],
        steps: 7,
        sun_scattering: 2.1,
    });
    bad_env.ocean = Some(OceanConfig {
        enabled: true,
        water_level: f32::INFINITY,
        extent: 9.0,
        wave_amplitude: 8.1,
        wave_frequency: 0.01,
        choppiness: 1.6,
        wind_speed: 20.1,
        deep_color: "blue".to_string(),
        shallow_color: "#12345".to_string(),
        foam_strength: -0.1,
        absorption: 0.005,
    });
    let rep_bad = validate_scene(&bad_scene, None, None);
    assert!(!rep_bad.ok);
    assert_eq!(
        rep_bad
            .findings
            .iter()
            .filter(|f| f.code == "hd-render-config-invalid")
            .count(),
        27
    );

    // Non-finite, upper-bound, and non-power-of-two edge cases.
    let mut bad_edge = base_3d();
    let edge_env = bad_edge.meta.environment.as_mut().unwrap();
    edge_env.deferred = Some(DeferredConfig {
        enabled: true,
        max_lights: 65,
    });
    edge_env.virtual_geometry = Some(VirtualGeometryConfig {
        enabled: true,
        cluster_size: 257,
        lod_bias: f32::NAN,
        error_threshold_px: 16.5,
        frustum_cull: false,
        gpu_cull: true,
        hi_z_occlusion: true,
    });
    edge_env.gi = Some(RtGiConfig {
        enabled: true,
        intensity: 4.1,
        max_distance: f32::INFINITY,
        rays_per_pixel: 17,
        bounces: 0,
        voxel_resolution: 128,
    });
    edge_env.clouds = Some(VolumetricCloudsConfig {
        enabled: true,
        coverage: -0.01,
        density: 4.1,
        altitude: 2001.0,
        thickness: f32::NAN,
        wind_speed: -101.0,
        wind_dir: [f32::NAN, 1.0],
        steps: 65,
        sun_scattering: -0.1,
    });
    edge_env.ocean = Some(OceanConfig {
        enabled: true,
        water_level: f32::NAN,
        extent: 2001.0,
        wave_amplitude: -0.1,
        wave_frequency: 4.1,
        choppiness: -0.1,
        wind_speed: -0.1,
        deep_color: "#gggggg".to_string(),
        shallow_color: "188996".to_string(),
        foam_strength: 2.1,
        absorption: 4.1,
    });
    let rep_edge = validate_scene(&bad_edge, None, None);
    assert!(!rep_edge.ok);
    assert_eq!(
        rep_edge
            .findings
            .iter()
            .filter(|f| f.code == "hd-render-config-invalid")
            .count(),
        27
    );

    // Additional gi voxel_resolution below lower bound (8) and clouds wind_dir overflow/infinite.
    let mut gi_low = base_3d();
    gi_low.meta.environment.as_mut().unwrap().gi = Some(RtGiConfig {
        voxel_resolution: 8,
        ..RtGiConfig::default()
    });
    assert!(validate_scene(&gi_low, None, None).has_code("hd-render-config-invalid"));

    let mut wind_inf = base_3d();
    wind_inf.meta.environment.as_mut().unwrap().clouds = Some(VolumetricCloudsConfig {
        wind_dir: [f32::MAX, 0.0],
        ..VolumetricCloudsConfig::default()
    });
    assert!(validate_scene(&wind_inf, None, None).has_code("hd-render-config-invalid"));
}

#[test]
fn v15_dxr_config_and_graphics_settings_rules_positive_and_negative() {
    use zulvox_contract::{DxrConfig, GraphicsQualityPreset, GraphicsSettings};
    use zulvox_critic::validate_graphics_settings;

    // Valid default and boundary DXR configs.
    let mut ok_scene = base_3d();
    ok_scene.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig::default());
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(rep_ok.ok, "valid default dxr failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("dxr-config-invalid"));

    let mut lo_scene = base_3d();
    lo_scene.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        gi_rays_per_pixel: 1,
        gi_intensity: 0.0,
        reflection_max_roughness: 0.0,
        reflection_intensity: 0.0,
        max_distance: 1.0,
        path_trace_bounces: 1,
        ..DxrConfig::default()
    });
    assert!(validate_scene(&lo_scene, None, None).ok);

    let mut hi_scene = base_3d();
    hi_scene.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        gi_rays_per_pixel: 8,
        gi_intensity: 4.0,
        reflection_max_roughness: 1.0,
        reflection_intensity: 2.0,
        max_distance: 500.0,
        path_trace_bounces: 4,
        ..DxrConfig::default()
    });
    assert!(validate_scene(&hi_scene, None, None).ok);

    // Invalid DXR values (all 6 fields out of range / non-finite).
    let mut bad_lo = base_3d();
    bad_lo.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        gi_rays_per_pixel: 0,
        gi_intensity: -0.1,
        reflection_max_roughness: f32::NAN,
        reflection_intensity: -0.1,
        max_distance: 0.5,
        path_trace_bounces: 0,
        ..DxrConfig::default()
    });
    let rep_lo = validate_scene(&bad_lo, None, None);
    assert!(!rep_lo.ok);
    assert_eq!(
        rep_lo
            .findings
            .iter()
            .filter(|f| f.code == "dxr-config-invalid")
            .count(),
        6
    );

    let mut bad_hi = base_3d();
    bad_hi.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        gi_rays_per_pixel: 9,
        gi_intensity: 4.1,
        reflection_max_roughness: 1.1,
        reflection_intensity: f32::INFINITY,
        max_distance: 500.1,
        path_trace_bounces: 9,
        ..DxrConfig::default()
    });
    let rep_hi = validate_scene(&bad_hi, None, None);
    assert!(!rep_hi.ok);
    assert_eq!(
        rep_hi
            .findings
            .iter()
            .filter(|f| f.code == "dxr-config-invalid")
            .count(),
        6
    );

    // Graphics settings positive & negative validation.
    for preset in [
        GraphicsQualityPreset::Low,
        GraphicsQualityPreset::Medium,
        GraphicsQualityPreset::High,
        GraphicsQualityPreset::Ultra,
        GraphicsQualityPreset::Custom,
    ] {
        let gs = GraphicsSettings::from_preset(preset);
        let rep = validate_graphics_settings(&gs);
        assert!(
            rep.ok,
            "preset {preset:?} failed validation: {:?}",
            rep.findings
        );
    }
    let mut edge_ok = GraphicsSettings {
        render_scale: 0.5,
        ..GraphicsSettings::default()
    };
    assert!(validate_graphics_settings(&edge_ok).ok);
    edge_ok.render_scale = 1.0;
    assert!(validate_graphics_settings(&edge_ok).ok);

    for bad_scale in [0.49, 1.01, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let gs = GraphicsSettings {
            render_scale: bad_scale,
            ..GraphicsSettings::default()
        };
        let rep = validate_graphics_settings(&gs);
        assert!(!rep.ok, "expected error for render_scale={bad_scale}");
        assert!(rep.has_code("graphics-settings-invalid"));
    }
}

#[test]
fn v16_dxr_svgf_and_path_trace_rules_positive_and_negative() {
    use zulvox_contract::DxrConfig;

    // Valid lower and upper bounds for v1.6.0 DXR fields.
    let mut lo_scene = base_3d();
    lo_scene.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        svgf_enabled: false,
        svgf_passes: 0,
        mis_emissive_sampling: false,
        path_trace_spp: 1,
        path_trace_bounces: 1,
        ..DxrConfig::default()
    });
    let rep_lo = validate_scene(&lo_scene, None, None);
    assert!(
        rep_lo.ok,
        "valid v1.6 low bounds failed: {:?}",
        rep_lo.findings
    );

    let mut hi_scene = base_3d();
    hi_scene.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        svgf_enabled: true,
        svgf_passes: 5,
        mis_emissive_sampling: true,
        path_trace_spp: 16,
        path_trace_bounces: 8,
        ..DxrConfig::default()
    });
    let rep_hi = validate_scene(&hi_scene, None, None);
    assert!(
        rep_hi.ok,
        "valid v1.6 high bounds failed: {:?}",
        rep_hi.findings
    );

    // Invalid lower bounds (path_trace_spp = 0, path_trace_bounces = 0).
    let mut bad_lo = base_3d();
    bad_lo.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        svgf_passes: 0,
        path_trace_spp: 0,
        path_trace_bounces: 0,
        ..DxrConfig::default()
    });
    let rep_bad_lo = validate_scene(&bad_lo, None, None);
    assert!(!rep_bad_lo.ok);
    assert_eq!(
        rep_bad_lo
            .findings
            .iter()
            .filter(|f| f.code == "dxr-config-invalid")
            .count(),
        2
    );

    // Invalid upper bounds (svgf_passes = 6, path_trace_spp = 17, path_trace_bounces = 9).
    let mut bad_hi = base_3d();
    bad_hi.meta.environment.as_mut().unwrap().dxr = Some(DxrConfig {
        svgf_passes: 6,
        path_trace_spp: 17,
        path_trace_bounces: 9,
        ..DxrConfig::default()
    });
    let rep_bad_hi = validate_scene(&bad_hi, None, None);
    assert!(!rep_bad_hi.ok);
    assert_eq!(
        rep_bad_hi
            .findings
            .iter()
            .filter(|f| f.code == "dxr-config-invalid")
            .count(),
        3
    );
}

#[test]
fn v19_multiplayer_config_validation() {
    use zulvox_contract::{
        CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, MultiplayerConfig,
        SplitScreenConfig, SplitScreenLayout,
    };

    let mut good = base_3d();
    good.meta.multiplayer = Some(MultiplayerConfig {
        max_players: 2,
        max_rollback_frames: 12,
        input_delay_frames: 2,
        desync_check_interval: 30,
        input_redundancy: 6,
        split_screen: Some(SplitScreenConfig {
            enabled: true,
            players: 2,
            layout: SplitScreenLayout::Horizontal,
            divider_width_px: 4,
            divider_color: "#0f172a".to_string(),
            show_player_badges: true,
        }),
        lobby: None,
    });
    if let Some(Component::Camera(c)) = good
        .entities
        .iter_mut()
        .find_map(|e| e.components.0.get_mut("camera"))
    {
        c.player_index = Some(0);
    }
    good.entities.push(
        EntityDoc::new("cam_p2", "P2 Camera").with_component(Component::Camera(CameraComponent {
            kind: CameraKind::Fixed,
            projection: CameraProjection::Perspective,
            fov: Some(60.0),
            ortho_size: None,
            pixels_per_unit: None,
            pixel_snap: None,
            primary: false,
            target: None,
            distance: None,
            near: Some(0.1),
            far: Some(500.0),
            player_index: Some(1),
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
    let rep_good = validate_scene(&good, None, None);
    assert!(
        rep_good.ok,
        "valid 2p split-screen scene failed: {:?}",
        rep_good.findings
    );

    // Invalid ranges + duplicate camera playerIndex + playerIndex >= maxPlayers.
    let mut bad = good.clone();
    bad.meta.multiplayer = Some(MultiplayerConfig {
        max_players: 2,
        max_rollback_frames: 0,
        input_delay_frames: 20,
        desync_check_interval: 700,
        input_redundancy: 0,
        split_screen: Some(SplitScreenConfig {
            enabled: true,
            players: 3,
            layout: SplitScreenLayout::Grid,
            divider_width_px: 32,
            divider_color: "not-hex".to_string(),
            show_player_badges: true,
        }),
        lobby: None,
    });
    if let Some(Component::Camera(c)) = bad
        .entities
        .iter_mut()
        .find(|e| e.id == "cam_p2")
        .and_then(|e| e.components.0.get_mut("camera"))
    {
        c.player_index = Some(0); // duplicates P1 camera
    }
    let rep_bad = validate_scene(&bad, None, None);
    assert!(!rep_bad.ok);
    let count = rep_bad
        .findings
        .iter()
        .filter(|f| f.code == "multiplayer-config-invalid")
        .count();
    assert!(
        count >= 8,
        "expected >= 8 multiplayer-config-invalid findings, got {count}: {:?}",
        rep_bad.findings
    );
}

#[test]
fn v20_distribution_config_validation() {
    use zulvox_contract::{DistributionConfig, MobileOrientation, WebBackendPreference};

    let tpl = generate_template(ProjectTemplate::ThreeDStarter, "Dist Validation");
    let mut manifest = tpl.manifest;
    let scene = tpl.scene;

    manifest.distribution = Some(DistributionConfig {
        version: "2.0.0".to_string(),
        bundle_id: Some("dev.zulvox.showcase".to_string()),
        android_package: Some("dev.zulvox.showcase".to_string()),
        apple_team_id: Some("ABCDE12345".to_string()),
        macos_min_version: Some("13.0".to_string()),
        ios_min_version: Some("16.0".to_string()),
        android_min_sdk: Some(26),
        orientation: Some(MobileOrientation::Landscape),
        signing_identity: Some("Developer ID Application: Zulvox (ABCDE12345)".to_string()),
        timestamp_url: Some("https://timestamp.digicert.com".to_string()),
        web_backend: Some(WebBackendPreference::Auto),
        web_sri: Some(true),
    });
    let rep_ok = validate_scene(&scene, None, Some(&manifest));
    assert!(
        rep_ok.ok,
        "valid distribution config failed: {:?}",
        rep_ok.findings
    );

    manifest.distribution = Some(DistributionConfig {
        version: "not-semver".to_string(),
        bundle_id: Some("nodots".to_string()),
        android_package: Some("dev.bad-pkg.app".to_string()),
        apple_team_id: Some("BAD TEAM!".to_string()),
        macos_min_version: None,
        ios_min_version: None,
        android_min_sdk: Some(15),
        orientation: None,
        signing_identity: Some("-----BEGIN PRIVATE KEY-----".to_string()),
        timestamp_url: Some("http://insecure.example.com".to_string()),
        web_backend: None,
        web_sri: None,
    });
    let rep_bad = validate_scene(&scene, None, Some(&manifest));
    assert!(!rep_bad.ok);
    let count = rep_bad
        .findings
        .iter()
        .filter(|f| f.code == "distribution-config-invalid")
        .count();
    assert_eq!(
        count, 7,
        "expected 7 distribution-config-invalid findings, got {count}: {:?}",
        rep_bad.findings
    );
}

#[test]
fn v21_window_audio_and_graphics_settings_validation() {
    use zulvox_contract::{
        AudioAttenuation, AudioBus, AudioComponent, GraphicsQualityPreset, GraphicsSettings,
        WindowMode,
    };
    use zulvox_critic::validate_graphics_settings;

    let tpl = generate_template(ProjectTemplate::ThreeDStarter, "V21 Validation");
    let mut manifest = tpl.manifest;
    let mut scene = tpl.scene;

    // 1. Valid window config (with boundary values and paired renderWidth/renderHeight).
    manifest.window.window_mode = WindowMode::WindowedFullscreen;
    manifest.window.resizable = false;
    manifest.window.width = 64;
    manifest.window.height = 64;
    manifest.window.render_width = Some(7680);
    manifest.window.render_height = Some(4320);

    // Valid audio component.
    scene.assets.insert(
        "sfx_hit".to_string(),
        AssetDecl {
            kind: AssetKind::Audio,
            path: "assets/hit.wav".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("audio_ok", "AudioOk").with_component(Component::Audio(AudioComponent {
            asset: "sfx_hit".to_string(),
            spatial: true,
            looped: false,
            volume: 0.0,
            autoplay: false,
            range: Some(15.0),
            bus: AudioBus::Ambient,
            attenuation: AudioAttenuation::Inverse,
            ref_distance: Some(1.5),
            rolloff: Some(0.0),
            loop_start_s: None,
            loop_end_s: None,
            loop_start_sample: None,
            loop_end_sample: None,
            persistent: false,
        })),
    );
    let rep_ok = validate_scene(&scene, None, Some(&manifest));
    assert!(rep_ok.ok, "valid v2.1 scene failed: {:?}", rep_ok.findings);
    assert!(!rep_ok.has_code("window-config-invalid"));
    assert!(!rep_ok.has_code("audio-config-invalid"));

    // 2. Invalid window config: out-of-range width/height + unpaired/out-of-range render dims.
    let mut bad_win_manifest = manifest.clone();
    bad_win_manifest.window.width = 63;
    bad_win_manifest.window.height = 4321;
    bad_win_manifest.window.render_width = Some(8000);
    bad_win_manifest.window.render_height = None;
    let rep_bad_win = validate_scene(&scene, None, Some(&bad_win_manifest));
    assert!(!rep_bad_win.ok);
    let win_count = rep_bad_win
        .findings
        .iter()
        .filter(|f| f.code == "window-config-invalid")
        .count();
    assert_eq!(
        win_count, 4,
        "expected 4 window-config-invalid findings, got {win_count}: {:?}",
        rep_bad_win.findings
    );

    let mut bad_win_h = manifest.clone();
    bad_win_h.window.render_width = Some(1280);
    bad_win_h.window.render_height = Some(63);
    assert!(validate_scene(&scene, None, Some(&bad_win_h)).has_code("window-config-invalid"));

    // 3. Invalid audio component: negative/NaN volume, non-positive range/ref_distance, negative rolloff.
    let mut bad_audio_scene = scene.clone();
    bad_audio_scene
        .entities
        .push(
            EntityDoc::new("audio_bad", "AudioBad").with_component(Component::Audio(
                AudioComponent {
                    asset: "sfx_hit".to_string(),
                    spatial: true,
                    looped: false,
                    volume: -0.1,
                    autoplay: false,
                    range: Some(0.0),
                    bus: AudioBus::Sfx,
                    attenuation: AudioAttenuation::Exponential,
                    ref_distance: Some(-1.0),
                    rolloff: Some(f32::NAN),
                    loop_start_s: None,
                    loop_end_s: None,
                    loop_start_sample: None,
                    loop_end_sample: None,
                    persistent: false,
                },
            )),
        );
    let rep_bad_audio = validate_scene(&bad_audio_scene, None, Some(&manifest));
    assert!(!rep_bad_audio.ok);
    let audio_count = rep_bad_audio
        .findings
        .iter()
        .filter(|f| f.code == "audio-config-invalid")
        .count();
    assert_eq!(
        audio_count, 4,
        "expected 4 audio-config-invalid findings, got {audio_count}: {:?}",
        rep_bad_audio.findings
    );

    // 4. validate_graphics_settings: valid & invalid render_width / render_height.
    let mut gfx_ok = GraphicsSettings::from_preset(GraphicsQualityPreset::High);
    assert!(validate_graphics_settings(&gfx_ok).ok);
    gfx_ok.render_width = Some(1920);
    gfx_ok.render_height = Some(1080);
    assert!(validate_graphics_settings(&gfx_ok).ok);

    let mut gfx_unpaired = gfx_ok.clone();
    gfx_unpaired.render_height = None;
    let rep_unpaired = validate_graphics_settings(&gfx_unpaired);
    assert!(!rep_unpaired.ok);
    assert!(rep_unpaired.has_code("graphics-settings-invalid"));

    let mut gfx_oob = gfx_ok.clone();
    gfx_oob.render_width = Some(32);
    gfx_oob.render_height = Some(5000);
    let rep_oob = validate_graphics_settings(&gfx_oob);
    assert!(!rep_oob.ok);
    assert_eq!(
        rep_oob
            .findings
            .iter()
            .filter(|f| f.code == "graphics-settings-invalid")
            .count(),
        2
    );
}

#[test]
fn v22_light2d_parallax2d_joint_and_collision_layer_rules() {
    use zulvox_contract::{
        JointComponent, JointKind, Light2dComponent, Light2dKind, Parallax2dComponent,
    };

    // Valid 2D scene with light2d, parallax2d, collisionLayer=4/mask=0, and joint linking two bodies.
    let mut s2 = base_2d();
    s2.entities.push(
        EntityDoc::new("torch", "Torch").with_component(Component::Light2d(Light2dComponent {
            kind: Light2dKind::Point,
            color: "#ffb347".to_string(),
            intensity: 2.0,
            radius: 8.0,
            cone_angle_deg: None,
            direction: None,
            cast_shadows: true,
            shadow_softness: Some(0.1),
            height: Some(1.2),
        })),
    );
    s2.entities.push(
        EntityDoc::new("bg_far", "BG").with_component(Component::Parallax2d(Parallax2dComponent {
            scroll_scale: [0.25, 0.1],
            repeat_size: Some([16.0, 0.0]),
            autoscroll: Some([0.1, 0.0]),
            offset: Some([0.0, 1.0]),
            screen_anchor: None,
            screen_offset_px: None,
        })),
    );
    s2.entities.push(
        EntityDoc::new("sensor_orb", "Orb").with_component(Component::Collider(
            ColliderComponent {
                shape: ColliderShape::Circle2d,
                size: None,
                radius: Some(0.5),
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: true,
                friction: None,
                restitution: None,
                collision_layer: 4,
                collision_mask: 0, // raycast-only target is allowed
            },
        )),
    );
    s2.entities.push(
        EntityDoc::new("anchor", "Anchor").with_component(Component::RigidBody(
            RigidBodyComponent {
                kind: RigidBodyKind::Static,
                mass: None,
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            },
        )),
    );
    s2.entities.push(
        EntityDoc::new("bob", "Bob")
            .with_component(Component::RigidBody(RigidBodyComponent {
                kind: RigidBodyKind::Dynamic,
                mass: Some(1.0),
                friction: None,
                restitution: None,
                ccd: false,
                lock_axes: None,
                gravity_scale: 1.0,
            }))
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Circle2d,
                size: None,
                radius: Some(0.3),
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 2,
                collision_mask: 2,
            }))
            .with_component(Component::Joint(JointComponent {
                kind: JointKind::Hinge,
                target_entity: "anchor".to_string(),
                local_anchor_a: [0.0, 1.0, 0.0],
                local_anchor_b: [0.0, 0.0, 0.0],
                axis: Some([0.0, 0.0, 1.0]),
                limits: Some([-1.0, 1.0]),
                motor_target_velocity: Some(1.0),
                motor_target_position: None,
                motor_stiffness: Some(10.0),
                motor_damping: Some(1.0),
                motor_max_force: Some(50.0),
                rest_length: None,
                stiffness: None,
                damping: None,
                contacts_enabled: false,
                enabled: true,
            })),
    );
    let rep_ok = validate_scene(&s2, None, None);
    assert!(rep_ok.ok, "valid v2.2 scene failed: {:?}", rep_ok.findings);

    // Invalid light2d/parallax2d in 3D + invalid fields.
    let mut s3_bad = base_3d();
    s3_bad.entities.push(
        EntityDoc::new("bad_l2d", "BadL2d").with_component(Component::Light2d(Light2dComponent {
            kind: Light2dKind::Spot,
            color: "nope".to_string(),
            intensity: -1.0,
            radius: 0.0,
            cone_angle_deg: Some(400.0),
            direction: Some([0.0, 0.0]),
            cast_shadows: false,
            shadow_softness: Some(-0.5),
            height: Some(-1.0),
        })),
    );
    s3_bad
        .entities
        .push(
            EntityDoc::new("bad_p2d", "BadP2d").with_component(Component::Parallax2d(
                Parallax2dComponent {
                    scroll_scale: [f32::NAN, 1.0],
                    repeat_size: Some([-2.0, 0.0]),
                    autoscroll: Some([f32::INFINITY, 0.0]),
                    offset: Some([0.0, f32::NAN]),
                    screen_anchor: None,
                    screen_offset_px: None,
                },
            )),
        );
    s3_bad.entities.push(
        EntityDoc::new("bad_col", "BadCol").with_component(Component::Collider(
            ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([1.0, 1.0, 1.0]),
                radius: None,
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: None,
                restitution: None,
                collision_layer: 0,
                collision_mask: u32::MAX,
            },
        )),
    );
    s3_bad
        .entities
        .push(
            EntityDoc::new("bad_joint_self", "BadJoint").with_component(Component::Joint(
                JointComponent {
                    kind: JointKind::Slider,
                    target_entity: "bad_joint_self".to_string(),
                    local_anchor_a: [f32::NAN, 0.0, 0.0],
                    local_anchor_b: [0.0, 0.0, 0.0],
                    axis: Some([0.0, 0.0, 0.0]),
                    limits: Some([2.0, 1.0]),
                    motor_target_velocity: None,
                    motor_target_position: None,
                    motor_stiffness: Some(-1.0),
                    motor_damping: None,
                    motor_max_force: Some(-5.0),
                    rest_length: Some(-1.0),
                    stiffness: Some(-2.0),
                    damping: Some(-3.0),
                    contacts_enabled: false,
                    enabled: true,
                },
            )),
        );
    let mut s3_missing_body = s3_bad;
    s3_missing_body.entities.push(
        EntityDoc::new("empty_a", "A").with_component(Component::Joint(JointComponent {
            kind: JointKind::Fixed,
            target_entity: "empty_b".to_string(),
            local_anchor_a: [0.0; 3],
            local_anchor_b: [0.0; 3],
            axis: None,
            limits: None,
            motor_target_velocity: None,
            motor_target_position: None,
            motor_stiffness: None,
            motor_damping: None,
            motor_max_force: None,
            rest_length: None,
            stiffness: None,
            damping: None,
            contacts_enabled: false,
            enabled: true,
        })),
    );
    s3_missing_body
        .entities
        .push(EntityDoc::new("empty_b", "B"));
    let rep_bad = validate_scene(&s3_missing_body, None, None);
    assert!(!rep_bad.ok);
    assert!(rep_bad.has_code("light2d-config-invalid"));
    assert!(rep_bad.has_code("parallax2d-config-invalid"));
    assert!(rep_bad.has_code("collision-layer-invalid"));
    assert!(rep_bad.has_code("joint-config-invalid"));
}

#[test]
fn v23_anim_graph_ik_decal_and_probe_validation() {
    use zulvox_contract::{
        AnimatorComponent, DecalComponent, IblPreset, IkChainSpec, ReflectionProbeComponent,
        ReflectionProbeShape,
    };

    let dir = std::env::temp_dir().join(format!(
        "zulvox_v23_critic_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let ok_graph = r#"{
        "schemaVersion": 1,
        "id": "loco",
        "defaultState": "idle",
        "parameters": { "speed": { "type": "float", "default": 0.0 } },
        "states": {
            "idle": { "clip": "idle", "events": [{ "name": "step", "timeNorm": 0.5 }] },
            "walk": { "blendTree": { "kind": "1d", "param": "speed", "children": [{ "clip": "walk", "threshold": 1.0 }] } }
        },
        "transitions": [
            { "from": "idle", "to": "walk", "conditions": [{ "param": "speed", "op": "gt", "floatValue": 0.2 }] }
        ]
    }"#;
    std::fs::write(dir.join("assets/loco.anim.json"), ok_graph).unwrap();
    let bad_graph = r#"{
        "schemaVersion": 1,
        "id": "bad",
        "defaultState": "missing",
        "parameters": { "flag": { "type": "bool", "default": false } },
        "states": {
            "both": { "clip": "a", "blendTree": { "kind": "1d", "param": "flag", "children": [] }, "events": [{ "name": "e", "timeNorm": 1.5 }] }
        },
        "transitions": [
            { "from": "both", "to": "nope", "crossfadeS": -1.0, "exitTime": 0.0, "conditions": [{ "param": "flag", "op": "eq", "floatValue": 1.0 }] }
        ]
    }"#;
    std::fs::write(dir.join("assets/bad.anim.json"), bad_graph).unwrap();

    // Positive 3D scene
    let mut s_ok = base_3d();
    s_ok.assets.insert(
        "loco".to_string(),
        AssetDecl {
            kind: AssetKind::AnimGraph,
            path: "assets/loco.anim.json".to_string(),
        },
    );
    s_ok.entities.push(
        EntityDoc::new("actor", "Actor").with_component(Component::Animator(AnimatorComponent {
            clip: "idle".to_string(),
            playing: true,
            looped: true,
            speed: 1.0,
            blend_s: 0.15,
            auto_locomotion: true,
            run_speed_threshold: None,
            graph: Some("loco".to_string()),
            ik_chains: vec![IkChainSpec {
                name: "foot_l".to_string(),
                root_joint: "leg_l".to_string(),
                mid_joint: None,
                tip_joint: "leg_l".to_string(),
                tip_offset: Some([0.0, -0.8, 0.0]),
                pole_vector: Some([0.0, 0.0, 1.0]),
                target: None,
                weight: 0.8,
                enabled: true,
            }],
        })),
    );
    s_ok.entities.push(
        EntityDoc::new("decal_ok", "Decal").with_component(Component::Decal(DecalComponent {
            texture: None,
            color: "#d4a34a".to_string(),
            opacity: 0.9,
            metallic: Some(0.8),
            roughness: Some(0.3),
            normal_angle_fade_deg: 75.0,
            sort_order: 0,
        })),
    );
    s_ok.entities
        .push(
            EntityDoc::new("probe_ok", "Probe").with_component(Component::ReflectionProbe(
                ReflectionProbeComponent {
                    shape: ReflectionProbeShape::Box,
                    extents: [5.0, 3.0, 5.0],
                    radius: 5.0,
                    blend_distance: 1.0,
                    intensity: 1.0,
                    priority: 1,
                    preset: IblPreset::Studio,
                    tint: Some("#ffe4b5".to_string()),
                    box_projection: true,
                    rotation_deg: 0.0,
                    resolution: 64,
                    enabled: true,
                },
            )),
        );
    let rep_ok = validate_scene(&s_ok, Some(&dir), None);
    assert!(rep_ok.ok, "unexpected findings: {:?}", rep_ok.findings);

    // Negative 3D scene
    let mut s_bad = base_3d();
    s_bad.assets.insert(
        "bad_g".to_string(),
        AssetDecl {
            kind: AssetKind::AnimGraph,
            path: "assets/bad.anim.json".to_string(),
        },
    );
    s_bad
        .entities
        .push(
            EntityDoc::new("actor_bad", "Bad Actor").with_component(Component::Animator(
                AnimatorComponent {
                    clip: "idle".to_string(),
                    playing: true,
                    looped: true,
                    speed: 1.0,
                    blend_s: 0.15,
                    auto_locomotion: true,
                    run_speed_threshold: None,
                    graph: Some("bad_g".to_string()),
                    ik_chains: vec![IkChainSpec {
                        name: "".to_string(),
                        root_joint: "".to_string(),
                        mid_joint: None,
                        tip_joint: "".to_string(),
                        tip_offset: Some([f32::NAN, 0.0, 0.0]),
                        pole_vector: None,
                        target: None,
                        weight: 1.5,
                        enabled: true,
                    }],
                },
            )),
        );
    s_bad.entities.push(
        EntityDoc::new("decal_bad", "Bad Decal").with_component(Component::Decal(DecalComponent {
            texture: Some("missing_tex".to_string()),
            color: "nope".to_string(),
            opacity: 2.0,
            metallic: Some(-0.1),
            roughness: Some(1.2),
            normal_angle_fade_deg: 0.0,
            sort_order: 0,
        })),
    );
    s_bad
        .entities
        .push(
            EntityDoc::new("probe_bad", "Bad Probe").with_component(Component::ReflectionProbe(
                ReflectionProbeComponent {
                    shape: ReflectionProbeShape::Sphere,
                    extents: [0.0, 1.0, 1.0],
                    radius: -2.0,
                    blend_distance: -0.5,
                    intensity: -1.0,
                    priority: 0,
                    preset: IblPreset::Night,
                    tint: Some("bad".to_string()),
                    box_projection: false,
                    rotation_deg: f32::NAN,
                    resolution: 8,
                    enabled: true,
                },
            )),
        );
    let rep_bad = validate_scene(&s_bad, Some(&dir), None);
    assert!(!rep_bad.ok);
    assert!(rep_bad.has_code("anim-graph-invalid"));
    assert!(rep_bad.has_code("ik-chain-invalid"));
    assert!(rep_bad.has_code("decal-config-invalid"));
    assert!(rep_bad.has_code("reflection-probe-invalid"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v25_audio_zone_adaptive_music_and_ktx2_rules_validate() {
    use std::collections::BTreeMap;
    use zulvox_contract::{
        AdaptiveMusicComponent, AdaptiveMusicStem, AudioBus, AudioZoneComponent, AudioZoneShape,
        ReverbPreset,
    };

    let dir = std::env::temp_dir().join(format!("zulvox_v25_critic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad_ktx = dir.join("bad.ktx2");
    std::fs::write(&bad_ktx, b"not-a-ktx2-file").unwrap();
    let wav = dir.join("mus.wav");
    std::fs::write(&wav, b"RIFF0000WAVE").unwrap();

    let mut scene = base_3d();
    scene.assets.insert(
        "bad_ktx".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "bad.ktx2".to_string(),
        },
    );
    scene.assets.insert(
        "mus".to_string(),
        AssetDecl {
            kind: AssetKind::Audio,
            path: "mus.wav".to_string(),
        },
    );
    scene
        .entities
        .push(
            EntityDoc::new("zone_bad", "Bad Zone").with_component(Component::AudioZone(
                AudioZoneComponent {
                    shape: AudioZoneShape::Sphere,
                    radius: -1.0,
                    extents: [0.0, 2.0, 2.0],
                    blend_distance: -0.5,
                    priority: 0,
                    reverb_preset: ReverbPreset::Cavern,
                    reverb_wet: 1.5,
                    low_pass_hz: Some(500.0),
                    high_pass_hz: Some(2000.0),
                    bus_ducking_db: None,
                    enabled: true,
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("music_bad", "Bad Music").with_component(Component::AdaptiveMusic(
                AdaptiveMusicComponent {
                    bus: AudioBus::Music,
                    bpm: 10.0,
                    beats_per_bar: 0,
                    crossfade_beats: -1.0,
                    active_state: "explore".to_string(),
                    playing: true,
                    volume: 2.0,
                    persistent: false,
                    stems: vec![AdaptiveMusicStem {
                        name: "s1".to_string(),
                        asset: "missing_audio".to_string(),
                        states: BTreeMap::from([("explore".to_string(), 1.5)]),
                        sync_mode: Default::default(),
                        loop_start_s: None,
                        loop_end_s: None,
                        loop_start_sample: None,
                        loop_end_sample: None,
                    }],
                },
            )),
        );
    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    assert!(rep.has_code("audio-zone-invalid"));
    assert!(rep.has_code("adaptive-music-invalid"));
    assert!(rep.has_code("texture-ktx2-invalid"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v26_material_trail_and_fog_volume_rules_validate() {
    use zulvox_contract::{FogVolumeComponent, FogVolumeShape, TrailComponent};

    let dir = std::env::temp_dir().join(format!("zulvox-v26-rules-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/materials")).unwrap();
    std::fs::write(
        dir.join("assets/materials/bad.mat.json"),
        r##"{ "schemaVersion": 1, "id": "bad", "name": "Bad Mat", "metallic": 1.8, "albedoMap": "nope" }"##,
    )
    .unwrap();
    std::fs::write(
        dir.join("assets/materials/good.mat.json"),
        r##"{ "schemaVersion": 1, "id": "good", "name": "Good Mat", "baseColor": "#d4a64a", "metallic": 0.9, "roughness": 0.25 }"##,
    )
    .unwrap();

    let mut scene = base_3d();
    scene.assets.insert(
        "bad_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/materials/bad.mat.json".to_string(),
        },
    );
    scene.assets.insert(
        "good_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/materials/good.mat.json".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("bad_trail", "Bad Trail").with_component(Component::Trail(TrailComponent {
            width_start: -1.0,
            width_end: 0.0,
            lifetime_s: 0.0,
            min_vertex_distance: 0.0,
            max_points: 1,
            color_start: "nope".to_string(),
            color_end: "#ffffff00".to_string(),
            emitting: true,
        })),
    );
    scene.entities.push(
        EntityDoc::new("bad_fog", "Bad Fog").with_component(Component::FogVolume(
            FogVolumeComponent {
                shape: FogVolumeShape::Sphere,
                extents: [1.0, 1.0, 1.0],
                radius: -2.0,
                density: -0.5,
                color: "badcolor".to_string(),
                emission: None,
                falloff: 2.0,
                height_fade: -1.0,
                priority: 0,
                enabled: true,
            },
        )),
    );
    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    assert!(rep.has_code("material-invalid"));
    assert!(rep.has_code("trail-invalid"));
    assert!(rep.has_code("fog-volume-invalid"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v27_behavior_nav_spline_foliage_rules_validate() {
    use zulvox_contract::{
        BehaviorComponent, FoliageAreaShape, FoliageScatterComponent, NavCostZoneComponent,
        NavLinkComponent, NavObstacleComponent, SplineComponent, SplineKind,
    };

    let dir = std::env::temp_dir().join(format!("zulvox-v27-critic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/ai")).unwrap();
    std::fs::write(
        dir.join("assets/ai/bad.bt.json"),
        r##"{ "schemaVersion": 1, "id": "bad", "name": "Bad", "root": { "kind": "selector", "id": "s", "children": [] } }"##,
    )
    .unwrap();

    let mut scene = zulvox_contract::parse_scene_json(
        r##"{ "schemaVersion": 1, "meta": { "name": "V27Critic", "space": "3d" }, "assets": {}, "entities": [] }"##,
    )
    .unwrap();
    scene.assets.insert(
        "bad_bt".to_string(),
        zulvox_contract::AssetDecl {
            kind: AssetKind::Behavior,
            path: "assets/ai/bad.bt.json".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("ai", "AI").with_component(Component::Behavior(BehaviorComponent {
            tree: "bad_bt".to_string(),
            enabled: true,
            tick_interval_ticks: 0,
            blackboard_overrides: Default::default(),
        })),
    );
    scene.entities.push(
        EntityDoc::new("obs", "Obs").with_component(Component::NavObstacle(NavObstacleComponent {
            extents: [0.0, 1.0, 1.0],
            radius: -1.0,
            height: 0.0,
            ..NavObstacleComponent::default()
        })),
    );
    scene.entities.push(
        EntityDoc::new("lnk", "Lnk")
            .with_component(Component::NavLink(NavLinkComponent {
                start: [1.0, 0.0, 1.0],
                end: [1.0, 0.0, 1.0],
                cost: 0.0,
                ..NavLinkComponent::default()
            }))
            .with_component(Component::NavCostZone(NavCostZoneComponent {
                cost_multiplier: -2.0,
                ..NavCostZoneComponent::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("spl", "Spl").with_component(Component::Spline(SplineComponent {
            kind: SplineKind::Bezier,
            points: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            samples_per_segment: 1,
            ..SplineComponent::default()
        })),
    );
    scene.entities.push(
        EntityDoc::new("fol", "Fol").with_component(Component::Foliage(FoliageScatterComponent {
            asset: "missing_mesh".to_string(),
            area_shape: FoliageAreaShape::Spline,
            spline_entity: None,
            count: 5000,
            min_spacing: -0.5,
            scale_range: [2.0, 1.0],
            ..FoliageScatterComponent::default()
        })),
    );

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    for code in [
        "behavior-invalid",
        "nav-obstacle-invalid",
        "nav-link-invalid",
        "spline-invalid",
        "foliage-invalid",
    ] {
        assert!(
            rep.has_code(code),
            "missing rule code {code}: {:?}",
            rep.findings
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v30_dialogue_vcam_bone_socket_rules_validate() {
    use zulvox_contract::{
        BoneSocketComponent, DialogueComponent, VirtualCameraComponent, VirtualCameraMode,
    };

    let dir = std::env::temp_dir().join("zulvox_v30_critic_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    // Invalid dialogue: missing string keys, unreachable node, dead-end node.
    std::fs::write(
        dir.join("assets/bad.dialogue.json"),
        r#"{
            "schemaVersion": 1,
            "id": "bad",
            "name": "Bad",
            "entryNode": "start",
            "nodes": [
                { "id": "start", "speakerKey": "@missing.s", "lineKey": "@missing.l" },
                { "id": "island", "speakerKey": "@missing.s", "lineKey": "@missing.l", "end": true }
            ]
        }"#,
    )
    .unwrap();

    let mut scene = base_3d();
    scene.assets.insert(
        "bad_dlg".to_string(),
        AssetDecl {
            kind: AssetKind::Dialogue,
            path: "assets/bad.dialogue.json".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("npc_dlg", "NpcDlg").with_component(Component::Dialogue(
            DialogueComponent {
                graph: "missing_dlg".to_string(),
                auto_start: false,
                enabled: true,
            },
        )),
    );
    scene
        .entities
        .push(
            EntityDoc::new("bad_vcam", "BadVCam").with_component(Component::VirtualCamera(
                VirtualCameraComponent {
                    mode: VirtualCameraMode::Rail,
                    distance: -1.0,
                    fov: Some(200.0),
                    rail_spline: Some("missing_spline".to_string()),
                    ..Default::default()
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("bad_sock", "BadSock").with_component(Component::BoneSocket(
                BoneSocketComponent {
                    target_entity: "bad_sock".to_string(),
                    bone: "".to_string(),
                    scale: [0.0, 1.0, 1.0],
                    ..Default::default()
                },
            )),
        );

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    for code in [
        "dialogue-invalid",
        "virtual-camera-invalid",
        "bone-socket-invalid",
    ] {
        assert!(
            rep.has_code(code),
            "missing rule code {code}: {:?}",
            rep.findings
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v31_stream_spritesheet_input_rules_validate() {
    use zulvox_contract::{
        ControllerComponent, ControllerKind, InputActionTrigger, InputTriggerKind,
        SpriteAnimatorComponent, StreamVolumeComponent,
    };

    let dir = std::env::temp_dir().join(format!("zulvox-v31-critic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/sprites")).unwrap();
    std::fs::write(
        dir.join("assets/sprites/bad.spritesheet.json"),
        r#"{ "schemaVersion": 1, "id": "bad", "name": "Bad", "texture": "missing_tex", "sheetWidth": 32, "sheetHeight": 16, "frameWidth": 16, "frameHeight": 16, "clips": [{ "name": "idle", "frames": [99], "fps": 0 }] }"#,
    )
    .unwrap();

    let mut scene = base_2d();
    scene.assets.insert(
        "bad_sheet".to_string(),
        AssetDecl {
            kind: AssetKind::SpriteSheet,
            path: "assets/sprites/bad.spritesheet.json".to_string(),
        },
    );
    let mut imap = zulvox_contract::default_input_map_2d();
    imap.action_triggers.insert(
        "jump".to_string(),
        InputActionTrigger {
            kind: InputTriggerKind::Hold,
            hold_s: Some(-0.5),
            window_s: None,
            chord_with: None,
        },
    );
    scene.meta.input = Some(imap);
    scene
        .entities
        .push(
            EntityDoc::new("bad_stream", "BadStream").with_component(Component::StreamVolume(
                StreamVolumeComponent {
                    sub_scene: "../escape.scene.json".to_string(),
                    prefix: "bad prefix!".to_string(),
                    load_radius: 10.0,
                    unload_radius: 4.0,
                    ..Default::default()
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("bad_sa", "BadSA").with_component(Component::SpriteAnimator(
                SpriteAnimatorComponent {
                    sheet: "missing_sheet".to_string(),
                    speed: -1.0,
                    ..Default::default()
                },
            )),
        );
    scene
        .entities
        .push(
            EntityDoc::new("bad_ctrl", "BadCtrl").with_component(Component::Controller(
                ControllerComponent {
                    kind: ControllerKind::Character2d,
                    coyote_time_s: 5.0,
                    jump_buffer_s: -1.0,
                    ..Default::default()
                },
            )),
        );

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    for code in [
        "scene-ref-invalid",
        "stream-volume-invalid",
        "spritesheet-invalid",
        "input-binding-invalid",
    ] {
        assert!(
            rep.has_code(code),
            "missing rule code {code}: {:?}",
            rep.findings
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v32_combat_inventory_and_physics_rules_validate() {
    use zulvox_contract::{
        DestructibleComponent, ForceVolumeComponent, HitboxComponent, HurtboxComponent,
        InventoryComponent, InventoryStack, StatsComponent, StatusEffectOp, StatusEffectSpec,
        VehicleComponent,
    };

    let dir = std::env::temp_dir().join(format!("zulvox-v32-critic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/items")).unwrap();
    std::fs::write(
        dir.join("assets/items/bad.items.json"),
        r#"{ "schemaVersion": 1, "id": "bad", "name": "Bad", "items": [{ "id": "gem", "nameKey": "@gem" }], "lootTables": [{ "id": "t1", "rolls": 0, "entries": [{ "item": "missing", "weight": -1.0, "minCount": 2, "maxCount": 1 }] }] }"#,
    )
    .unwrap();

    let mut scene = base_3d();
    scene.assets.insert(
        "bad_items".to_string(),
        AssetDecl {
            kind: AssetKind::Items,
            path: "assets/items/bad.items.json".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("bad_stats", "BadStats").with_component(Component::Stats(StatsComponent {
            hp: -5.0,
            active_effects: vec![StatusEffectSpec {
                id: "burn".to_string(),
                stat: "hp".to_string(),
                op: StatusEffectOp::Dot,
                value: 2.0,
                duration_s: 0.0,
                tick_interval_s: None,
            }],
            ..Default::default()
        })),
    );
    scene.entities.push(
        EntityDoc::new("bad_combat", "BadCombat")
            .with_component(Component::Hitbox(HitboxComponent {
                damage: -1.0,
                radius: 0.0,
                ..Default::default()
            }))
            .with_component(Component::Hurtbox(HurtboxComponent {
                i_frames_s: -0.2,
                ..Default::default()
            })),
    );
    scene.entities.push(
        EntityDoc::new("bad_inv", "BadInv").with_component(Component::Inventory(
            InventoryComponent {
                database: "bad_items".to_string(),
                capacity: 0,
                items: vec![InventoryStack {
                    item: "nope".to_string(),
                    count: 1,
                }],
                loot_table: Some("missing_table".to_string()),
                ..Default::default()
            },
        )),
    );
    scene.entities.push(
        EntityDoc::new("bad_fv", "BadFV").with_component(Component::ForceVolume(
            ForceVolumeComponent {
                extents: [0.0, 1.0, 1.0],
                drag: -0.1,
                ..Default::default()
            },
        )),
    );
    scene.entities.push(
        EntityDoc::new("bad_veh", "BadVeh")
            .with_component(Component::Vehicle(VehicleComponent {
                wheels: vec![],
                max_steer_deg: 120.0,
                ..Default::default()
            }))
            .with_component(Component::Destructible(DestructibleComponent {
                hp: 10.0,
                max_hp: 0.0,
                shard_count: 100,
                loot_table: Some("orphan_table".to_string()),
                ..Default::default()
            })),
    );

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    for code in [
        "stats-invalid",
        "combat-box-invalid",
        "items-inventory-invalid",
        "force-volume-invalid",
        "vehicle-destructible-invalid",
    ] {
        assert!(
            rep.has_code(code),
            "missing rule code {code}: {:?}",
            rep.findings
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v33_gpu_particles_splat_postfx_outline_rules_validate() {
    use zulvox_contract::{
        GpuParticlesComponent, MeshComponent, OutlineConfig, PostFxVolumeComponent,
        TerrainComponent, TerrainSplatBrushOp,
    };

    let dir = std::env::temp_dir().join(format!("zulvox-v33-critic-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/luts")).unwrap();
    std::fs::write(dir.join("assets/luts/bad.cube"), "LUT_3D_SIZE 2\n0 0 0\n").unwrap();

    let mut scene = base_3d();
    scene.assets.insert(
        "bad_lut".to_string(),
        AssetDecl {
            kind: AssetKind::Lut,
            path: "assets/luts/bad.cube".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("bad_gp", "BadGP").with_component(Component::GpuParticles(
            GpuParticlesComponent {
                count: 100_000,
                texture: Some("missing_tex".to_string()),
                ..Default::default()
            },
        )),
    );
    scene.entities.push(
        EntityDoc::new("bad_ter", "BadTer").with_component(Component::Terrain(TerrainComponent {
            triplanar_slope_threshold_deg: 120.0,
            splat_ops: vec![TerrainSplatBrushOp {
                x: 0.0,
                z: 0.0,
                radius: -1.0,
                layer: 9,
                strength: 2.0,
                falloff: 0.0,
            }],
            ..Default::default()
        })),
    );
    scene.entities.push(
        EntityDoc::new("bad_pfx", "BadPfx")
            .with_component(Component::PostFxVolume(PostFxVolumeComponent {
                lut_intensity: 2.5,
                lut_asset: Some("missing_lut".to_string()),
                ..Default::default()
            }))
            .with_component(Component::Mesh(MeshComponent {
                outline: Some(OutlineConfig {
                    enabled: true,
                    color: "not-hex".to_string(),
                    width_px: 30.0,
                }),
                ..Default::default()
            })),
    );

    let rep = validate_scene(&scene, Some(&dir), None);
    assert!(!rep.ok);
    for code in [
        "gpu-particles-invalid",
        "terrain-splat-invalid",
        "postfx-volume-invalid",
    ] {
        assert!(
            rep.has_code(code),
            "missing rule code {code}: {:?}",
            rep.findings
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v34_net_lobby_config_validation() {
    use zulvox_contract::{MultiplayerConfig, NetLobbyConfig};

    let mut good = base_3d();
    good.meta.multiplayer = Some(MultiplayerConfig {
        lobby: Some(NetLobbyConfig {
            enabled: true,
            lan_discovery_port: 7801,
            max_spectators: 4,
            allow_late_join: true,
            relay_url: Some("ws://127.0.0.1:7802".to_string()),
            room_code: Some("ROOM_01".to_string()),
        }),
        ..MultiplayerConfig::default()
    });
    assert!(validate_scene(&good, None, None).ok);

    let mut bad = base_3d();
    bad.meta.multiplayer = Some(MultiplayerConfig {
        lobby: Some(NetLobbyConfig {
            enabled: true,
            lan_discovery_port: 80,
            max_spectators: 24,
            allow_late_join: true,
            relay_url: Some("http://invalid".to_string()),
            room_code: Some("bad room!".to_string()),
        }),
        ..MultiplayerConfig::default()
    });
    let rep = validate_scene(&bad, None, None);
    assert_eq!(
        rep.findings
            .iter()
            .filter(|f| f.code == "net-lobby-config-invalid")
            .count(),
        4,
        "findings: {:?}",
        rep.findings
    );
}

fn minimal_valid_sfnt() -> Vec<u8> {
    // Minimal SFNT header: 1 table ('head') pointing to valid 54-byte slice inside file.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // TrueType sfntVersion
    bytes.extend_from_slice(&1u16.to_be_bytes()); // numTables = 1
    bytes.extend_from_slice(&16u16.to_be_bytes()); // searchRange
    bytes.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
    bytes.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
    // Table record: tag='head', checksum=0, offset=28, length=54
    bytes.extend_from_slice(b"head");
    bytes.extend_from_slice(&0u32.to_be_bytes());
    bytes.extend_from_slice(&28u32.to_be_bytes());
    bytes.extend_from_slice(&54u32.to_be_bytes());
    bytes.resize(28 + 54, 0);
    bytes
}

#[test]
fn gap1_font_invalid_rule_validates_ttf_font_json_bmfont_and_ui_refs() {
    use zulvox_contract::{ProjectUiConfig, UiDocument, UiNode, UiNodeKind, UiStyle};

    let dir = std::env::temp_dir().join(format!("zulvox-gap1-font-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/fonts")).unwrap();
    std::fs::write(dir.join("assets/fonts/atlas.png"), b"PNG_PLACEHOLDER").unwrap();
    std::fs::write(dir.join("assets/fonts/good.ttf"), minimal_valid_sfnt()).unwrap();
    std::fs::write(
        dir.join("assets/fonts/good.font.json"),
        r#"{
            "schemaVersion": 1,
            "texture": "font_atlas",
            "lineHeight": 16,
            "baseSize": 16,
            "antiAlias": false,
            "grid": { "cellWidth": 8, "cellHeight": 16, "cols": 16 }
        }"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("assets/fonts/good.fnt"),
        "info face=\"Pixel\" size=16\ncommon lineHeight=16 base=12 scaleW=128 scaleH=128 pages=1\npage id=0 file=\"atlas.png\"\nchar id=65 x=0 y=0 width=8 height=16 xoffset=0 yoffset=0 xadvance=8 page=0 chnl=15\n",
    )
    .unwrap();

    let tpl = generate_template(ProjectTemplate::TwoDStarter, "FontTest");
    let mut manifest = tpl.manifest;
    manifest.ui = Some(ProjectUiConfig {
        default_font_asset: Some("pixel_json".to_string()),
        ..ProjectUiConfig::default()
    });
    let mut scene = tpl.scene;
    scene.assets.insert(
        "font_atlas".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/fonts/atlas.png".to_string(),
        },
    );
    scene.assets.insert(
        "ttf_font".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/good.ttf".to_string(),
        },
    );
    scene.assets.insert(
        "pixel_json".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/good.font.json".to_string(),
        },
    );
    scene.assets.insert(
        "bm_font".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/good.fnt".to_string(),
        },
    );
    scene.ui = Some(UiDocument {
        schema_version: 1,
        id: "hud".to_string(),
        name: "HUD".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            children: vec![UiNode {
                id: "lbl".to_string(),
                kind: UiNodeKind::Text,
                text: Some("Hi".to_string()),
                style: UiStyle {
                    font_asset: Some("bm_font".to_string()),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    });
    let rep_ok = validate_scene(&scene, Some(&dir), Some(&manifest));
    assert!(
        rep_ok.ok,
        "expected valid fonts to pass, got: {:?}",
        rep_ok.findings
    );

    // Invalid TTF, malformed .font.json, traversal .fnt, and dangling UI/manifest font refs.
    std::fs::write(dir.join("assets/fonts/bad.ttf"), b"not-a-ttf-file").unwrap();
    std::fs::write(
        dir.join("assets/fonts/bad.font.json"),
        r#"{ "schemaVersion": 1, "texture": "../escape.png", "lineHeight": 0 }"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("assets/fonts/bad.fnt"),
        "common lineHeight=16\npage id=0 file=\"../secret.png\"\n",
    )
    .unwrap();

    let mut bad_scene = scene.clone();
    bad_scene.assets.insert(
        "bad_ttf".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/bad.ttf".to_string(),
        },
    );
    bad_scene.assets.insert(
        "bad_json".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/bad.font.json".to_string(),
        },
    );
    bad_scene.assets.insert(
        "bad_fnt".to_string(),
        AssetDecl {
            kind: AssetKind::Font,
            path: "assets/fonts/bad.fnt".to_string(),
        },
    );
    bad_scene.ui.as_mut().unwrap().root.children[0]
        .style
        .font_asset = Some("missing_font_key".to_string());
    let mut bad_manifest = manifest.clone();
    bad_manifest.ui.as_mut().unwrap().default_font_asset = Some("../outside.ttf".to_string());

    let rep_bad = validate_scene(&bad_scene, Some(&dir), Some(&bad_manifest));
    assert!(!rep_bad.ok);
    let font_errs: Vec<_> = rep_bad
        .findings
        .iter()
        .filter(|f| f.code == "font-invalid")
        .collect();
    assert!(
        font_errs.len() >= 5,
        "expected >= 5 font-invalid errors, got {}: {font_errs:?}",
        font_errs.len()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gap4_sprite_shader_params_and_palette_lut_validation() {
    use zulvox_contract::SpriteComponent;
    use zulvox_critic::validate_wgsl_source;

    let dir = std::env::temp_dir().join(format!("zulvox-gap4-sprite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets/shaders")).unwrap();
    let valid_wgsl = r#"
        fn shade_surface(in: SurfaceInput) -> vec4<f32> {
            return vec4<f32>(in.base_color.rgb * in.p0.rgb, in.base_color.a);
        }
    "#;
    std::fs::write(dir.join("assets/shaders/tint.wgsl"), valid_wgsl).unwrap();
    std::fs::write(dir.join("assets/lut.png"), b"PNG").unwrap();
    std::fs::write(dir.join("assets/hero.png"), b"PNG").unwrap();

    // Verify custom WGSL passes naga validation through compose_custom_pbr_wgsl
    let wgsl_rep = validate_wgsl_source(valid_wgsl, Some("assets/shaders/tint.wgsl"));
    assert!(
        wgsl_rep.ok,
        "valid sprite shader failed naga: {:?}",
        wgsl_rep.findings
    );

    let mut scene = base_2d();
    scene.assets.insert(
        "hero_tex".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/hero.png".to_string(),
        },
    );
    scene.assets.insert(
        "lut_tex".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/lut.png".to_string(),
        },
    );
    scene.assets.insert(
        "tint_shader".to_string(),
        AssetDecl {
            kind: AssetKind::Shader,
            path: "assets/shaders/tint.wgsl".to_string(),
        },
    );
    scene.entities.push(
        EntityDoc::new("fx_sprite", "FXSprite").with_component(Component::Sprite(
            SpriteComponent {
                asset: Some("hero_tex".to_string()),
                shader: Some("tint_shader".to_string()),
                shader_params: BTreeMap::from([("tint".to_string(), [1.0, 0.5, 0.25, 1.0])]),
                palette_lut: Some("lut_tex".to_string()),
                ..SpriteComponent::default()
            },
        )),
    );
    let rep_ok = validate_scene(&scene, Some(&dir), None);
    assert!(
        rep_ok.ok,
        "expected valid sprite shader/lut, got: {:?}",
        rep_ok.findings
    );

    // Invalid shader ref, non-finite shader_params, wrong kind palette_lut
    let mut bad_scene = scene.clone();
    std::fs::write(dir.join("assets/shaders/bad.wgsl"), "fn not_valid( { }").unwrap();
    bad_scene.assets.insert(
        "bad_shader".to_string(),
        AssetDecl {
            kind: AssetKind::Shader,
            path: "assets/shaders/bad.wgsl".to_string(),
        },
    );
    bad_scene
        .entities
        .push(
            EntityDoc::new("bad_sprite", "BadSprite").with_component(Component::Sprite(
                SpriteComponent {
                    shader: Some("bad_shader".to_string()),
                    shader_params: BTreeMap::from([("bad".to_string(), [f32::NAN, 0.0, 0.0, 1.0])]),
                    palette_lut: Some("tint_shader".to_string()), // Shader instead of Texture
                    ..SpriteComponent::default()
                },
            )),
        );
    let rep_bad = validate_scene(&bad_scene, Some(&dir), None);
    assert!(!rep_bad.ok);
    assert!(rep_bad.has_code("shader-invalid"));
    assert!(rep_bad.has_code("dangling-asset"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gap5_parallax2d_screen_anchor_and_offset_validation() {
    use zulvox_contract::Parallax2dComponent;

    let mut ok_scene = base_2d();
    ok_scene
        .entities
        .push(
            EntityDoc::new("hud_bg", "HudBg").with_component(Component::Parallax2d(
                Parallax2dComponent {
                    scroll_scale: [0.0, 0.0],
                    repeat_size: None,
                    autoscroll: None,
                    offset: None,
                    screen_anchor: Some([0.0, 1.0]),
                    screen_offset_px: Some([16.0, -16.0]),
                },
            )),
        );
    let rep_ok = validate_scene(&ok_scene, None, None);
    assert!(
        rep_ok.ok,
        "valid screenAnchor failed: {:?}",
        rep_ok.findings
    );

    let mut bad_scene = base_2d();
    bad_scene
        .entities
        .push(
            EntityDoc::new("bad_bg", "BadBg").with_component(Component::Parallax2d(
                Parallax2dComponent {
                    scroll_scale: [0.0, 0.0],
                    repeat_size: None,
                    autoscroll: None,
                    offset: None,
                    screen_anchor: Some([f32::NAN, 1.0]),
                    screen_offset_px: Some([16.0, f32::INFINITY]),
                },
            )),
        );
    let rep_bad = validate_scene(&bad_scene, None, None);
    assert!(!rep_bad.ok);
    assert_eq!(
        rep_bad
            .findings
            .iter()
            .filter(|f| f.code == "parallax2d-config-invalid")
            .count(),
        2
    );
}

#[test]
fn gap8_scene_kind_exempts_player_spawn_for_cutscene_and_menu_only() {
    use zulvox_contract::SceneKind;

    for kind in [SceneKind::Cutscene, SceneKind::Menu] {
        let mut s = base_3d();
        s.meta.scene_kind = kind;
        s.entities.retain(|e| e.id != "player");
        for ent in &mut s.entities {
            if let Some(Component::Camera(cam)) = ent.components.0.get_mut("camera") {
                cam.target = None;
            }
        }
        let rep = validate_scene(&s, None, None);
        assert!(
            rep.ok,
            "sceneKind={kind:?} should pass without player spawn: {:?}",
            rep.findings
        );
        assert!(!rep.has_code("player-spawn"));

        // Still enforces primary-camera on cutscene & menu scenes
        s.entities.retain(|e| e.id != "main_camera");
        let rep_no_cam = validate_scene(&s, None, None);
        assert!(!rep_no_cam.ok);
        assert!(rep_no_cam.has_code("primary-camera"));
        assert!(!rep_no_cam.has_code("player-spawn"));
    }

    // Gameplay still requires player-spawn
    let mut gameplay = base_3d();
    gameplay.meta.scene_kind = SceneKind::Gameplay;
    gameplay.entities.retain(|e| e.id != "player");
    let rep_gp = validate_scene(&gameplay, None, None);
    assert!(!rep_gp.ok);
    assert!(rep_gp.has_code("player-spawn"));
}

#[test]
fn gap10_sprite_hidden_with_script_warning() {
    use zulvox_contract::SpriteComponent;

    let dir = std::env::temp_dir().join(format!("zulvox-gap10-sprite-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("scripts")).unwrap();
    std::fs::write(
        dir.join("scripts/no_reveal.ts"),
        "export function onTick() {}\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("scripts/reveals.ts"),
        "export function onEvent(ctx: any) { ctx.self.setSpriteVisible(true); }\n",
    )
    .unwrap();

    let mut scene = base_2d();
    scene.entities.push(
        EntityDoc::new("secret_prop", "Secret")
            .with_component(Component::Sprite(SpriteComponent {
                visible: false,
                ..SpriteComponent::default()
            }))
            .with_component(Component::Script(ScriptComponent {
                module: "scripts/no_reveal.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
    );
    let rep_warn = validate_scene(&scene, Some(&dir), None);
    assert!(rep_warn.ok, "warning must not fail validation");
    assert!(
        rep_warn.has_code("sprite-hidden-with-script"),
        "expected sprite-hidden-with-script warning: {:?}",
        rep_warn.findings
    );

    let mut scene_revealed = base_2d();
    scene_revealed.entities.push(
        EntityDoc::new("revealed_prop", "Revealed")
            .with_component(Component::Sprite(SpriteComponent {
                visible: false,
                ..SpriteComponent::default()
            }))
            .with_component(Component::Script(ScriptComponent {
                module: "scripts/reveals.ts".to_string(),
                props: BTreeMap::new(),
                run_while_paused: false,
            })),
    );
    let rep_clean = validate_scene(&scene_revealed, Some(&dir), None);
    assert!(rep_clean.ok);
    assert!(!rep_clean.has_code("sprite-hidden-with-script"));

    let _ = std::fs::remove_dir_all(&dir);
}
