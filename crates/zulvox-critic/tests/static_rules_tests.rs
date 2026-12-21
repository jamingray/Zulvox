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
