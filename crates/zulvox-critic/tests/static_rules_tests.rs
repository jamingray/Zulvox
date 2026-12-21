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
