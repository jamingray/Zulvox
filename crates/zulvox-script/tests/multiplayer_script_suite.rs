use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, SceneDocument, SceneMeta,
    SceneSpace, ScriptComponent, SpawnComponent,
};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::{InputCommand, World};

#[test]
fn script_reads_independent_player_input_and_survives_restore() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir: PathBuf =
        std::env::temp_dir().join(format!("zulvox-mp-script-{}-{stamp}", std::process::id()));
    let scripts_dir = dir.join("scripts");
    fs::create_dir_all(&scripts_dir).unwrap();
    fs::write(
        scripts_dir.join("reader.ts"),
        r#"
export function init(ctx) {
  ctx.state.p0x = 0;
  ctx.state.p1x = 0;
  ctx.state.p1jump = false;
}
export function update(ctx, _dt) {
  const p0 = ctx.input.player(0).axis("move");
  const p1 = ctx.input.player(1).axis("move");
  ctx.state.p0x = p0[0];
  ctx.state.p1x = p1[0];
  ctx.state.p1jump = ctx.input.held("jump", 1);
}
"#,
    )
    .unwrap();

    let scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "MPScript".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: Default::default(),
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: None,
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: Default::default(),
        entities: vec![
            EntityDoc::new("cam", "Cam").with_component(Component::Camera(CameraComponent {
                kind: CameraKind::Fixed,
                projection: CameraProjection::Perspective,
                fov: Some(60.0),
                ortho_size: None,
                pixels_per_unit: None,
                pixel_snap: None,
                primary: true,
                target: None,
                distance: None,
                near: Some(0.1),
                far: Some(100.0),
                player_index: Some(0),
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
            EntityDoc::new("reader", "Reader")
                .with_component(Component::Spawn(SpawnComponent {
                    for_kind: "player".to_string(),
                    player_index: Some(0),
                }))
                .with_component(Component::Script(ScriptComponent {
                    module: "scripts/reader.ts".to_string(),
                    props: Default::default(),
                    run_while_paused: false,
                })),
        ],
        ui: None,
    };

    let mut world = World::from_scene(scene, None, 7);
    let engine = QuickJsScriptEngine::new(Some(dir.clone()), ScriptConfig::default()).unwrap();
    world.attach_script_engine(Box::new(engine)).unwrap();

    world.apply_player_input(
        0,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([0.5, 0.0]),
            frames: Some(10),
        },
    );
    world.apply_player_input(
        1,
        InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([-0.75, 0.0]),
            frames: Some(10),
        },
    );
    world.apply_player_input(
        1,
        InputCommand {
            action: "jump".to_string(),
            pressed: Some(true),
            axis: None,
            frames: Some(10),
        },
    );

    world.step_n(2);
    let snap = world.snapshot().unwrap();
    world.step_n(3);
    let expected = world.digest();

    let st = &world.entities["reader"].script_state;
    assert_eq!(st["p0x"].as_f64(), Some(0.5));
    assert_eq!(st["p1x"].as_f64(), Some(-0.75));
    assert_eq!(st["p1jump"].as_bool(), Some(true));

    world.restore(&snap).unwrap();
    world.step_n(3);
    assert_eq!(world.digest().overall, expected.overall);

    let _ = fs::remove_dir_all(&dir);
}
