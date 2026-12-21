use std::fs;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use zulvox_contract::{TransformDoc, parse_manifest_json, parse_scene_json};
use zulvox_query::{CameraOverride, InspectRequest, RenderFrameRequest};
use zulvox_render::{WgpuRenderer, interpolate_transform};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig};
use zulvox_sim::{InputCommand, World};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn load_world(project_dir: &Path, seed: u64, with_scripts: bool) -> World {
    let manifest_raw =
        fs::read_to_string(project_dir.join("zulvox.project.json")).expect("read manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse manifest");
    let scene_raw =
        fs::read_to_string(project_dir.join(&manifest.startup_scene)).expect("read startup scene");
    let scene = parse_scene_json(&scene_raw).expect("parse scene");
    let mut world = World::from_scene(scene, Some(&manifest), seed);
    if with_scripts {
        let eng =
            QuickJsScriptEngine::new(Some(project_dir.to_path_buf()), ScriptConfig::default())
                .expect("create quickjs engine");
        world
            .attach_script_engine(Box::new(eng))
            .expect("attach script engine");
    }
    world
}

fn build_minimal_pyramid_glb() -> Vec<u8> {
    // 5 vertices (base square + apex), 6 triangles (4 sides + 2 base).
    let positions: [[f32; 3]; 5] = [
        [-0.8, 0.0, 0.8],
        [0.8, 0.0, 0.8],
        [0.8, 0.0, -0.8],
        [-0.8, 0.0, -0.8],
        [0.0, 1.8, 0.0],
    ];
    let indices: [u16; 18] = [
        0, 1, 4, // front
        1, 2, 4, // right
        2, 3, 4, // back
        3, 0, 4, // left
        0, 2, 1, // base 1
        0, 3, 2, // base 2
    ];

    let mut bin = Vec::new();
    for p in &positions {
        for f in p {
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_offset;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let json = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.9, 0.55, 0.15, 1.0],
                "metallicFactor": 0.4,
                "roughnessFactor": 0.35
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 60, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": idx_len, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 5,
                "type": "VEC3",
                "min": [-0.8, 0.0, -0.8],
                "max": [0.8, 1.8, 0.8]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 18,
                "type": "SCALAR",
                "min": [0],
                "max": [4]
            }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&json).expect("serialize gltf json");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN\0
    glb.extend_from_slice(&bin);
    glb
}

#[test]
fn interpolation_lerps_position_scale_and_shortest_arc_slerp() {
    let q0 = Quat::from_rotation_y(0.1).normalize();
    // Negated quaternion represents the exact same rotation; shortest-arc must avoid spinning 360°.
    let q1 = -(Quat::from_rotation_y(0.5).normalize());

    let prev = TransformDoc {
        position: [0.0, 2.0, -4.0],
        rotation: q0.to_array(),
        scale: [1.0, 1.0, 1.0],
    };
    let curr = TransformDoc {
        position: [10.0, 6.0, 0.0],
        rotation: q1.to_array(),
        scale: [2.0, 3.0, 4.0],
    };

    let (p0, r0, s0) = interpolate_transform(&prev, &curr, 0.0);
    assert!((p0 - Vec3::new(0.0, 2.0, -4.0)).length() < 1e-5);
    assert!((s0 - Vec3::splat(1.0)).length() < 1e-5);
    assert!(r0.dot(q0).abs() > 0.9999);

    let (pm, rm, sm) = interpolate_transform(&prev, &curr, 0.5);
    assert!((pm - Vec3::new(5.0, 4.0, -2.0)).length() < 1e-5);
    assert!((sm - Vec3::new(1.5, 2.0, 2.5)).length() < 1e-5);
    let expected_mid = Quat::from_rotation_y(0.3).normalize();
    assert!(
        rm.dot(expected_mid).abs() > 0.9999,
        "expected shortest-arc midpoint {expected_mid:?}, got {rm:?}"
    );

    let (p1, r1, s1) = interpolate_transform(&prev, &curr, 1.0);
    assert!((p1 - Vec3::new(10.0, 6.0, 0.0)).length() < 1e-5);
    assert!((s1 - Vec3::new(2.0, 3.0, 4.0)).length() < 1e-5);
    assert!(r1.dot(q1).abs() > 0.9999);
}

#[test]
fn offscreen_3d_pbr_key_door_renders_nonblank_png_and_inspects_occlusion_and_unlock() {
    let dir = repo_root().join("benchmarks").join("key-door-3d");
    let mut world = load_world(&dir, 7, true);
    let mut renderer =
        WgpuRenderer::new_offscreen(Some(dir.clone())).expect("init offscreen wgpu renderer");

    let req = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        ..Default::default()
    };
    let png_before = renderer
        .render_png(&world, &req)
        .expect("render pre-unlock PNG");
    assert!(png_before.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let inspect_before = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                focus: vec![
                    "player".to_string(),
                    "door".to_string(),
                    "key_item".to_string(),
                    "floor".to_string(),
                ],
                ..Default::default()
            },
        )
        .expect("inspect pre-unlock");
    assert!(!inspect_before.tone.is_flat_black, "{inspect_before:?}");
    assert!(!inspect_before.tone.is_flat_color, "{inspect_before:?}");
    for id in ["player", "door", "key_item", "floor"] {
        let found = inspect_before
            .focus
            .iter()
            .find(|f| f.id == id)
            .expect("focus item present");
        assert!(found.visible, "expected {id} visible pre-unlock: {found:?}");
    }

    // Straight-on camera positioned in front of player looking straight through door toward goal_exit.
    let occ_cam = CameraOverride {
        eye: [0.0, 1.5, -1.5],
        target: [0.0, 1.5, -7.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let occ_before = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(occ_cam.clone()),
                focus: vec!["goal_exit".to_string()],
                pick: Some([160, 90]),
                ..Default::default()
            },
        )
        .expect("inspect occlusion before unlock");
    let goal_focus = &occ_before.focus[0];
    assert!(
        goal_focus.occluded,
        "expected goal_exit occluded before unlock: {goal_focus:?}"
    );
    assert_eq!(
        goal_focus.occluder_id.as_deref(),
        Some("door"),
        "expected door to occlude goal_exit: {goal_focus:?}"
    );
    assert_eq!(
        occ_before
            .pixel_pick
            .as_ref()
            .and_then(|p| p.entity_id.as_deref()),
        Some("door"),
        "expected center pixel pick to hit door: {occ_before:?}"
    );

    // Solve the key-door-3d benchmark inputs
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(35),
    });
    world.step_n(35);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([-1.0, 0.0]),
        frames: Some(35),
    });
    world.step_n(35);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([0.0, 1.0]),
        frames: Some(90),
    });
    world.step_n(90);

    assert!(world.goals_reached.contains("exit"));

    let png_after = renderer
        .render_png(&world, &req)
        .expect("render post-unlock PNG");
    assert_ne!(
        png_before.png_bytes, png_after.png_bytes,
        "expected PNG to change after collecting key & unlocking door"
    );

    let inspect_after = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(occ_cam),
                focus: vec![
                    "door".to_string(),
                    "key_item".to_string(),
                    "goal_exit".to_string(),
                ],
                ..Default::default()
            },
        )
        .expect("inspect post-unlock");
    for hidden_id in ["door", "key_item"] {
        assert!(
            !inspect_after.top_visible.iter().any(|v| v.id == hidden_id),
            "expected {hidden_id} absent from ID buffer after unlock: {inspect_after:?}"
        );
    }
    let goal_after = inspect_after
        .focus
        .iter()
        .find(|f| f.id == "goal_exit")
        .expect("goal_exit focus present");
    assert!(
        goal_after.visible && !goal_after.occluded,
        "expected goal_exit visible and unoccluded after unlock: {goal_after:?}"
    );
}

#[test]
fn offscreen_2d_sprites_and_tilemap_render_and_pick_accurately() {
    let kd2d = repo_root().join("benchmarks").join("key-door-2d");
    let world_kd = load_world(&kd2d, 1, true);
    let mut r_kd = WgpuRenderer::new_offscreen(Some(kd2d)).expect("init wgpu for key-door-2d");
    let inspect_kd = r_kd
        .inspect(
            &world_kd,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                focus: vec![
                    "player".to_string(),
                    "door".to_string(),
                    "key_item".to_string(),
                    "goal_exit".to_string(),
                ],
                ..Default::default()
            },
        )
        .expect("inspect key-door-2d");
    assert!(!inspect_kd.tone.is_flat_black, "{inspect_kd:?}");
    for id in ["player", "door", "key_item", "goal_exit"] {
        assert!(
            inspect_kd.top_visible.iter().any(|v| v.id == id),
            "expected {id} visible in key-door-2d: {inspect_kd:?}"
        );
    }

    let tm2d = repo_root().join("benchmarks").join("tilemap-2d");
    let world_tm = load_world(&tm2d, 1, false);
    let mut r_tm = WgpuRenderer::new_offscreen(Some(tm2d)).expect("init wgpu for tilemap-2d");
    let inspect_tm = r_tm
        .inspect(
            &world_tm,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                focus: vec![
                    "level_map".to_string(),
                    "player".to_string(),
                    "goal_flag".to_string(),
                ],
                ..Default::default()
            },
        )
        .expect("inspect tilemap-2d");
    assert!(!inspect_tm.tone.is_flat_black, "{inspect_tm:?}");
    assert!(!inspect_tm.tone.is_flat_color, "{inspect_tm:?}");
    for id in ["level_map", "player", "goal_flag"] {
        assert!(
            inspect_tm.top_visible.iter().any(|v| v.id == id),
            "expected {id} visible in tilemap-2d: {inspect_tm:?}"
        );
    }
}

#[test]
fn gltf_glb_asset_loads_and_renders_with_pbr() {
    let tmp = std::env::temp_dir().join(format!("zulvox-glb-{}", uuid::Uuid::new_v4().simple()));
    let assets_dir = tmp.join("assets");
    fs::create_dir_all(&assets_dir).expect("create assets dir");
    let glb_bytes = build_minimal_pyramid_glb();
    fs::write(assets_dir.join("pyramid.glb"), glb_bytes).expect("write pyramid.glb");

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "GLB Test",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] }
        },
        "assets": {
            "pyramid": { "kind": "mesh", "path": "assets/pyramid.glb" }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 10.0, 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#ffffff", "intensity": 3.0 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 2.0, 4.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": { "kind": "fixed", "projection": "perspective", "fov": 50.0, "primary": true, "near": 0.1, "far": 100.0 }
                }
            },
            {
                "id": "hero_pyramid",
                "name": "Pyramid",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "mesh": { "asset": "pyramid", "color": "#ffffff" }
                }
            }
        ]
    });

    let scene = parse_scene_json(&scene_json.to_string()).expect("parse glb test scene");
    let world = World::from_scene(scene, None, 1);
    let mut renderer = WgpuRenderer::new_offscreen(Some(tmp.clone())).expect("init wgpu renderer");
    let report = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(CameraOverride {
                    eye: [0.0, 1.8, 4.5],
                    target: [0.0, 0.8, 0.0],
                    fov_deg: Some(50.0),
                    ortho_size: None,
                }),
                focus: vec!["hero_pyramid".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect pyramid glb");
    let pyr = report
        .top_visible
        .iter()
        .find(|v| v.id == "hero_pyramid")
        .expect("hero_pyramid should be visible in ID buffer");
    assert!(
        pyr.pixel_count > 100,
        "expected substantial pixels: {pyr:?}"
    );
    assert!(pyr.min_depth_m.is_finite() && pyr.min_depth_m > 0.5);

    let _ = fs::remove_dir_all(&tmp);
}
