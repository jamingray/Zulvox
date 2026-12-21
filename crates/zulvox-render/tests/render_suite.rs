use std::fs;
use std::path::{Path, PathBuf};

use glam::{Quat, Vec3};
use zulvox_contract::{Component, TransformDoc, parse_manifest_json, parse_scene_json};
use zulvox_query::{CameraOverride, InspectRequest, RenderFrameRequest};
use zulvox_render::geometry::build_tilemap_mesh;
use zulvox_render::{WgpuRenderer, interpolate_transform, resolve_camera};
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

#[test]
fn tilemap_uvs_are_inset_strictly_inside_atlas_cells() {
    let tm2d = repo_root().join("benchmarks").join("tilemap-2d");
    let world = load_world(&tm2d, 1, false);
    let tm = match world.entities["level_map"].components.get("tilemap") {
        Some(Component::Tilemap(tm)) => tm,
        other => panic!("expected tilemap component, got {other:?}"),
    };
    let cpu = build_tilemap_mesh(tm, Some((64, 32)));
    assert!(!cpu.vertices.is_empty());
    assert_eq!(cpu.vertices.len() % 4, 0);

    for quad in cpu.vertices.as_chunks::<4>().0 {
        let mid_u = 0.25 * (quad[0].uv[0] + quad[1].uv[0] + quad[2].uv[0] + quad[3].uv[0]);
        let mid_v = 0.25 * (quad[0].uv[1] + quad[1].uv[1] + quad[2].uv[1] + quad[3].uv[1]);
        let ac = (mid_u * 4.0).floor() as u32;
        let ar = (mid_v * 2.0).floor() as u32;
        let min_u = (ac as f32) / 4.0;
        let max_u = ((ac + 1) as f32) / 4.0;
        let min_v = (ar as f32) / 2.0;
        let max_v = ((ar + 1) as f32) / 2.0;
        for v in quad {
            assert!(
                v.uv[0] > min_u && v.uv[0] < max_u,
                "u={} not strictly inside ({min_u}, {max_u})",
                v.uv[0]
            );
            assert!(
                v.uv[1] > min_v && v.uv[1] < max_v,
                "v={} not strictly inside ({min_v}, {max_v})",
                v.uv[1]
            );
        }
    }
}

#[test]
fn ortho_pixel_snap_keeps_followed_player_locked_with_zero_relative_shake() {
    let kd2d = repo_root().join("benchmarks").join("key-door-2d");
    let mut world = load_world(&kd2d, 1, true);
    world.apply_input(InputCommand {
        action: "move".to_string(),
        pressed: None,
        axis: Some([1.0, 0.0]),
        frames: Some(20),
    });
    world.step_n(12);
    let player = &world.entities["player"];
    for i in 0..20 {
        let alpha = (i as f32) / 19.0;
        let cam = resolve_camera(&world, 1280, 720, alpha, None);
        let step = cam
            .snap_step
            .expect("ortho pixel_snap camera sets snap_step");
        let (mut pos, _, _) =
            interpolate_transform(&player.prev_transform, &player.transform, alpha);
        pos.x = (pos.x / step).round() * step;
        pos.y = (pos.y / step).round() * step;
        let dx = (pos.x - cam.basis.eye[0]).abs();
        let dy = (pos.y - cam.basis.eye[1]).abs();
        assert!(
            dx < 1e-6 && dy < 1e-6,
            "alpha={alpha}: relative shake dx={dx}, dy={dy} (player={pos:?}, eye={:?})",
            cam.basis.eye
        );
    }
}

#[test]
fn ui_overlay_renders_distinct_pixels_and_reacts_to_binding_updates() {
    let dir = repo_root().join("benchmarks").join("key-door-3d");
    let mut world = load_world(&dir, 7, true);
    let mut renderer =
        WgpuRenderer::new_offscreen(Some(dir)).expect("init offscreen wgpu renderer for ui test");

    let req = RenderFrameRequest {
        width: Some(1280),
        height: Some(720),
        ..Default::default()
    };

    let png_no_ui = renderer
        .render_png(&world, &req)
        .expect("render scene without ui");

    world
        .scene
        .meta
        .strings
        .insert("hud_title".to_string(), "ZULVOX HUD [v1.0]".to_string());
    world.scene.meta.strings.insert(
        "hud_goals".to_string(),
        "Goals: {goalsReached}/{goalsTotal} (100% = ok!)".to_string(),
    );
    let ui_doc: zulvox_contract::UiDocument = serde_json::from_value(serde_json::json!({
        "schemaVersion": 1,
        "id": "demo_hud",
        "name": "Demo HUD",
        "root": {
            "id": "root",
            "kind": "container",
            "style": {
                "direction": "column",
                "justifyContent": "space-between",
                "padding": [24.0, 24.0, 24.0, 24.0]
            },
            "children": [
                {
                    "id": "top_panel",
                    "kind": "panel",
                    "style": {
                        "direction": "column",
                        "width": 420.0,
                        "padding": [16.0, 16.0, 16.0, 16.0],
                        "gap": 10.0,
                        "background": "#0f172ad9",
                        "borderColor": "#38bdf8",
                        "borderWidth": 2.0,
                        "borderRadius": 10.0
                    },
                    "children": [
                        {
                            "id": "title_row",
                            "kind": "container",
                            "style": {
                                "direction": "row",
                                "alignItems": "center",
                                "justifyContent": "space-between",
                                "gap": 12.0
                            },
                            "children": [
                                {
                                    "id": "hud_title",
                                    "kind": "text",
                                    "textKey": "hud_title",
                                    "style": { "fontSize": 20.0, "color": "#f8fafc" }
                                },
                                {
                                    "id": "mode_badge",
                                    "kind": "badge",
                                    "text": "3D",
                                    "style": {
                                        "width": 48.0,
                                        "height": 26.0,
                                        "background": "#0284c7",
                                        "color": "#ffffff",
                                        "fontSize": 14.0,
                                        "borderRadius": 6.0
                                    }
                                }
                            ]
                        },
                        {
                            "id": "goals_label",
                            "kind": "text",
                            "textKey": "hud_goals",
                            "style": { "fontSize": 15.0, "color": "#cbd5e1" }
                        },
                        {
                            "id": "goal_progress",
                            "kind": "progress-bar",
                            "value": 0.45,
                            "max": 1.0,
                            "style": {
                                "width": 384.0,
                                "height": 18.0,
                                "background": "#1e293b",
                                "color": "#22c55e",
                                "borderColor": "#475569",
                                "borderWidth": 1.0,
                                "borderRadius": 6.0
                            }
                        },
                        {
                            "id": "btn_row",
                            "kind": "container",
                            "style": { "direction": "row", "gap": 10.0 },
                            "children": [
                                {
                                    "id": "pause_btn",
                                    "kind": "button",
                                    "text": "Pause",
                                    "action": "ui-toggle-pause",
                                    "style": {
                                        "width": 120.0,
                                        "height": 36.0,
                                        "background": "#2563eb",
                                        "borderColor": "#93c5fd",
                                        "borderWidth": 1.5,
                                        "borderRadius": 6.0,
                                        "color": "#ffffff",
                                        "fontSize": 16.0
                                    }
                                },
                                {
                                    "id": "reset_btn",
                                    "kind": "button",
                                    "text": "Reset",
                                    "action": "ui-reset",
                                    "style": {
                                        "width": 120.0,
                                        "height": 36.0,
                                        "background": "#334155",
                                        "borderColor": "#94a3b8",
                                        "borderWidth": 1.5,
                                        "borderRadius": 6.0,
                                        "color": "#f8fafc",
                                        "fontSize": 16.0
                                    }
                                }
                            ]
                        }
                    ]
                },
                {
                    "id": "hint_panel",
                    "kind": "panel",
                    "style": {
                        "width": 380.0,
                        "padding": [10.0, 14.0, 10.0, 14.0],
                        "background": "#0f172acc",
                        "borderColor": "#475569",
                        "borderWidth": 1.0,
                        "borderRadius": 8.0
                    },
                    "children": [
                        {
                            "id": "hint_text",
                            "kind": "text",
                            "text": "Move: WASD / Arrows | +, - : 0-9",
                            "style": { "fontSize": 14.0, "color": "#e2e8f0" }
                        }
                    ]
                }
            ]
        }
    }))
    .expect("parse ui doc");
    world.scene.ui = Some(ui_doc);

    let png_ui_0 = renderer
        .render_png(&world, &req)
        .expect("render scene with ui (0 goals)");
    assert_ne!(
        png_no_ui.png_bytes, png_ui_0.png_bytes,
        "UI overlay must visibly alter rendered PNG"
    );

    if let Ok(out_path) = std::env::var("ZULVOX_SAVE_UI_SCREENSHOT") {
        let p = PathBuf::from(out_path);
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(&p, &png_ui_0.png_bytes).expect("write ui screenshot");
    }

    // Mutate goals_reached binding without moving camera or entities -> pixels must update.
    assert!(world.reach_goal("exit", None, None));
    let png_ui_1 = renderer
        .render_png(&world, &req)
        .expect("render scene with ui (1 goal)");
    assert_ne!(
        png_ui_0.png_bytes, png_ui_1.png_bytes,
        "updating goalsReached binding must change rendered UI pixels"
    );
}

#[test]
fn terrain_heightfield_renders_and_picks_in_inspect() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "TerrainRenderTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
            "environment": { "skyColor": "#1e3a5f", "ambientColor": "#dbeafe", "ambientIntensity": 0.55 }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [6.0, 12.0, 8.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#fffbeb", "intensity": 3.0 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 7.0, 14.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "fixed",
                        "projection": "perspective",
                        "fov": 50.0,
                        "primary": true,
                        "near": 0.1,
                        "far": 120.0
                    }
                }
            },
            {
                "id": "terrain",
                "name": "Highland",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "terrain": {
                        "width": 33,
                        "depth": 33,
                        "size": [20.0, 20.0],
                        "heightScale": 1.0,
                        "seed": 11,
                        "ops": [
                            { "op": "fbm", "octaves": 4, "frequency": 0.14, "amplitude": 1.4, "lacunarity": 2.0, "gain": 0.5 },
                            { "op": "raise-lower", "x": 0.0, "z": 0.0, "radius": 5.0, "delta": 2.8, "falloff": 1.0 }
                        ],
                        "lowColor": "#4d7c4f",
                        "midColor": "#64748b",
                        "highColor": "#cbd5e1"
                    }
                }
            }
        ]
    });
    let scene = parse_scene_json(&scene_json.to_string()).expect("parse terrain scene");
    let world = World::from_scene(scene, None, 11);
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init offscreen renderer");
    let cam = CameraOverride {
        eye: [0.0, 7.0, 14.0],
        target: [0.0, 1.0, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };

    let png = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam.clone()),
                ..Default::default()
            },
        )
        .expect("render terrain png");
    assert!(png.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let report = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam),
                focus: vec!["terrain".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect terrain");
    assert!(!report.tone.is_flat_black, "{report:?}");
    assert!(!report.tone.is_flat_color, "{report:?}");
    let t_vis = report
        .top_visible
        .iter()
        .find(|v| v.id == "terrain")
        .expect("terrain visible in /inspect ID buffer");
    assert!(
        t_vis.pixel_count > 1000,
        "expected substantial terrain coverage: {t_vis:?}"
    );
}

#[test]
fn skinned_character_animates_across_walk_frames() {
    let tmp =
        std::env::temp_dir().join(format!("zulvox-skinned-{}", uuid::Uuid::new_v4().simple()));
    let assets_dir = tmp.join("assets");
    fs::create_dir_all(&assets_dir).expect("create assets dir");
    let hero_spec = zulvox_anim::RiggedCharacterSpec::preset("hero", 42);
    zulvox_anim::write_rigged_character_glb(&hero_spec, &assets_dir.join("hero.glb"))
        .expect("write rigged hero glb");

    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "SkinnedHeroTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
            "environment": { "skyColor": "#0f172a", "ambientColor": "#cbd5e1", "ambientIntensity": 0.6 }
        },
        "assets": {
            "hero_rig": { "kind": "mesh", "path": "assets/hero.glb" }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [4.0, 8.0, 6.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#ffffff", "intensity": 3.0 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [2.2, 1.3, 2.8], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "fixed",
                        "projection": "perspective",
                        "fov": 45.0,
                        "primary": true,
                        "near": 0.1,
                        "far": 100.0
                    }
                }
            },
            {
                "id": "hero",
                "name": "Hero",
                "transform": { "position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "mesh": { "asset": "hero_rig" },
                    "animator": { "clip": "walk", "speed": 1.0, "loop": true, "playing": true, "autoLocomotion": false }
                }
            }
        ]
    });
    let scene = parse_scene_json(&scene_json.to_string()).expect("parse skinned hero scene");
    let mut world = World::from_scene(scene, None, 42);
    let mut renderer =
        WgpuRenderer::new_offscreen(Some(tmp.clone())).expect("init offscreen renderer");

    let cam = CameraOverride {
        eye: [2.2, 1.3, 2.8],
        target: [0.0, 0.9, 0.0],
        fov_deg: Some(45.0),
        ortho_size: None,
    };
    let req = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        camera: Some(cam.clone()),
        ..Default::default()
    };

    // Frame at anim_time = 0.0
    world.entities.get_mut("hero").unwrap().anim_time = 0.0;
    let png_t0 = renderer.render_png(&world, &req).expect("render t=0.0");

    // Frame at anim_time = 0.2 (quarter walk cycle, peak limb swing)
    world.entities.get_mut("hero").unwrap().anim_time = 0.2;
    let png_t1 = renderer.render_png(&world, &req).expect("render t=0.2");

    assert_ne!(
        png_t0.png_bytes, png_t1.png_bytes,
        "skinned hero PNG must change visibly as limbs swing"
    );

    let img0 = image::load_from_memory(&png_t0.png_bytes)
        .expect("decode t=0.0")
        .to_rgba8();
    let img1 = image::load_from_memory(&png_t1.png_bytes)
        .expect("decode t=0.2")
        .to_rgba8();
    let diff_pixels = img0
        .pixels()
        .zip(img1.pixels())
        .filter(|(a, b)| {
            (a[0] as i32 - b[0] as i32).abs()
                + (a[1] as i32 - b[1] as i32).abs()
                + (a[2] as i32 - b[2] as i32).abs()
                > 12
        })
        .count();
    assert!(
        diff_pixels > 50,
        "expected significant pixel change from walk limb swing, got {diff_pixels}"
    );

    let report = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam),
                focus: vec!["hero".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect skinned hero");
    let hero_vis = report
        .top_visible
        .iter()
        .find(|v| v.id == "hero")
        .expect("hero visible in /inspect ID buffer");
    assert!(
        hero_vis.pixel_count > 100,
        "expected substantial hero coverage: {hero_vis:?}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn vfx_particles_render_visibly_over_scene() {
    let scene_json = serde_json::json!({
        "schemaVersion": 1,
        "meta": {
            "name": "VfxRenderTest",
            "space": "3d",
            "bounds": { "min": [-20.0, -5.0, -20.0], "max": [20.0, 20.0, 20.0] },
            "environment": { "skyColor": "#0b1120", "ambientColor": "#94a3b8", "ambientIntensity": 0.4 }
        },
        "entities": [
            {
                "id": "sun",
                "name": "Sun",
                "transform": { "position": [0.0, 10.0, 5.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.5 }
                }
            },
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 1.5, 5.5], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "camera": {
                        "kind": "fixed",
                        "projection": "perspective",
                        "fov": 50.0,
                        "primary": true,
                        "near": 0.1,
                        "far": 100.0
                    }
                }
            },
            {
                "id": "backdrop",
                "name": "Backdrop",
                "transform": { "position": [0.0, 1.0, -2.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [6.0, 4.0, 0.5] },
                "components": {
                    "mesh": { "asset": "builtin:box", "color": "#1e293b" }
                }
            }
        ]
    });
    let scene = parse_scene_json(&scene_json.to_string()).expect("parse vfx scene");
    let mut world = World::from_scene(scene, None, 9);
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("init offscreen renderer");

    let cam = CameraOverride {
        eye: [0.0, 1.5, 5.5],
        target: [0.0, 1.2, 0.0],
        fov_deg: Some(50.0),
        ortho_size: None,
    };
    let req = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        camera: Some(cam.clone()),
        ..Default::default()
    };
    let png_without = renderer
        .render_png(&world, &req)
        .expect("render without vfx");

    world
        .vfx
        .trigger_burst("magic_burst", [0.0, 1.0, 0.0], None, Some("magic"), 48, 77);
    world
        .vfx
        .trigger_burst("spark_burst", [0.0, 1.0, 0.0], None, Some("sparks"), 48, 78);
    world.step_n(8);
    assert!(world.vfx.total_particles() > 0);

    let png_with = renderer.render_png(&world, &req).expect("render with vfx");
    assert_ne!(
        png_without.png_bytes, png_with.png_bytes,
        "VFX billboard particles must render visibly over the scene"
    );

    // Ensure particles do not pollute /inspect entity picking IDs.
    let report = renderer
        .inspect(
            &world,
            &InspectRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam),
                focus: vec!["backdrop".to_string()],
                ..Default::default()
            },
        )
        .expect("inspect with vfx");
    assert!(
        report.top_visible.iter().all(|v| v.id == "backdrop"),
        "particles must not pollute /inspect ID buffer: {report:?}"
    );

    let _ = resolve_camera(&world, 320, 180, 1.0, None);
}
