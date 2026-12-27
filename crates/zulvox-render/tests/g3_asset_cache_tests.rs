use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::{Rgba, RgbaImage};
use zulvox_contract::{
    AssetDecl, AssetKind, Component, EntityDoc, LightComponent, LightKind, MeshComponent,
    UiDocument, UiNode, UiNodeKind, UiStyle, parse_scene_json,
};
use zulvox_query::{CameraOverride, RenderFrameRequest};
use zulvox_render::{MAX_ASSET_LOAD_RETRIES, WgpuRenderer};
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-g3-{tag}-{}", uuid::Uuid::new_v4()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("assets")).expect("create assets dir");
    fs::create_dir_all(dir.join("shaders")).expect("create shaders dir");
    fs::create_dir_all(dir.join("scripts")).expect("create scripts dir");
    dir
}

fn write_solid_png(path: &Path, rgba: [u8; 4], w: u32, h: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create png parent");
    }
    let img = RgbaImage::from_pixel(w, h, Rgba(rgba));
    img.save(path).expect("save solid png");
}

fn build_box_glb(half_extents: [f32; 3], base_color: [f32; 4]) -> Vec<u8> {
    let [hx, hy, hz] = half_extents;
    let positions: &[[f32; 3]] = &[
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
        [hx, -hy, -hz],
        [-hx, -hy, -hz],
        [-hx, hy, -hz],
        [hx, hy, -hz],
        [hx, -hy, hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [hx, hy, hz],
        [-hx, -hy, -hz],
        [-hx, -hy, hz],
        [-hx, hy, hz],
        [-hx, hy, -hz],
        [-hx, hy, hz],
        [hx, hy, hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, -hy, hz],
        [-hx, -hy, hz],
    ];
    let normals: &[[f32; 3]] = &[
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
    ];
    let uvs: &[[f32; 2]] = &[
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [1.0, 0.0],
        [0.0, 0.0],
    ];
    let mut indices = Vec::with_capacity(36);
    for face in 0..6u32 {
        let b = face * 4;
        indices.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    let mut bin = Vec::new();
    let pos_off = bin.len();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    for uv in uvs {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;

    let idx_off = bin.len();
    for i in &indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": 0.0,
                "roughnessFactor": 0.9
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                "indices": 3,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": 34962 },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3",
                "min": [-hx, -hy, -hz], "max": [hx, hy, hz]
            },
            { "bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": 24, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5125, "count": 36, "type": "SCALAR" }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&doc).expect("serialize glb json");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn render_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> RgbaImage {
    let req = RenderFrameRequest {
        width: Some(w),
        height: Some(h),
        alpha: Some(1.0),
        camera: Some(CameraOverride {
            eye: [0.0, 0.0, 4.0],
            target: [0.0, 0.0, 0.0],
            fov_deg: Some(50.0),
            ortho_size: None,
        }),
        ..Default::default()
    };
    let frame = renderer.render_png(world, &req).expect("render_png");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
        .to_rgba8()
}

fn build_scene_world(
    mesh_path: &str,
    mat_path: Option<&str>,
    tex_path: Option<&str>,
    shader_path: Option<&str>,
    ui_img_path: Option<&str>,
    font_path: Option<&str>,
) -> World {
    let mut doc = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "G3Test",
                "space": "3d",
                "environment": {
                    "skyColor": "#04060c",
                    "ambientColor": "#ffffff",
                    "ambientIntensity": 1.0,
                    "shadows": { "enabled": false },
                    "postFx": { "enabled": false }
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 4.0] },
                    "components": { "camera": { "kind": "fixed", "primary": true, "fov": 50.0 } }
                }
            ]
        }"##,
    )
    .expect("parse base scene");

    doc.assets.insert(
        "hero".to_string(),
        AssetDecl {
            kind: AssetKind::Mesh,
            path: mesh_path.to_string(),
        },
    );
    if let Some(mp) = mat_path {
        doc.assets.insert(
            "hero_mat".to_string(),
            AssetDecl {
                kind: AssetKind::Material,
                path: mp.to_string(),
            },
        );
    }
    if let Some(tp) = tex_path {
        doc.assets.insert(
            "hero_tex".to_string(),
            AssetDecl {
                kind: AssetKind::Texture,
                path: tp.to_string(),
            },
        );
    }
    if let Some(sp) = shader_path {
        doc.assets.insert(
            "hero_sh".to_string(),
            AssetDecl {
                kind: AssetKind::Shader,
                path: sp.to_string(),
            },
        );
    }
    if let Some(up) = ui_img_path {
        doc.assets.insert(
            "hero_ui".to_string(),
            AssetDecl {
                kind: AssetKind::Texture,
                path: up.to_string(),
            },
        );
    }
    if let Some(fp) = font_path {
        doc.assets.insert(
            "hero_font".to_string(),
            AssetDecl {
                kind: AssetKind::Font,
                path: fp.to_string(),
            },
        );
    }

    doc.entities.push(
        EntityDoc::new("sun", "Sun").with_component(Component::Light(LightComponent {
            kind: LightKind::Directional,
            color: "#ffffff".to_string(),
            intensity: 2.0,
            range: None,
            angle_deg: None,
            cast_shadow: false,
        })),
    );
    doc.entities.push(
        EntityDoc::new("hero_ent", "Hero").with_component(Component::Mesh(MeshComponent {
            asset: "hero".to_string(),
            material: mat_path.map(|_| "hero_mat".to_string()),
            shader: shader_path.map(|_| "hero_sh".to_string()),
            cast_shadow: false,
            receive_shadow: false,
            ..Default::default()
        })),
    );

    if ui_img_path.is_some() || font_path.is_some() {
        let mut children = Vec::new();
        if ui_img_path.is_some() {
            children.push(UiNode {
                id: "badge".to_string(),
                kind: UiNodeKind::Image,
                image_asset: Some("hero_ui".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(4.0),
                    top: Some(4.0),
                    width: Some(32.0),
                    height: Some(32.0),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            });
        }
        if font_path.is_some() {
            children.push(UiNode {
                id: "lbl".to_string(),
                kind: UiNodeKind::Text,
                text: Some("A".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(4.0),
                    top: Some(44.0),
                    width: Some(40.0),
                    height: Some(40.0),
                    font_size: Some(28.0),
                    font_asset: Some("hero_font".to_string()),
                    color: Some("#ffffff".to_string()),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            });
        }
        doc.ui = Some(UiDocument {
            schema_version: 1,
            id: "hud".to_string(),
            name: "HUD".to_string(),
            root: UiNode {
                id: "root".to_string(),
                kind: UiNodeKind::Container,
                style: UiStyle {
                    width: Some(160.0),
                    height: Some(120.0),
                    ..UiStyle::default()
                },
                children,
                ..UiNode::default()
            },
        });
    }

    World::from_scene(doc, None, 1)
}

fn write_bitmap_font(dir: &Path, font_rel: &str, tex_rel: &str) {
    let font_doc = serde_json::json!({
        "schemaVersion": 1,
        "texture": tex_rel,
        "lineHeight": 16.0,
        "baseSize": 16.0,
        "antiAlias": false,
        "glyphs": {
            "A": { "x": 0, "y": 0, "width": 16, "height": 16, "xOffset": 0.0, "yOffset": 0.0, "xAdvance": 16.0 }
        }
    });
    fs::write(dir.join(font_rel), font_doc.to_string()).expect("write font.json");
}

#[test]
fn g3_scene_switch_with_colliding_local_keys_renders_distinct_meshes_and_materials() {
    let dir = temp_dir("scene-collide");
    // Narrow tall mesh vs wide flat mesh, and distinct red vs blue materials/textures/shaders/UI.
    fs::write(
        dir.join("assets/hero_a.glb"),
        build_box_glb([0.35, 1.3, 0.35], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    fs::write(
        dir.join("assets/hero_b.glb"),
        build_box_glb([1.5, 0.35, 0.35], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    write_solid_png(&dir.join("assets/red.png"), [245, 20, 20, 255], 8, 8);
    write_solid_png(&dir.join("assets/blue.png"), [20, 30, 245, 255], 8, 8);
    write_solid_png(&dir.join("assets/ui_red.png"), [245, 20, 20, 255], 8, 8);
    write_solid_png(&dir.join("assets/ui_blue.png"), [20, 30, 245, 255], 8, 8);
    fs::write(
        dir.join("assets/mat_a.mat.json"),
        r#"{ "schemaVersion": 1, "id": "mat_a", "name": "MatA", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();
    fs::write(
        dir.join("assets/mat_b.mat.json"),
        r#"{ "schemaVersion": 1, "id": "mat_b", "name": "MatB", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };

    // Both worlds have scene_generation == 0 and identical local keys ("hero", "hero_mat", "hero_tex", "hero_ui").
    let w1 = build_scene_world(
        "assets/hero_a.glb",
        Some("assets/mat_a.mat.json"),
        Some("assets/red.png"),
        None,
        Some("assets/ui_red.png"),
        None,
    );
    let w2 = build_scene_world(
        "assets/hero_b.glb",
        Some("assets/mat_b.mat.json"),
        Some("assets/blue.png"),
        None,
        Some("assets/ui_blue.png"),
        None,
    );
    assert_eq!(w1.scene_generation, 0);
    assert_eq!(w2.scene_generation, 0);

    let img1 = render_rgba(&mut renderer, &w1, 160, 120);
    let center1 = img1.get_pixel(80, 60).0;
    let top_arm1 = img1.get_pixel(80, 25).0;
    let side_arm1 = img1.get_pixel(115, 60).0;
    let ui1 = img1.get_pixel(16, 16).0;
    assert!(
        center1[0] > 160 && center1[2] < 60,
        "Scene 1 center should be red from hero_a/mat_a, got {center1:?}"
    );
    assert!(
        top_arm1[0] > 160 && side_arm1[0] < 40,
        "Scene 1 mesh should be tall & narrow (top={top_arm1:?}, side={side_arm1:?})"
    );
    assert!(
        ui1[0] > 160 && ui1[2] < 60,
        "Scene 1 UI image should be red, got {ui1:?}"
    );

    let img2 = render_rgba(&mut renderer, &w2, 160, 120);
    let center2 = img2.get_pixel(80, 60).0;
    let top_arm2 = img2.get_pixel(80, 25).0;
    let side_arm2 = img2.get_pixel(115, 60).0;
    let ui2 = img2.get_pixel(16, 16).0;
    assert!(
        center2[2] > 160 && center2[0] < 60,
        "Scene 2 center should be blue from hero_b/mat_b, got {center2:?}"
    );
    assert!(
        side_arm2[2] > 160 && top_arm2[2] < 40,
        "Scene 2 mesh should be wide & short (top={top_arm2:?}, side={side_arm2:?})"
    );
    assert!(
        ui2[2] > 160 && ui2[0] < 60,
        "Scene 2 UI image should be blue, got {ui2:?}"
    );

    // Colliding local custom shader key ("hero_sh") across two scene_generation==0 worlds.
    fs::write(
        dir.join("shaders/sh_a.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(0.95, 0.01, 0.01, 1.0); }\n",
    )
    .unwrap();
    fs::write(
        dir.join("shaders/sh_b.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(0.01, 0.95, 0.01, 1.0); }\n",
    )
    .unwrap();
    let ws1 = build_scene_world(
        "assets/hero_a.glb",
        None,
        None,
        Some("shaders/sh_a.shader.wgsl"),
        None,
        None,
    );
    let ws2 = build_scene_world(
        "assets/hero_a.glb",
        None,
        None,
        Some("shaders/sh_b.shader.wgsl"),
        None,
        None,
    );
    let is1 = render_rgba(&mut renderer, &ws1, 160, 120);
    let is2 = render_rgba(&mut renderer, &ws2, 160, 120);
    let p_s1 = is1.get_pixel(80, 60).0;
    let p_s2 = is2.get_pixel(80, 60).0;
    assert!(
        p_s1[0] > 180 && p_s1[1] < 60,
        "expected red from sh_a, got {p_s1:?}"
    );
    assert!(
        p_s2[1] > 180 && p_s2[0] < 60,
        "expected green from sh_b, got {p_s2:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn g3_project_switch_during_delayed_async_load_discards_stale_and_propagates_to_ui_pass() {
    let dir_a = temp_dir("proj-a");
    let dir_b = temp_dir("proj-b");

    // Identical relative paths in both projects, different colors.
    fs::write(
        dir_a.join("assets/hero.glb"),
        build_box_glb([1.1, 1.1, 0.4], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    fs::write(
        dir_b.join("assets/hero.glb"),
        build_box_glb([1.1, 1.1, 0.4], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    write_solid_png(&dir_a.join("assets/hero.png"), [245, 20, 20, 255], 16, 16);
    write_solid_png(&dir_b.join("assets/hero.png"), [20, 245, 30, 255], 16, 16);
    write_solid_png(&dir_a.join("assets/ui.png"), [245, 20, 20, 255], 16, 16);
    write_solid_png(&dir_b.join("assets/ui.png"), [20, 245, 30, 255], 16, 16);
    fs::write(
        dir_a.join("assets/mat.mat.json"),
        r#"{ "schemaVersion": 1, "id": "mat", "name": "Mat", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();
    fs::write(
        dir_b.join("assets/mat.mat.json"),
        r#"{ "schemaVersion": 1, "id": "mat", "name": "Mat", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir_a.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir_a);
            let _ = fs::remove_dir_all(&dir_b);
            return;
        }
    };
    renderer.set_async_streaming(true);
    assert_eq!(renderer.project_generation(), 0);
    assert_eq!(renderer.ui_project_generation(), 0);

    let world = build_scene_world(
        "assets/hero.glb",
        Some("assets/mat.mat.json"),
        Some("assets/hero.png"),
        None,
        Some("assets/ui.png"),
        None,
    );

    // Frame 1 on Project A: queues async texture load for Project A (gen=0) and renders placeholder.
    let img_a_placeholder = render_rgba(&mut renderer, &world, 160, 120);
    let px_a = img_a_placeholder.get_pixel(80, 60).0;
    assert!(
        (px_a[0] as i32 - px_a[2] as i32).abs() < 40,
        "expected neutral streaming placeholder before drain, got {px_a:?}"
    );
    assert!(img_a_placeholder.get_pixel(16, 16).0[0] > 160);

    // Switch to Project B before Project A's async completion is consumed.
    renderer.set_project_root(Some(dir_b.clone()));
    assert_eq!(renderer.project_generation(), 1);
    assert_eq!(renderer.ui_project_generation(), 1);

    // Frame 1 on Project B drains Project A's delayed completion -> must discard it as stale,
    // retain "__streaming_placeholder", queue Project B's green texture, and update UiPass to green.
    let img_b_1 = render_rgba(&mut renderer, &world, 160, 120);
    let stats_after_b1 = renderer.asset_cache_stats();
    assert!(
        stats_after_b1.stale_completions_discarded >= 1,
        "expected stale async completion from project A to be discarded, stats={stats_after_b1:?}"
    );
    let mesh_px_b1 = img_b_1.get_pixel(80, 60).0;
    assert!(
        (mesh_px_b1[0] as i32 - mesh_px_b1[2] as i32).abs() < 40,
        "expected neutral streaming placeholder on Project B frame 1 (Project A red must not leak), got {mesh_px_b1:?}"
    );
    let ui_px_b1 = img_b_1.get_pixel(16, 16).0;
    assert!(
        ui_px_b1[1] > 160 && ui_px_b1[0] < 60,
        "UiPass must clear Project A image cache and load Project B green UI icon, got {ui_px_b1:?}"
    );

    // Frame 2 on Project B drains Project B's streamed green texture and uploads it cleanly.
    let img_b_2 = render_rgba(&mut renderer, &world, 160, 120);
    let mesh_px_b2 = img_b_2.get_pixel(80, 60).0;
    assert!(
        mesh_px_b2[1] > 160 && mesh_px_b2[0] < 60,
        "expected Project B green texture after streaming drain, got {mesh_px_b2:?}"
    );

    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[test]
fn g3_failed_asset_recovers_after_fix_and_100_cycles_stay_bounded() {
    let dir = temp_dir("retries-and-100-cycles");
    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };

    // Write deliberately invalid/missing assets first.
    fs::write(dir.join("assets/broken.glb"), b"not-a-glb").unwrap();
    fs::write(dir.join("assets/broken.png"), b"not-a-png").unwrap();
    fs::write(dir.join("assets/broken.mat.json"), b"{bad-json").unwrap();
    fs::write(
        dir.join("shaders/broken.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { loop { break; } return vec4<f32>(1.0); }\n",
    )
    .unwrap();
    fs::write(dir.join("assets/broken_ui.png"), b"not-a-png").unwrap();

    let world = build_scene_world(
        "assets/broken.glb",
        Some("assets/broken.mat.json"),
        Some("assets/broken.png"),
        Some("shaders/broken.shader.wgsl"),
        Some("assets/broken_ui.png"),
        None,
    );

    // Render beyond MAX_ASSET_LOAD_RETRIES frames while broken.
    for _ in 0..(MAX_ASSET_LOAD_RETRIES + 3) {
        let _ = render_rgba(&mut renderer, &world, 128, 96);
    }
    let broken_stats = renderer.asset_cache_stats();
    assert!(
        broken_stats.failed_count >= 2,
        "expected broken mesh and UI image recorded as Failed, got {broken_stats:?}"
    );
    assert_eq!(broken_stats.resident_count, 0);

    // Repair all broken assets on disk and invalidate them.
    fs::write(
        dir.join("assets/broken.glb"),
        build_box_glb([1.1, 1.1, 0.4], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    write_solid_png(&dir.join("assets/broken.png"), [20, 230, 240, 255], 8, 8);
    write_solid_png(&dir.join("assets/broken_ui.png"), [20, 230, 240, 255], 8, 8);
    fs::write(
        dir.join("assets/broken.mat.json"),
        r#"{ "schemaVersion": 1, "id": "broken", "name": "Broken", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();
    fs::write(
        dir.join("shaders/broken.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(in.albedo_tex.rgb, 1.0); }\n",
    )
    .unwrap();

    for path in [
        "assets/broken.glb",
        "assets/broken.png",
        "assets/broken.mat.json",
        "shaders/broken.shader.wgsl",
        "assets/broken_ui.png",
    ] {
        renderer.invalidate_asset(path);
    }

    let recovered = render_rgba(&mut renderer, &world, 128, 96);
    let rec_stats = renderer.asset_cache_stats();
    assert_eq!(
        rec_stats.failed_count, 0,
        "expected all failed counts cleared after repair + invalidate, got {rec_stats:?}"
    );
    assert!(rec_stats.resident_count >= 5);
    let center = recovered.get_pixel(64, 48).0;
    assert!(
        center[1] > 170 && center[2] > 170 && center[0] < 60,
        "expected recovered cyan render, got {center:?}"
    );

    // 100 cycles of scene/asset invalidation & project switches: counts & byte residency stay bounded.
    let mut stats_at_10 = None;
    for cycle in 0..100u32 {
        let col = if cycle % 2 == 0 {
            [20, 230, 240, 255]
        } else {
            [240, 180, 20, 255]
        };
        write_solid_png(&dir.join("assets/broken.png"), col, 8, 8);
        renderer.invalidate_asset("assets/broken.png");
        if cycle % 10 == 0 {
            renderer.set_project_root(Some(dir.clone()));
        }
        let _ = render_rgba(&mut renderer, &world, 64, 48);
        if cycle == 10 {
            stats_at_10 = Some(renderer.asset_cache_stats());
        }
    }
    let stats_at_10 = stats_at_10.expect("stats at cycle 10");
    let stats_at_99 = renderer.asset_cache_stats();
    assert_eq!(stats_at_99.failed_count, 0);
    assert_eq!(stats_at_99.pending_count, 0);
    assert!(
        stats_at_99.resident_count <= stats_at_10.resident_count + 1
            && stats_at_99.resident_count <= 12,
        "resident_count grew unbounded across 100 cycles: c10={stats_at_10:?}, c99={stats_at_99:?}"
    );
    assert!(
        stats_at_99.total_cpu_bytes <= stats_at_10.total_cpu_bytes.max(1) * 2,
        "total_cpu_bytes grew unbounded across 100 cycles: c10={stats_at_10:?}, c99={stats_at_99:?}"
    );
    assert!(
        stats_at_99.total_gpu_bytes <= stats_at_10.total_gpu_bytes.max(1) * 2,
        "total_gpu_bytes grew unbounded across 100 cycles: c10={stats_at_10:?}, c99={stats_at_99:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn g3_dependency_invalidation_on_texture_material_shader_font_script() {
    let dir = temp_dir("deps");
    fs::write(
        dir.join("assets/hero.glb"),
        build_box_glb([1.0, 1.0, 0.4], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    write_solid_png(&dir.join("assets/tex.png"), [240, 20, 20, 255], 8, 8);
    write_solid_png(&dir.join("assets/ui.png"), [240, 20, 20, 255], 8, 8);
    write_solid_png(
        &dir.join("assets/font_atlas.png"),
        [240, 20, 20, 255],
        16,
        16,
    );
    write_bitmap_font(&dir, "assets/test.font.json", "assets/font_atlas.png");
    fs::write(
        dir.join("assets/hero.mat.json"),
        r#"{ "schemaVersion": 1, "id": "hero", "name": "Hero", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();
    fs::write(
        dir.join("shaders/tint.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(in.albedo_tex.rgb, 1.0); }\n",
    )
    .unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };

    let world = build_scene_world(
        "assets/hero.glb",
        Some("assets/hero.mat.json"),
        Some("assets/tex.png"),
        Some("shaders/tint.shader.wgsl"),
        Some("assets/ui.png"),
        Some("assets/test.font.json"),
    );

    // 1. Baseline: texture-backed shader, UI image, and bitmap font are RED.
    let img0 = render_rgba(&mut renderer, &world, 160, 120);
    assert!(img0.get_pixel(80, 60).0[0] > 180 && img0.get_pixel(80, 60).0[1] < 50);
    assert!(img0.get_pixel(16, 16).0[0] > 180 && img0.get_pixel(16, 16).0[1] < 50);
    assert!(img0.get_pixel(12, 52).0[0] > 180 && img0.get_pixel(12, 52).0[1] < 50);

    // 2. Texture invalidation propagates to material bind groups, UI image, and bitmap font texture.
    write_solid_png(&dir.join("assets/tex.png"), [20, 240, 30, 255], 8, 8);
    write_solid_png(&dir.join("assets/ui.png"), [20, 240, 30, 255], 8, 8);
    write_solid_png(
        &dir.join("assets/font_atlas.png"),
        [20, 30, 245, 255],
        16,
        16,
    );
    renderer.invalidate_asset("assets/tex.png");
    renderer.invalidate_asset("assets/ui.png");
    renderer.invalidate_asset("assets/font_atlas.png");

    let img1 = render_rgba(&mut renderer, &world, 160, 120);
    assert!(
        img1.get_pixel(80, 60).0[1] > 180 && img1.get_pixel(80, 60).0[0] < 50,
        "mesh should turn green after tex.png invalidation, got {:?}",
        img1.get_pixel(80, 60).0
    );
    assert!(
        img1.get_pixel(16, 16).0[1] > 180 && img1.get_pixel(16, 16).0[0] < 50,
        "UI image should turn green after ui.png invalidation, got {:?}",
        img1.get_pixel(16, 16).0
    );
    assert!(
        img1.get_pixel(12, 52).0[2] > 180 && img1.get_pixel(12, 52).0[0] < 50,
        "bitmap font should turn blue after font_atlas.png invalidation, got {:?}",
        img1.get_pixel(12, 52).0
    );

    // 3. Material invalidation updates mesh when material changes baseColor and drops albedoMap.
    fs::write(
        dir.join("assets/hero.mat.json"),
        r##"{ "schemaVersion": 1, "id": "hero", "name": "Hero", "baseColor": "#1020f5", "roughness": 0.9 }"##,
    )
    .unwrap();
    renderer.invalidate_asset("assets/hero.mat.json");
    // Update shader to output in.base_color so material baseColor change is directly visible.
    fs::write(
        dir.join("shaders/tint.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(in.base_color.rgb, 1.0); }\n",
    )
    .unwrap();
    renderer.invalidate_asset("shaders/tint.shader.wgsl");

    let img2 = render_rgba(&mut renderer, &world, 160, 120);
    assert!(
        img2.get_pixel(80, 60).0[2] > 180 && img2.get_pixel(80, 60).0[1] < 60,
        "mesh should turn blue after material+shader invalidation, got {:?}",
        img2.get_pixel(80, 60).0
    );

    // 4. Shader-only invalidation switches output color without touching mesh/material.
    fs::write(
        dir.join("shaders/tint.shader.wgsl"),
        "fn shade_surface(in: SurfaceInput) -> vec4<f32> { return vec4<f32>(0.95, 0.95, 0.05, 1.0); }\n",
    )
    .unwrap();
    renderer.invalidate_asset("shaders/tint.shader.wgsl");
    let img3 = render_rgba(&mut renderer, &world, 160, 120);
    let px3 = img3.get_pixel(80, 60).0;
    assert!(
        px3[0] > 180 && px3[1] > 180 && px3[2] < 60,
        "mesh should turn yellow after shader invalidation, got {px3:?}"
    );

    // 5. Font document invalidation reloads updated font definition.
    write_solid_png(
        &dir.join("assets/font_atlas_2.png"),
        [240, 20, 240, 255],
        16,
        16,
    );
    write_bitmap_font(&dir, "assets/test.font.json", "assets/font_atlas_2.png");
    renderer.invalidate_asset("assets/test.font.json");
    let img4 = render_rgba(&mut renderer, &world, 160, 120);
    let font_px4 = img4.get_pixel(12, 52).0;
    assert!(
        font_px4[0] > 180 && font_px4[2] > 180 && font_px4[1] < 60,
        "bitmap font should turn magenta after test.font.json invalidation, got {font_px4:?}"
    );

    // 6. Script invalidation bumps script dependency revision.
    let srev0 = renderer.script_dependency_revision();
    renderer.invalidate_asset("scripts/player.ts");
    let srev1 = renderer.script_dependency_revision();
    assert!(srev1 > srev0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn g3_invalidate_asset_while_async_load_in_flight_discards_stale_revision() {
    let dir = temp_dir("async-invalidate-inflight");
    fs::write(
        dir.join("assets/hero.glb"),
        build_box_glb([1.1, 1.1, 0.4], [1.0, 1.0, 1.0, 1.0]),
    )
    .unwrap();
    write_solid_png(&dir.join("assets/hero.png"), [245, 20, 20, 255], 16, 16);
    fs::write(
        dir.join("assets/mat.mat.json"),
        r#"{ "schemaVersion": 1, "id": "mat", "name": "Mat", "albedoMap": "hero_tex", "roughness": 0.9 }"#,
    )
    .unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };
    renderer.set_async_streaming(true);

    let world = build_scene_world(
        "assets/hero.glb",
        Some("assets/mat.mat.json"),
        Some("assets/hero.png"),
        None,
        None,
        None,
    );

    // Frame 1 queues :r0 RED load and renders neutral placeholder.
    let img_0 = render_rgba(&mut renderer, &world, 160, 120);
    let px_0 = img_0.get_pixel(80, 60).0;
    assert!(
        (px_0[0] as i32 - px_0[2] as i32).abs() < 40,
        "expected neutral placeholder on frame 1, got {px_0:?}"
    );

    // Overwrite with BLUE and invalidate while :r0 is still in flight / undrained.
    write_solid_png(&dir.join("assets/hero.png"), [20, 30, 245, 255], 16, 16);
    renderer.invalidate_asset("assets/hero.png");

    // Frame 2 drains stale :r0 RED -> must discard it, render neutral placeholder, and queue :r1 BLUE.
    let img_1 = render_rgba(&mut renderer, &world, 160, 120);
    let stats_1 = renderer.asset_cache_stats();
    assert!(
        stats_1.stale_completions_discarded >= 1,
        "expected stale :r0 completion discarded after invalidate_asset, stats={stats_1:?}"
    );
    let px_1 = img_1.get_pixel(80, 60).0;
    assert!(
        (px_1[0] as i32 - px_1[2] as i32).abs() < 40,
        "stale :r0 RED must NOT upload or render on frame 2, got {px_1:?}"
    );

    // Frame 3 drains :r1 BLUE and renders bright blue.
    let img_2 = render_rgba(&mut renderer, &world, 160, 120);
    let px_2 = img_2.get_pixel(80, 60).0;
    assert!(
        px_2[2] > 160 && px_2[0] < 60,
        "expected :r1 BLUE texture on frame 3, got {px_2:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn g3_unit_basetypes_and_empty_alias_smoke() {
    let mut map: BTreeMap<String, AssetDecl> = BTreeMap::new();
    map.insert(
        "k".to_string(),
        AssetDecl {
            kind: AssetKind::Texture,
            path: "assets/k.png".to_string(),
        },
    );
    assert_eq!(map.len(), 1);
}
