use std::collections::{BTreeMap, BTreeSet};

use image::ImageReader;
use serde_json::Value;
use zulvox_contract::SceneSpace;
use zulvox_procgen::{
    MeshGenSpec, RoomGenSpec, TextureGenSpec, generate_mesh, generate_room, generate_texture,
    list_mesh_kinds, list_texture_kinds, write_mesh_glb, write_texture_png,
};

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

fn quantize(p: [f32; 3]) -> [i64; 3] {
    [
        (p[0] * 100_000.0).round() as i64,
        (p[1] * 100_000.0).round() as i64,
        (p[2] * 100_000.0).round() as i64,
    ]
}

fn assert_valid_glb(glb: &[u8], expected_verts: usize, expected_tris: usize) {
    assert!(glb.len() >= 28, "GLB shorter than header + chunks");
    assert_eq!(&glb[0..4], b"glTF", "GLB magic mismatch");
    assert_eq!(read_u32_le(glb, 4), 2, "GLB version must be 2");
    assert_eq!(
        read_u32_le(glb, 8) as usize,
        glb.len(),
        "GLB declared length mismatch"
    );

    // Chunk 0: JSON
    let json_len = read_u32_le(glb, 12) as usize;
    let json_type = read_u32_le(glb, 16);
    assert_eq!(json_type, 0x4E4F_534A, "chunk 0 must be JSON");
    assert_eq!(json_len % 4, 0, "JSON chunk must be 4-byte aligned");
    let json_start = 20;
    let json_end = json_start + json_len;
    let json_slice = &glb[json_start..json_end];
    let doc: Value = serde_json::from_slice(json_slice).expect("valid GLB JSON");
    assert_eq!(doc["asset"]["version"], "2.0");

    // Verify trailing padding bytes (if any) are ASCII spaces
    let trimmed_len = json_slice
        .iter()
        .rposition(|&b| b != b' ')
        .map(|i| i + 1)
        .unwrap_or(0);
    assert!(
        json_slice[trimmed_len..].iter().all(|&b| b == b' '),
        "JSON chunk padding must be 0x20"
    );

    // Chunk 1: BIN
    let bin_len = read_u32_le(glb, json_end) as usize;
    let bin_type = read_u32_le(glb, json_end + 4);
    assert_eq!(bin_type, 0x004E_4942, "chunk 1 must be BIN");
    assert_eq!(bin_len % 4, 0, "BIN chunk must be 4-byte aligned");
    let bin_start = json_end + 8;
    let bin_end = bin_start + bin_len;
    assert_eq!(bin_end, glb.len(), "BIN chunk must end exactly at EOF");
    let bin = &glb[bin_start..bin_end];

    assert_eq!(
        doc["buffers"][0]["byteLength"].as_u64(),
        Some(bin_len as u64)
    );

    let prim = &doc["meshes"][0]["primitives"][0];
    let pos_acc = &doc["accessors"][prim["attributes"]["POSITION"].as_u64().unwrap() as usize];
    let norm_acc = &doc["accessors"][prim["attributes"]["NORMAL"].as_u64().unwrap() as usize];
    let uv_acc = &doc["accessors"][prim["attributes"]["TEXCOORD_0"].as_u64().unwrap() as usize];
    let idx_acc = &doc["accessors"][prim["indices"].as_u64().unwrap() as usize];

    assert_eq!(pos_acc["count"].as_u64(), Some(expected_verts as u64));
    assert_eq!(pos_acc["componentType"].as_u64(), Some(5126));
    assert_eq!(pos_acc["type"], "VEC3");
    assert_eq!(norm_acc["count"].as_u64(), Some(expected_verts as u64));
    assert_eq!(norm_acc["type"], "VEC3");
    assert_eq!(uv_acc["count"].as_u64(), Some(expected_verts as u64));
    assert_eq!(uv_acc["type"], "VEC2");
    assert_eq!(idx_acc["componentType"].as_u64(), Some(5125));
    assert_eq!(idx_acc["type"], "SCALAR");
    assert_eq!(idx_acc["count"].as_u64(), Some((expected_tris * 3) as u64));

    let mat = &doc["materials"][prim["material"].as_u64().unwrap() as usize];
    assert!(mat["pbrMetallicRoughness"]["baseColorFactor"].is_array());
    assert!(mat["pbrMetallicRoughness"]["metallicFactor"].is_number());
    assert!(mat["pbrMetallicRoughness"]["roughnessFactor"].is_number());

    // Decode positions, normals, indices and check exact min/max, unit normals, watertightness, and positive volume.
    let views = doc["bufferViews"].as_array().unwrap();
    let pos_v = &views[pos_acc["bufferView"].as_u64().unwrap() as usize];
    let pos_off = pos_v["byteOffset"].as_u64().unwrap() as usize;
    let norm_v = &views[norm_acc["bufferView"].as_u64().unwrap() as usize];
    let norm_off = norm_v["byteOffset"].as_u64().unwrap() as usize;
    let idx_v = &views[idx_acc["bufferView"].as_u64().unwrap() as usize];
    let idx_off = idx_v["byteOffset"].as_u64().unwrap() as usize;

    let mut positions = Vec::with_capacity(expected_verts);
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for i in 0..expected_verts {
        let p = [
            read_f32_le(bin, pos_off + i * 12),
            read_f32_le(bin, pos_off + i * 12 + 4),
            read_f32_le(bin, pos_off + i * 12 + 8),
        ];
        assert!(p.iter().all(|c| c.is_finite()), "non-finite position");
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k]);
            bmax[k] = bmax[k].max(p[k]);
        }
        positions.push(p);

        let n = [
            read_f32_le(bin, norm_off + i * 12),
            read_f32_le(bin, norm_off + i * 12 + 4),
            read_f32_le(bin, norm_off + i * 12 + 8),
        ];
        let nlen = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((nlen - 1.0).abs() < 1e-3, "normal not unit length: {nlen}");
    }

    let acc_min = pos_acc["min"].as_array().unwrap();
    let acc_max = pos_acc["max"].as_array().unwrap();
    for k in 0..3 {
        assert!((acc_min[k].as_f64().unwrap() as f32 - bmin[k]).abs() < 1e-5);
        assert!((acc_max[k].as_f64().unwrap() as f32 - bmax[k]).abs() < 1e-5);
    }
    assert!(
        bmin[1].abs() < 1e-5,
        "mesh must be grounded at y=0, got min_y={}",
        bmin[1]
    );

    let mut directed_edges: BTreeMap<([i64; 3], [i64; 3]), usize> = BTreeMap::new();
    let mut signed_volume = 0.0f64;
    for t in 0..expected_tris {
        let i0 = read_u32_le(bin, idx_off + t * 12) as usize;
        let i1 = read_u32_le(bin, idx_off + t * 12 + 4) as usize;
        let i2 = read_u32_le(bin, idx_off + t * 12 + 8) as usize;
        assert!(i0 < expected_verts && i1 < expected_verts && i2 < expected_verts);
        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let q0 = quantize(p0);
        let q1 = quantize(p1);
        let q2 = quantize(p2);
        *directed_edges.entry((q0, q1)).or_default() += 1;
        *directed_edges.entry((q1, q2)).or_default() += 1;
        *directed_edges.entry((q2, q0)).or_default() += 1;

        let cx = p1[1] as f64 * p2[2] as f64 - p1[2] as f64 * p2[1] as f64;
        let cy = p1[2] as f64 * p2[0] as f64 - p1[0] as f64 * p2[2] as f64;
        let cz = p1[0] as f64 * p2[1] as f64 - p1[1] as f64 * p2[0] as f64;
        signed_volume += (p0[0] as f64 * cx + p0[1] as f64 * cy + p0[2] as f64 * cz) / 6.0;
    }

    assert!(
        signed_volume > 0.01,
        "expected outward-wound positive volume, got {signed_volume}"
    );
    for (&(a, b), &count) in &directed_edges {
        let opp = directed_edges.get(&(b, a)).copied().unwrap_or(0);
        assert_eq!(
            count, opp,
            "mesh not watertight: edge {a:?}->{b:?} has count {count} vs opposite {opp}"
        );
    }
}

#[test]
fn all_mesh_kinds_valid_watertight_grounded_and_deterministic() {
    let expected = [
        "arch", "pillar", "stairs", "crate", "key", "pedestal", "tree", "crystal", "ramp",
    ];
    assert_eq!(list_mesh_kinds(), expected);

    let mut signatures = BTreeSet::new();
    for kind in list_mesh_kinds() {
        let spec = MeshGenSpec {
            kind: (*kind).to_string(),
            seed: 42,
            scale: [1.0, 1.0, 1.0],
            color: [0.6, 0.7, 0.8, 1.0],
            metallic: 0.25,
            roughness: 0.55,
        };
        let a = generate_mesh(&spec).unwrap();
        let b = generate_mesh(&spec).unwrap();
        assert_eq!(a, b, "mesh kind '{kind}' must be deterministic");
        assert!(a.vertex_count > 0);
        assert!(a.triangle_count > 0);
        assert_valid_glb(&a.glb_bytes, a.vertex_count, a.triangle_count);

        // Ensure different seeds produce distinct meshes for every kind.
        let mut alt = spec.clone();
        alt.seed = 999;
        let c = generate_mesh(&alt).unwrap();
        assert_valid_glb(&c.glb_bytes, c.vertex_count, c.triangle_count);
        assert_ne!(a.glb_bytes, c.glb_bytes, "seed should vary '{kind}'");

        // Ensure scale applies and remains grounded at y = 0.
        let mut scaled = spec.clone();
        scaled.scale = [2.0, 1.5, 0.5];
        let s = generate_mesh(&scaled).unwrap();
        assert_valid_glb(&s.glb_bytes, s.vertex_count, s.triangle_count);
        assert!((s.bounds_max[1] - a.bounds_max[1] * 1.5).abs() < 1e-4);

        signatures.insert((a.vertex_count, a.triangle_count, a.glb_bytes.len()));
    }
    assert_eq!(
        signatures.len(),
        expected.len(),
        "each mesh kind should produce distinct geometry"
    );
}

#[test]
fn mesh_rejects_invalid_specs_and_writes_glb() {
    let err = generate_mesh(&MeshGenSpec {
        kind: "spaceship".to_string(),
        ..Default::default()
    });
    assert!(err.is_err());

    let err = generate_mesh(&MeshGenSpec {
        scale: [1.0, 0.0, 1.0],
        ..Default::default()
    });
    assert!(err.is_err());

    let out_path = std::env::temp_dir()
        .join("zulvox_procgen_test")
        .join("nested")
        .join("arch.glb");
    let _ = std::fs::remove_dir_all(std::env::temp_dir().join("zulvox_procgen_test"));
    let generated = write_mesh_glb(
        &MeshGenSpec {
            kind: "arch".to_string(),
            seed: 7,
            ..Default::default()
        },
        &out_path,
    )
    .unwrap();
    let disk = std::fs::read(&out_path).unwrap();
    assert_eq!(disk, generated.glb_bytes);
    let _ = std::fs::remove_dir_all(std::env::temp_dir().join("zulvox_procgen_test"));
}

#[test]
fn all_texture_kinds_valid_png_dims_and_deterministic() {
    let expected = [
        "brick-tileset",
        "dungeon-tileset",
        "grass-tileset",
        "checker",
        "sprite-hero",
        "sprite-key",
        "sprite-door",
        "sprite-flag",
        "noise",
    ];
    assert_eq!(list_texture_kinds(), expected);

    for kind in list_texture_kinds() {
        let spec = TextureGenSpec {
            kind: (*kind).to_string(),
            seed: 123,
            width: 0,
            height: 0,
            primary_color: None,
            secondary_color: None,
            accent_color: None,
        };
        let a = generate_texture(&spec).unwrap();
        let b = generate_texture(&spec).unwrap();
        assert_eq!(a, b, "texture kind '{kind}' must be deterministic");
        assert!(a.png_bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));

        let decoded = ImageReader::new(std::io::Cursor::new(&a.png_bytes))
            .with_guessed_format()
            .unwrap()
            .decode()
            .unwrap()
            .to_rgba8();
        assert_eq!(decoded.width(), a.width);
        assert_eq!(decoded.height(), a.height);

        if kind.ends_with("-tileset") {
            assert_eq!((a.width, a.height), (64, 32));
        } else if kind.starts_with("sprite-") {
            assert_eq!((a.width, a.height), (16, 16));
            // Sprites should have transparent corners and opaque interior pixels.
            assert_eq!(
                decoded.get_pixel(0, 0).0[3],
                0,
                "{kind} top-left should be transparent"
            );
            let opaque_count = decoded.pixels().filter(|p| p.0[3] == 255).count();
            assert!(
                opaque_count > 40,
                "{kind} should have visible sprite pixels"
            );
        } else {
            assert_eq!((a.width, a.height), (64, 64));
        }
    }

    // Custom colors and upscaled sprite dimensions work cleanly.
    let custom = generate_texture(&TextureGenSpec {
        kind: "sprite-hero".to_string(),
        seed: 5,
        width: 32,
        height: 32,
        primary_color: Some("#f0a".to_string()),
        secondary_color: Some("#112233".to_string()),
        accent_color: Some("#ffcc00ff".to_string()),
    })
    .unwrap();
    assert_eq!((custom.width, custom.height), (32, 32));

    let bad_color = generate_texture(&TextureGenSpec {
        kind: "checker".to_string(),
        primary_color: Some("not-a-color".to_string()),
        ..Default::default()
    });
    assert!(bad_color.is_err());

    let out_path = std::env::temp_dir()
        .join("zulvox_procgen_tex_test")
        .join("dungeon.png");
    let _ = std::fs::remove_dir_all(std::env::temp_dir().join("zulvox_procgen_tex_test"));
    let written = write_texture_png(
        &TextureGenSpec {
            kind: "dungeon-tileset".to_string(),
            seed: 9,
            ..Default::default()
        },
        &out_path,
    )
    .unwrap();
    assert_eq!(std::fs::read(&out_path).unwrap(), written.png_bytes);
    let _ = std::fs::remove_dir_all(std::env::temp_dir().join("zulvox_procgen_tex_test"));
}

fn verify_room(space: SceneSpace) {
    let spec = RoomGenSpec {
        space,
        width: 18.0,
        depth: 14.0,
        seed: 77,
        obstacle_count: 5,
        include_goal: true,
    };
    let room = generate_room(&spec);
    let room_again = generate_room(&spec);
    assert_eq!(room, room_again, "room generation must be deterministic");

    let mut ids = BTreeSet::new();
    let mut has_floor = false;
    let mut has_player = false;
    let mut has_goal = false;
    let mut obstacles = 0usize;

    for ent in &room.entities {
        assert!(
            ids.insert(ent.id.clone()),
            "duplicate entity id '{}'",
            ent.id
        );
        let q = ent.transform.rotation;
        let qlen = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        assert!(
            (qlen - 1.0).abs() < 1e-5,
            "rotation not unit quat for '{}'",
            ent.id
        );

        for axis in 0..3 {
            assert!(
                ent.transform.position[axis] > room.bounds.min[axis]
                    && ent.transform.position[axis] < room.bounds.max[axis],
                "entity '{}' pos {:?} outside bounds {:?}",
                ent.id,
                ent.transform.position,
                room.bounds
            );
            assert!(ent.transform.scale[axis] > 0.0);
        }

        if let Some(zulvox_contract::Component::Collider(c)) = ent.components.get("collider") {
            if let Some(size) = c.size {
                assert!(size[0] > 0.0 && size[1] > 0.0 && size[2] > 0.0);
                for axis in 0..3 {
                    let half = size[axis] * 0.5;
                    assert!(
                        ent.transform.position[axis] - half >= room.bounds.min[axis]
                            && ent.transform.position[axis] + half <= room.bounds.max[axis],
                        "entity '{}' collider extents outside bounds",
                        ent.id
                    );
                }
            }
            if let Some(r) = c.radius {
                assert!(r > 0.0);
            }
            if let Some(h) = c.height {
                assert!(h > 0.0);
            }
        }

        if ent.id == "floor" {
            has_floor = true;
        }
        if ent.components.contains_key("spawn") {
            has_player = true;
        }
        if ent.components.contains_key("goal") {
            has_goal = true;
        }
        if ent.tags.iter().any(|t| t == "obstacle") {
            obstacles += 1;
        }
    }

    assert!(has_floor);
    assert!(has_player);
    assert!(has_goal);
    assert_eq!(obstacles, 5);

    let no_goal = generate_room(&RoomGenSpec {
        include_goal: false,
        obstacle_count: 0,
        ..spec
    });
    assert!(
        no_goal
            .entities
            .iter()
            .all(|e| !e.components.contains_key("goal"))
    );
}

#[test]
fn room_generation_3d_and_2d_valid_unique_and_bounded() {
    verify_room(SceneSpace::ThreeD);
    verify_room(SceneSpace::TwoD);
}
