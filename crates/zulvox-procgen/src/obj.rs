//! Pure-Rust Wavefront `.obj` + `.mtl` to self-contained glTF 2.0 `.glb` converter.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde_json::{Value, json};

use crate::ProcgenError;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_FLOAT: u32 = 5126;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const MODE_TRIANGLES: u32 = 4;

/// Options controlling `.obj` to `.glb` conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjImportOptions {
    pub scale: f32,
    pub ground_y: bool,
    pub center_xz: bool,
    pub flip_uv_v: bool,
}

impl Default for ObjImportOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            ground_y: false,
            center_xz: false,
            flip_uv_v: true,
        }
    }
}

/// Output bytes and metadata produced by converting an `.obj` asset to `.glb`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjImportReport {
    pub glb_bytes: Vec<u8>,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub material_count: usize,
    pub embedded_textures: usize,
    pub has_emissive_strength: bool,
    pub max_emissive_strength: f32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

#[derive(Debug, Clone)]
struct MtlMaterial {
    name: String,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
    emissive_strength: f32,
    map_kd: Option<String>,
    map_normal: Option<String>,
    map_ke: Option<String>,
}

impl MtlMaterial {
    fn default_named(name: &str) -> Self {
        Self {
            name: name.to_string(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            metallic: 0.0,
            roughness: 0.6,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            map_kd: None,
            map_normal: None,
            map_ke: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct FaceVertexKey {
    v: usize,
    vt: Option<usize>,
    vn: Option<usize>,
    has_flat_normal: bool,
}

#[derive(Debug, Clone, Copy)]
struct Tri {
    verts: [(usize, Option<usize>, Option<usize>); 3],
}

fn parse_f32_tok(tok: Option<&str>, fallback: f32) -> f32 {
    tok.and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(fallback)
}

fn parse_rgb(parts: &[&str], start: usize) -> Option<[f32; 3]> {
    let r = parts.get(start)?.parse::<f32>().ok()?;
    let g = parts.get(start + 1)?.parse::<f32>().ok()?;
    let b = parts.get(start + 2)?.parse::<f32>().ok()?;
    if r.is_finite() && g.is_finite() && b.is_finite() {
        Some([r, g, b])
    } else {
        None
    }
}

/// Extracts the texture file path from an MTL map line, skipping common option flags.
fn extract_mtl_map_path(rest: &str) -> Option<String> {
    let tokens: Vec<&str> = rest.split_whitespace().collect();
    if tokens.is_empty() {
        return None;
    }
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        match tok {
            "-blendu" | "-blendv" | "-cc" | "-clamp" | "-imfchan" | "-type" | "-texres" => {
                i += 2;
            }
            "-bm" | "-boost" => {
                i += 2;
            }
            "-mm" => {
                i += 3;
            }
            "-o" | "-s" | "-t" => {
                i += 4;
            }
            _ => {
                return Some(tokens[i..].join(" "));
            }
        }
    }
    None
}

fn parse_mtl_str(mtl_src: &str, out: &mut BTreeMap<String, MtlMaterial>) {
    let mut cur_name: Option<String> = None;
    for raw_line in mtl_src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((keyword, rest)) = split_first_token(line) else {
            continue;
        };
        match keyword {
            "newmtl" => {
                let name = rest.trim().to_string();
                if !name.is_empty() {
                    out.entry(name.clone())
                        .or_insert_with(|| MtlMaterial::default_named(&name));
                    cur_name = Some(name);
                }
            }
            "Kd" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    let p: Vec<&str> = rest.split_whitespace().collect();
                    if let Some([r, g, b]) = parse_rgb(&p, 0) {
                        mat.base_color[0] = r.clamp(0.0, 1.0);
                        mat.base_color[1] = g.clamp(0.0, 1.0);
                        mat.base_color[2] = b.clamp(0.0, 1.0);
                    }
                }
            }
            "d" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.base_color[3] =
                        parse_f32_tok(rest.split_whitespace().next(), 1.0).clamp(0.0, 1.0);
                }
            }
            "Tr" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    let tr = parse_f32_tok(rest.split_whitespace().next(), 0.0).clamp(0.0, 1.0);
                    mat.base_color[3] = (1.0 - tr).clamp(0.0, 1.0);
                }
            }
            "Pm" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.metallic =
                        parse_f32_tok(rest.split_whitespace().next(), 0.0).clamp(0.0, 1.0);
                }
            }
            "Pr" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.roughness =
                        parse_f32_tok(rest.split_whitespace().next(), 0.6).clamp(0.05, 1.0);
                }
            }
            "Ns" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    let ns = parse_f32_tok(rest.split_whitespace().next(), 32.0).max(0.0);
                    mat.roughness = (2.0 / (ns + 2.0)).sqrt().clamp(0.05, 1.0);
                }
            }
            "Ke" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    let p: Vec<&str> = rest.split_whitespace().collect();
                    if let Some([r, g, b]) = parse_rgb(&p, 0) {
                        let r = r.max(0.0);
                        let g = g.max(0.0);
                        let b = b.max(0.0);
                        let max_c = r.max(g).max(b);
                        if max_c > 1.0 {
                            mat.emissive = [r / max_c, g / max_c, b / max_c];
                            mat.emissive_strength = max_c;
                        } else {
                            mat.emissive = [r, g, b];
                            mat.emissive_strength = 1.0;
                        }
                    }
                }
            }
            "map_Kd" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.map_kd = extract_mtl_map_path(rest);
                }
            }
            "map_Bump" | "bump" | "norm" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.map_normal = extract_mtl_map_path(rest);
                }
            }
            "map_Ke" => {
                if let Some(ref name) = cur_name
                    && let Some(mat) = out.get_mut(name)
                {
                    mat.map_ke = extract_mtl_map_path(rest);
                }
            }
            _ => {}
        }
    }
}

fn split_first_token(line: &str) -> Option<(&str, &str)> {
    let idx = line.find(char::is_whitespace);
    match idx {
        Some(i) => Some((&line[..i], line[i..].trim_start())),
        None => Some((line, "")),
    }
}

fn resolve_obj_index(raw: &str, count: usize) -> Option<usize> {
    if raw.is_empty() || count == 0 {
        return None;
    }
    let idx: isize = raw.parse().ok()?;
    if idx > 0 {
        let z = (idx - 1) as usize;
        (z < count).then_some(z)
    } else if idx < 0 {
        let offset = (-idx) as usize;
        (offset <= count).then_some(count - offset)
    } else {
        None
    }
}

fn parse_face_corner(
    token: &str,
    pos_count: usize,
    uv_count: usize,
    norm_count: usize,
) -> Option<(usize, Option<usize>, Option<usize>)> {
    let mut parts = token.split('/');
    let v_str = parts.next()?;
    let v = resolve_obj_index(v_str, pos_count)?;
    let vt = parts.next().and_then(|s| resolve_obj_index(s, uv_count));
    let vn = parts.next().and_then(|s| resolve_obj_index(s, norm_count));
    Some((v, vt, vn))
}

fn compute_face_normal(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> [f32; 3] {
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cx = e1[1] * e2[2] - e1[2] * e2[1];
    let cy = e1[2] * e2[0] - e1[0] * e2[2];
    let cz = e1[0] * e2[1] - e1[1] * e2[0];
    let len = (cx * cx + cy * cy + cz * cz).sqrt();
    if len.is_finite() && len > 1e-8 {
        [cx / len, cy / len, cz / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn is_safe_relative_sibling(rel: &str) -> bool {
    let p = Path::new(rel);
    !p.is_absolute()
}

fn load_texture_bytes(base_dir: Option<&Path>, rel: &str) -> Option<(Vec<u8>, &'static str)> {
    let dir = base_dir?;
    if !is_safe_relative_sibling(rel) {
        return None;
    }
    let full = dir.join(rel);
    if !full.is_file() {
        return None;
    }
    let bytes = std::fs::read(&full).ok()?;
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some((bytes, "image/png"))
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some((bytes, "image/jpeg"))
    } else {
        // Attempt transcoding non-PNG/JPEG formats decodable by `image` to PNG.
        let img = image::load_from_memory(&bytes).ok()?;
        let mut png_bytes = Vec::new();
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        img.write_to(&mut cursor, image::ImageFormat::Png).ok()?;
        Some((png_bytes, "image/png"))
    }
}

fn push_f32_array<const N: usize>(bin: &mut Vec<u8>, slice: &[[f32; N]]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let off = bin.len();
    for item in slice {
        for &v in item {
            bin.extend_from_slice(&v.to_le_bytes());
        }
    }
    let len = bin.len() - off;
    (off, len)
}

fn push_u32_array(bin: &mut Vec<u8>, slice: &[u32]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let off = bin.len();
    for &v in slice {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    let len = bin.len() - off;
    (off, len)
}

fn push_raw_bytes(bin: &mut Vec<u8>, bytes: &[u8]) -> (usize, usize) {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let off = bin.len();
    bin.extend_from_slice(bytes);
    let len = bin.len() - off;
    (off, len)
}

#[allow(clippy::too_many_arguments)]
fn embed_texture_in_glb(
    base_dir: Option<&Path>,
    rel_path: &str,
    bin: &mut Vec<u8>,
    buffer_views: &mut Vec<Value>,
    gltf_images: &mut Vec<Value>,
    gltf_textures: &mut Vec<Value>,
    tex_cache: &mut HashMap<String, usize>,
) -> Option<usize> {
    if let Some(&idx) = tex_cache.get(rel_path) {
        return Some(idx);
    }
    let (bytes, mime) = load_texture_bytes(base_dir, rel_path)?;
    let (off, len) = push_raw_bytes(bin, &bytes);
    let bv_idx = buffer_views.len();
    buffer_views.push(json!({
        "buffer": 0,
        "byteOffset": off,
        "byteLength": len
    }));
    let img_idx = gltf_images.len();
    gltf_images.push(json!({
        "bufferView": bv_idx,
        "mimeType": mime,
        "name": rel_path
    }));
    let tex_idx = gltf_textures.len();
    gltf_textures.push(json!({
        "source": img_idx
    }));
    tex_cache.insert(rel_path.to_string(), tex_idx);
    Some(tex_idx)
}

/// Converts Wavefront `.obj` text (plus optional inline/disk `.mtl`) into a self-contained `.glb`.
pub fn convert_obj_str_to_glb(
    obj_src: &str,
    base_dir: Option<&Path>,
    asset_name: &str,
    opts: &ObjImportOptions,
) -> Result<ObjImportReport, ProcgenError> {
    if !opts.scale.is_finite() || opts.scale <= 0.0 {
        return Err(ProcgenError::InvalidParameter {
            field: "scale",
            reason: format!("scale must be finite and > 0, got {}", opts.scale),
        });
    }

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut vert_colors: Vec<Option<[f32; 3]>> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut materials: BTreeMap<String, MtlMaterial> = BTreeMap::new();
    let mut groups: BTreeMap<String, Vec<Tri>> = BTreeMap::new();
    let mut current_mtl = "default".to_string();

    for raw_line in obj_src.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((keyword, rest)) = split_first_token(line) else {
            continue;
        };
        match keyword {
            "v" => {
                let p: Vec<&str> = rest.split_whitespace().collect();
                if let Some([x, y, z]) = parse_rgb(&p, 0) {
                    positions.push([x * opts.scale, y * opts.scale, z * opts.scale]);
                    let col = if p.len() >= 6 {
                        parse_rgb(&p, 3).map(|c| c.map(|v| v.clamp(0.0, 1.0)))
                    } else {
                        None
                    };
                    vert_colors.push(col);
                }
            }
            "vt" => {
                let p: Vec<&str> = rest.split_whitespace().collect();
                if p.len() >= 2 {
                    let u = parse_f32_tok(p.first().copied(), 0.0);
                    let raw_v = parse_f32_tok(p.get(1).copied(), 0.0);
                    let v = if opts.flip_uv_v { 1.0 - raw_v } else { raw_v };
                    uvs.push([u, v]);
                }
            }
            "vn" => {
                let p: Vec<&str> = rest.split_whitespace().collect();
                if let Some([nx, ny, nz]) = parse_rgb(&p, 0) {
                    let len = (nx * nx + ny * ny + nz * nz).sqrt();
                    if len > 1e-8 {
                        normals.push([nx / len, ny / len, nz / len]);
                    } else {
                        normals.push([0.0, 1.0, 0.0]);
                    }
                }
            }
            "mtllib" => {
                if let Some(dir) = base_dir {
                    let mtl_rel = rest.trim();
                    if !mtl_rel.is_empty() && is_safe_relative_sibling(mtl_rel) {
                        let mtl_path = dir.join(mtl_rel);
                        if mtl_path.is_file()
                            && let Ok(mtl_src) = std::fs::read_to_string(&mtl_path)
                        {
                            parse_mtl_str(&mtl_src, &mut materials);
                        }
                    }
                }
            }
            "usemtl" => {
                let name = rest.trim();
                if !name.is_empty() {
                    current_mtl = name.to_string();
                }
            }
            "f" => {
                let corners: Vec<(usize, Option<usize>, Option<usize>)> = rest
                    .split_whitespace()
                    .filter_map(|tok| {
                        parse_face_corner(tok, positions.len(), uvs.len(), normals.len())
                    })
                    .collect();
                if corners.len() >= 3 {
                    let bucket = groups.entry(current_mtl.clone()).or_default();
                    for i in 1..(corners.len() - 1) {
                        bucket.push(Tri {
                            verts: [corners[0], corners[i], corners[i + 1]],
                        });
                    }
                }
            }
            _ => {}
        }
    }

    groups.retain(|_, tris| !tris.is_empty());
    if positions.is_empty() || groups.is_empty() {
        return Err(ProcgenError::ObjParse(
            "OBJ file contains no valid vertices or faces".into(),
        ));
    }

    // Compute bounds over referenced vertices for optional center/ground shift.
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for tris in groups.values() {
        for tri in tris {
            for (vi, _, _) in tri.verts {
                let p = positions[vi];
                for c in 0..3 {
                    bmin[c] = bmin[c].min(p[c]);
                    bmax[c] = bmax[c].max(p[c]);
                }
            }
        }
    }
    if !bmin[0].is_finite() {
        return Err(ProcgenError::ObjParse(
            "OBJ file has no referenced vertex coordinates".into(),
        ));
    }

    let shift_x = if opts.center_xz {
        -0.5 * (bmin[0] + bmax[0])
    } else {
        0.0
    };
    let shift_y = if opts.ground_y { -bmin[1] } else { 0.0 };
    let shift_z = if opts.center_xz {
        -0.5 * (bmin[2] + bmax[2])
    } else {
        0.0
    };
    if shift_x != 0.0 || shift_y != 0.0 || shift_z != 0.0 {
        for p in &mut positions {
            p[0] += shift_x;
            p[1] += shift_y;
            p[2] += shift_z;
        }
        bmin[0] += shift_x;
        bmax[0] += shift_x;
        bmin[1] += shift_y;
        bmax[1] += shift_y;
        bmin[2] += shift_z;
        bmax[2] += shift_z;
    }

    let multi_material = groups.len() > 1;
    let has_any_vert_color = vert_colors.iter().any(Option::is_some);
    let bake_colors = multi_material || has_any_vert_color;

    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views: Vec<Value> = Vec::new();
    let mut accessors: Vec<Value> = Vec::new();
    let mut gltf_images: Vec<Value> = Vec::new();
    let mut gltf_textures: Vec<Value> = Vec::new();
    let mut tex_cache: HashMap<String, usize> = HashMap::new();
    let mut gltf_materials: Vec<Value> = Vec::new();
    let mut primitives: Vec<Value> = Vec::new();

    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut has_emissive_strength = false;
    let mut max_emissive_strength = 1.0_f32;

    for (mtl_name, tris) in &groups {
        let mat = materials
            .get(mtl_name)
            .cloned()
            .unwrap_or_else(|| MtlMaterial::default_named(mtl_name));

        let mut p_pos: Vec<[f32; 3]> = Vec::new();
        let mut p_norm: Vec<[f32; 3]> = Vec::new();
        let mut p_uv: Vec<[f32; 2]> = Vec::new();
        let mut p_col: Vec<[f32; 4]> = Vec::new();
        let mut p_idx: Vec<u32> = Vec::new();
        let mut p_bmin = [f32::INFINITY; 3];
        let mut p_bmax = [f32::NEG_INFINITY; 3];
        let mut dedup: HashMap<FaceVertexKey, u32> = HashMap::new();

        for tri in tris {
            let needs_flat = tri.verts.iter().any(|(_, _, vn)| vn.is_none());
            let flat_n = if needs_flat {
                compute_face_normal(
                    positions[tri.verts[0].0],
                    positions[tri.verts[1].0],
                    positions[tri.verts[2].0],
                )
            } else {
                [0.0, 1.0, 0.0]
            };

            for &(vi, vti, vni) in &tri.verts {
                let idx = if !needs_flat {
                    let key = FaceVertexKey {
                        v: vi,
                        vt: vti,
                        vn: vni,
                        has_flat_normal: false,
                    };
                    if let Some(&existing) = dedup.get(&key) {
                        existing
                    } else {
                        let next = p_pos.len() as u32;
                        let pos = positions[vi];
                        for c in 0..3 {
                            p_bmin[c] = p_bmin[c].min(pos[c]);
                            p_bmax[c] = p_bmax[c].max(pos[c]);
                        }
                        p_pos.push(pos);
                        p_norm.push(vni.map(|ni| normals[ni]).unwrap_or(flat_n));
                        p_uv.push(vti.map(|ti| uvs[ti]).unwrap_or([0.0, 0.0]));
                        if bake_colors {
                            let vc = vert_colors[vi].unwrap_or([1.0, 1.0, 1.0]);
                            if multi_material {
                                p_col.push([
                                    vc[0] * mat.base_color[0],
                                    vc[1] * mat.base_color[1],
                                    vc[2] * mat.base_color[2],
                                    1.0,
                                ]);
                            } else {
                                p_col.push([vc[0], vc[1], vc[2], 1.0]);
                            }
                        }
                        dedup.insert(key, next);
                        next
                    }
                } else {
                    let next = p_pos.len() as u32;
                    let pos = positions[vi];
                    for c in 0..3 {
                        p_bmin[c] = p_bmin[c].min(pos[c]);
                        p_bmax[c] = p_bmax[c].max(pos[c]);
                    }
                    p_pos.push(pos);
                    p_norm.push(vni.map(|ni| normals[ni]).unwrap_or(flat_n));
                    p_uv.push(vti.map(|ti| uvs[ti]).unwrap_or([0.0, 0.0]));
                    if bake_colors {
                        let vc = vert_colors[vi].unwrap_or([1.0, 1.0, 1.0]);
                        if multi_material {
                            p_col.push([
                                vc[0] * mat.base_color[0],
                                vc[1] * mat.base_color[1],
                                vc[2] * mat.base_color[2],
                                1.0,
                            ]);
                        } else {
                            p_col.push([vc[0], vc[1], vc[2], 1.0]);
                        }
                    }
                    next
                };
                p_idx.push(idx);
            }
        }

        total_verts += p_pos.len();
        total_tris += tris.len();

        let (pos_off, pos_len) = push_f32_array(&mut bin, &p_pos);
        let pos_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": TARGET_ARRAY_BUFFER
        }));
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv, "componentType": COMPONENT_FLOAT,
            "count": p_pos.len(), "type": "VEC3",
            "min": p_bmin, "max": p_bmax
        }));

        let (norm_off, norm_len) = push_f32_array(&mut bin, &p_norm);
        let norm_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len, "target": TARGET_ARRAY_BUFFER
        }));
        let norm_acc = accessors.len();
        accessors.push(json!({
            "bufferView": norm_bv, "componentType": COMPONENT_FLOAT,
            "count": p_norm.len(), "type": "VEC3"
        }));

        let (uv_off, uv_len) = push_f32_array(&mut bin, &p_uv);
        let uv_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": TARGET_ARRAY_BUFFER
        }));
        let uv_acc = accessors.len();
        accessors.push(json!({
            "bufferView": uv_bv, "componentType": COMPONENT_FLOAT,
            "count": p_uv.len(), "type": "VEC2"
        }));

        let mut attrs = json!({
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
            "TEXCOORD_0": uv_acc
        });

        if bake_colors {
            let (col_off, col_len) = push_f32_array(&mut bin, &p_col);
            let col_bv = buffer_views.len();
            buffer_views.push(json!({
                "buffer": 0, "byteOffset": col_off, "byteLength": col_len, "target": TARGET_ARRAY_BUFFER
            }));
            let col_acc = accessors.len();
            accessors.push(json!({
                "bufferView": col_bv, "componentType": COMPONENT_FLOAT,
                "count": p_col.len(), "type": "VEC4"
            }));
            attrs["COLOR_0"] = json!(col_acc);
        }

        let (idx_off, idx_len) = push_u32_array(&mut bin, &p_idx);
        let idx_bv = buffer_views.len();
        buffer_views.push(json!({
            "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": TARGET_ELEMENT_ARRAY_BUFFER
        }));
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv, "componentType": COMPONENT_UNSIGNED_INT,
            "count": p_idx.len(), "type": "SCALAR"
        }));

        let base_color_factor = if multi_material {
            [1.0, 1.0, 1.0, mat.base_color[3]]
        } else {
            mat.base_color
        };
        let mut pbr = json!({
            "baseColorFactor": base_color_factor,
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness
        });
        if let Some(ref rel) = mat.map_kd
            && let Some(tex_idx) = embed_texture_in_glb(
                base_dir,
                rel,
                &mut bin,
                &mut buffer_views,
                &mut gltf_images,
                &mut gltf_textures,
                &mut tex_cache,
            )
        {
            pbr["baseColorTexture"] = json!({ "index": tex_idx });
        }

        let mut gltf_mat = json!({
            "name": mat.name,
            "pbrMetallicRoughness": pbr
        });
        if let Some(ref rel) = mat.map_normal
            && let Some(tex_idx) = embed_texture_in_glb(
                base_dir,
                rel,
                &mut bin,
                &mut buffer_views,
                &mut gltf_images,
                &mut gltf_textures,
                &mut tex_cache,
            )
        {
            gltf_mat["normalTexture"] = json!({ "index": tex_idx });
        }
        if mat.emissive != [0.0, 0.0, 0.0] {
            gltf_mat["emissiveFactor"] = json!(mat.emissive);
        }
        if let Some(ref rel) = mat.map_ke
            && let Some(tex_idx) = embed_texture_in_glb(
                base_dir,
                rel,
                &mut bin,
                &mut buffer_views,
                &mut gltf_images,
                &mut gltf_textures,
                &mut tex_cache,
            )
        {
            gltf_mat["emissiveTexture"] = json!({ "index": tex_idx });
            if mat.emissive == [0.0, 0.0, 0.0] {
                gltf_mat["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
            }
        }
        if mat.emissive_strength > 1.0 {
            has_emissive_strength = true;
            max_emissive_strength = max_emissive_strength.max(mat.emissive_strength);
            gltf_mat["extensions"] = json!({
                "KHR_materials_emissive_strength": {
                    "emissiveStrength": mat.emissive_strength
                }
            });
        }

        let mat_idx = gltf_materials.len();
        gltf_materials.push(gltf_mat);

        primitives.push(json!({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx,
            "mode": MODE_TRIANGLES
        }));
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0x00);
    }

    let mut root = json!({
        "asset": {
            "version": "2.0",
            "generator": "zulvox-procgen-obj"
        },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": asset_name }],
        "materials": gltf_materials,
        "meshes": [{
            "name": asset_name,
            "primitives": primitives
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    if !gltf_images.is_empty() {
        root["images"] = Value::Array(gltf_images);
        root["textures"] = Value::Array(gltf_textures);
    }
    if has_emissive_strength {
        root["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }

    let mut json_bytes = serde_json::to_vec(&root)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    glb.extend_from_slice(&GLB_VERSION.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    glb.extend_from_slice(&bin);

    Ok(ObjImportReport {
        glb_bytes: glb,
        vertex_count: total_verts,
        triangle_count: total_tris,
        material_count: groups.len(),
        embedded_textures: tex_cache.len(),
        has_emissive_strength,
        max_emissive_strength,
        bounds_min: bmin,
        bounds_max: bmax,
    })
}

/// Reads a Wavefront `.obj` file (and sibling `.mtl`/textures) from disk and converts it to `.glb`.
pub fn convert_obj_file_to_glb(
    obj_path: &Path,
    opts: &ObjImportOptions,
) -> Result<ObjImportReport, ProcgenError> {
    let obj_src = std::fs::read_to_string(obj_path).map_err(|source| ProcgenError::Io {
        path: obj_path.display().to_string(),
        source,
    })?;
    let name = obj_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("obj_asset");
    convert_obj_str_to_glb(&obj_src, obj_path.parent(), name, opts)
}
