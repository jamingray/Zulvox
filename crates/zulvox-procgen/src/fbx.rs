//! Pure-Rust native `.fbx` (binary v7100–v7700 with zlib via `flate2` + ASCII FBX)
//! to self-contained glTF 2.0 `.glb` converter (`v2.6.0`, `GAP-P4`).

use std::io::Read;
use std::path::Path;

use flate2::read::ZlibDecoder;
use serde_json::json;

use crate::ProcgenError;

const FBX_BINARY_MAGIC: &[u8; 21] = b"Kaydara FBX Binary  \x00";
const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_FLOAT: u32 = 5126;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const MODE_TRIANGLES: u32 = 4;

/// Options controlling `.fbx` to `.glb` conversion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FbxImportOptions {
    pub scale: f32,
    pub ground_y: bool,
    pub center_xz: bool,
}

impl Default for FbxImportOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            ground_y: false,
            center_xz: false,
        }
    }
}

/// Output bytes and metadata produced by converting an `.fbx` asset to `.glb`.
#[derive(Debug, Clone, PartialEq)]
pub struct FbxImportReport {
    pub glb_bytes: Vec<u8>,
    pub fbx_format: &'static str,
    pub fbx_version: u32,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub material_count: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

#[derive(Debug, Clone)]
enum FbxProp {
    I16(i16),
    Bool(bool),
    I32(i32),
    F32(f32),
    F64(f64),
    I64(i64),
    Str(String),
    Raw,
    F32Array(Vec<f32>),
    F64Array(Vec<f64>),
    I32Array(Vec<i32>),
    I64Array,
    BoolArray,
}

#[derive(Debug, Clone)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], ProcgenError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ProcgenError::FbxParse("binary FBX offset overflow".into()))?;
        if end > self.data.len() {
            return Err(ProcgenError::FbxParse(format!(
                "unexpected EOF reading {n} bytes at offset {}",
                self.pos
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ProcgenError> {
        Ok(self.read_bytes(1)?[0])
    }
    fn read_i16(&mut self) -> Result<i16, ProcgenError> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }
    fn read_u32(&mut self) -> Result<u32, ProcgenError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_i32(&mut self) -> Result<i32, ProcgenError> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_f32(&mut self) -> Result<f32, ProcgenError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn read_f64(&mut self) -> Result<f64, ProcgenError> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_i64(&mut self) -> Result<i64, ProcgenError> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn read_u64(&mut self) -> Result<u64, ProcgenError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn read_fbx_array_raw(
    cur: &mut Cursor<'_>,
    elem_size: usize,
) -> Result<(usize, Vec<u8>), ProcgenError> {
    let array_len = cur.read_u32()? as usize;
    let encoding = cur.read_u32()?;
    let compressed_len = cur.read_u32()? as usize;
    let payload = cur.read_bytes(compressed_len)?;
    let expected = array_len
        .checked_mul(elem_size)
        .ok_or_else(|| ProcgenError::FbxParse("FBX array byte size overflow".into()))?;
    if encoding == 0 {
        if payload.len() < expected {
            return Err(ProcgenError::FbxParse(format!(
                "short uncompressed FBX array ({} < {expected})",
                payload.len()
            )));
        }
        Ok((array_len, payload[..expected].to_vec()))
    } else if encoding == 1 {
        let mut decoder = ZlibDecoder::new(payload);
        let mut out = Vec::with_capacity(expected.min(16 * 1024 * 1024));
        decoder
            .read_to_end(&mut out)
            .map_err(|e| ProcgenError::FbxParse(format!("zlib inflate failed: {e}")))?;
        if out.len() < expected {
            return Err(ProcgenError::FbxParse(format!(
                "short inflated FBX array ({} < {expected})",
                out.len()
            )));
        }
        Ok((array_len, out))
    } else {
        Err(ProcgenError::FbxParse(format!(
            "unsupported FBX array encoding {encoding}"
        )))
    }
}

fn read_fbx_prop(cur: &mut Cursor<'_>) -> Result<FbxProp, ProcgenError> {
    let tag = cur.read_u8()?;
    match tag {
        b'Y' => Ok(FbxProp::I16(cur.read_i16()?)),
        b'C' => Ok(FbxProp::Bool(cur.read_u8()? != 0)),
        b'I' => Ok(FbxProp::I32(cur.read_i32()?)),
        b'F' => Ok(FbxProp::F32(cur.read_f32()?)),
        b'D' => Ok(FbxProp::F64(cur.read_f64()?)),
        b'L' => Ok(FbxProp::I64(cur.read_i64()?)),
        b'S' => {
            let len = cur.read_u32()? as usize;
            let bytes = cur.read_bytes(len)?;
            Ok(FbxProp::Str(String::from_utf8_lossy(bytes).into_owned()))
        }
        b'R' => {
            let len = cur.read_u32()? as usize;
            let _ = cur.read_bytes(len)?;
            Ok(FbxProp::Raw)
        }
        b'f' => {
            let (count, raw) = read_fbx_array_raw(cur, 4)?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let o = i * 4;
                out.push(f32::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                ]));
            }
            Ok(FbxProp::F32Array(out))
        }
        b'd' => {
            let (count, raw) = read_fbx_array_raw(cur, 8)?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let o = i * 8;
                out.push(f64::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                    raw[o + 4],
                    raw[o + 5],
                    raw[o + 6],
                    raw[o + 7],
                ]));
            }
            Ok(FbxProp::F64Array(out))
        }
        b'i' => {
            let (count, raw) = read_fbx_array_raw(cur, 4)?;
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                let o = i * 4;
                out.push(i32::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                ]));
            }
            Ok(FbxProp::I32Array(out))
        }
        b'l' => {
            let _ = read_fbx_array_raw(cur, 8)?;
            Ok(FbxProp::I64Array)
        }
        b'b' => {
            let _ = read_fbx_array_raw(cur, 1)?;
            Ok(FbxProp::BoolArray)
        }
        other => Err(ProcgenError::FbxParse(format!(
            "unknown FBX property tag 0x{other:02X}"
        ))),
    }
}

fn read_fbx_node(
    cur: &mut Cursor<'_>,
    version: u32,
    depth: usize,
) -> Result<Option<FbxNode>, ProcgenError> {
    if depth > 64 {
        return Err(ProcgenError::FbxParse(
            "FBX nesting depth exceeded 64".into(),
        ));
    }
    let sentinel_size = if version >= 7500 { 25 } else { 13 };
    if cur.pos + sentinel_size > cur.data.len() {
        return Ok(None);
    }
    let (end_offset, num_props, _prop_list_len) = if version >= 7500 {
        (
            cur.read_u64()? as usize,
            cur.read_u64()? as usize,
            cur.read_u64()? as usize,
        )
    } else {
        (
            cur.read_u32()? as usize,
            cur.read_u32()? as usize,
            cur.read_u32()? as usize,
        )
    };
    let name_len = cur.read_u8()? as usize;
    if end_offset == 0 {
        return Ok(None);
    }
    if end_offset > cur.data.len() || end_offset < cur.pos + name_len {
        return Err(ProcgenError::FbxParse(format!(
            "invalid FBX node end_offset={end_offset} at pos={}",
            cur.pos
        )));
    }
    let name = String::from_utf8_lossy(cur.read_bytes(name_len)?).into_owned();
    let mut props = Vec::with_capacity(num_props.min(64));
    for _ in 0..num_props {
        props.push(read_fbx_prop(cur)?);
    }
    let mut children = Vec::new();
    while cur.pos + sentinel_size <= end_offset {
        match read_fbx_node(cur, version, depth + 1)? {
            Some(child) => children.push(child),
            None => break,
        }
    }
    cur.pos = end_offset;
    Ok(Some(FbxNode {
        name,
        props,
        children,
    }))
}

#[derive(Debug, Default)]
struct RawGeometry {
    vertices: Vec<f32>,
    poly_indices: Vec<i32>,
    normals: Vec<f32>,
    uvs: Vec<f32>,
}

fn prop_to_f64(p: &FbxProp) -> Option<f64> {
    match p {
        FbxProp::F64(v) => Some(*v),
        FbxProp::F32(v) => Some(f64::from(*v)),
        FbxProp::I32(v) => Some(f64::from(*v)),
        FbxProp::I64(v) => Some(*v as f64),
        FbxProp::I16(v) => Some(f64::from(*v)),
        FbxProp::Bool(v) => Some(if *v { 1.0 } else { 0.0 }),
        FbxProp::Str(_)
        | FbxProp::Raw
        | FbxProp::F32Array(_)
        | FbxProp::F64Array(_)
        | FbxProp::I32Array(_)
        | FbxProp::I64Array
        | FbxProp::BoolArray => None,
    }
}

fn prop_as_f32_vec(p: &FbxProp) -> Option<Vec<f32>> {
    match p {
        FbxProp::F32Array(v) => Some(v.clone()),
        FbxProp::F64Array(v) => Some(v.iter().map(|&x| x as f32).collect()),
        _ => None,
    }
}

fn parse_binary_fbx(
    bytes: &[u8],
) -> Result<(u32, Vec<RawGeometry>, [f32; 4], [f32; 3], f32), ProcgenError> {
    if bytes.len() < 27 {
        return Err(ProcgenError::FbxParse("binary FBX header truncated".into()));
    }
    let mut cur = Cursor::new(bytes);
    let _ = cur.read_bytes(23)?;
    let version = cur.read_u32()?;
    let mut roots = Vec::new();
    while let Some(node) = read_fbx_node(&mut cur, version, 0)? {
        roots.push(node);
    }

    let mut geoms = Vec::new();
    let mut base_color = [0.82_f32, 0.84, 0.88, 1.0];
    let mut emissive = [0.0_f32; 3];
    let mut emissive_strength = 0.0_f32;

    if let Some(objects) = roots.iter().find(|n| n.name == "Objects") {
        for obj in &objects.children {
            if obj.name == "Geometry" {
                let mut g = RawGeometry::default();
                for ch in &obj.children {
                    match ch.name.as_str() {
                        "Vertices" => {
                            if let Some(p) = ch.props.first()
                                && let Some(v) = prop_as_f32_vec(p)
                            {
                                g.vertices = v;
                            }
                        }
                        "PolygonVertexIndex" => {
                            if let Some(FbxProp::I32Array(idx)) = ch.props.first() {
                                g.poly_indices = idx.clone();
                            }
                        }
                        "LayerElementNormal" => {
                            if let Some(n) = ch.children.iter().find(|c| c.name == "Normals")
                                && let Some(p) = n.props.first()
                                && let Some(v) = prop_as_f32_vec(p)
                            {
                                g.normals = v;
                            }
                        }
                        "LayerElementUV" => {
                            if let Some(u) = ch.children.iter().find(|c| c.name == "UV")
                                && let Some(p) = u.props.first()
                                && let Some(v) = prop_as_f32_vec(p)
                            {
                                g.uvs = v;
                            }
                        }
                        _ => {}
                    }
                }
                if !g.vertices.is_empty() && !g.poly_indices.is_empty() {
                    geoms.push(g);
                }
            } else if obj.name == "Material"
                && let Some(p70) = obj.children.iter().find(|c| c.name == "Properties70")
            {
                for p in &p70.children {
                    if p.name != "P" {
                        continue;
                    }
                    let Some(FbxProp::Str(prop_name)) = p.props.first() else {
                        continue;
                    };
                    if prop_name == "DiffuseColor" && p.props.len() >= 7 {
                        let r = prop_to_f64(&p.props[4]).unwrap_or(0.82) as f32;
                        let g = prop_to_f64(&p.props[5]).unwrap_or(0.84) as f32;
                        let b = prop_to_f64(&p.props[6]).unwrap_or(0.88) as f32;
                        base_color = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0];
                    } else if prop_name == "EmissiveColor" && p.props.len() >= 7 {
                        let r = prop_to_f64(&p.props[4]).unwrap_or(0.0) as f32;
                        let g = prop_to_f64(&p.props[5]).unwrap_or(0.0) as f32;
                        let b = prop_to_f64(&p.props[6]).unwrap_or(0.0) as f32;
                        emissive = [r.max(0.0), g.max(0.0), b.max(0.0)];
                    } else if prop_name == "EmissiveFactor" && p.props.len() >= 5 {
                        emissive_strength = prop_to_f64(&p.props[4]).unwrap_or(0.0).max(0.0) as f32;
                    }
                }
            }
        }
    }

    if geoms.is_empty() {
        return Err(ProcgenError::FbxParse(
            "binary FBX contains no Geometry Vertices/PolygonVertexIndex data".into(),
        ));
    }
    Ok((version, geoms, base_color, emissive, emissive_strength))
}

fn extract_ascii_array_block(text: &str, keyword: &str) -> Option<String> {
    let idx = text.find(keyword)?;
    let rest = &text[idx + keyword.len()..];
    let a_pos = rest.find("a:")?;
    let after_a = &rest[a_pos + 2..];
    let end = after_a.find('}')?;
    Some(after_a[..end].to_string())
}

fn parse_ascii_f32s(block: &str) -> Vec<f32> {
    block
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<f32>().ok())
        .collect()
}

fn parse_ascii_i32s(block: &str) -> Vec<i32> {
    block
        .split(|c: char| c == ',' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<i32>().ok())
        .collect()
}

fn parse_ascii_fbx(
    text: &str,
) -> Result<(u32, Vec<RawGeometry>, [f32; 4], [f32; 3], f32), ProcgenError> {
    let mut version = 7400u32;
    if let Some(vp) = text.find("FBXVersion:") {
        let num: String = text[vp + 11..]
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        if let Ok(v) = num.parse::<u32>() {
            version = v;
        }
    }
    let Some(verts_blk) = extract_ascii_array_block(text, "Vertices:") else {
        return Err(ProcgenError::FbxParse(
            "ASCII FBX missing Vertices block".into(),
        ));
    };
    let Some(idx_blk) = extract_ascii_array_block(text, "PolygonVertexIndex:") else {
        return Err(ProcgenError::FbxParse(
            "ASCII FBX missing PolygonVertexIndex block".into(),
        ));
    };
    let vertices = parse_ascii_f32s(&verts_blk);
    let poly_indices = parse_ascii_i32s(&idx_blk);
    if vertices.len() < 9 || poly_indices.len() < 3 {
        return Err(ProcgenError::FbxParse(
            "ASCII FBX geometry has fewer than 3 vertices or indices".into(),
        ));
    }
    let normals = extract_ascii_array_block(text, "Normals:")
        .map(|b| parse_ascii_f32s(&b))
        .unwrap_or_default();
    let uvs = extract_ascii_array_block(text, "UV:")
        .map(|b| parse_ascii_f32s(&b))
        .unwrap_or_default();

    let mut base_color = [0.82_f32, 0.84, 0.88, 1.0];
    for line in text.lines() {
        let t = line.trim();
        if t.contains("\"DiffuseColor\"") {
            let parts: Vec<&str> = t.split(',').collect();
            if parts.len() >= 7
                && let (Ok(r), Ok(g), Ok(b)) = (
                    parts[4].trim().parse::<f32>(),
                    parts[5].trim().parse::<f32>(),
                    parts[6].trim().parse::<f32>(),
                )
            {
                base_color = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0];
            }
        }
    }

    Ok((
        version,
        vec![RawGeometry {
            vertices,
            poly_indices,
            normals,
            uvs,
        }],
        base_color,
        [0.0; 3],
        0.0,
    ))
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn build_glb(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    base_color: [f32; 4],
    emissive: [f32; 3],
    emissive_strength: f32,
) -> Result<(Vec<u8>, [f32; 3], [f32; 3]), ProcgenError> {
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in positions {
        for c in 0..3 {
            min_p[c] = min_p[c].min(p[c]);
            max_p[c] = max_p[c].max(p[c]);
        }
    }

    let mut bin = Vec::new();
    let push_padded = |buf: &mut Vec<u8>, data: &[u8]| -> (usize, usize) {
        let off = buf.len();
        buf.extend_from_slice(data);
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        (off, data.len())
    };

    let mut pos_bytes = Vec::with_capacity(positions.len() * 12);
    for p in positions {
        for v in p {
            pos_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let (pos_off, pos_len) = push_padded(&mut bin, &pos_bytes);

    let mut nrm_bytes = Vec::with_capacity(normals.len() * 12);
    for n in normals {
        for v in n {
            nrm_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let (nrm_off, nrm_len) = push_padded(&mut bin, &nrm_bytes);

    let mut uv_bytes = Vec::with_capacity(uvs.len() * 8);
    for uv in uvs {
        for v in uv {
            uv_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let (uv_off, uv_len) = push_padded(&mut bin, &uv_bytes);

    let mut idx_bytes = Vec::with_capacity(indices.len() * 4);
    for i in indices {
        idx_bytes.extend_from_slice(&i.to_le_bytes());
    }
    let (idx_off, idx_len) = push_padded(&mut bin, &idx_bytes);

    let has_em = emissive_strength > 0.0 && emissive.iter().any(|&v| v > 0.0);
    let mut mat = json!({
        "name": "FbxMaterial",
        "pbrMetallicRoughness": {
            "baseColorFactor": base_color,
            "metallicFactor": 0.1,
            "roughnessFactor": 0.6
        }
    });
    if has_em {
        mat["emissiveFactor"] = json!(emissive);
        mat["extensions"] = json!({
            "KHR_materials_emissive_strength": {
                "emissiveStrength": emissive_strength
            }
        });
    }

    let mut gltf = json!({
        "asset": { "version": "2.0", "generator": "zulvox-fbx-native" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [mat],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3,
                "material": 0,
                "mode": MODE_TRIANGLES
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": TARGET_ARRAY_BUFFER },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len, "target": TARGET_ARRAY_BUFFER },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len, "target": TARGET_ARRAY_BUFFER },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": TARGET_ELEMENT_ARRAY_BUFFER }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": COMPONENT_FLOAT, "count": positions.len(), "type": "VEC3", "min": min_p, "max": max_p },
            { "bufferView": 1, "componentType": COMPONENT_FLOAT, "count": normals.len(), "type": "VEC3" },
            { "bufferView": 2, "componentType": COMPONENT_FLOAT, "count": uvs.len(), "type": "VEC2" },
            { "bufferView": 3, "componentType": COMPONENT_UNSIGNED_INT, "count": indices.len(), "type": "SCALAR" }
        ]
    });
    if has_em {
        gltf["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }

    let mut json_bytes = serde_json::to_vec(&gltf)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok((out, min_p, max_p))
}

/// Converts raw binary or ASCII `.fbx` bytes into a self-contained glTF 2.0 `.glb`.
pub fn convert_fbx_bytes_to_glb(
    bytes: &[u8],
    opts: FbxImportOptions,
) -> Result<FbxImportReport, ProcgenError> {
    let is_binary = bytes.len() >= FBX_BINARY_MAGIC.len()
        && &bytes[..FBX_BINARY_MAGIC.len()] == FBX_BINARY_MAGIC;
    let (fbx_format, fbx_version, geoms, base_color, emissive, emissive_strength) = if is_binary {
        let (v, g, bc, em, es) = parse_binary_fbx(bytes)?;
        ("binary-fbx", v, g, bc, em, es)
    } else {
        let text = std::str::from_utf8(bytes).map_err(|_| {
            ProcgenError::FbxParse("FBX is neither valid binary FBX nor UTF-8 ASCII FBX".into())
        })?;
        let (v, g, bc, em, es) = parse_ascii_fbx(text)?;
        ("ascii-fbx", v, g, bc, em, es)
    };

    let scale = if opts.scale.is_finite() && opts.scale > 0.0 {
        opts.scale
    } else {
        1.0
    };

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for geom in geoms {
        let v_count = geom.vertices.len() / 3;
        if v_count == 0 {
            continue;
        }
        let base_v = positions.len() as u32;
        for vi in 0..v_count {
            let p = [
                geom.vertices[vi * 3] * scale,
                geom.vertices[vi * 3 + 1] * scale,
                geom.vertices[vi * 3 + 2] * scale,
            ];
            positions.push(p);
            if geom.normals.len() == v_count * 3 {
                normals.push(normalize3([
                    geom.normals[vi * 3],
                    geom.normals[vi * 3 + 1],
                    geom.normals[vi * 3 + 2],
                ]));
            } else {
                normals.push([0.0, 0.0, 0.0]);
            }
            if geom.uvs.len() == v_count * 2 {
                uvs.push([geom.uvs[vi * 2], 1.0 - geom.uvs[vi * 2 + 1]]);
            } else {
                uvs.push([0.0, 0.0]);
            }
        }
        let need_normals = geom.normals.len() != v_count * 3;
        let mut poly: Vec<u32> = Vec::new();
        for &raw_idx in &geom.poly_indices {
            let (idx, end_poly) = if raw_idx < 0 {
                ((!raw_idx) as usize, true)
            } else {
                (raw_idx as usize, false)
            };
            if idx < v_count {
                poly.push(base_v + idx as u32);
            }
            if end_poly {
                if poly.len() >= 3 {
                    for i in 1..(poly.len() - 1) {
                        let (i0, i1, i2) = (poly[0], poly[i], poly[i + 1]);
                        indices.extend_from_slice(&[i0, i1, i2]);
                        if need_normals {
                            let a = positions[i0 as usize];
                            let b = positions[i1 as usize];
                            let c = positions[i2 as usize];
                            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                            let fnrm = [
                                ab[1] * ac[2] - ab[2] * ac[1],
                                ab[2] * ac[0] - ab[0] * ac[2],
                                ab[0] * ac[1] - ab[1] * ac[0],
                            ];
                            for vi in [i0 as usize, i1 as usize, i2 as usize] {
                                normals[vi][0] += fnrm[0];
                                normals[vi][1] += fnrm[1];
                                normals[vi][2] += fnrm[2];
                            }
                        }
                    }
                }
                poly.clear();
            }
        }
        if need_normals {
            for n in &mut normals[base_v as usize..] {
                *n = normalize3(*n);
            }
        }
    }

    if positions.is_empty() || indices.is_empty() {
        return Err(ProcgenError::FbxParse(
            "FBX produced zero triangles after triangulation".into(),
        ));
    }

    if opts.ground_y || opts.center_xz {
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for p in &positions {
            for c in 0..3 {
                min_p[c] = min_p[c].min(p[c]);
                max_p[c] = max_p[c].max(p[c]);
            }
        }
        let off_x = if opts.center_xz {
            -0.5 * (min_p[0] + max_p[0])
        } else {
            0.0
        };
        let off_y = if opts.ground_y { -min_p[1] } else { 0.0 };
        let off_z = if opts.center_xz {
            -0.5 * (min_p[2] + max_p[2])
        } else {
            0.0
        };
        for p in &mut positions {
            p[0] += off_x;
            p[1] += off_y;
            p[2] += off_z;
        }
    }

    let (glb_bytes, bounds_min, bounds_max) = build_glb(
        &positions,
        &normals,
        &uvs,
        &indices,
        base_color,
        emissive,
        emissive_strength,
    )?;

    Ok(FbxImportReport {
        glb_bytes,
        fbx_format,
        fbx_version,
        vertex_count: positions.len(),
        triangle_count: indices.len() / 3,
        material_count: 1,
        bounds_min,
        bounds_max,
    })
}

/// Reads an `.fbx` file from disk and converts it into a self-contained `.glb`.
pub fn convert_fbx_file_to_glb(
    path: &Path,
    opts: FbxImportOptions,
) -> Result<FbxImportReport, ProcgenError> {
    let bytes = std::fs::read(path).map_err(|source| ProcgenError::Io {
        path: path.display().to_string(),
        source,
    })?;
    convert_fbx_bytes_to_glb(&bytes, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    fn write_bin_node(out: &mut Vec<u8>, name: &str, props: &[Vec<u8>], children: &[u8]) {
        let mut prop_bytes = Vec::new();
        for p in props {
            prop_bytes.extend_from_slice(p);
        }
        let header_len = 13 + name.len();
        let body_len = prop_bytes.len() + children.len() + if children.is_empty() { 0 } else { 13 };
        let end_off = (out.len() + header_len + body_len) as u32;
        out.extend_from_slice(&end_off.to_le_bytes());
        out.extend_from_slice(&(props.len() as u32).to_le_bytes());
        out.extend_from_slice(&(prop_bytes.len() as u32).to_le_bytes());
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&prop_bytes);
        if !children.is_empty() {
            out.extend_from_slice(children);
            out.extend_from_slice(&[0u8; 13]);
        }
    }

    fn prop_zlib_f64_array(vals: &[f64]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw).unwrap();
        let comp = enc.finish().unwrap();
        let mut p = vec![b'd'];
        p.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes()); // zlib
        p.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        p.extend_from_slice(&comp);
        p
    }

    fn prop_i32_array(vals: &[i32]) -> Vec<u8> {
        let mut p = vec![b'i'];
        p.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes());
        p.extend_from_slice(&((vals.len() * 4) as u32).to_le_bytes());
        for v in vals {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p
    }

    fn prop_str(s: &str) -> Vec<u8> {
        let mut p = vec![b'S'];
        p.extend_from_slice(&(s.len() as u32).to_le_bytes());
        p.extend_from_slice(s.as_bytes());
        p
    }

    fn prop_f64(v: f64) -> Vec<u8> {
        let mut p = vec![b'D'];
        p.extend_from_slice(&v.to_le_bytes());
        p
    }

    pub(crate) fn build_test_binary_fbx_quad() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(FBX_BINARY_MAGIC);
        out.extend_from_slice(&[0x1A, 0x00]);
        out.extend_from_slice(&7400u32.to_le_bytes());

        // Relative offsets inside nested nodes work cleanly by writing children at their final offsets.
        let objects_start = out.len();
        let _ = objects_start;
        let mut objects_children = Vec::new();
        let mut geom_children = Vec::new();
        let verts =
            prop_zlib_f64_array(&[-1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 3.0, 0.0, -1.0, 3.0, 0.0]);
        let poly = prop_i32_array(&[0, 1, 2, -4]); // quad with negated end index (-4 => ~(-4) == 3)
        // Build via fixed-offset helper by using a relative base offset!
        let write_at =
            |buf: &mut Vec<u8>, base: usize, name: &str, props: &[Vec<u8>], ch: &[u8]| {
                let mut pb = Vec::new();
                for p in props {
                    pb.extend_from_slice(p);
                }
                let end_off = (base
                    + buf.len()
                    + 13
                    + name.len()
                    + pb.len()
                    + ch.len()
                    + if ch.is_empty() { 0 } else { 13 }) as u32;
                buf.extend_from_slice(&end_off.to_le_bytes());
                buf.extend_from_slice(&(props.len() as u32).to_le_bytes());
                buf.extend_from_slice(&(pb.len() as u32).to_le_bytes());
                buf.push(name.len() as u8);
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&pb);
                if !ch.is_empty() {
                    buf.extend_from_slice(ch);
                    buf.extend_from_slice(&[0u8; 13]);
                }
            };

        let obj_hdr = 13 + "Objects".len();
        let geom_base = out.len() + obj_hdr;
        let geom_hdr = 13 + "Geometry".len();
        let gch_base = geom_base + geom_hdr;
        write_at(&mut geom_children, gch_base, "Vertices", &[verts], &[]);
        write_at(
            &mut geom_children,
            gch_base,
            "PolygonVertexIndex",
            &[poly],
            &[],
        );
        write_at(
            &mut objects_children,
            geom_base,
            "Geometry",
            &[],
            &geom_children,
        );

        let mat_base = geom_base + objects_children.len();
        let mut p70_children = Vec::new();
        let p70_base = mat_base + 13 + "Material".len() + 13 + "Properties70".len();
        write_at(
            &mut p70_children,
            p70_base,
            "P",
            &[
                prop_str("DiffuseColor"),
                prop_str("Color"),
                prop_str(""),
                prop_str("A"),
                prop_f64(0.2),
                prop_f64(0.75),
                prop_f64(0.45),
            ],
            &[],
        );
        let mut mat_children = Vec::new();
        let mat_ch_base = mat_base + 13 + "Material".len();
        write_at(
            &mut mat_children,
            mat_ch_base,
            "Properties70",
            &[],
            &p70_children,
        );
        write_at(
            &mut objects_children,
            geom_base,
            "Material",
            &[],
            &mat_children,
        );

        write_bin_node(&mut out, "Objects", &[], &objects_children);
        out.extend_from_slice(&[0u8; 13]);
        out
    }

    #[test]
    fn converts_zlib_binary_and_ascii_fbx_to_glb() {
        let bin_fbx = build_test_binary_fbx_quad();
        let rep = convert_fbx_bytes_to_glb(
            &bin_fbx,
            FbxImportOptions {
                scale: 1.0,
                ground_y: true,
                center_xz: true,
            },
        )
        .expect("binary FBX converts");
        assert_eq!(rep.fbx_format, "binary-fbx");
        assert_eq!(rep.fbx_version, 7400);
        assert_eq!(rep.vertex_count, 4);
        assert_eq!(rep.triangle_count, 2);
        assert!((rep.bounds_min[1] - 0.0).abs() < 1e-4);
        assert_eq!(&rep.glb_bytes[0..4], b"glTF");

        let ascii = r#"
; FBX 7.4.0 project file
FBXHeaderExtension:  {
    FBXVersion: 7400
}
Objects:  {
    Geometry: 1, "Geometry::Quad", "Mesh" {
        Vertices: *12 {
            a: -1,2,0, 1,2,0, 1,4,0, -1,4,0
        }
        PolygonVertexIndex: *4 {
            a: 0,1,2,-4
        }
    }
    Material: 2, "Material::Gold", "" {
        Properties70:  {
            P: "DiffuseColor", "Color", "", "A",0.9,0.7,0.2
        }
    }
}
"#;
        let rep_a = convert_fbx_bytes_to_glb(
            ascii.as_bytes(),
            FbxImportOptions {
                ground_y: true,
                ..Default::default()
            },
        )
        .expect("ASCII FBX converts");
        assert_eq!(rep_a.fbx_format, "ascii-fbx");
        assert_eq!(rep_a.triangle_count, 2);
        assert!((rep_a.bounds_min[1] - 0.0).abs() < 1e-4);
        assert_eq!(&rep_a.glb_bytes[0..4], b"glTF");
    }
}
