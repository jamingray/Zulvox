//! Pure-Rust glTF 2.0 / GLB skinned mesh, skeleton, and animation clip loader.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::Path;

use glam::{Mat4, Vec3};
use gltf::animation::Interpolation;
use gltf::animation::util::ReadOutputs;
use gltf::mesh::Mode;
use serde::{Deserialize, Serialize};

use crate::AnimError;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const MAX_JSON_PROBE_BYTES: usize = 32 * 1024 * 1024;

/// A single skinned mesh vertex with up to 4 bone influences.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinnedVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

/// Skeleton joint metadata and rest transform in glTF local coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointDef {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_translation: [f32; 3],
    /// Quaternion in `[x, y, z, w]` order.
    pub rest_rotation: [f32; 4],
    pub rest_scale: [f32; 3],
    /// Column-major 4x4 inverse bind matrix matching `glam::Mat4::to_cols_array_2d()`.
    pub inverse_bind: [[f32; 4]; 4],
}

/// Animated transform channel path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelPath {
    Translation,
    Rotation,
    Scale,
}

/// Keyframe interpolation mode for an [`AnimChannel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChannelInterpolation {
    #[default]
    Linear,
    Step,
    CubicSpline,
}

/// Single keyframe track targeting one joint index and transform path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimChannel {
    pub joint_idx: usize,
    pub path: ChannelPath,
    pub times: Vec<f32>,
    /// Keyframe values: `[x, y, z, 0.0]` for translation/scale, `[x, y, z, w]` for rotation.
    pub values: Vec<[f32; 4]>,
    pub step: bool,
    #[serde(default)]
    pub interpolation: ChannelInterpolation,
    /// Incoming tangents (`a_k`) for glTF 2.0 `CUBICSPLINE` channels, aligned with `times`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub in_tangents: Vec<[f32; 4]>,
    /// Outgoing tangents (`b_k`) for glTF 2.0 `CUBICSPLINE` channels, aligned with `times`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub out_tangents: Vec<[f32; 4]>,
}

/// Named animation clip composed of joint transform channels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub duration_s: f32,
    pub channels: Vec<AnimChannel>,
}

fn default_emissive_strength() -> f32 {
    1.0
}

fn default_alpha_cutoff() -> f32 {
    0.5
}

fn default_ior() -> f32 {
    1.5
}

/// Embedded RGBA8 image decoded from a skinned glTF/GLB asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedTexture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Per-primitive material slice inside a skinned mesh index buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinnedSubMesh {
    pub first_index: u32,
    pub index_count: u32,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub emissive_factor: [f32; 3],
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    #[serde(default)]
    pub alpha_mode: u8,
    #[serde(default = "default_alpha_cutoff")]
    pub alpha_cutoff: f32,
    #[serde(default)]
    pub double_sided: bool,
    #[serde(default)]
    pub transmission: f32,
    #[serde(default = "default_ior")]
    pub ior: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub albedo_tex: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_tex: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mr_tex: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_tex: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_tex: Option<usize>,
}

/// Loaded skinned character mesh, skeleton hierarchy, clips, and primary PBR parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinnedAsset {
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
    pub joints: Vec<JointDef>,
    pub clips: BTreeMap<String, AnimationClip>,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    #[serde(default)]
    pub emissive_factor: [f32; 3],
    #[serde(default = "default_emissive_strength")]
    pub emissive_strength: f32,
    #[serde(default)]
    pub textures: Vec<EmbeddedTexture>,
    #[serde(default)]
    pub submeshes: Vec<SkinnedSubMesh>,
}

/// Diagnostic report returned alongside a loaded [`SkinnedAsset`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinnedAssetLoadReport {
    pub asset: SkinnedAsset,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub morph_target_channels: usize,
    #[serde(default)]
    pub cubic_spline_channels: usize,
    #[serde(default)]
    pub unmapped_node_channels: usize,
}
#[derive(Deserialize)]
struct SkinProbe {
    skins: Option<Vec<serde::de::IgnoredAny>>,
}

/// Fast header-only check reporting whether a `.gltf` or `.glb` file defines at least one skin.
pub fn is_skinned_gltf(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0u8; 12];
    let Ok(n) = file.read(&mut header) else {
        return false;
    };
    if n == 12 {
        let magic = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let version = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        if magic == GLB_MAGIC && version == GLB_VERSION_2 {
            let mut chunk_hdr = [0u8; 8];
            if file.read_exact(&mut chunk_hdr).is_err() {
                return false;
            }
            let chunk_len =
                u32::from_le_bytes([chunk_hdr[0], chunk_hdr[1], chunk_hdr[2], chunk_hdr[3]])
                    as usize;
            let chunk_type =
                u32::from_le_bytes([chunk_hdr[4], chunk_hdr[5], chunk_hdr[6], chunk_hdr[7]]);
            if chunk_type != GLB_CHUNK_JSON || chunk_len == 0 || chunk_len > MAX_JSON_PROBE_BYTES {
                return false;
            }
            let mut json_buf = vec![0u8; chunk_len];
            if file.read_exact(&mut json_buf).is_err() {
                return false;
            }
            return serde_json::from_slice::<SkinProbe>(&json_buf)
                .ok()
                .and_then(|p| p.skins)
                .is_some_and(|s| !s.is_empty());
        }
    }

    let mut rest = Vec::with_capacity(1024);
    rest.extend_from_slice(&header[..n]);
    if file.read_to_end(&mut rest).is_err() || rest.len() > MAX_JSON_PROBE_BYTES {
        return false;
    }
    serde_json::from_slice::<SkinProbe>(&rest)
        .ok()
        .and_then(|p| p.skins)
        .is_some_and(|s| !s.is_empty())
}

fn convert_gltf_image_to_rgba(img: &gltf::image::Data) -> EmbeddedTexture {
    let w = img.width;
    let h = img.height;
    let px = (w as usize).saturating_mul(h as usize);
    let mut rgba = Vec::with_capacity(px * 4);
    match img.format {
        gltf::image::Format::R8G8B8A8 => {
            rgba.extend_from_slice(&img.pixels);
        }
        gltf::image::Format::R8G8B8 => {
            for c in img.pixels.chunks_exact(3) {
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        gltf::image::Format::R8G8 => {
            for c in img.pixels.chunks_exact(2) {
                rgba.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
        }
        gltf::image::Format::R8 => {
            for &v in &img.pixels {
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        gltf::image::Format::R16G16B16A16 => {
            for c in img.pixels.chunks_exact(8) {
                rgba.extend_from_slice(&[c[1], c[3], c[5], c[7]]);
            }
        }
        gltf::image::Format::R16G16B16 => {
            for c in img.pixels.chunks_exact(6) {
                rgba.extend_from_slice(&[c[1], c[3], c[5], 255]);
            }
        }
        gltf::image::Format::R16G16 => {
            for c in img.pixels.chunks_exact(4) {
                rgba.extend_from_slice(&[c[1], c[1], c[1], c[3]]);
            }
        }
        gltf::image::Format::R16 => {
            for c in img.pixels.chunks_exact(2) {
                rgba.extend_from_slice(&[c[1], c[1], c[1], 255]);
            }
        }
        gltf::image::Format::R32G32B32FLOAT => {
            for c in img.pixels.chunks_exact(12) {
                let r =
                    (f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(0.0, 1.0) * 255.0) as u8;
                let g =
                    (f32::from_le_bytes([c[4], c[5], c[6], c[7]]).clamp(0.0, 1.0) * 255.0) as u8;
                let b =
                    (f32::from_le_bytes([c[8], c[9], c[10], c[11]]).clamp(0.0, 1.0) * 255.0) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        gltf::image::Format::R32G32B32A32FLOAT => {
            for c in img.pixels.chunks_exact(16) {
                let r =
                    (f32::from_le_bytes([c[0], c[1], c[2], c[3]]).clamp(0.0, 1.0) * 255.0) as u8;
                let g =
                    (f32::from_le_bytes([c[4], c[5], c[6], c[7]]).clamp(0.0, 1.0) * 255.0) as u8;
                let b =
                    (f32::from_le_bytes([c[8], c[9], c[10], c[11]]).clamp(0.0, 1.0) * 255.0) as u8;
                let a = (f32::from_le_bytes([c[12], c[13], c[14], c[15]]).clamp(0.0, 1.0) * 255.0)
                    as u8;
                rgba.extend_from_slice(&[r, g, b, a]);
            }
        }
    }
    rgba.resize(px * 4, 255);
    EmbeddedTexture {
        width: w,
        height: h,
        rgba,
    }
}

/// Loads a skinned glTF/GLB asset from disk using `gltf::import`.
pub fn load_skinned_gltf(path: &Path) -> Result<SkinnedAsset, AnimError> {
    Ok(load_skinned_gltf_with_report(path)?.asset)
}

/// Loads a skinned glTF/GLB asset from disk along with fidelity/feature warnings.
pub fn load_skinned_gltf_with_report(path: &Path) -> Result<SkinnedAssetLoadReport, AnimError> {
    let (doc, buffers, images) = gltf::import(path)?;
    parse_document(&doc, &buffers, &images)
}

/// Loads a skinned GLB asset from in-memory bytes using `gltf::import_slice`.
pub fn load_skinned_glb_bytes(bytes: &[u8]) -> Result<SkinnedAsset, AnimError> {
    Ok(load_skinned_glb_bytes_with_report(bytes)?.asset)
}

/// Loads a skinned GLB asset from in-memory bytes along with fidelity/feature warnings.
pub fn load_skinned_glb_bytes_with_report(
    bytes: &[u8],
) -> Result<SkinnedAssetLoadReport, AnimError> {
    let (doc, buffers, images) = gltf::import_slice(bytes)?;
    parse_document(&doc, &buffers, &images)
}

fn normalize_weights(raw: [f32; 4]) -> [f32; 4] {
    let mut w = raw.map(|v| if v.is_finite() && v > 0.0 { v } else { 0.0 });
    let sum = w[0] + w[1] + w[2] + w[3];
    if sum > 1e-6 {
        let inv = 1.0 / sum;
        for c in &mut w {
            *c *= inv;
        }
        w
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

fn compute_flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let fnrm = (p1 - p0).cross(p2 - p0);
        accum[i0] += fnrm;
        accum[i1] += fnrm;
        accum[i2] += fnrm;
    }
    accum
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(Vec3::Y).to_array())
        .collect()
}

fn parse_document(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
) -> Result<SkinnedAssetLoadReport, AnimError> {
    let skin = doc.skins().next().ok_or(AnimError::NoSkin)?;

    let joint_nodes: Vec<gltf::Node<'_>> = skin.joints().collect();
    if joint_nodes.is_empty() {
        return Err(AnimError::NoSkin);
    }

    let mut joint_map: HashMap<usize, usize> = HashMap::with_capacity(joint_nodes.len());
    for (ji, node) in joint_nodes.iter().enumerate() {
        joint_map.insert(node.index(), ji);
    }

    let mut node_parent: HashMap<usize, usize> = HashMap::new();
    for node in doc.nodes() {
        for child in node.children() {
            node_parent.insert(child.index(), node.index());
        }
    }

    let inverse_binds: Vec<[[f32; 4]; 4]> = skin
        .reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()))
        .read_inverse_bind_matrices()
        .map(|iter| iter.collect())
        .unwrap_or_default();

    let mut joints = Vec::with_capacity(joint_nodes.len());
    for (ji, node) in joint_nodes.iter().enumerate() {
        let parent = node_parent
            .get(&node.index())
            .and_then(|p_node| joint_map.get(p_node).copied());
        let (rest_translation, rest_rotation, rest_scale) = node.transform().decomposed();
        let inverse_bind = inverse_binds
            .get(ji)
            .copied()
            .unwrap_or_else(|| Mat4::IDENTITY.to_cols_array_2d());
        joints.push(JointDef {
            name: node
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("joint_{ji}")),
            parent,
            rest_translation,
            rest_rotation,
            rest_scale,
            inverse_bind,
        });
    }

    let joint_count = joints.len();
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut base_color = [1.0, 1.0, 1.0, 1.0];
    let mut metallic = 0.0_f32;
    let mut roughness = 0.8_f32;
    let mut emissive_factor = [0.0_f32; 3];
    let mut emissive_strength = 1.0_f32;
    let mut captured_material = false;
    let textures: Vec<EmbeddedTexture> = images.iter().map(convert_gltf_image_to_rgba).collect();
    let mut submeshes: Vec<SkinnedSubMesh> = Vec::new();

    let skinned_meshes: Vec<gltf::Mesh<'_>> = doc
        .nodes()
        .filter(|n| n.skin().is_some_and(|s| s.index() == skin.index()))
        .filter_map(|n| n.mesh())
        .collect();
    let meshes_to_read: Vec<gltf::Mesh<'_>> = if skinned_meshes.is_empty() {
        doc.meshes().collect()
    } else {
        skinned_meshes
    };

    for mesh in meshes_to_read {
        for prim in mesh.primitives() {
            if prim.mode() != Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            if positions.is_empty() {
                continue;
            }

            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let prim_base_color = pbr.base_color_factor();
            let prim_metallic = pbr.metallic_factor();
            let prim_roughness = pbr.roughness_factor();
            let prim_emissive_factor = mat.emissive_factor();
            let prim_emissive_strength = mat
                .emissive_strength()
                .filter(|s| s.is_finite() && *s >= 0.0)
                .unwrap_or(1.0);
            let prim_normal_scale = mat.normal_texture().map(|n| n.scale()).unwrap_or(1.0);
            let prim_alpha_mode = match mat.alpha_mode() {
                gltf::material::AlphaMode::Opaque => 0u8,
                gltf::material::AlphaMode::Mask => 1u8,
                gltf::material::AlphaMode::Blend => 2u8,
            };
            let prim_alpha_cutoff = mat.alpha_cutoff().unwrap_or(0.5).clamp(0.0, 1.0);
            let prim_double_sided = mat.double_sided();
            let prim_transmission = mat
                .transmission()
                .map(|t| t.transmission_factor().clamp(0.0, 1.0))
                .unwrap_or(0.0);
            let prim_ior = mat.ior().unwrap_or(1.5).clamp(1.0, 3.0);
            let albedo_tex = pbr
                .base_color_texture()
                .map(|i| i.texture().source().index())
                .filter(|&idx| idx < textures.len());
            let normal_tex = mat
                .normal_texture()
                .map(|i| i.texture().source().index())
                .filter(|&idx| idx < textures.len());
            let mr_tex = pbr
                .metallic_roughness_texture()
                .map(|i| i.texture().source().index())
                .filter(|&idx| idx < textures.len());
            let emissive_tex = mat
                .emissive_texture()
                .map(|i| i.texture().source().index())
                .filter(|&idx| idx < textures.len());
            let ao_tex = mat
                .occlusion_texture()
                .map(|i| i.texture().source().index())
                .filter(|&idx| idx < textures.len());
            if !captured_material {
                base_color = prim_base_color;
                metallic = prim_metallic;
                roughness = prim_roughness;
                emissive_factor = prim_emissive_factor;
                emissive_strength = prim_emissive_strength;
                captured_material = true;
            }

            let prim_indices: Vec<u32> = reader
                .read_indices()
                .map(|r| r.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());
            if prim_indices.is_empty() {
                continue;
            }

            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| compute_flat_normals(&positions, &prim_indices));
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let colors: Vec<[f32; 4]> = reader
                .read_colors(0)
                .map(|c| c.into_rgba_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]);
            let raw_joints: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|j| j.into_u16().collect())
                .unwrap_or_else(|| vec![[0, 0, 0, 0]; positions.len()]);
            let raw_weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|w| w.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; positions.len()]);

            let base_vert = vertices.len() as u32;
            for (i, &pos) in positions.iter().enumerate() {
                let mut j = raw_joints.get(i).copied().unwrap_or([0, 0, 0, 0]);
                let w =
                    normalize_weights(raw_weights.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 0.0]));
                for k in 0..4 {
                    if (j[k] as usize) >= joint_count {
                        if w[k] > 0.0 {
                            return Err(AnimError::InvalidAsset(format!(
                                "vertex {i} references out-of-range joint {} (joint count {joint_count})",
                                j[k]
                            )));
                        }
                        j[k] = 0;
                    }
                }
                let n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                let n_unit = Vec3::from_array(n)
                    .try_normalize()
                    .unwrap_or(Vec3::Y)
                    .to_array();
                vertices.push(SkinnedVertex {
                    pos,
                    normal: n_unit,
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    color: colors.get(i).copied().unwrap_or([1.0, 1.0, 1.0, 1.0]),
                    joints: j,
                    weights: w,
                });
            }

            let first_index = indices.len() as u32;
            for idx in prim_indices {
                if (idx as usize) >= positions.len() {
                    return Err(AnimError::InvalidAsset(format!(
                        "triangle index {idx} out of range for primitive with {} vertices",
                        positions.len()
                    )));
                }
                indices.push(base_vert + idx);
            }
            let index_count = (indices.len() as u32).saturating_sub(first_index);
            if index_count > 0 {
                submeshes.push(SkinnedSubMesh {
                    first_index,
                    index_count,
                    base_color: prim_base_color,
                    metallic: prim_metallic,
                    roughness: prim_roughness,
                    normal_scale: prim_normal_scale,
                    emissive_factor: prim_emissive_factor,
                    emissive_strength: prim_emissive_strength,
                    alpha_mode: prim_alpha_mode,
                    alpha_cutoff: prim_alpha_cutoff,
                    double_sided: prim_double_sided,
                    transmission: prim_transmission,
                    ior: prim_ior,
                    albedo_tex,
                    normal_tex,
                    mr_tex,
                    emissive_tex,
                    ao_tex,
                });
            }
        }
    }

    if vertices.is_empty() || indices.is_empty() {
        return Err(AnimError::NoMesh);
    }

    let mut clips: BTreeMap<String, AnimationClip> = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut morph_target_channels = 0usize;
    let mut cubic_spline_channels = 0usize;
    let mut unmapped_node_channels = 0usize;

    for anim in doc.animations() {
        let base_name = anim
            .name()
            .map(str::to_string)
            .unwrap_or_else(|| format!("clip_{}", anim.index()));
        let name = if clips.contains_key(&base_name) {
            format!("{base_name}_{}", anim.index())
        } else {
            base_name
        };

        let mut duration_s = 0.0_f32;
        let mut channels = Vec::new();
        for ch in anim.channels() {
            if ch.target().property() == gltf::animation::Property::MorphTargetWeights {
                morph_target_channels += 1;
                warnings.push(format!(
                    "clip '{name}' contains unsupported MorphTargetWeights animation channel targeting node {} (skipped)",
                    ch.target().node().index()
                ));
                continue;
            }
            let Some(&joint_idx) = joint_map.get(&ch.target().node().index()) else {
                unmapped_node_channels += 1;
                continue;
            };
            let reader = ch.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            let Some(time_iter) = reader.read_inputs() else {
                continue;
            };
            let times: Vec<f32> = time_iter.collect();
            if times.is_empty() {
                continue;
            }
            let Some(outputs) = reader.read_outputs() else {
                continue;
            };
            let interp = ch.sampler().interpolation();
            let interpolation = match interp {
                Interpolation::Linear => ChannelInterpolation::Linear,
                Interpolation::Step => ChannelInterpolation::Step,
                Interpolation::CubicSpline => ChannelInterpolation::CubicSpline,
            };
            let step = interpolation == ChannelInterpolation::Step;
            let is_cubic = interpolation == ChannelInterpolation::CubicSpline;

            let (path, raw_values): (ChannelPath, Vec<[f32; 4]>) = match outputs {
                ReadOutputs::Translations(it) => (
                    ChannelPath::Translation,
                    it.map(|v| [v[0], v[1], v[2], 0.0]).collect(),
                ),
                ReadOutputs::Rotations(it) => (ChannelPath::Rotation, it.into_f32().collect()),
                ReadOutputs::Scales(it) => (
                    ChannelPath::Scale,
                    it.map(|v| [v[0], v[1], v[2], 0.0]).collect(),
                ),
                ReadOutputs::MorphTargetWeights(_) => {
                    morph_target_channels += 1;
                    warnings.push(format!(
                        "clip '{name}' contains unsupported MorphTargetWeights animation channel targeting node {} (skipped)",
                        ch.target().node().index()
                    ));
                    continue;
                }
            };

            let (values, in_tangents, out_tangents) =
                if is_cubic && raw_values.len() == times.len() * 3 {
                    cubic_spline_channels += 1;
                    let mut vals = Vec::with_capacity(times.len());
                    let mut ins = Vec::with_capacity(times.len());
                    let mut outs = Vec::with_capacity(times.len());
                    for chunk in raw_values.as_chunks::<3>().0 {
                        ins.push(chunk[0]);
                        vals.push(chunk[1]);
                        outs.push(chunk[2]);
                    }
                    (vals, ins, outs)
                } else {
                    (raw_values, Vec::new(), Vec::new())
                };

            if values.len() != times.len() {
                return Err(AnimError::InvalidAsset(format!(
                    "clip '{name}' channel for joint {joint_idx} has {} times vs {} values",
                    times.len(),
                    values.len()
                )));
            }

            let max_t = times.iter().copied().fold(0.0_f32, f32::max);
            duration_s = duration_s.max(max_t);
            channels.push(AnimChannel {
                joint_idx,
                path,
                times,
                values,
                step,
                interpolation,
                in_tangents,
                out_tangents,
            });
        }

        clips.insert(
            name.clone(),
            AnimationClip {
                name,
                duration_s,
                channels,
            },
        );
    }

    let asset = SkinnedAsset {
        vertices,
        indices,
        joints,
        clips,
        base_color,
        metallic,
        roughness,
        emissive_factor,
        emissive_strength,
        textures,
        submeshes,
    };

    Ok(SkinnedAssetLoadReport {
        asset,
        warnings,
        morph_target_channels,
        cubic_spline_channels,
        unmapped_node_channels,
    })
}
