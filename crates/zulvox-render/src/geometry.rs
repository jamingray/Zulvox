use std::f32::consts::{PI, TAU};
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use zulvox_contract::{ColliderComponent, ColliderShape, SpriteComponent, TilemapComponent};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct CpuMesh {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub emissive_factor: [f32; 3],
    pub emissive_strength: f32,
    pub texture_rgba: Option<(u32, u32, Vec<u8>)>,
    pub normal_rgba: Option<(u32, u32, Vec<u8>)>,
    pub metallic_roughness_rgba: Option<(u32, u32, Vec<u8>)>,
    pub emissive_rgba: Option<(u32, u32, Vec<u8>)>,
    pub ao_rgba: Option<(u32, u32, Vec<u8>)>,
}

impl CpuMesh {
    pub fn simple(
        vertices: Vec<Vertex3D>,
        indices: Vec<u32>,
        base_color: [f32; 4],
        metallic: f32,
        roughness: f32,
    ) -> Self {
        Self {
            vertices,
            indices,
            base_color,
            metallic,
            roughness,
            normal_scale: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            texture_rgba: None,
            normal_rgba: None,
            metallic_roughness_rgba: None,
            emissive_rgba: None,
            ao_rgba: None,
        }
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Parses `#RGB`, `#RRGGBB`, or `#RRGGBBAA` hex color into linear RGBA floats.
pub fn parse_hex_color_linear(hex_str: &str) -> [f32; 4] {
    let s = hex_str.trim().trim_start_matches('#');
    let parse_pair = |i: usize| -> Option<f32> {
        u8::from_str_radix(s.get(i..i + 2)?, 16)
            .ok()
            .map(|v| (v as f32) / 255.0)
    };
    let (r, g, b, a) = match s.len() {
        3 => {
            let expand = |i: usize| -> Option<f32> {
                let d = u8::from_str_radix(s.get(i..i + 1)?, 16).ok()?;
                Some(((d * 17) as f32) / 255.0)
            };
            (
                expand(0).unwrap_or(1.0),
                expand(1).unwrap_or(1.0),
                expand(2).unwrap_or(1.0),
                1.0,
            )
        }
        6 => (
            parse_pair(0).unwrap_or(1.0),
            parse_pair(2).unwrap_or(1.0),
            parse_pair(4).unwrap_or(1.0),
            1.0,
        ),
        8 => (
            parse_pair(0).unwrap_or(1.0),
            parse_pair(2).unwrap_or(1.0),
            parse_pair(4).unwrap_or(1.0),
            parse_pair(6).unwrap_or(1.0),
        ),
        _ => (1.0, 1.0, 1.0, 1.0),
    };
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), a]
}

/// Computes visual scale for `builtin:*` meshes so entities with colliders match physics extents.
pub fn collider_visual_scale(asset: &str, col: Option<&ColliderComponent>, scale: Vec3) -> Vec3 {
    let Some(col) = col else {
        return scale;
    };
    let is_unit = (scale - Vec3::ONE).length_squared() < 1e-4;
    if !is_unit {
        return scale;
    }
    match (asset, col.shape) {
        ("builtin:box", ColliderShape::Box) => {
            let s = col.size.unwrap_or([1.0, 1.0, 1.0]);
            Vec3::new(s[0], s[1], s[2])
        }
        ("builtin:sphere", ColliderShape::Sphere) => {
            let d = col.radius.unwrap_or(0.5) * 2.0;
            Vec3::splat(d)
        }
        ("builtin:cylinder", ColliderShape::Cylinder) => {
            let d = col.radius.unwrap_or(0.5) * 2.0;
            let h = col.height.unwrap_or(1.0);
            Vec3::new(d, h, d)
        }
        ("builtin:capsule", ColliderShape::Capsule) => {
            let d = col.radius.unwrap_or(0.4) * 2.0;
            let h = col.height.unwrap_or(1.8);
            Vec3::new(d, h, d)
        }
        _ => scale,
    }
}

pub fn build_builtin_mesh(name: &str) -> CpuMesh {
    match name {
        "builtin:box" => build_box(),
        "builtin:sphere" => build_uv_sphere(20, 14),
        "builtin:capsule" => build_capsule(18, 8),
        "builtin:cylinder" => build_cylinder(20),
        "builtin:plane" => build_plane_xz(),
        "builtin:quad" | "builtin:pixel" => build_quad_xy(),
        _ => build_box(),
    }
}

fn push_quad(
    verts: &mut Vec<Vertex3D>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
) {
    let base = verts.len() as u32;
    let white = [1.0, 1.0, 1.0, 1.0];
    verts.push(Vertex3D {
        pos: p0,
        normal,
        uv: [0.0, 1.0],
        color: white,
    });
    verts.push(Vertex3D {
        pos: p1,
        normal,
        uv: [1.0, 1.0],
        color: white,
    });
    verts.push(Vertex3D {
        pos: p2,
        normal,
        uv: [1.0, 0.0],
        color: white,
    });
    verts.push(Vertex3D {
        pos: p3,
        normal,
        uv: [0.0, 0.0],
        color: white,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn build_box() -> CpuMesh {
    let mut v = Vec::with_capacity(24);
    let mut i = Vec::with_capacity(36);
    let h = 0.5;
    // +Z front
    push_quad(
        &mut v,
        &mut i,
        [-h, -h, h],
        [h, -h, h],
        [h, h, h],
        [-h, h, h],
        [0.0, 0.0, 1.0],
    );
    // -Z back
    push_quad(
        &mut v,
        &mut i,
        [h, -h, -h],
        [-h, -h, -h],
        [-h, h, -h],
        [h, h, -h],
        [0.0, 0.0, -1.0],
    );
    // +X right
    push_quad(
        &mut v,
        &mut i,
        [h, -h, h],
        [h, -h, -h],
        [h, h, -h],
        [h, h, h],
        [1.0, 0.0, 0.0],
    );
    // -X left
    push_quad(
        &mut v,
        &mut i,
        [-h, -h, -h],
        [-h, -h, h],
        [-h, h, h],
        [-h, h, -h],
        [-1.0, 0.0, 0.0],
    );
    // +Y top
    push_quad(
        &mut v,
        &mut i,
        [-h, h, h],
        [h, h, h],
        [h, h, -h],
        [-h, h, -h],
        [0.0, 1.0, 0.0],
    );
    // -Y bottom
    push_quad(
        &mut v,
        &mut i,
        [-h, -h, -h],
        [h, -h, -h],
        [h, -h, h],
        [-h, -h, h],
        [0.0, -1.0, 0.0],
    );
    CpuMesh::simple(v, i, [1.0, 1.0, 1.0, 1.0], 0.05, 0.6)
}

fn build_plane_xz() -> CpuMesh {
    let mut v = Vec::new();
    let mut i = Vec::new();
    push_quad(
        &mut v,
        &mut i,
        [-0.5, 0.0, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.0, -0.5],
        [-0.5, 0.0, -0.5],
        [0.0, 1.0, 0.0],
    );
    CpuMesh::simple(v, i, [1.0, 1.0, 1.0, 1.0], 0.0, 0.85)
}

fn build_quad_xy() -> CpuMesh {
    let mut v = Vec::new();
    let mut i = Vec::new();
    push_quad(
        &mut v,
        &mut i,
        [-0.5, -0.5, 0.0],
        [0.5, -0.5, 0.0],
        [0.5, 0.5, 0.0],
        [-0.5, 0.5, 0.0],
        [0.0, 0.0, 1.0],
    );
    CpuMesh::simple(v, i, [1.0, 1.0, 1.0, 1.0], 0.0, 0.8)
}

fn build_uv_sphere(sectors: u32, stacks: u32) -> CpuMesh {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let r = 0.5_f32;
    for st in 0..=stacks {
        let v_t = st as f32 / stacks as f32;
        let phi = PI * v_t;
        for se in 0..=sectors {
            let u_t = se as f32 / sectors as f32;
            let theta = TAU * u_t;
            let nx = phi.sin() * theta.cos();
            let ny = phi.cos();
            let nz = phi.sin() * theta.sin();
            verts.push(Vertex3D {
                pos: [nx * r, ny * r, nz * r],
                normal: [nx, ny, nz],
                uv: [u_t, v_t],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
    }
    let stride = sectors + 1;
    for st in 0..stacks {
        for se in 0..sectors {
            let a = st * stride + se;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    CpuMesh::simple(verts, indices, [1.0, 1.0, 1.0, 1.0], 0.25, 0.35)
}

fn build_cylinder(sectors: u32) -> CpuMesh {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let r = 0.5_f32;
    let half_h = 0.5_f32;

    // Side wall
    for se in 0..=sectors {
        let t = se as f32 / sectors as f32;
        let ang = TAU * t;
        let (sx, sz) = (ang.cos(), ang.sin());
        verts.push(Vertex3D {
            pos: [sx * r, -half_h, sz * r],
            normal: [sx, 0.0, sz],
            uv: [t, 1.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
        verts.push(Vertex3D {
            pos: [sx * r, half_h, sz * r],
            normal: [sx, 0.0, sz],
            uv: [t, 0.0],
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }
    for se in 0..sectors {
        let a = se * 2;
        indices.extend_from_slice(&[a, a + 1, a + 2, a + 2, a + 1, a + 3]);
    }

    // Top & bottom caps
    let top_center = verts.len() as u32;
    verts.push(Vertex3D {
        pos: [0.0, half_h, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
        color: [1.0, 1.0, 1.0, 1.0],
    });
    for se in 0..=sectors {
        let ang = TAU * (se as f32 / sectors as f32);
        verts.push(Vertex3D {
            pos: [ang.cos() * r, half_h, ang.sin() * r],
            normal: [0.0, 1.0, 0.0],
            uv: [ang.cos() * 0.5 + 0.5, ang.sin() * 0.5 + 0.5],
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }
    for se in 0..sectors {
        indices.extend_from_slice(&[top_center, top_center + 2 + se, top_center + 1 + se]);
    }

    let bot_center = verts.len() as u32;
    verts.push(Vertex3D {
        pos: [0.0, -half_h, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
        color: [1.0, 1.0, 1.0, 1.0],
    });
    for se in 0..=sectors {
        let ang = TAU * (se as f32 / sectors as f32);
        verts.push(Vertex3D {
            pos: [ang.cos() * r, -half_h, ang.sin() * r],
            normal: [0.0, -1.0, 0.0],
            uv: [ang.cos() * 0.5 + 0.5, ang.sin() * 0.5 + 0.5],
            color: [1.0, 1.0, 1.0, 1.0],
        });
    }
    for se in 0..sectors {
        indices.extend_from_slice(&[bot_center, bot_center + 1 + se, bot_center + 2 + se]);
    }

    CpuMesh::simple(verts, indices, [1.0, 1.0, 1.0, 1.0], 0.1, 0.5)
}

fn build_capsule(sectors: u32, rings: u32) -> CpuMesh {
    // Unit capsule: total height = 1.0, radius = 0.5 (stretched cleanly by scale/collider).
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let r = 0.5_f32;
    let body_half = 0.25_f32;
    let total_rows = rings * 2 + 1;
    for row in 0..=total_rows {
        let (y_off, ny, sin_p) = if row <= rings {
            let t = row as f32 / rings as f32;
            let phi = (PI * 0.5) * t;
            (body_half + phi.cos() * 0.25, phi.cos(), phi.sin())
        } else {
            let t = (row - rings - 1) as f32 / rings as f32;
            let phi = PI * 0.5 + (PI * 0.5) * t;
            (-body_half + phi.cos() * 0.25, phi.cos(), phi.sin())
        };
        let v_t = row as f32 / total_rows as f32;
        for se in 0..=sectors {
            let u_t = se as f32 / sectors as f32;
            let theta = TAU * u_t;
            let nx = sin_p * theta.cos();
            let nz = sin_p * theta.sin();
            let n = Vec3::new(nx, ny, nz).normalize_or(Vec3::Y);
            verts.push(Vertex3D {
                pos: [nx * r, y_off, nz * r],
                normal: n.to_array(),
                uv: [u_t, v_t],
                color: [1.0, 1.0, 1.0, 1.0],
            });
        }
    }
    let stride = sectors + 1;
    for row in 0..total_rows {
        for se in 0..sectors {
            let a = row * stride + se;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }
    CpuMesh::simple(verts, indices, [1.0, 1.0, 1.0, 1.0], 0.1, 0.45)
}

pub fn build_sprite_quad(sprite: &SpriteComponent) -> CpuMesh {
    let w = sprite.size[0];
    let h = sprite.size[1];
    let x0 = -sprite.anchor[0] * w;
    let x1 = x0 + w;
    let y0 = -sprite.anchor[1] * h;
    let y1 = y0 + h;
    let (u0, u1) = if sprite.flip_x {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let (v0, v1) = if sprite.flip_y {
        (0.0, 1.0)
    } else {
        (1.0, 0.0)
    };
    let mut color = sprite
        .color
        .as_deref()
        .map(parse_hex_color_linear)
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);
    color[3] *= sprite.opacity.clamp(0.0, 1.0);
    let n = [0.0, 0.0, 1.0];
    let white = [1.0, 1.0, 1.0, 1.0];
    CpuMesh::simple(
        vec![
            Vertex3D {
                pos: [x0, y0, 0.0],
                normal: n,
                uv: [u0, v0],
                color: white,
            },
            Vertex3D {
                pos: [x1, y0, 0.0],
                normal: n,
                uv: [u1, v0],
                color: white,
            },
            Vertex3D {
                pos: [x1, y1, 0.0],
                normal: n,
                uv: [u1, v1],
                color: white,
            },
            Vertex3D {
                pos: [x0, y1, 0.0],
                normal: n,
                uv: [u0, v1],
                color: white,
            },
        ],
        vec![0, 1, 2, 0, 2, 3],
        color,
        0.0,
        1.0,
    )
}

pub fn build_tilemap_mesh(tm: &TilemapComponent, tileset_dims: Option<(u32, u32)>) -> CpuMesh {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let cw = tm.cell_size[0];
    let ch = tm.cell_size[1];
    let (tex_w, tex_h) = tileset_dims.unwrap_or((64, 32));
    let cols = (tex_w / 16).max(1);
    let rows_atlas = (tex_h / 16).max(1);
    // Inset tile UVs slightly inside each atlas cell so nearest-neighbor sampling never
    // rounds onto a neighboring tile's border texel during camera panning or fractional scaling.
    let eps_u = 0.15 / (tex_w.max(1) as f32);
    let eps_v = 0.15 / (tex_h.max(1) as f32);

    let mut layers: Vec<_> = tm.layers.iter().collect();
    layers.sort_by_key(|l| l.sort_layer);
    for layer in layers {
        let z = (layer.sort_layer as f32) * 0.01;
        let num_rows = layer.rows.len();
        for (ri, row_str) in layer.rows.iter().enumerate() {
            let y0 = ((num_rows - 1 - ri) as f32) * ch;
            let y1 = y0 + ch;
            for (ci, ch_sym) in row_str.chars().enumerate() {
                if ch_sym == ' ' {
                    continue;
                }
                let key = ch_sym.to_string();
                let Some(&tile_id) = tm.legend.get(&key) else {
                    continue;
                };
                let x0 = (ci as f32) * cw;
                let x1 = x0 + cw;
                let ac = tile_id % cols;
                let ar = (tile_id / cols) % rows_atlas;
                let u0 = (ac as f32) / (cols as f32) + eps_u;
                let u1 = ((ac + 1) as f32) / (cols as f32) - eps_u;
                let v0 = (ar as f32) / (rows_atlas as f32) + eps_v;
                let v1 = ((ar + 1) as f32) / (rows_atlas as f32) - eps_v;
                let base = verts.len() as u32;
                let white = [1.0, 1.0, 1.0, 1.0];
                let n = [0.0, 0.0, 1.0];
                verts.push(Vertex3D {
                    pos: [x0, y0, z],
                    normal: n,
                    uv: [u0, v1],
                    color: white,
                });
                verts.push(Vertex3D {
                    pos: [x1, y0, z],
                    normal: n,
                    uv: [u1, v1],
                    color: white,
                });
                verts.push(Vertex3D {
                    pos: [x1, y1, z],
                    normal: n,
                    uv: [u1, v0],
                    color: white,
                });
                verts.push(Vertex3D {
                    pos: [x0, y1, z],
                    normal: n,
                    uv: [u0, v0],
                    color: white,
                });
                indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }

    CpuMesh::simple(verts, indices, [1.0, 1.0, 1.0, 1.0], 0.0, 1.0)
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> (u32, u32, Vec<u8>) {
    let w = img.width;
    let h = img.height;
    let px_count = (w * h) as usize;
    let rgba = match img.format {
        gltf::image::Format::R8G8B8A8 => img.pixels.clone(),
        gltf::image::Format::R8G8B8 => {
            let mut out = Vec::with_capacity(px_count * 4);
            for chunk in img.pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
            }
            out
        }
        gltf::image::Format::R8 => {
            let mut out = Vec::with_capacity(px_count * 4);
            for &g in &img.pixels {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        gltf::image::Format::R8G8 => {
            let mut out = Vec::with_capacity(px_count * 4);
            for chunk in img.pixels.as_chunks::<2>().0 {
                out.extend_from_slice(&[chunk[0], chunk[1], chunk[0], 255]);
            }
            out
        }
        _ => vec![255u8; px_count * 4],
    };
    (w, h, rgba)
}

struct GltfMaterialExtract {
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    emissive_factor: [f32; 3],
    emissive_strength: f32,
    texture_rgba: Option<(u32, u32, Vec<u8>)>,
    normal_rgba: Option<(u32, u32, Vec<u8>)>,
    metallic_roughness_rgba: Option<(u32, u32, Vec<u8>)>,
    emissive_rgba: Option<(u32, u32, Vec<u8>)>,
    ao_rgba: Option<(u32, u32, Vec<u8>)>,
}

impl Default for GltfMaterialExtract {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.6,
            normal_scale: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            texture_rgba: None,
            normal_rgba: None,
            metallic_roughness_rgba: None,
            emissive_rgba: None,
            ao_rgba: None,
        }
    }
}

fn collect_gltf_node(
    node: &gltf::Node<'_>,
    parent_xform: Mat4,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    out_verts: &mut Vec<Vertex3D>,
    out_indices: &mut Vec<u32>,
    mat_out: &mut GltfMaterialExtract,
) {
    let local = Mat4::from_cols_array_2d(&node.transform().matrix());
    let world = parent_xform * local;
    let normal_mat = world.inverse().transpose();

    if let Some(mesh) = node.mesh() {
        for prim in mesh.primitives() {
            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            if out_verts.is_empty() {
                mat_out.base_color = pbr.base_color_factor();
                mat_out.metallic = pbr.metallic_factor();
                mat_out.roughness = pbr.roughness_factor();
                mat_out.emissive_factor = mat.emissive_factor();
                mat_out.emissive_strength = mat
                    .emissive_strength()
                    .filter(|s| s.is_finite() && *s >= 0.0)
                    .unwrap_or(1.0);
                if let Some(info) = pbr.base_color_texture()
                    && let Some(img) = images.get(info.texture().source().index())
                {
                    mat_out.texture_rgba = Some(gltf_image_to_rgba(img));
                }
                if let Some(info) = mat.normal_texture() {
                    mat_out.normal_scale = info.scale();
                    if let Some(img) = images.get(info.texture().source().index()) {
                        mat_out.normal_rgba = Some(gltf_image_to_rgba(img));
                    }
                }
                if let Some(info) = pbr.metallic_roughness_texture()
                    && let Some(img) = images.get(info.texture().source().index())
                {
                    mat_out.metallic_roughness_rgba = Some(gltf_image_to_rgba(img));
                }
                if let Some(info) = mat.emissive_texture()
                    && let Some(img) = images.get(info.texture().source().index())
                {
                    mat_out.emissive_rgba = Some(gltf_image_to_rgba(img));
                }
                if let Some(info) = mat.occlusion_texture()
                    && let Some(img) = images.get(info.texture().source().index())
                {
                    mat_out.ao_rgba = Some(gltf_image_to_rgba(img));
                }
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|i| i.collect());
            let uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|t| t.into_f32().collect());
            let colors: Option<Vec<[f32; 4]>> =
                reader.read_colors(0).map(|c| c.into_rgba_f32().collect());
            let prim_indices: Vec<u32> = reader
                .read_indices()
                .map(|idx| idx.into_u32().collect())
                .unwrap_or_else(|| (0..positions.len() as u32).collect());

            let base_v = out_verts.len() as u32;
            for (vi, p) in positions.iter().enumerate() {
                let wp = world.transform_point3(Vec3::from_array(*p));
                let wn = normals
                    .as_ref()
                    .and_then(|ns| ns.get(vi))
                    .map(|n| {
                        normal_mat
                            .transform_vector3(Vec3::from_array(*n))
                            .normalize_or(Vec3::Y)
                    })
                    .unwrap_or(Vec3::Y);
                let uv = uvs
                    .as_ref()
                    .and_then(|u| u.get(vi))
                    .copied()
                    .unwrap_or([0.0, 0.0]);
                let col = colors
                    .as_ref()
                    .and_then(|c| c.get(vi))
                    .copied()
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                out_verts.push(Vertex3D {
                    pos: wp.to_array(),
                    normal: wn.to_array(),
                    uv,
                    color: col,
                });
            }

            // Compute flat face normals if source lacked normals
            if normals.is_none() {
                for tri in prim_indices.as_chunks::<3>().0 {
                    let i0 = (base_v + tri[0]) as usize;
                    let i1 = (base_v + tri[1]) as usize;
                    let i2 = (base_v + tri[2]) as usize;
                    let p0 = Vec3::from_array(out_verts[i0].pos);
                    let p1 = Vec3::from_array(out_verts[i1].pos);
                    let p2 = Vec3::from_array(out_verts[i2].pos);
                    let fnm = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::Y).to_array();
                    out_verts[i0].normal = fnm;
                    out_verts[i1].normal = fnm;
                    out_verts[i2].normal = fnm;
                }
            }

            for idx in prim_indices {
                out_indices.push(base_v + idx);
            }
        }
    }

    for child in node.children() {
        collect_gltf_node(
            &child,
            world,
            buffers,
            images,
            out_verts,
            out_indices,
            mat_out,
        );
    }
}

/// Imports a `.glb` or `.gltf` file into a single batched `CpuMesh`.
pub fn load_gltf_mesh(path: &Path) -> Result<CpuMesh, String> {
    let (doc, buffers, images) =
        gltf::import(path).map_err(|e| format!("failed to load glTF {}: {e}", path.display()))?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut mat_out = GltfMaterialExtract::default();

    let scene = doc
        .default_scene()
        .or_else(|| doc.scenes().next())
        .ok_or_else(|| format!("glTF {} contains no scene", path.display()))?;
    for node in scene.nodes() {
        collect_gltf_node(
            &node,
            Mat4::IDENTITY,
            &buffers,
            &images,
            &mut vertices,
            &mut indices,
            &mut mat_out,
        );
    }
    if vertices.is_empty() {
        return Err(format!(
            "glTF {} contains no renderable vertices",
            path.display()
        ));
    }
    Ok(CpuMesh {
        vertices,
        indices,
        base_color: mat_out.base_color,
        metallic: mat_out.metallic,
        roughness: mat_out.roughness,
        normal_scale: mat_out.normal_scale,
        emissive_factor: mat_out.emissive_factor,
        emissive_strength: mat_out.emissive_strength,
        texture_rgba: mat_out.texture_rgba,
        normal_rgba: mat_out.normal_rgba,
        metallic_roughness_rgba: mat_out.metallic_roughness_rgba,
        emissive_rgba: mat_out.emissive_rgba,
        ao_rgba: mat_out.ao_rgba,
    })
}
