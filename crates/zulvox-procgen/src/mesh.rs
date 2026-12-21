use std::f32::consts::{PI, TAU};
use std::path::Path;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::{ProcgenError, rng_range, write_bytes};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_FLOAT: u32 = 5126;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const MODE_TRIANGLES: u32 = 4;

pub const MESH_KINDS: &[&str] = &[
    "arch", "pillar", "stairs", "crate", "key", "pedestal", "tree", "crystal", "ramp",
];

pub fn list_mesh_kinds() -> &'static [&'static str] {
    MESH_KINDS
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeshGenSpec {
    pub kind: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
    #[serde(default = "default_color")]
    pub color: [f32; 4],
    #[serde(default = "default_metallic")]
    pub metallic: f32,
    #[serde(default = "default_roughness")]
    pub roughness: f32,
}

impl Default for MeshGenSpec {
    fn default() -> Self {
        Self {
            kind: "crate".to_string(),
            seed: 1,
            scale: default_scale(),
            color: default_color(),
            metallic: default_metallic(),
            roughness: default_roughness(),
        }
    }
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

fn default_color() -> [f32; 4] {
    [0.78, 0.72, 0.62, 1.0]
}

fn default_metallic() -> f32 {
    0.05
}

fn default_roughness() -> f32 {
    0.75
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratedMesh {
    pub kind: String,
    pub glb_bytes: Vec<u8>,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

pub fn generate_mesh(spec: &MeshGenSpec) -> Result<GeneratedMesh, ProcgenError> {
    if !MESH_KINDS.contains(&spec.kind.as_str()) {
        return Err(ProcgenError::UnknownMeshKind(
            spec.kind.clone(),
            MESH_KINDS.join(", "),
        ));
    }
    for (i, &s) in spec.scale.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(ProcgenError::InvalidParameter {
                field: "scale",
                reason: format!("component {i} must be finite and > 0, got {s}"),
            });
        }
    }
    for (i, &c) in spec.color.iter().enumerate() {
        if !c.is_finite() {
            return Err(ProcgenError::InvalidParameter {
                field: "color",
                reason: format!("component {i} must be finite, got {c}"),
            });
        }
    }
    if !spec.metallic.is_finite() {
        return Err(ProcgenError::InvalidParameter {
            field: "metallic",
            reason: format!("must be finite, got {}", spec.metallic),
        });
    }
    if !spec.roughness.is_finite() {
        return Err(ProcgenError::InvalidParameter {
            field: "roughness",
            reason: format!("must be finite, got {}", spec.roughness),
        });
    }

    let color = spec.color.map(|c| c.clamp(0.0, 1.0));
    let metallic = spec.metallic.clamp(0.0, 1.0);
    let roughness = spec.roughness.clamp(0.0, 1.0);

    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);
    let mut b = MeshBuilder::default();

    match spec.kind.as_str() {
        "arch" => build_arch(&mut b, &mut rng),
        "pillar" => build_pillar(&mut b, &mut rng),
        "stairs" => build_stairs(&mut b, &mut rng),
        "crate" => build_crate(&mut b, &mut rng),
        "key" => build_key(&mut b, &mut rng),
        "pedestal" => build_pedestal(&mut b, &mut rng),
        "tree" => build_tree(&mut b, &mut rng),
        "crystal" => build_crystal(&mut b, &mut rng),
        "ramp" => build_ramp(&mut b, &mut rng),
        _ => unreachable!(),
    }

    b.apply_scale_and_ground(spec.scale);
    let (bounds_min, bounds_max) = b.compute_bounds();
    let glb_bytes = pack_glb(
        &spec.kind, &b, bounds_min, bounds_max, color, metallic, roughness,
    )?;

    Ok(GeneratedMesh {
        kind: spec.kind.clone(),
        glb_bytes,
        vertex_count: b.positions.len(),
        triangle_count: b.indices.len() / 3,
        bounds_min,
        bounds_max,
    })
}

pub fn write_mesh_glb(spec: &MeshGenSpec, out_path: &Path) -> Result<GeneratedMesh, ProcgenError> {
    let generated = generate_mesh(spec)?;
    write_bytes(out_path, &generated.glb_bytes)?;
    Ok(generated)
}

#[derive(Default)]
struct MeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn push_vert(&mut self, pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.normals.push(normalize(normal));
        self.uvs.push(uv);
        idx
    }

    /// Adds a single flat-shaded triangle in CCW outward order.
    fn add_tri(
        &mut self,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        uv0: [f32; 2],
        uv1: [f32; 2],
        uv2: [f32; 2],
    ) {
        let n = cross(sub(p1, p0), sub(p2, p0));
        let n = normalize(n);
        let i0 = self.push_vert(p0, n, uv0);
        let i1 = self.push_vert(p1, n, uv1);
        let i2 = self.push_vert(p2, n, uv2);
        self.indices.extend_from_slice(&[i0, i1, i2]);
    }

    /// Adds a flat-shaded CCW outward quad (`p0, p1, p2, p3`).
    fn add_quad(&mut self, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) {
        let n = normalize(cross(sub(p1, p0), sub(p2, p0)));
        let i0 = self.push_vert(p0, n, [0.0, 1.0]);
        let i1 = self.push_vert(p1, n, [1.0, 1.0]);
        let i2 = self.push_vert(p2, n, [1.0, 0.0]);
        let i3 = self.push_vert(p3, n, [0.0, 0.0]);
        self.indices.extend_from_slice(&[i0, i1, i2, i0, i2, i3]);
    }

    /// Adds a closed watertight axis-aligned box `[min, max]`.
    fn add_box(&mut self, min: [f32; 3], max: [f32; 3]) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        // +Z front
        self.add_quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]);
        // -Z back
        self.add_quad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]);
        // +X right
        self.add_quad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]);
        // -X left
        self.add_quad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]);
        // +Y top
        self.add_quad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]);
        // -Y bottom
        self.add_quad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]);
    }

    /// Connects a closed sequence of equal-length CCW rings (ordered bottom -> top) with caps.
    fn add_lofted_rings(&mut self, rings: &[Vec<[f32; 3]>], cap_bottom: bool, cap_top: bool) {
        if rings.len() < 2 {
            return;
        }
        let n = rings[0].len();
        debug_assert!(n >= 3);
        for pair in rings.windows(2) {
            let r0 = &pair[0];
            let r1 = &pair[1];
            for i in 0..n {
                let j = (i + 1) % n;
                self.add_quad(r0[i], r0[j], r1[j], r1[i]);
            }
        }
        if cap_bottom {
            let r = &rings[0];
            let c = centroid(r);
            for i in 0..n {
                let j = (i + 1) % n;
                let uv_j = [
                    0.5 + 0.5 * (j as f32 / n as f32 * TAU).cos(),
                    0.5 + 0.5 * (j as f32 / n as f32 * TAU).sin(),
                ];
                let uv_i = [
                    0.5 + 0.5 * (i as f32 / n as f32 * TAU).cos(),
                    0.5 + 0.5 * (i as f32 / n as f32 * TAU).sin(),
                ];
                self.add_tri(c, r[j], r[i], [0.5, 0.5], uv_j, uv_i);
            }
        }
        if cap_top {
            let r = &rings[rings.len() - 1];
            let c = centroid(r);
            for i in 0..n {
                let j = (i + 1) % n;
                let uv_i = [
                    0.5 + 0.5 * (i as f32 / n as f32 * TAU).cos(),
                    0.5 + 0.5 * (i as f32 / n as f32 * TAU).sin(),
                ];
                let uv_j = [
                    0.5 + 0.5 * (j as f32 / n as f32 * TAU).cos(),
                    0.5 + 0.5 * (j as f32 / n as f32 * TAU).sin(),
                ];
                self.add_tri(c, r[i], r[j], [0.5, 0.5], uv_i, uv_j);
            }
        }
    }

    /// Adds a closed watertight loft whose final ring converges to a single apex point.
    fn add_pointed_rings(&mut self, rings: &[Vec<[f32; 3]>], apex: [f32; 3]) {
        if rings.is_empty() {
            return;
        }
        let n = rings[0].len();
        if rings.len() >= 2 {
            self.add_lofted_rings(rings, true, false);
        } else {
            let r = &rings[0];
            let c = centroid(r);
            for i in 0..n {
                let j = (i + 1) % n;
                self.add_tri(c, r[j], r[i], [0.5, 0.5], [1.0, 0.0], [0.0, 0.0]);
            }
        }
        let top = &rings[rings.len() - 1];
        for i in 0..n {
            let j = (i + 1) % n;
            self.add_tri(top[i], top[j], apex, [0.0, 1.0], [1.0, 1.0], [0.5, 0.0]);
        }
    }

    /// Adds a closed watertight cylinder along Y from `y0` to `y1`.
    fn add_cylinder_y(
        &mut self,
        center_xz: [f32; 2],
        y0: f32,
        y1: f32,
        r0: f32,
        r1: f32,
        sides: usize,
    ) {
        let ring0 = regular_ring_y(center_xz, y0, r0, sides, 0.0);
        let ring1 = regular_ring_y(center_xz, y1, r1, sides, 0.0);
        self.add_lofted_rings(&[ring0, ring1], true, true);
    }

    /// Extrudes a closed CCW polygon in the XY plane along `[z0, z1]`.
    fn add_extruded_xy_poly(&mut self, poly: &[[f32; 2]], z0: f32, z1: f32) {
        // Rings arranged so `r0 -> r1` goes in `+Z`, and poly is CCW looking from `+Z` toward `-Z`.
        // Side quads between `r0` (at z0) and `r1` (at z1) need outward winding:
        // for edge p_i -> p_j CCW on XY, `(p_j - p_i) x (+Z)` points outward.
        // Thus quad `(r1[i], r1[j], r0[j], r0[i])` gives `(r1[j]-r1[i]) x (r0[j]-r1[i]) = edge x (-Z)` (inward!).
        // Check: quad `(r0[i], r0[j], r1[j], r1[i])` gives `edge x (+Z)` (outward!).
        let r0: Vec<[f32; 3]> = poly.iter().map(|&[x, y]| [x, y, z0]).collect();
        let r1: Vec<[f32; 3]> = poly.iter().map(|&[x, y]| [x, y, z1]).collect();
        let n = poly.len();
        for i in 0..n {
            let j = (i + 1) % n;
            self.add_quad(r0[i], r0[j], r1[j], r1[i]);
        }
        // Front cap (+Z) via ear clipping so concave polygons (like stairs) stay exact & watertight.
        let tris = triangulate_ccw_2d(poly);
        for [a, b, c] in tris {
            self.add_tri(
                r1[a],
                r1[b],
                r1[c],
                uv_from_xy(poly[a]),
                uv_from_xy(poly[b]),
                uv_from_xy(poly[c]),
            );
            self.add_tri(
                r0[a],
                r0[c],
                r0[b],
                uv_from_xy(poly[a]),
                uv_from_xy(poly[c]),
                uv_from_xy(poly[b]),
            );
        }
    }

    fn apply_scale_and_ground(&mut self, scale: [f32; 3]) {
        let [sx, sy, sz] = scale;
        let inv = [1.0 / sx, 1.0 / sy, 1.0 / sz];
        let mut min_y = f32::INFINITY;
        for p in &mut self.positions {
            p[0] *= sx;
            p[1] *= sy;
            p[2] *= sz;
            if p[1] < min_y {
                min_y = p[1];
            }
        }
        if min_y.is_finite() {
            for p in &mut self.positions {
                p[1] -= min_y;
                if p[1].abs() < 1e-7 {
                    p[1] = 0.0;
                }
            }
        }
        for n in &mut self.normals {
            *n = normalize([n[0] * inv[0], n[1] * inv[1], n[2] * inv[2]]);
        }
        // Scrub any -0.0
        for p in &mut self.positions {
            for c in p {
                if *c == 0.0 {
                    *c = 0.0;
                }
            }
        }
    }

    fn compute_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for i in 0..3 {
                min[i] = min[i].min(p[i]);
                max[i] = max[i].max(p[i]);
            }
        }
        if !min[0].is_finite() {
            return ([0.0; 3], [0.0; 3]);
        }
        (min, max)
    }
}

fn regular_ring_y(
    center_xz: [f32; 2],
    y: f32,
    radius: f32,
    sides: usize,
    phase: f32,
) -> Vec<[f32; 3]> {
    (0..sides)
        .map(|i| {
            let a = phase + (i as f32 / sides as f32) * TAU;
            [
                center_xz[0] + radius * a.cos(),
                y,
                center_xz[1] - radius * a.sin(),
            ]
        })
        .collect()
}

fn uv_from_xy(p: [f32; 2]) -> [f32; 2] {
    [p[0] * 0.5 + 0.5, 0.5 - p[1] * 0.5]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn centroid(pts: &[[f32; 3]]) -> [f32; 3] {
    let inv = 1.0 / (pts.len() as f32);
    let mut sum = [0.0f32; 3];
    for p in pts {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn orient_2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_in_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> bool {
    let o1 = orient_2d(a, b, p);
    let o2 = orient_2d(b, c, p);
    let o3 = orient_2d(c, a, p);
    o1 >= -1e-6 && o2 >= -1e-6 && o3 >= -1e-6
}

/// Simple ear-clipping triangulator for simple CCW 2D polygons.
fn triangulate_ccw_2d(poly: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let mut rem: Vec<usize> = (0..poly.len()).collect();
    let mut tris = Vec::with_capacity(poly.len().saturating_sub(2));
    let mut guard = poly.len() * poly.len() + 4;
    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = rem[(i + m - 1) % m];
            let curr = rem[i];
            let next = rem[(i + 1) % m];
            let a = poly[prev];
            let b = poly[curr];
            let c = poly[next];
            if orient_2d(a, b, c) <= 1e-6 {
                continue;
            }
            let any_inside = rem
                .iter()
                .any(|&k| k != prev && k != curr && k != next && point_in_tri_2d(poly[k], a, b, c));
            if !any_inside {
                tris.push([prev, curr, next]);
                rem.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if rem.len() == 3 {
        tris.push([rem[0], rem[1], rem[2]]);
    }
    tris
}

fn rotate_axis_angle(v: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let k = normalize(axis);
    let c = angle.cos();
    let s = angle.sin();
    let kdv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    let kcv = cross(k, v);
    [
        v[0] * c + kcv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kcv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kcv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

// -----------------------------------------------------------------------------
// 9 Distinct Solid Grounded Procedural Mesh Kinds
// -----------------------------------------------------------------------------

fn build_arch(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let span = rng_range(rng, 1.4, 2.0);
    let inner_r = span * 0.5;
    let thickness = rng_range(rng, 0.38, 0.52);
    let outer_r = inner_r + thickness;
    let depth = rng_range(rng, 0.55, 0.85);
    let hd = depth * 0.5;
    let pier_h = rng_range(rng, 1.25, 1.75);
    let plinth_h = 0.22;
    let plinth_extra = 0.08;
    let segs = 8 + (rng.next_u32() % 5) as usize; // 8..=12

    // Left and right piers + plinths + impost caps
    for sign in [-1.0f32, 1.0f32] {
        let x_in = sign * inner_r;
        let x_out = sign * outer_r;
        let (x0, x1) = if x_in < x_out {
            (x_in, x_out)
        } else {
            (x_out, x_in)
        };
        b.add_box(
            [x0 - plinth_extra, 0.0, -hd - plinth_extra],
            [x1 + plinth_extra, plinth_h, hd + plinth_extra],
        );
        b.add_box([x0, plinth_h, -hd], [x1, pier_h, hd]);
        b.add_box(
            [x0 - 0.05, pier_h - 0.14, -hd - 0.05],
            [x1 + 0.05, pier_h, hd + 0.05],
        );
    }

    // Semicircular closed arch ring sitting atop piers at y = pier_h.
    // Built as a closed ring sequence of 4-vertex cross sections along theta = 0..=PI.
    let mut rings = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = i as f32 / segs as f32;
        let theta = t * PI;
        let (ca, sa) = (theta.cos(), theta.sin());
        let ri = inner_r;
        let ro = outer_r;
        // Cross-section quad ordered CCW looking along the tangent direction (increasing theta).
        // Check: at theta=0, tangent is (+Y -> -X) => (0,1,0).
        // p0=(ri,0,-hd), p1=(ro,0,-hd), p2=(ro,0,+hd), p3=(ri,0,+hd).
        // Quad from r[i] to r[i+1]: (r[i][0], r[i][1], r[i+1][1], r[i+1][0]) => (+X) x (+Y) = (+Z)! Wait:
        // we want face at -hd to point -Z!
        // Check (r0[0], r0[1], r1[1], r1[0]): r0[0]=(ri,y,-hd), r0[1]=(ro,y,-hd), r1[1]=(ro,y',-hd).
        // (r0[1]-r0[0]) = (+X), (r1[1]-r0[0]) = (+X, +Y). Cross = (0, 0, +1) (wrong sign!).
        // Ordering cross-section clockwise around tangent fixes all 4 sides + both caps:
        // p0=(ro, -hd), p1=(ri, -hd), p2=(ri, +hd), p3=(ro, +hd):
        // (-X) x (+Y) = -Z (back face), (+Z) x (+Y) = -X (inner face), (+X) x (+Y) = +Z (front face), (-Z) x (+Y) = +X (outer face)!
        rings.push(vec![
            [ro * ca, pier_h + ro * sa, -hd],
            [ri * ca, pier_h + ri * sa, -hd],
            [ri * ca, pier_h + ri * sa, hd],
            [ro * ca, pier_h + ro * sa, hd],
        ]);
    }
    b.add_lofted_rings(&rings, true, true);

    // Subtle keystone protruding slightly at the crown
    let kw = rng_range(rng, 0.14, 0.22);
    b.add_box(
        [-kw, pier_h + inner_r - 0.04, -hd - 0.06],
        [kw, pier_h + outer_r + 0.08, hd + 0.06],
    );
}

fn build_pillar(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let height = rng_range(rng, 2.6, 3.6);
    let base_r = rng_range(rng, 0.34, 0.44);
    let top_r = base_r * rng_range(rng, 0.78, 0.90);
    let sides = 8 + (rng.next_u32() % 5) as usize; // 8..=12
    let plinth_h = 0.22;
    let plinth_w = base_r * 1.42;
    let abacus_h = 0.20;

    // Square base plinth
    b.add_box([-plinth_w, 0.0, -plinth_w], [plinth_w, plinth_h, plinth_w]);
    // Flared base torus-like collar
    let collar0 = regular_ring_y([0.0, 0.0], plinth_h, plinth_w * 0.92, sides, 0.0);
    let collar1 = regular_ring_y([0.0, 0.0], plinth_h + 0.14, base_r * 1.04, sides, 0.0);
    b.add_lofted_rings(&[collar0, collar1], true, true);

    // Main shaft with subtle entasis bulge
    let shaft_y0 = plinth_h + 0.14;
    let shaft_y1 = height - abacus_h - 0.20;
    let shaft_ym = (shaft_y0 + shaft_y1) * 0.5;
    let mid_r = (base_r + top_r) * 0.53;
    let rings = vec![
        regular_ring_y([0.0, 0.0], shaft_y0, base_r, sides, 0.0),
        regular_ring_y([0.0, 0.0], shaft_ym, mid_r, sides, 0.0),
        regular_ring_y([0.0, 0.0], shaft_y1, top_r, sides, 0.0),
    ];
    b.add_lofted_rings(&rings, true, true);

    // Flared capital & square abacus
    let cap0 = regular_ring_y([0.0, 0.0], shaft_y1, top_r * 1.02, sides, 0.0);
    let cap1 = regular_ring_y([0.0, 0.0], height - abacus_h, plinth_w * 0.96, sides, 0.0);
    b.add_lofted_rings(&[cap0, cap1], true, true);
    b.add_box(
        [-plinth_w, height - abacus_h, -plinth_w],
        [plinth_w, height, plinth_w],
    );
}

fn build_stairs(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let steps = 5 + (rng.next_u32() % 4) as usize; // 5..=8
    let width = rng_range(rng, 1.4, 2.2);
    let step_rise = rng_range(rng, 0.22, 0.30);
    let step_run = rng_range(rng, 0.30, 0.42);
    let total_run = step_run * (steps as f32);
    let total_h = step_rise * (steps as f32);

    // Monolithic CCW profile in the YZ plane extruded along X (constructed in XY then rotated).
    let mut poly = Vec::with_capacity(steps * 2 + 2);
    let x_start = -total_run * 0.5;
    poly.push([x_start, 0.0]);
    poly.push([x_start + total_run, 0.0]);
    poly.push([x_start + total_run, total_h]);
    for i in (0..steps).rev() {
        let sx = x_start + (i as f32) * step_run;
        let top_y = ((i + 1) as f32) * step_rise;
        let bot_y = (i as f32) * step_rise;
        poly.push([sx, top_y]);
        if i > 0 {
            poly.push([sx, bot_y]);
        }
    }
    b.add_extruded_xy_poly(&poly, -width * 0.5, width * 0.5);
}

fn build_crate(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let w = rng_range(rng, 0.90, 1.15);
    let h = rng_range(rng, 0.90, 1.15);
    let d = rng_range(rng, 0.90, 1.15);
    let hw = w * 0.5;
    let hd = d * 0.5;
    let frame = rng_range(rng, 0.08, 0.12);
    let inset = rng_range(rng, 0.03, 0.06);

    // Recessed inner core body
    b.add_box(
        [-hw + inset, inset, -hd + inset],
        [hw - inset, h - inset, hd - inset],
    );
    // 4 vertical corner posts
    for sx in [-1.0f32, 1.0f32] {
        for sz in [-1.0f32, 1.0f32] {
            let x0 = if sx < 0.0 { -hw } else { hw - frame };
            let x1 = if sx < 0.0 { -hw + frame } else { hw };
            let z0 = if sz < 0.0 { -hd } else { hd - frame };
            let z1 = if sz < 0.0 { -hd + frame } else { hd };
            b.add_box([x0, 0.0, z0], [x1, h, z1]);
        }
    }
    // Top & bottom horizontal rim bars along X and Z
    for y0 in [0.0, h - frame] {
        let y1 = y0 + frame;
        b.add_box([-hw, y0, -hd], [hw, y1, -hd + frame]);
        b.add_box([-hw, y0, hd - frame], [hw, y1, hd]);
        b.add_box([-hw, y0, -hd], [-hw + frame, y1, hd]);
        b.add_box([hw - frame, y0, -hd], [hw, y1, hd]);
    }
    // Subtle middle belt slat
    let mid_y = h * 0.5 - frame * 0.4;
    b.add_box([-hw, mid_y, -hd], [hw, mid_y + frame * 0.8, hd]);
}

fn build_key(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let shaft_len = rng_range(rng, 0.85, 1.15);
    let shaft_r = rng_range(rng, 0.065, 0.085);
    let bow_r = rng_range(rng, 0.24, 0.32);
    let tube_r = rng_range(rng, 0.06, 0.08);
    let tip_h = 0.08;
    let bow_cy = tip_h + shaft_len + bow_r * 0.82;

    // Grounded vertical shaft
    b.add_cylinder_y(
        [0.0, 0.0],
        0.0,
        tip_h + shaft_len,
        shaft_r * 0.85,
        shaft_r,
        8,
    );
    // Decorative collar ring just below bow
    b.add_cylinder_y(
        [0.0, 0.0],
        tip_h + shaft_len - 0.10,
        tip_h + shaft_len,
        shaft_r * 1.65,
        shaft_r * 1.65,
        8,
    );
    // Closed watertight torus bow in XY plane
    let u_segs = 14usize;
    let v_segs = 8usize;
    let mut rings = Vec::with_capacity(u_segs);
    for u in 0..u_segs {
        let theta = (u as f32 / u_segs as f32) * TAU;
        let (ct, st) = (theta.cos(), theta.sin());
        let ring: Vec<[f32; 3]> = (0..v_segs)
            .map(|v| {
                let phi = (v as f32 / v_segs as f32) * TAU;
                let (cp, sp) = (phi.cos(), phi.sin());
                let rad = bow_r + tube_r * cp;
                [rad * ct, bow_cy + rad * st, tube_r * sp]
            })
            .collect();
        rings.push(ring);
    }
    // Stitch torus loop closed (connect last ring back to first).
    for u in 0..u_segs {
        let r0 = &rings[u];
        let r1 = &rings[(u + 1) % u_segs];
        for v in 0..v_segs {
            let vn = (v + 1) % v_segs;
            b.add_quad(r0[v], r1[v], r1[vn], r0[vn]);
        }
    }

    // 2..=3 key teeth extending along +X near the base
    let teeth = 2 + (rng.next_u32() % 2) as usize;
    let tz = shaft_r * 0.65;
    for i in 0..teeth {
        let ty0 = 0.08 + (i as f32) * 0.17;
        let th = 0.095;
        let tooth_len = rng_range(rng, 0.18, 0.30);
        b.add_box([0.0, ty0, -tz], [shaft_r + tooth_len, ty0 + th, tz]);
    }
}

fn build_pedestal(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let sides = match rng.next_u32() % 3 {
        0 => 6,
        1 => 8,
        _ => 10,
    };
    let h = rng_range(rng, 1.0, 1.45);
    let base_r = rng_range(rng, 0.56, 0.70);
    let waist_r = base_r * rng_range(rng, 0.42, 0.56);
    let top_r = base_r * rng_range(rng, 0.74, 0.88);
    let phase = PI / (sides as f32);

    let profile = [
        (0.0, base_r),
        (0.14 * h, base_r * 0.96),
        (0.24 * h, waist_r * 1.18),
        (0.72 * h, waist_r),
        (0.84 * h, top_r * 0.95),
        (h, top_r),
    ];
    let rings: Vec<Vec<[f32; 3]>> = profile
        .iter()
        .map(|&(y, r)| regular_ring_y([0.0, 0.0], y, r, sides, phase))
        .collect();
    b.add_lofted_rings(&rings, true, true);

    // Low square display cap slightly inset above top
    let cap_w = top_r * 0.62;
    b.add_box([-cap_w, h, -cap_w], [cap_w, h + 0.06, cap_w]);
}

fn build_tree(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let trunk_sides = 6 + (rng.next_u32() % 3) as usize; // 6..=8
    let trunk_h = rng_range(rng, 1.15, 1.75);
    let r_base = rng_range(rng, 0.22, 0.30);
    let r_top = r_base * rng_range(rng, 0.58, 0.72);
    let lean_x = rng_range(rng, -0.10, 0.10);
    let lean_z = rng_range(rng, -0.10, 0.10);

    let trunk_rings = vec![
        regular_ring_y([0.0, 0.0], 0.0, r_base * 1.25, trunk_sides, 0.0),
        regular_ring_y(
            [lean_x * 0.35, lean_z * 0.35],
            trunk_h * 0.32,
            r_base * 0.92,
            trunk_sides,
            0.0,
        ),
        regular_ring_y([lean_x, lean_z], trunk_h, r_top, trunk_sides, 0.0),
    ];
    b.add_lofted_rings(&trunk_rings, true, true);

    // Stacked faceted foliage tiers
    let tiers = 2 + (rng.next_u32() % 2) as usize; // 2..=3
    let crown_sides = 7 + (rng.next_u32() % 3) as usize; // 7..=9
    let mut y = trunk_h - 0.12;
    let mut tier_r = rng_range(rng, 0.95, 1.22);
    for i in 0..tiers {
        let tier_h = rng_range(rng, 0.78, 1.05) * (1.0 - (i as f32) * 0.10);
        let phase = (i as f32) * 0.55 + rng_range(rng, -0.15, 0.15);
        let center = [lean_x, lean_z];
        let base_ring = regular_ring_y(center, y, tier_r, crown_sides, phase);
        if i + 1 == tiers {
            b.add_pointed_rings(&[base_ring], [lean_x, y + tier_h, lean_z]);
        } else {
            let top_ring = regular_ring_y(
                center,
                y + tier_h * 0.78,
                tier_r * 0.42,
                crown_sides,
                phase + 0.18,
            );
            b.add_lofted_rings(&[base_ring, top_ring], true, true);
        }
        y += tier_h * 0.56;
        tier_r *= rng_range(rng, 0.68, 0.78);
    }
}

fn build_crystal(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let shards = 3 + (rng.next_u32() % 3) as usize; // 3..=5
    let base_sides = 7usize;
    let base_r = rng_range(rng, 0.44, 0.58);
    b.add_cylinder_y([0.0, 0.0], 0.0, 0.22, base_r, base_r * 0.78, base_sides);

    for i in 0..shards {
        let is_main = i == 0;
        let sides = if is_main {
            6
        } else {
            5 + (rng.next_u32() % 2) as usize
        };
        let radius = if is_main {
            rng_range(rng, 0.24, 0.30)
        } else {
            rng_range(rng, 0.13, 0.20)
        };
        let shaft_h = if is_main {
            rng_range(rng, 1.35, 1.85)
        } else {
            rng_range(rng, 0.70, 1.15)
        };
        let tip_h = radius * rng_range(rng, 1.8, 2.5);
        let tilt = if is_main {
            rng_range(rng, 0.0, 0.10)
        } else {
            rng_range(rng, 0.22, 0.48)
        };
        let az = if is_main {
            rng_range(rng, 0.0, TAU)
        } else {
            ((i - 1) as f32 / (shards - 1).max(1) as f32) * TAU + rng_range(rng, -0.35, 0.35)
        };
        let offset_r = if is_main {
            0.0
        } else {
            rng_range(rng, 0.14, 0.24)
        };
        let origin = [offset_r * az.cos(), 0.04, -offset_r * az.sin()];
        let tilt_axis = [-az.sin(), 0.0, -az.cos()];

        let r0 = regular_ring_y([0.0, 0.0], 0.0, radius, sides, az);
        let r1 = regular_ring_y([0.0, 0.0], shaft_h, radius * 0.86, sides, az);
        let apex = [0.0, shaft_h + tip_h, 0.0];

        let xform = |p: [f32; 3]| add(origin, rotate_axis_angle(p, tilt_axis, tilt));
        let r0w: Vec<[f32; 3]> = r0.into_iter().map(xform).collect();
        let r1w: Vec<[f32; 3]> = r1.into_iter().map(xform).collect();
        b.add_pointed_rings(&[r0w, r1w], xform(apex));
    }
}

fn build_ramp(b: &mut MeshBuilder, rng: &mut ChaCha8Rng) {
    let width = rng_range(rng, 1.4, 2.2);
    let length = rng_range(rng, 2.0, 3.0);
    let height = rng_range(rng, 0.9, 1.45);
    let hw = width * 0.5;
    let hl = length * 0.5;

    // Closed triangular wedge: low at +Z, high at -Z.
    let bl = [-hw, 0.0, hl];
    let br = [hw, 0.0, hl];
    let bkl = [-hw, 0.0, -hl];
    let bkr = [hw, 0.0, -hl];
    let bktl = [-hw, height, -hl];
    let bktr = [hw, height, -hl];

    // Slope (+Y, +Z)
    b.add_quad(bl, br, bktr, bktl);
    // Back (-Z)
    b.add_quad(bkr, bkl, bktl, bktr);
    // Bottom (-Y)
    b.add_quad(bkl, bkr, br, bl);
    // Right (+X)
    b.add_tri(br, bkr, bktr, [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]);
    // Left (-X)
    b.add_tri(bkl, bl, bktl, [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]);

    // Optional seeded side curbs flanking the slope
    if rng.next_u32().is_multiple_of(2) {
        let curb_w = 0.12;
        let curb_h = 0.12;
        for sx in [-hw, hw - curb_w] {
            let poly = [
                [hl, 0.0],
                [hl, curb_h],
                [-hl, height + curb_h],
                [-hl, height],
            ];
            // Map poly (z, y) directly into a tiny closed strip along X.
            let x0 = sx;
            let x1 = sx + curb_w;
            let p_x0: Vec<[f32; 3]> = poly.iter().map(|&[z, y]| [x0, y, z]).collect();
            let p_x1: Vec<[f32; 3]> = poly.iter().map(|&[z, y]| [x1, y, z]).collect();
            // Side caps (-X, +X)
            b.add_quad(p_x0[0], p_x0[1], p_x0[2], p_x0[3]);
            b.add_quad(p_x1[3], p_x1[2], p_x1[1], p_x1[0]);
            // Perimeter quads
            for i in 0..4 {
                let j = (i + 1) % 4;
                b.add_quad(p_x0[j], p_x0[i], p_x1[i], p_x1[j]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// GLB 2.0 Binary Packer (deterministic field order via Serialize structs)
// -----------------------------------------------------------------------------

#[derive(Serialize)]
struct GltfRoot<'a> {
    asset: GltfAsset<'a>,
    scene: usize,
    scenes: Vec<GltfScene>,
    nodes: Vec<GltfNode<'a>>,
    materials: Vec<GltfMaterial>,
    meshes: Vec<GltfMesh<'a>>,
    buffers: Vec<GltfBuffer>,
    #[serde(rename = "bufferViews")]
    buffer_views: Vec<GltfBufferView>,
    accessors: Vec<GltfAccessor<'a>>,
}

#[derive(Serialize)]
struct GltfAsset<'a> {
    version: &'a str,
    generator: &'a str,
}

#[derive(Serialize)]
struct GltfScene {
    nodes: Vec<usize>,
}

#[derive(Serialize)]
struct GltfNode<'a> {
    mesh: usize,
    name: &'a str,
}

#[derive(Serialize)]
struct GltfMaterial {
    name: String,
    #[serde(rename = "pbrMetallicRoughness")]
    pbr_metallic_roughness: GltfPbrMetallicRoughness,
}

#[derive(Serialize)]
struct GltfPbrMetallicRoughness {
    #[serde(rename = "baseColorFactor")]
    base_color_factor: [f32; 4],
    #[serde(rename = "metallicFactor")]
    metallic_factor: f32,
    #[serde(rename = "roughnessFactor")]
    roughness_factor: f32,
}

#[derive(Serialize)]
struct GltfMesh<'a> {
    name: &'a str,
    primitives: Vec<GltfPrimitive>,
}

#[derive(Serialize)]
struct GltfPrimitive {
    attributes: GltfAttributes,
    indices: usize,
    material: usize,
    mode: u32,
}

#[derive(Serialize)]
struct GltfAttributes {
    #[serde(rename = "POSITION")]
    position: usize,
    #[serde(rename = "NORMAL")]
    normal: usize,
    #[serde(rename = "TEXCOORD_0")]
    texcoord_0: usize,
}

#[derive(Serialize)]
struct GltfBuffer {
    #[serde(rename = "byteLength")]
    byte_length: usize,
}

#[derive(Serialize)]
struct GltfBufferView {
    buffer: usize,
    #[serde(rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    target: u32,
}

#[derive(Serialize)]
struct GltfAccessor<'a> {
    #[serde(rename = "bufferView")]
    buffer_view: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    kind: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<[f32; 3]>,
}

fn pack_glb(
    name: &str,
    b: &MeshBuilder,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    color: [f32; 4],
    metallic: f32,
    roughness: f32,
) -> Result<Vec<u8>, ProcgenError> {
    let mut bin = Vec::with_capacity(
        b.positions.len() * 12 + b.normals.len() * 12 + b.uvs.len() * 8 + b.indices.len() * 4,
    );

    let pos_off = bin.len();
    for p in &b.positions {
        for &c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in &b.normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    for uv in &b.uvs {
        for &c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;

    let idx_off = bin.len();
    for &idx in &b.indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_len = bin.len() - idx_off;

    while !bin.len().is_multiple_of(4) {
        bin.push(0x00);
    }

    let root = GltfRoot {
        asset: GltfAsset {
            version: "2.0",
            generator: "zulvox-procgen",
        },
        scene: 0,
        scenes: vec![GltfScene { nodes: vec![0] }],
        nodes: vec![GltfNode { mesh: 0, name }],
        materials: vec![GltfMaterial {
            name: format!("{name}_mat"),
            pbr_metallic_roughness: GltfPbrMetallicRoughness {
                base_color_factor: color,
                metallic_factor: metallic,
                roughness_factor: roughness,
            },
        }],
        meshes: vec![GltfMesh {
            name,
            primitives: vec![GltfPrimitive {
                attributes: GltfAttributes {
                    position: 0,
                    normal: 1,
                    texcoord_0: 2,
                },
                indices: 3,
                material: 0,
                mode: MODE_TRIANGLES,
            }],
        }],
        buffers: vec![GltfBuffer {
            byte_length: bin.len(),
        }],
        buffer_views: vec![
            GltfBufferView {
                buffer: 0,
                byte_offset: pos_off,
                byte_length: pos_len,
                target: TARGET_ARRAY_BUFFER,
            },
            GltfBufferView {
                buffer: 0,
                byte_offset: norm_off,
                byte_length: norm_len,
                target: TARGET_ARRAY_BUFFER,
            },
            GltfBufferView {
                buffer: 0,
                byte_offset: uv_off,
                byte_length: uv_len,
                target: TARGET_ARRAY_BUFFER,
            },
            GltfBufferView {
                buffer: 0,
                byte_offset: idx_off,
                byte_length: idx_len,
                target: TARGET_ELEMENT_ARRAY_BUFFER,
            },
        ],
        accessors: vec![
            GltfAccessor {
                buffer_view: 0,
                component_type: COMPONENT_FLOAT,
                count: b.positions.len(),
                kind: "VEC3",
                min: Some(bounds_min),
                max: Some(bounds_max),
            },
            GltfAccessor {
                buffer_view: 1,
                component_type: COMPONENT_FLOAT,
                count: b.normals.len(),
                kind: "VEC3",
                min: None,
                max: None,
            },
            GltfAccessor {
                buffer_view: 2,
                component_type: COMPONENT_FLOAT,
                count: b.uvs.len(),
                kind: "VEC2",
                min: None,
                max: None,
            },
            GltfAccessor {
                buffer_view: 3,
                component_type: COMPONENT_UNSIGNED_INT,
                count: b.indices.len(),
                kind: "SCALAR",
                min: None,
                max: None,
            },
        ],
    };

    let mut json_bytes = serde_json::to_vec(&root)?;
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

    Ok(out)
}
