use glam::{Mat4, Vec3};
use zulvox_contract::VirtualGeometryConfig;

use crate::geometry::CpuMesh;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusterLod {
    pub index_offset: u32,
    pub index_count: u32,
    pub geom_error_m: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshletCluster {
    pub center: [f32; 3],
    pub radius: f32,
    pub cone_axis: [f32; 3],
    pub cone_cutoff: f32,
    pub lods: [ClusterLod; 3],
}

#[derive(Debug, Clone)]
pub struct VirtualMesh {
    pub cluster_size: u32,
    pub clusters: Vec<MeshletCluster>,
    pub packed_indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterRange {
    pub first_index: u32,
    pub index_count: u32,
    pub lod: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VirtualGeoStats {
    pub total_clusters: u32,
    pub visible_clusters: u32,
    pub culled_clusters: u32,
    pub lod0_clusters: u32,
    pub lod1_clusters: u32,
    pub lod2_clusters: u32,
    pub triangles_submitted: u32,
}

impl VirtualGeoStats {
    pub fn accumulate(&mut self, other: &Self) {
        self.total_clusters += other.total_clusters;
        self.visible_clusters += other.visible_clusters;
        self.culled_clusters += other.culled_clusters;
        self.lod0_clusters += other.lod0_clusters;
        self.lod1_clusters += other.lod1_clusters;
        self.lod2_clusters += other.lod2_clusters;
        self.triangles_submitted += other.triangles_submitted;
    }
}

fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

fn morton_code_3d(p: Vec3, min_b: Vec3, inv_span: Vec3) -> u32 {
    let nx = ((p.x - min_b.x) * inv_span.x).clamp(0.0, 1.0);
    let ny = ((p.y - min_b.y) * inv_span.y).clamp(0.0, 1.0);
    let nz = ((p.z - min_b.z) * inv_span.z).clamp(0.0, 1.0);
    let ix = (nx * 1023.0).round() as u32;
    let iy = (ny * 1023.0).round() as u32;
    let iz = (nz * 1023.0).round() as u32;
    (expand_bits_10(ix) << 2) | (expand_bits_10(iy) << 1) | expand_bits_10(iz)
}

fn compute_cluster_bounds(positions: &[Vec3], tris: &[[u32; 3]]) -> ([f32; 3], f32, [f32; 3], f32) {
    let mut unique = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        unique.push(t[0]);
        unique.push(t[1]);
        unique.push(t[2]);
    }
    unique.sort_unstable();
    unique.dedup();

    if unique.is_empty() {
        return ([0.0; 3], 0.0, [0.0, 1.0, 0.0], 1.0);
    }

    // Tight deterministic bounding sphere via AABB center + farthest point refinement.
    let first = positions[unique[0] as usize];
    let mut min_p = first;
    let mut max_p = first;
    for &vi in &unique {
        let p = positions[vi as usize];
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }
    let center = (min_p + max_p) * 0.5;
    let mut radius_sq = 0.0_f32;
    for &vi in &unique {
        let d2 = (positions[vi as usize] - center).length_squared();
        if d2 > radius_sq {
            radius_sq = d2;
        }
    }
    let radius = radius_sq.sqrt();

    let mut normal_sum = Vec3::ZERO;
    let mut face_normals = Vec::with_capacity(tris.len());
    for t in tris {
        let p0 = positions[t[0] as usize];
        let p1 = positions[t[1] as usize];
        let p2 = positions[t[2] as usize];
        let fnm = (p1 - p0).cross(p2 - p0).normalize_or(Vec3::ZERO);
        if fnm.length_squared() > 0.5 {
            normal_sum += fnm;
            face_normals.push(fnm);
        }
    }
    let axis = normal_sum.normalize_or(Vec3::Y);
    let cutoff = if face_normals.is_empty() || normal_sum.length_squared() < 1e-4 {
        1.0
    } else {
        let mut min_dot = 1.0_f32;
        for fnm in &face_normals {
            min_dot = min_dot.min(fnm.dot(axis));
        }
        if min_dot <= 0.0 {
            1.0
        } else {
            -(1.0 - min_dot * min_dot).max(0.0).sqrt()
        }
    };

    (center.to_array(), radius, axis.to_array(), cutoff)
}

fn simplify_cluster_grid(
    positions: &[Vec3],
    tris: &[[u32; 3]],
    min_b: Vec3,
    span: Vec3,
    grid_n: u32,
) -> (Vec<u32>, f32) {
    use std::collections::BTreeMap;

    let inv_span = Vec3::new(
        if span.x > 1e-5 { 1.0 / span.x } else { 0.0 },
        if span.y > 1e-5 { 1.0 / span.y } else { 0.0 },
        if span.z > 1e-5 { 1.0 / span.z } else { 0.0 },
    );
    let max_cell = grid_n.saturating_sub(1);
    let scale = max_cell as f32;

    let mut cell_verts: BTreeMap<(u32, u32, u32), Vec<u32>> = BTreeMap::new();
    let mut unique = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        unique.push(t[0]);
        unique.push(t[1]);
        unique.push(t[2]);
    }
    unique.sort_unstable();
    unique.dedup();

    let cell_of = |p: Vec3| -> (u32, u32, u32) {
        let ix = (((p.x - min_b.x) * inv_span.x).clamp(0.0, 1.0) * scale).round() as u32;
        let iy = (((p.y - min_b.y) * inv_span.y).clamp(0.0, 1.0) * scale).round() as u32;
        let iz = (((p.z - min_b.z) * inv_span.z).clamp(0.0, 1.0) * scale).round() as u32;
        (ix.min(max_cell), iy.min(max_cell), iz.min(max_cell))
    };

    for &vi in &unique {
        cell_verts
            .entry(cell_of(positions[vi as usize]))
            .or_default()
            .push(vi);
    }

    let mut vert_to_rep: BTreeMap<u32, u32> = BTreeMap::new();
    let mut max_disp = 0.0_f32;
    for verts in cell_verts.values() {
        let mut avg = Vec3::ZERO;
        for &vi in verts {
            avg += positions[vi as usize];
        }
        avg /= verts.len().max(1) as f32;
        let mut rep = verts[0];
        let mut best_d2 = (positions[rep as usize] - avg).length_squared();
        for &vi in &verts[1..] {
            let d2 = (positions[vi as usize] - avg).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                rep = vi;
            }
        }
        let rep_pos = positions[rep as usize];
        for &vi in verts {
            vert_to_rep.insert(vi, rep);
            let disp = (positions[vi as usize] - rep_pos).length();
            if disp > max_disp {
                max_disp = disp;
            }
        }
    }

    let mut out = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        let r0 = vert_to_rep[&t[0]];
        let r1 = vert_to_rep[&t[1]];
        let r2 = vert_to_rep[&t[2]];
        if r0 != r1 && r1 != r2 && r0 != r2 {
            out.push(r0);
            out.push(r1);
            out.push(r2);
        }
    }
    (out, max_disp)
}

fn build_simplified_lod(
    positions: &[Vec3],
    tris: &[[u32; 3]],
    cluster_radius: f32,
    target_tris: usize,
    max_prev_tris: usize,
    min_error: f32,
    grids: &[u32],
) -> Option<(Vec<u32>, f32)> {
    if tris.len() < 4 || target_tris == 0 {
        return None;
    }
    let first = positions[tris[0][0] as usize];
    let mut min_b = first;
    let mut max_b = first;
    for t in tris {
        for &vi in t {
            let p = positions[vi as usize];
            min_b = min_b.min(p);
            max_b = max_b.max(p);
        }
    }
    let span = max_b - min_b;

    let mut best: Option<(Vec<u32>, f32, usize)> = None;
    for &g in grids {
        let (indices, disp) = simplify_cluster_grid(positions, tris, min_b, span, g);
        let tri_count = indices.len() / 3;
        if tri_count == 0 || tri_count >= max_prev_tris {
            continue;
        }
        let score = tri_count.abs_diff(target_tris);
        if best.as_ref().is_none_or(|b| score < b.2) {
            best = Some((indices, disp, score));
        }
    }

    best.map(|(indices, disp, _)| {
        let tri_ratio_err =
            (1.0 - (indices.len() / 3) as f32 / tris.len().max(1) as f32) * cluster_radius * 0.12;
        let err = disp.max(tri_ratio_err).max(min_error + 1e-4);
        (indices, err)
    })
}

/// Partitions a mesh into spatially sorted meshlet clusters with a deterministic 3-level LOD hierarchy.
pub fn build_virtual_mesh(cpu: &CpuMesh, cluster_size: u32) -> VirtualMesh {
    let clamped_size = cluster_size.clamp(16, 256);
    let max_tris = clamped_size as usize;
    let positions: Vec<Vec3> = cpu
        .vertices
        .iter()
        .map(|v| Vec3::from_array(v.pos))
        .collect();
    let vert_count = positions.len();

    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(cpu.indices.len() / 3);
    for chunk in cpu.indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
        if (i0 as usize) >= vert_count || (i1 as usize) >= vert_count || (i2 as usize) >= vert_count
        {
            continue;
        }
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        tris.push([i0, i1, i2]);
    }

    if tris.is_empty() {
        return VirtualMesh {
            cluster_size: clamped_size,
            clusters: Vec::new(),
            packed_indices: Vec::new(),
        };
    }

    let first_c = (positions[tris[0][0] as usize]
        + positions[tris[0][1] as usize]
        + positions[tris[0][2] as usize])
        / 3.0;
    let mut min_c = first_c;
    let mut max_c = first_c;
    let mut keyed: Vec<(u32, usize, [u32; 3])> = Vec::with_capacity(tris.len());
    let mut centroids: Vec<Vec3> = Vec::with_capacity(tris.len());
    for &t in &tris {
        let c =
            (positions[t[0] as usize] + positions[t[1] as usize] + positions[t[2] as usize]) / 3.0;
        min_c = min_c.min(c);
        max_c = max_c.max(c);
        centroids.push(c);
    }
    let span = max_c - min_c;
    let inv_span = Vec3::new(
        if span.x > 1e-5 { 1.0 / span.x } else { 0.0 },
        if span.y > 1e-5 { 1.0 / span.y } else { 0.0 },
        if span.z > 1e-5 { 1.0 / span.z } else { 0.0 },
    );
    for (idx, (&t, &c)) in tris.iter().zip(centroids.iter()).enumerate() {
        keyed.push((morton_code_3d(c, min_c, inv_span), idx, t));
    }
    keyed.sort_unstable_by_key(|&(code, idx, _)| (code, idx));
    let sorted_tris: Vec<[u32; 3]> = keyed.into_iter().map(|(_, _, t)| t).collect();

    let num_clusters = sorted_tris.len().div_ceil(max_tris);
    let mut clusters = Vec::with_capacity(num_clusters);
    let mut packed_indices = Vec::with_capacity(sorted_tris.len() * 6);
    let mut lod1_staging: Vec<u32> = Vec::with_capacity(sorted_tris.len() * 2);
    let mut lod2_staging: Vec<u32> = Vec::with_capacity(sorted_tris.len());
    // Track whether each cluster's LOD1 / LOD2 used staged indices (true) vs aliased a prior LOD (false).
    let mut lod1_staged: Vec<bool> = Vec::with_capacity(num_clusters);
    let mut lod2_staged: Vec<bool> = Vec::with_capacity(num_clusters);

    for chunk in sorted_tris.chunks(max_tris) {
        let (center, radius, cone_axis, cone_cutoff) = compute_cluster_bounds(&positions, chunk);
        let lod0_tris = chunk.len();

        let lod0_off = packed_indices.len() as u32;
        for t in chunk {
            packed_indices.extend_from_slice(t);
        }
        let lod0 = ClusterLod {
            index_offset: lod0_off,
            index_count: (lod0_tris * 3) as u32,
            geom_error_m: 0.0,
        };

        let target_lod1 = (lod0_tris / 2).max(1);
        let lod1_data = build_simplified_lod(
            &positions,
            chunk,
            radius,
            target_lod1,
            lod0_tris,
            0.0,
            &[12, 10, 8, 6, 5, 4, 3, 2],
        );
        let (lod1, lod1_tris_count, is_lod1_staged) = if let Some((idx1, err1)) = lod1_data {
            let off = lod1_staging.len() as u32;
            let count = idx1.len() as u32;
            lod1_staging.extend_from_slice(&idx1);
            (
                ClusterLod {
                    index_offset: off,
                    index_count: count,
                    geom_error_m: err1,
                },
                (count / 3) as usize,
                true,
            )
        } else {
            // Tiny/flat cluster: alias LOD0 cleanly so indices remain valid.
            (lod0, lod0_tris, false)
        };
        lod1_staged.push(is_lod1_staged);

        let target_lod2 = (lod0_tris / 4).max(1);
        let lod2_data = build_simplified_lod(
            &positions,
            chunk,
            radius,
            target_lod2,
            lod1_tris_count,
            lod1.geom_error_m,
            &[6, 5, 4, 3, 2],
        );
        let (lod2, is_lod2_staged) = if let Some((idx2, err2)) = lod2_data {
            let off = lod2_staging.len() as u32;
            let count = idx2.len() as u32;
            lod2_staging.extend_from_slice(&idx2);
            (
                ClusterLod {
                    index_offset: off,
                    index_count: count,
                    geom_error_m: err2,
                },
                true,
            )
        } else {
            (lod1, false)
        };
        lod2_staged.push(is_lod2_staged);

        clusters.push(MeshletCluster {
            center,
            radius,
            cone_axis,
            cone_cutoff,
            lods: [lod0, lod1, lod2],
        });
    }

    // Group packed_indices strictly by LOD tier: [all LOD0, all LOD1, all LOD2].
    let lod1_base = packed_indices.len() as u32;
    packed_indices.extend_from_slice(&lod1_staging);
    let lod2_base = packed_indices.len() as u32;
    packed_indices.extend_from_slice(&lod2_staging);

    for (i, c) in clusters.iter_mut().enumerate() {
        if lod1_staged[i] {
            c.lods[1].index_offset += lod1_base;
        }
        if lod2_staged[i] {
            c.lods[2].index_offset += lod2_base;
        } else {
            c.lods[2] = c.lods[1];
        }
    }

    VirtualMesh {
        cluster_size: clamped_size,
        clusters,
        packed_indices,
    }
}

/// Coalesces adjacent contiguous cluster index ranges (`prev.first_index + prev.index_count == next.first_index`)
/// into merged draw spans to reduce `draw_indexed` calls.
pub fn coalesce_cluster_ranges(ranges: &[ClusterRange]) -> Vec<ClusterRange> {
    let mut out: Vec<ClusterRange> = Vec::with_capacity(ranges.len());
    for &r in ranges {
        if r.index_count == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.first_index + last.index_count == r.first_index
        {
            last.index_count += r.index_count;
            continue;
        }
        out.push(r);
    }
    out
}

/// Transforms a local-space AABB into a tight world-space AABB under arbitrary affine `model`.
pub fn transform_aabb(
    model: Mat4,
    local_min: [f32; 3],
    local_max: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let mut w_min = model.w_axis.truncate();
    let mut w_max = w_min;
    let cols = [
        model.x_axis.truncate(),
        model.y_axis.truncate(),
        model.z_axis.truncate(),
    ];
    for i in 0..3 {
        let c = cols[i];
        let a = c * local_min[i];
        let b = c * local_max[i];
        w_min += a.min(b);
        w_max += a.max(b);
    }
    (w_min.to_array(), w_max.to_array())
}

/// Conservative world-space AABB vs 6-plane frustum intersection test.
pub fn aabb_in_frustum(min: [f32; 3], max: [f32; 3], planes: &[[f32; 4]; 6]) -> bool {
    const EPS: f32 = 0.05;
    for p in planes {
        let px = if p[0] >= 0.0 { max[0] } else { min[0] };
        let py = if p[1] >= 0.0 { max[1] } else { min[1] };
        let pz = if p[2] >= 0.0 { max[2] } else { min[2] };
        if p[0] * px + p[1] * py + p[2] * pz + p[3] < -EPS {
            return false;
        }
    }
    true
}

/// Extracts 6 normalized inward-facing frustum planes for right-handed `[0, 1]` DX12/WGPU clip depth.
pub fn extract_frustum_planes(view_proj: Mat4) -> [[f32; 4]; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);

    let raw = [
        r3 + r0, // Left
        r3 - r0, // Right
        r3 + r1, // Bottom
        r3 - r1, // Top
        r2,      // Near (z_clip >= 0 for [0, 1] depth)
        r3 - r2, // Far  (z_clip <= w)
    ];

    raw.map(|p| {
        let len = Vec3::new(p.x, p.y, p.z).length();
        if len > 1e-6 {
            (p / len).to_array()
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    })
}

/// Performs per-cluster bounding-sphere frustum culling and screen-space-error LOD selection.
pub fn select_visible_clusters(
    vmesh: &VirtualMesh,
    model: Mat4,
    frustum_planes: &[[f32; 4]; 6],
    cam_pos: Vec3,
    viewport_h: f32,
    fov_rad: f32,
    cfg: &VirtualGeometryConfig,
) -> (Vec<ClusterRange>, VirtualGeoStats) {
    let mut stats = VirtualGeoStats {
        total_clusters: vmesh.clusters.len() as u32,
        ..VirtualGeoStats::default()
    };
    let mut out = Vec::with_capacity(vmesh.clusters.len());

    let max_scale = model
        .x_axis
        .truncate()
        .length()
        .max(model.y_axis.truncate().length())
        .max(model.z_axis.truncate().length())
        .max(1e-5);
    let tan_half_fov = (fov_rad.clamp(0.1, 3.0) * 0.5).tan().max(1e-4);
    let proj_factor = viewport_h.max(1.0) / (2.0 * tan_half_fov);
    let bias_mul = 2.0_f32.powf(cfg.lod_bias.clamp(-8.0, 8.0));
    let threshold = cfg.error_threshold_px.max(0.0);

    for c in &vmesh.clusters {
        let wc = model.transform_point3(Vec3::from_array(c.center));
        let wr = c.radius * max_scale;

        if cfg.frustum_cull {
            let mut culled = false;
            for p in frustum_planes {
                let d = p[0] * wc.x + p[1] * wc.y + p[2] * wc.z + p[3];
                if d < -wr {
                    culled = true;
                    break;
                }
            }
            if culled {
                stats.culled_clusters += 1;
                continue;
            }
        }

        let eff_dist = ((wc - cam_pos).length() - wr).max(0.1);
        let mut chosen = 0usize;
        for lod_idx in [2usize, 1usize, 0usize] {
            if lod_idx == 0 {
                chosen = 0;
                break;
            }
            let world_err = c.lods[lod_idx].geom_error_m * max_scale;
            let px_err = (world_err / eff_dist) * proj_factor * bias_mul;
            if px_err <= threshold {
                chosen = lod_idx;
                break;
            }
        }

        let lod_info = c.lods[chosen];
        if lod_info.index_count == 0 {
            stats.culled_clusters += 1;
            continue;
        }
        stats.visible_clusters += 1;
        match chosen {
            0 => stats.lod0_clusters += 1,
            1 => stats.lod1_clusters += 1,
            _ => stats.lod2_clusters += 1,
        }
        stats.triangles_submitted += lod_info.index_count / 3;
        out.push(ClusterRange {
            first_index: lod_info.index_offset,
            index_count: lod_info.index_count,
            lod: chosen as u8,
        });
    }

    (out, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Vertex3D, build_builtin_mesh};

    fn make_subdivided_grid(nx: u32, nz: u32) -> CpuMesh {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for z in 0..=nz {
            for x in 0..=nx {
                let fx = x as f32 / nx as f32 * 8.0 - 4.0;
                let fz = z as f32 / nz as f32 * 8.0 - 4.0;
                let fy = (fx * 0.8).sin() * (fz * 0.8).cos() * 0.35;
                vertices.push(Vertex3D {
                    pos: [fx, fy, fz],
                    normal: [0.0, 1.0, 0.0],
                    uv: [x as f32 / nx as f32, z as f32 / nz as f32],
                    color: [1.0; 4],
                });
            }
        }
        let stride = nx + 1;
        for z in 0..nz {
            for x in 0..nx {
                let a = z * stride + x;
                let b = a + stride;
                indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        CpuMesh::simple(vertices, indices, [1.0; 4], 0.0, 0.5)
    }

    #[test]
    fn virtual_mesh_handles_tiny_box_with_valid_indices() {
        let box_mesh = build_builtin_mesh("builtin:box");
        let vmesh = build_virtual_mesh(&box_mesh, 64);
        assert_eq!(vmesh.clusters.len(), 1);
        for lod in &vmesh.clusters[0].lods {
            assert!(lod.index_count > 0 && lod.index_count.is_multiple_of(3));
            let end = (lod.index_offset + lod.index_count) as usize;
            assert!(end <= vmesh.packed_indices.len());
            for &idx in &vmesh.packed_indices[lod.index_offset as usize..end] {
                assert!((idx as usize) < box_mesh.vertices.len());
            }
        }
    }

    #[test]
    fn frustum_culling_skips_offscreen_clusters() {
        let mesh = make_subdivided_grid(20, 20);
        let vmesh = build_virtual_mesh(&mesh, 64);
        assert!(vmesh.clusters.len() >= 8);

        let view = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.0, 3.0, 12.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
        );
        let proj = glam::camera::rh::proj::directx::perspective(
            45.0_f32.to_radians(),
            16.0 / 9.0,
            0.1,
            100.0,
        );
        let planes = extract_frustum_planes(proj * view);
        let cfg = VirtualGeometryConfig::default();

        let (vis_on, stats_on) = select_visible_clusters(
            &vmesh,
            Mat4::IDENTITY,
            &planes,
            Vec3::new(0.0, 3.0, 12.0),
            720.0,
            45.0_f32.to_radians(),
            &cfg,
        );
        assert_eq!(vis_on.len() as u32, stats_on.visible_clusters);
        assert!(stats_on.visible_clusters > 0);

        let (vis_off, stats_off) = select_visible_clusters(
            &vmesh,
            Mat4::from_translation(Vec3::new(100.0, 0.0, 0.0)),
            &planes,
            Vec3::new(0.0, 3.0, 12.0),
            720.0,
            45.0_f32.to_radians(),
            &cfg,
        );
        assert!(vis_off.is_empty());
        assert_eq!(stats_off.culled_clusters, stats_off.total_clusters);
    }

    #[test]
    fn increasing_distance_drives_monotonic_lod_transitions() {
        let mesh = make_subdivided_grid(24, 24);
        let vmesh = build_virtual_mesh(&mesh, 64);
        assert!(vmesh.clusters.len() >= 8);
        let mut saw_strict_hierarchy = false;
        for c in &vmesh.clusters {
            if c.lods[0].index_count > c.lods[1].index_count
                && c.lods[1].index_count > c.lods[2].index_count
                && c.lods[0].geom_error_m < c.lods[1].geom_error_m
                && c.lods[1].geom_error_m < c.lods[2].geom_error_m
            {
                saw_strict_hierarchy = true;
            }
        }
        assert!(
            saw_strict_hierarchy,
            "expected strict LOD0 > LOD1 > LOD2 triangle reduction"
        );

        let cfg = VirtualGeometryConfig {
            enabled: true,
            cluster_size: 64,
            lod_bias: 0.0,
            error_threshold_px: 1.5,
            frustum_cull: false,
            gpu_cull: true,
            hi_z_occlusion: true,
        };
        let planes = [[0.0, 0.0, 0.0, 1.0]; 6];
        let mut prev_tris = u32::MAX;
        let mut saw_lod0 = false;
        let mut saw_lod1 = false;
        let mut saw_lod2 = false;

        for dist in [1.0_f32, 12.0, 40.0, 120.0, 400.0] {
            let (_, stats) = select_visible_clusters(
                &vmesh,
                Mat4::IDENTITY,
                &planes,
                Vec3::new(0.0, 0.0, dist),
                720.0,
                45.0_f32.to_radians(),
                &cfg,
            );
            assert!(
                stats.triangles_submitted <= prev_tris,
                "triangle count must decrease monotonically as distance increases (dist={dist}, {} > {prev_tris})",
                stats.triangles_submitted
            );
            prev_tris = stats.triangles_submitted;
            saw_lod0 |= stats.lod0_clusters > 0;
            saw_lod1 |= stats.lod1_clusters > 0;
            saw_lod2 |= stats.lod2_clusters > 0;
        }
        assert!(saw_lod0, "close distance should select LOD0");
        assert!(saw_lod1, "mid distance should select LOD1");
        assert!(saw_lod2, "far distance should select LOD2");
    }

    #[test]
    fn packed_indices_group_by_lod_and_coalesce_adjacent_ranges() {
        let mesh = make_subdivided_grid(24, 24);
        let vmesh = build_virtual_mesh(&mesh, 64);
        assert!(vmesh.clusters.len() >= 8);

        // Verify all LOD0 ranges are packed contiguously at the front of packed_indices.
        let mut cursor = 0u32;
        for c in &vmesh.clusters {
            assert_eq!(c.lods[0].index_offset, cursor);
            cursor += c.lods[0].index_count;
        }
        // Verify non-aliased LOD1 ranges follow contiguously after LOD0.
        for c in &vmesh.clusters {
            if c.lods[1].index_offset != c.lods[0].index_offset {
                assert_eq!(c.lods[1].index_offset, cursor);
                cursor += c.lods[1].index_count;
            }
        }
        // Verify non-aliased LOD2 ranges follow contiguously after LOD1.
        for c in &vmesh.clusters {
            if c.lods[2].index_offset != c.lods[1].index_offset {
                assert_eq!(c.lods[2].index_offset, cursor);
                cursor += c.lods[2].index_count;
            }
        }
        assert_eq!(cursor as usize, vmesh.packed_indices.len());

        // Close view: all clusters at LOD0 coalesce into a single draw range.
        let cfg = VirtualGeometryConfig {
            enabled: true,
            cluster_size: 64,
            lod_bias: 0.0,
            error_threshold_px: 1.5,
            frustum_cull: false,
            gpu_cull: true,
            hi_z_occlusion: true,
        };
        let planes = [[0.0, 0.0, 0.0, 1.0]; 6];
        let (ranges_close, stats_close) = select_visible_clusters(
            &vmesh,
            Mat4::IDENTITY,
            &planes,
            Vec3::new(0.0, 0.0, 0.5),
            720.0,
            45.0_f32.to_radians(),
            &cfg,
        );
        assert_eq!(ranges_close.len() as u32, stats_close.visible_clusters);
        let coalesced = coalesce_cluster_ranges(&ranges_close);
        assert_eq!(
            coalesced.len(),
            1,
            "contiguous LOD0 clusters should coalesce to 1 span"
        );
        assert_eq!(
            coalesced[0].index_count,
            stats_close.triangles_submitted * 3
        );
    }

    #[test]
    fn aabb_transform_and_frustum_culling_work_accurately() {
        let view = glam::camera::rh::view::look_at_mat4(
            Vec3::new(0.0, 2.0, 10.0),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::Y,
        );
        let proj = glam::camera::rh::proj::directx::perspective(
            45.0_f32.to_radians(),
            16.0 / 9.0,
            0.1,
            50.0,
        );
        let planes = extract_frustum_planes(proj * view);

        let (min_in, max_in) = transform_aabb(
            Mat4::from_scale(Vec3::new(2.0, 1.0, 2.0)),
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
        );
        assert!(aabb_in_frustum(min_in, max_in, &planes));

        let (min_out, max_out) = transform_aabb(
            Mat4::from_translation(Vec3::new(80.0, 0.0, 0.0)),
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
        );
        assert!(!aabb_in_frustum(min_out, max_out, &planes));

        let (min_behind, max_behind) = transform_aabb(
            Mat4::from_translation(Vec3::new(0.0, 2.0, 20.0)),
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, 0.5],
        );
        assert!(!aabb_in_frustum(min_behind, max_behind, &planes));
    }
}
