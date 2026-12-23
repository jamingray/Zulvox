//! Deterministic procedural rigged humanoid `.glb` (glTF 2.0 binary) generator.

use std::fs;
use std::path::Path;

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::AnimError;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;
const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;
const MODE_TRIANGLES: u32 = 4;

const JOINT_ROOT: usize = 0;
const JOINT_TORSO: usize = 1;
const JOINT_HEAD: usize = 2;
const JOINT_ARM_L: usize = 3;
const JOINT_ARM_R: usize = 4;
const JOINT_LEG_L: usize = 5;
const JOINT_LEG_R: usize = 6;
const JOINT_COUNT: usize = 7;

const JOINT_NAMES: [&str; JOINT_COUNT] =
    ["root", "torso", "head", "arm_l", "arm_r", "leg_l", "leg_r"];

/// Parameters driving procedural rigged humanoid `.glb` generation.
/// Colors are linear RGBA `[r, g, b, a]` matching glTF 2.0 `COLOR_0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RiggedCharacterSpec {
    pub style: String,
    pub seed: u64,
    pub height: f32,
    pub primary_color: [f32; 4],
    pub secondary_color: [f32; 4],
    pub accent_color: [f32; 4],
}

fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn hex_linear(rgb: u32) -> [f32; 4] {
    let r = ((rgb >> 16) & 0xFF) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xFF) as f32 / 255.0;
    let b = (rgb & 0xFF) as f32 / 255.0;
    [srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0]
}

fn scale_rgb(c: [f32; 4], factor: f32) -> [f32; 4] {
    [
        (c[0] * factor).clamp(0.0, 1.0),
        (c[1] * factor).clamp(0.0, 1.0),
        (c[2] * factor).clamp(0.0, 1.0),
        c[3],
    ]
}

fn seed_tint(seed: u64) -> f32 {
    // Deterministic subtle luminance shift in [0.96, 1.04] using splitmix64.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (z & 0xFFFF) as f32 / 65535.0;
    0.96 + u * 0.08
}

impl RiggedCharacterSpec {
    /// Creates a readable character preset (`"hero"` or `"guardian"`).
    pub fn preset(style: &str, seed: u64) -> Self {
        let tint = seed_tint(seed);
        match style.to_ascii_lowercase().as_str() {
            "guardian" => Self {
                style: "guardian".to_string(),
                seed,
                height: 1.75,
                primary_color: scale_rgb(hex_linear(0xDC2626), tint), // crimson armor
                secondary_color: scale_rgb(hex_linear(0x475569), tint), // iron plate
                accent_color: scale_rgb(hex_linear(0xCD7F32), tint),  // bronze trim
            },
            _ => Self {
                style: if style.is_empty() {
                    "hero".to_string()
                } else {
                    style.to_string()
                },
                seed,
                height: 1.75,
                primary_color: scale_rgb(hex_linear(0x2563EB), tint), // cobalt tunic
                secondary_color: scale_rgb(hex_linear(0x06B6D4), tint), // cyan trim/sash
                accent_color: scale_rgb(hex_linear(0xF59E0B), tint),  // gold trim
            },
        }
    }
}

struct RigMeshBuilder {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    colors: Vec<[f32; 4]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl RigMeshBuilder {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            colors: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_quad(&mut self, pts: [[f32; 3]; 4], normal: [f32; 3], color: [f32; 4], joint: usize) {
        let base = self.positions.len() as u32;
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let j = [joint as u16, 0, 0, 0];
        let w = [1.0, 0.0, 0.0, 0.0];
        for i in 0..4 {
            self.positions.push(pts[i]);
            self.normals.push(normal);
            self.uvs.push(uvs[i]);
            self.colors.push(color);
            self.joints.push(j);
            self.weights.push(w);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Adds an axis-aligned watertight CCW box spanning `[min, max]` assigned to `joint`.
    fn add_box(&mut self, min: [f32; 3], max: [f32; 3], color: [f32; 4], joint: usize) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        // +Z front
        self.push_quad(
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            color,
            joint,
        );
        // -Z back
        self.push_quad(
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            [0.0, 0.0, -1.0],
            color,
            joint,
        );
        // +X right
        self.push_quad(
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            [1.0, 0.0, 0.0],
            color,
            joint,
        );
        // -X left
        self.push_quad(
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            [-1.0, 0.0, 0.0],
            color,
            joint,
        );
        // +Y top
        self.push_quad(
            [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
            [0.0, 1.0, 0.0],
            color,
            joint,
        );
        // -Y bottom
        self.push_quad(
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
            color,
            joint,
        );
    }

    /// Adds a flat-shaded CCW octahedron centered at `center` with half-extents `radius`.
    fn add_octahedron(
        &mut self,
        center: [f32; 3],
        radius: [f32; 3],
        color: [f32; 4],
        joint: usize,
    ) {
        let c = Vec3::from_array(center);
        let [rx, ry, rz] = radius;
        let top = c + Vec3::new(0.0, ry, 0.0);
        let bot = c + Vec3::new(0.0, -ry, 0.0);
        let px = c + Vec3::new(rx, 0.0, 0.0);
        let nx = c + Vec3::new(-rx, 0.0, 0.0);
        let pz = c + Vec3::new(0.0, 0.0, rz);
        let nz = c + Vec3::new(0.0, 0.0, -rz);

        let faces = [
            (top, pz, px),
            (top, px, nz),
            (top, nz, nx),
            (top, nx, pz),
            (bot, px, pz),
            (bot, nz, px),
            (bot, nx, nz),
            (bot, pz, nx),
        ];
        for (a, b, d) in faces {
            let n = (b - a).cross(d - a).try_normalize().unwrap_or(Vec3::Y);
            let base = self.positions.len() as u32;
            for (pt, uv) in [(a, [0.5, 0.0]), (b, [0.0, 1.0]), (d, [1.0, 1.0])] {
                self.positions.push(pt.to_array());
                self.normals.push(n.to_array());
                self.uvs.push(uv);
                self.colors.push(color);
                self.joints.push([joint as u16, 0, 0, 0]);
                self.weights.push([1.0, 0.0, 0.0, 0.0]);
            }
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
    }

    fn rotate_y_180(&mut self) {
        let clean = |v: f32| if v == 0.0 { 0.0 } else { v };
        for p in &mut self.positions {
            p[0] = clean(-p[0]);
            p[2] = clean(-p[2]);
        }
        for n in &mut self.normals {
            n[0] = clean(-n[0]);
            n[2] = clean(-n[2]);
        }
        for j in &mut self.joints {
            j[0] = match j[0] as usize {
                JOINT_ARM_L => JOINT_ARM_R as u16,
                JOINT_ARM_R => JOINT_ARM_L as u16,
                JOINT_LEG_L => JOINT_LEG_R as u16,
                JOINT_LEG_R => JOINT_LEG_L as u16,
                other => other as u16,
            };
        }
    }

    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        (mn, mx)
    }
}

struct ClipTrackSpec {
    joint_idx: usize,
    is_translation: bool,
    times: Vec<f32>,
    values: Vec<[f32; 4]>,
}

struct ClipSpec {
    name: &'static str,
    tracks: Vec<ClipTrackSpec>,
}

fn rot_x(deg: f32) -> [f32; 4] {
    Quat::from_rotation_x(deg.to_radians()).to_array()
}

fn rot_xy(x_deg: f32, y_deg: f32) -> [f32; 4] {
    (Quat::from_rotation_y(y_deg.to_radians()) * Quat::from_rotation_x(x_deg.to_radians()))
        .normalize()
        .to_array()
}

fn rot_xz(x_deg: f32, z_deg: f32) -> [f32; 4] {
    (Quat::from_rotation_z(z_deg.to_radians()) * Quat::from_rotation_x(x_deg.to_radians()))
        .normalize()
        .to_array()
}

fn vec3_val(v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], 0.0]
}

fn build_character_geometry(
    spec: &RiggedCharacterSpec,
    is_guardian: bool,
    s: f32,
    shoulder_x: f32,
    hip_x: f32,
) -> RigMeshBuilder {
    let mut b = RigMeshBuilder::new();
    let primary = spec.primary_color;
    let secondary = spec.secondary_color;
    let accent = spec.accent_color;
    let skin = hex_linear(0xE8B896);
    let hair = hex_linear(0x1E293B);
    let leather = hex_linear(0x2B3446);
    let dark_iron = scale_rgb(secondary, 0.55);
    let eye_dark = hex_linear(0x0F172A);
    let visor_glow = hex_linear(0xFF8C1A);

    // Legs & boots (grounded at EXACTLY y = 0.0).
    for (joint, side) in [(JOINT_LEG_L, -1.0_f32), (JOINT_LEG_R, 1.0_f32)] {
        let cx = side * hip_x;
        let leg_hw = if is_guardian { 0.088 * s } else { 0.078 * s };
        let leg_hd = if is_guardian { 0.092 * s } else { 0.082 * s };
        let boot_hw = leg_hw * 1.12;
        let leg_col = if is_guardian {
            secondary
        } else {
            scale_rgb(primary, 0.58)
        };
        let boot_col = if is_guardian { dark_iron } else { leather };

        // Built in local +Z front space, then rotated 180° around Y into canonical -Z forward at the end.
        // Boot sole sits flush on y = 0.0 and extends slightly forward (becomes -Z after rotate_y_180).
        b.add_box(
            [cx - boot_hw, 0.0, -0.095 * s],
            [cx + boot_hw, 0.14 * s, 0.165 * s],
            boot_col,
            joint,
        );
        // Boot cuff trim.
        b.add_box(
            [cx - boot_hw * 1.04, 0.135 * s, -0.098 * s],
            [cx + boot_hw * 1.04, 0.18 * s, 0.105 * s],
            accent,
            joint,
        );
        // Leg shaft up to pelvis overlap (0.82*s).
        b.add_box(
            [cx - leg_hw, 0.14 * s, -leg_hd],
            [cx + leg_hw, 0.82 * s, leg_hd],
            leg_col,
            joint,
        );
        // Knee guard on +Z face.
        b.add_box(
            [cx - leg_hw * 0.72, 0.41 * s, leg_hd - 0.005 * s],
            [cx + leg_hw * 0.72, 0.51 * s, leg_hd + 0.032 * s],
            if is_guardian { accent } else { secondary },
            joint,
        );
    }

    // Torso, belt, cape/backplate, neck.
    let torso_hw = if is_guardian { 0.25 * s } else { 0.215 * s };
    let torso_hd = if is_guardian { 0.15 * s } else { 0.13 * s };

    // Pelvis / belt band.
    b.add_box(
        [-torso_hw * 0.96, 0.78 * s, -torso_hd * 0.94],
        [torso_hw * 0.96, 0.91 * s, torso_hd * 0.94],
        if is_guardian { dark_iron } else { leather },
        JOINT_TORSO,
    );
    // Belt buckle on +Z.
    b.add_box(
        [-0.065 * s, 0.80 * s, torso_hd * 0.92],
        [0.065 * s, 0.89 * s, torso_hd * 1.08],
        accent,
        JOINT_TORSO,
    );
    // Chest block.
    b.add_box(
        [-torso_hw, 0.90 * s, -torso_hd],
        [torso_hw, 1.33 * s, torso_hd],
        primary,
        JOINT_TORSO,
    );
    // Neck collar.
    b.add_box(
        [-0.072 * s, 1.31 * s, -0.072 * s],
        [0.072 * s, 1.40 * s, 0.072 * s],
        if is_guardian { dark_iron } else { skin },
        JOINT_TORSO,
    );

    if is_guardian {
        // Heavy armored chest ridge + bronze trim bands.
        b.add_box(
            [-torso_hw * 0.82, 1.04 * s, torso_hd - 0.005 * s],
            [torso_hw * 0.82, 1.29 * s, torso_hd + 0.048 * s],
            secondary,
            JOINT_TORSO,
        );
        b.add_box(
            [-torso_hw * 1.04, 1.26 * s, -torso_hd * 1.04],
            [torso_hw * 1.04, 1.335 * s, torso_hd * 1.04],
            accent,
            JOINT_TORSO,
        );
        // Glowing core diamond on chest.
        b.add_octahedron(
            [0.0, 1.15 * s, torso_hd + 0.055 * s],
            [0.06 * s, 0.075 * s, 0.032 * s],
            visor_glow,
            JOINT_TORSO,
        );
        // Armored back reactor pack & glowing spine gem (-Z).
        b.add_box(
            [-0.17 * s, 0.98 * s, -torso_hd - 0.08 * s],
            [0.17 * s, 1.30 * s, -torso_hd],
            dark_iron,
            JOINT_TORSO,
        );
        b.add_octahedron(
            [0.0, 1.14 * s, -torso_hd - 0.085 * s],
            [0.05 * s, 0.08 * s, 0.035 * s],
            visor_glow,
            JOINT_TORSO,
        );
        // Armored front/back tassets (loin plates).
        b.add_box(
            [-0.18 * s, 0.65 * s, torso_hd * 0.72],
            [0.18 * s, 0.81 * s, torso_hd * 0.98],
            primary,
            JOINT_TORSO,
        );
        b.add_box(
            [-0.18 * s, 0.66 * s, -torso_hd * 0.98],
            [0.18 * s, 0.81 * s, -torso_hd * 0.72],
            primary,
            JOINT_TORSO,
        );
    } else {
        // Hero cyan sash/tabard down front + gold chest emblem.
        b.add_box(
            [-0.085 * s, 0.65 * s, torso_hd * 0.96],
            [0.085 * s, 1.29 * s, torso_hd + 0.025 * s],
            secondary,
            JOINT_TORSO,
        );
        b.add_octahedron(
            [0.0, 1.14 * s, torso_hd + 0.038 * s],
            [0.058 * s, 0.068 * s, 0.025 * s],
            accent,
            JOINT_TORSO,
        );
        // Gold collar mantle.
        b.add_box(
            [-torso_hw * 1.03, 1.29 * s, -torso_hd * 1.03],
            [torso_hw * 1.03, 1.345 * s, torso_hd * 1.03],
            accent,
            JOINT_TORSO,
        );
        // Short hero cape on back (becomes +Z after rotate_y_180 so 3rd-person camera reads sharply).
        b.add_box(
            [-0.195 * s, 0.56 * s, -torso_hd - 0.045 * s],
            [0.195 * s, 1.31 * s, -torso_hd],
            scale_rgb(primary, 0.75),
            JOINT_TORSO,
        );
        b.add_box(
            [-0.20 * s, 0.54 * s, -torso_hd - 0.050 * s],
            [0.20 * s, 0.59 * s, -torso_hd - 0.002 * s],
            accent,
            JOINT_TORSO,
        );
    }

    // Arms, pauldrons, gauntlets, hands.
    for (joint, side) in [(JOINT_ARM_L, -1.0_f32), (JOINT_ARM_R, 1.0_f32)] {
        let cx = side * shoulder_x;
        let arm_hw = if is_guardian { 0.078 * s } else { 0.065 * s };
        let arm_col = if is_guardian { primary } else { secondary };
        let hand_col = if is_guardian { dark_iron } else { skin };

        // Shoulder pauldron.
        let phw = if is_guardian { 0.125 * s } else { 0.095 * s };
        b.add_box(
            [cx - phw, 1.20 * s, -phw * 0.92],
            [cx + phw, 1.36 * s, phw * 0.92],
            accent,
            joint,
        );
        if is_guardian {
            b.add_octahedron(
                [cx + side * phw * 0.55, 1.38 * s, 0.0],
                [0.055 * s, 0.075 * s, 0.055 * s],
                primary,
                joint,
            );
        }

        // Main arm shaft.
        b.add_box(
            [cx - arm_hw, 0.82 * s, -arm_hw],
            [cx + arm_hw, 1.24 * s, arm_hw],
            arm_col,
            joint,
        );
        // Wrist cuff / gauntlet.
        b.add_box(
            [cx - arm_hw * 1.12, 0.80 * s, -arm_hw * 1.12],
            [cx + arm_hw * 1.12, 0.90 * s, arm_hw * 1.12],
            if is_guardian { accent } else { leather },
            joint,
        );
        // Hand.
        b.add_box(
            [cx - arm_hw * 0.94, 0.70 * s, -arm_hw * 0.94],
            [cx + arm_hw * 0.94, 0.81 * s, arm_hw * 0.94],
            hand_col,
            joint,
        );
    }

    // Head / helm (top reaches EXACTLY spec.height = 1.75 * s).
    let max_h = spec.height;
    if is_guardian {
        b.add_box(
            [-0.15 * s, 1.37 * s, -0.155 * s],
            [0.15 * s, 1.66 * s, 0.155 * s],
            secondary,
            JOINT_HEAD,
        );
        // Glowing visor slit across front (+Z).
        b.add_box(
            [-0.12 * s, 1.50 * s, 0.150 * s],
            [0.12 * s, 1.57 * s, 0.175 * s],
            visor_glow,
            JOINT_HEAD,
        );
        // Brow ridge.
        b.add_box(
            [-0.16 * s, 1.57 * s, 0.135 * s],
            [0.16 * s, 1.61 * s, 0.185 * s],
            accent,
            JOINT_HEAD,
        );
        // Crimson plume crest reaching exact spec.height.
        b.add_box(
            [-0.045 * s, 1.65 * s, -0.14 * s],
            [0.045 * s, max_h, 0.13 * s],
            primary,
            JOINT_HEAD,
        );
        // Bronze side horns.
        b.add_octahedron(
            [-0.185 * s, 1.62 * s, 0.02 * s],
            [0.055 * s, 0.08 * s, 0.04 * s],
            accent,
            JOINT_HEAD,
        );
        b.add_octahedron(
            [0.185 * s, 1.62 * s, 0.02 * s],
            [0.055 * s, 0.08 * s, 0.04 * s],
            accent,
            JOINT_HEAD,
        );
    } else {
        // Hero head.
        b.add_box(
            [-0.14 * s, 1.37 * s, -0.135 * s],
            [0.14 * s, 1.65 * s, 0.14 * s],
            skin,
            JOINT_HEAD,
        );
        // Eyes on +Z.
        b.add_box(
            [-0.082 * s, 1.50 * s, 0.138 * s],
            [-0.036 * s, 1.545 * s, 0.152 * s],
            eye_dark,
            JOINT_HEAD,
        );
        b.add_box(
            [0.036 * s, 1.50 * s, 0.138 * s],
            [0.082 * s, 1.545 * s, 0.152 * s],
            eye_dark,
            JOINT_HEAD,
        );
        // Hair crown & back tuft.
        b.add_box(
            [-0.155 * s, 1.57 * s, -0.155 * s],
            [0.155 * s, 1.71 * s, 0.15 * s],
            hair,
            JOINT_HEAD,
        );
        b.add_box(
            [-0.15 * s, 1.42 * s, -0.16 * s],
            [0.15 * s, 1.59 * s, -0.115 * s],
            hair,
            JOINT_HEAD,
        );
        // Gold circlet headband + crest diamond reaching exact spec.height.
        b.add_box(
            [-0.162 * s, 1.56 * s, -0.162 * s],
            [0.162 * s, 1.605 * s, 0.158 * s],
            accent,
            JOINT_HEAD,
        );
        b.add_box(
            [-0.032 * s, 1.70 * s, -0.06 * s],
            [0.032 * s, max_h, 0.08 * s],
            accent,
            JOINT_HEAD,
        );
    }

    // Orient mesh and L/R joint bindings to Zulvox's canonical -Z forward convention.
    b.rotate_y_180();
    b
}

fn build_clips(s: f32, pelvis_y: f32) -> Vec<ClipSpec> {
    // idle (1.6s): subtle breathing torso bob + gentle arm/head sway.
    let idle = ClipSpec {
        name: "idle",
        tracks: vec![
            ClipTrackSpec {
                joint_idx: JOINT_TORSO,
                is_translation: true,
                times: vec![0.0, 0.4, 0.8, 1.2, 1.6],
                values: vec![
                    vec3_val([0.0, pelvis_y, 0.0]),
                    vec3_val([0.0, pelvis_y + 0.012 * s, 0.0]),
                    vec3_val([0.0, pelvis_y + 0.022 * s, 0.0]),
                    vec3_val([0.0, pelvis_y + 0.012 * s, 0.0]),
                    vec3_val([0.0, pelvis_y, 0.0]),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_TORSO,
                is_translation: false,
                times: vec![0.0, 0.8, 1.6],
                values: vec![rot_x(0.0), rot_x(-2.0), rot_x(0.0)],
            },
            ClipTrackSpec {
                joint_idx: JOINT_HEAD,
                is_translation: false,
                times: vec![0.0, 0.4, 0.8, 1.2, 1.6],
                values: vec![
                    rot_xy(0.0, 0.0),
                    rot_xy(1.5, -3.0),
                    rot_xy(2.5, 0.0),
                    rot_xy(1.5, 3.0),
                    rot_xy(0.0, 0.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_L,
                is_translation: false,
                times: vec![0.0, 0.8, 1.6],
                values: vec![rot_xz(-2.0, -4.0), rot_xz(3.0, -8.5), rot_xz(-2.0, -4.0)],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_R,
                is_translation: false,
                times: vec![0.0, 0.8, 1.6],
                values: vec![rot_xz(2.0, 4.0), rot_xz(-3.0, 8.5), rot_xz(2.0, 4.0)],
            },
        ],
    };

    // walk (0.8s): brisk opposite arm/leg swing (+/-38° legs, +/-30° arms) + vertical stride bob.
    let walk = ClipSpec {
        name: "walk",
        tracks: vec![
            ClipTrackSpec {
                joint_idx: JOINT_ROOT,
                is_translation: true,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    vec3_val([0.0, 0.0, 0.0]),
                    vec3_val([0.0, 0.045 * s, 0.0]),
                    vec3_val([0.0, 0.0, 0.0]),
                    vec3_val([0.0, 0.045 * s, 0.0]),
                    vec3_val([0.0, 0.0, 0.0]),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_TORSO,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_xy(-5.0, 0.0),
                    rot_xy(-7.0, 7.0),
                    rot_xy(-5.0, 0.0),
                    rot_xy(-7.0, -7.0),
                    rot_xy(-5.0, 0.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_HEAD,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_xy(3.0, 0.0),
                    rot_xy(4.5, -5.0),
                    rot_xy(3.0, 0.0),
                    rot_xy(4.5, 5.0),
                    rot_xy(3.0, 0.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_LEG_L,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_x(0.0),
                    rot_x(38.0),
                    rot_x(0.0),
                    rot_x(-38.0),
                    rot_x(0.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_LEG_R,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_x(0.0),
                    rot_x(-38.0),
                    rot_x(0.0),
                    rot_x(38.0),
                    rot_x(0.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_L,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_xz(0.0, -5.0),
                    rot_xz(-30.0, -7.0),
                    rot_xz(0.0, -5.0),
                    rot_xz(30.0, -7.0),
                    rot_xz(0.0, -5.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_R,
                is_translation: false,
                times: vec![0.0, 0.2, 0.4, 0.6, 0.8],
                values: vec![
                    rot_xz(0.0, 5.0),
                    rot_xz(30.0, 7.0),
                    rot_xz(0.0, 5.0),
                    rot_xz(-30.0, 7.0),
                    rot_xz(0.0, 5.0),
                ],
            },
        ],
    };

    // jump (0.6s): arms raised overhead, legs tucked cleanly for mid-air readability.
    let jump = ClipSpec {
        name: "jump",
        tracks: vec![
            ClipTrackSpec {
                joint_idx: JOINT_ROOT,
                is_translation: true,
                times: vec![0.0, 0.25, 0.6],
                values: vec![
                    vec3_val([0.0, 0.02 * s, 0.0]),
                    vec3_val([0.0, 0.07 * s, 0.0]),
                    vec3_val([0.0, 0.04 * s, 0.0]),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_TORSO,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![rot_x(-6.0), rot_x(-10.0), rot_x(-6.0)],
            },
            ClipTrackSpec {
                joint_idx: JOINT_HEAD,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![rot_x(8.0), rot_x(12.0), rot_x(6.0)],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_L,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![
                    rot_xz(105.0, -14.0),
                    rot_xz(145.0, -20.0),
                    rot_xz(125.0, -16.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_ARM_R,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![
                    rot_xz(105.0, 14.0),
                    rot_xz(145.0, 20.0),
                    rot_xz(125.0, 16.0),
                ],
            },
            ClipTrackSpec {
                joint_idx: JOINT_LEG_L,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![rot_x(34.0), rot_x(52.0), rot_x(40.0)],
            },
            ClipTrackSpec {
                joint_idx: JOINT_LEG_R,
                is_translation: false,
                times: vec![0.0, 0.25, 0.6],
                values: vec![rot_x(16.0), rot_x(28.0), rot_x(22.0)],
            },
        ],
    };

    vec![idle, walk, jump]
}

// -----------------------------------------------------------------------------
// GLB 2.0 JSON structures (deterministic field order)
// -----------------------------------------------------------------------------

#[derive(Serialize)]
struct GltfRoot {
    asset: GltfAsset,
    scene: usize,
    scenes: Vec<GltfScene>,
    nodes: Vec<GltfNode>,
    skins: Vec<GltfSkin>,
    materials: Vec<GltfMaterial>,
    meshes: Vec<GltfMesh>,
    animations: Vec<GltfAnimation>,
    buffers: Vec<GltfBuffer>,
    #[serde(rename = "bufferViews")]
    buffer_views: Vec<GltfBufferView>,
    accessors: Vec<GltfAccessor>,
}

#[derive(Serialize)]
struct GltfAsset {
    version: &'static str,
    generator: &'static str,
}

#[derive(Serialize)]
struct GltfScene {
    nodes: Vec<usize>,
}

#[derive(Serialize)]
struct GltfNode {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    mesh: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    skin: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    children: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    translation: Option<[f32; 3]>,
}

#[derive(Serialize)]
struct GltfSkin {
    name: String,
    #[serde(rename = "inverseBindMatrices")]
    inverse_bind_matrices: usize,
    skeleton: usize,
    joints: Vec<usize>,
}

#[derive(Serialize)]
struct GltfMaterial {
    name: String,
    #[serde(rename = "pbrMetallicRoughness")]
    pbr_metallic_roughness: GltfPbr,
}

#[derive(Serialize)]
struct GltfPbr {
    #[serde(rename = "baseColorFactor")]
    base_color_factor: [f32; 4],
    #[serde(rename = "metallicFactor")]
    metallic_factor: f32,
    #[serde(rename = "roughnessFactor")]
    roughness_factor: f32,
}

#[derive(Serialize)]
struct GltfMesh {
    name: String,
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
    #[serde(rename = "COLOR_0")]
    color_0: usize,
    #[serde(rename = "JOINTS_0")]
    joints_0: usize,
    #[serde(rename = "WEIGHTS_0")]
    weights_0: usize,
}

#[derive(Serialize)]
struct GltfAnimation {
    name: String,
    samplers: Vec<GltfAnimSampler>,
    channels: Vec<GltfAnimChannel>,
}

#[derive(Serialize)]
struct GltfAnimSampler {
    input: usize,
    interpolation: &'static str,
    output: usize,
}

#[derive(Serialize)]
struct GltfAnimChannel {
    sampler: usize,
    target: GltfAnimTarget,
}

#[derive(Serialize)]
struct GltfAnimTarget {
    node: usize,
    path: &'static str,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<u32>,
}

#[derive(Serialize)]
struct GltfAccessor {
    #[serde(rename = "bufferView")]
    buffer_view: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    count: usize,
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    min: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max: Option<Vec<f32>>,
}

fn push_f32_slice(bin: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
    let off = bin.len();
    for &v in vals {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    (off, bin.len() - off)
}

struct AccessorMeta {
    target: Option<u32>,
    component_type: u32,
    count: usize,
    kind: &'static str,
    min: Option<Vec<f32>>,
    max: Option<Vec<f32>>,
}

fn push_buffer_view_and_accessor(
    views: &mut Vec<GltfBufferView>,
    accessors: &mut Vec<GltfAccessor>,
    byte_offset: usize,
    byte_length: usize,
    meta: AccessorMeta,
) -> usize {
    let bv = views.len();
    views.push(GltfBufferView {
        buffer: 0,
        byte_offset,
        byte_length,
        target: meta.target,
    });
    let acc = accessors.len();
    accessors.push(GltfAccessor {
        buffer_view: bv,
        component_type: meta.component_type,
        count: meta.count,
        kind: meta.kind,
        min: meta.min,
        max: meta.max,
    });
    acc
}

/// Generates a valid, grounded, byte-deterministic glTF 2.0 binary `.glb` rigged humanoid.
pub fn generate_rigged_character_glb(spec: &RiggedCharacterSpec) -> Result<Vec<u8>, AnimError> {
    if !spec.height.is_finite() || spec.height <= 0.0 {
        return Err(AnimError::InvalidSpec(format!(
            "character height must be positive and finite, got {}",
            spec.height
        )));
    }

    let is_guardian = spec.style.eq_ignore_ascii_case("guardian");
    let s = spec.height / 1.75;
    let pelvis_y = 0.80 * s;
    let head_local_y = 0.57 * s; // global y = 1.37 * s
    let shoulder_x = if is_guardian { 0.34 * s } else { 0.30 * s };
    let shoulder_local_y = 0.47 * s; // global y = 1.27 * s
    let hip_x = 0.105 * s;

    let mesh = build_character_geometry(spec, is_guardian, s, shoulder_x, hip_x);
    let (pos_min, pos_max) = mesh.bounds();

    // Local rest translations for the 7 joints (node index = joint_idx + 1).
    let local_translations: [[f32; 3]; JOINT_COUNT] = [
        [0.0, 0.0, 0.0],                      // root
        [0.0, pelvis_y, 0.0],                 // torso
        [0.0, head_local_y, 0.0],             // head
        [-shoulder_x, shoulder_local_y, 0.0], // arm_l
        [shoulder_x, shoulder_local_y, 0.0],  // arm_r
        [-hip_x, pelvis_y, 0.0],              // leg_l
        [hip_x, pelvis_y, 0.0],               // leg_r
    ];
    let parents: [Option<usize>; JOINT_COUNT] = [
        None,
        Some(JOINT_ROOT),
        Some(JOINT_TORSO),
        Some(JOINT_TORSO),
        Some(JOINT_TORSO),
        Some(JOINT_ROOT),
        Some(JOINT_ROOT),
    ];

    let mut global_pos = [Vec3::ZERO; JOINT_COUNT];
    for ji in 0..JOINT_COUNT {
        let local = Vec3::from_array(local_translations[ji]);
        global_pos[ji] = match parents[ji] {
            Some(p) => global_pos[p] + local,
            None => local,
        };
    }

    let mut bin = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();

    // 0: POSITION
    let pos_off = bin.len();
    for p in &mesh.positions {
        for &c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pos_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        pos_off,
        bin.len() - pos_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_FLOAT,
            count: mesh.positions.len(),
            kind: "VEC3",
            min: Some(pos_min.to_vec()),
            max: Some(pos_max.to_vec()),
        },
    );

    // 1: NORMAL
    let norm_off = bin.len();
    for n in &mesh.normals {
        for &c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        norm_off,
        bin.len() - norm_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_FLOAT,
            count: mesh.normals.len(),
            kind: "VEC3",
            min: None,
            max: None,
        },
    );

    // 2: TEXCOORD_0
    let uv_off = bin.len();
    for uv in &mesh.uvs {
        for &c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let uv_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        uv_off,
        bin.len() - uv_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_FLOAT,
            count: mesh.uvs.len(),
            kind: "VEC2",
            min: None,
            max: None,
        },
    );

    // 3: COLOR_0
    let col_off = bin.len();
    for col in &mesh.colors {
        for &c in col {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let col_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        col_off,
        bin.len() - col_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_FLOAT,
            count: mesh.colors.len(),
            kind: "VEC4",
            min: None,
            max: None,
        },
    );

    // 4: JOINTS_0 (UNSIGNED_SHORT vec4 -> 8 bytes/vertex, stays 4-byte aligned)
    let joints_off = bin.len();
    for j in &mesh.joints {
        for &ji in j {
            bin.extend_from_slice(&ji.to_le_bytes());
        }
    }
    let joints_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        joints_off,
        bin.len() - joints_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_UNSIGNED_SHORT,
            count: mesh.joints.len(),
            kind: "VEC4",
            min: None,
            max: None,
        },
    );

    // 5: WEIGHTS_0
    let weights_off = bin.len();
    for w in &mesh.weights {
        for &wc in w {
            bin.extend_from_slice(&wc.to_le_bytes());
        }
    }
    let weights_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        weights_off,
        bin.len() - weights_off,
        AccessorMeta {
            target: Some(TARGET_ARRAY_BUFFER),
            component_type: COMPONENT_FLOAT,
            count: mesh.weights.len(),
            kind: "VEC4",
            min: None,
            max: None,
        },
    );

    // 6: indices
    let idx_off = bin.len();
    for &idx in &mesh.indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let idx_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        idx_off,
        bin.len() - idx_off,
        AccessorMeta {
            target: Some(TARGET_ELEMENT_ARRAY_BUFFER),
            component_type: COMPONENT_UNSIGNED_INT,
            count: mesh.indices.len(),
            kind: "SCALAR",
            min: None,
            max: None,
        },
    );

    // 7: inverseBindMatrices (column-major MAT4 per joint, no target)
    let ibm_off = bin.len();
    for gp in &global_pos {
        let ibm = Mat4::from_translation(-*gp);
        for c in ibm.to_cols_array() {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let ibm_acc = push_buffer_view_and_accessor(
        &mut buffer_views,
        &mut accessors,
        ibm_off,
        bin.len() - ibm_off,
        AccessorMeta {
            target: None,
            component_type: COMPONENT_FLOAT,
            count: JOINT_COUNT,
            kind: "MAT4",
            min: None,
            max: None,
        },
    );

    // Animations ("idle", "walk", "jump")
    let clip_specs = build_clips(s, pelvis_y);
    let mut animations = Vec::with_capacity(clip_specs.len());
    for clip in clip_specs {
        let mut samplers = Vec::with_capacity(clip.tracks.len());
        let mut channels = Vec::with_capacity(clip.tracks.len());
        for (si, track) in clip.tracks.into_iter().enumerate() {
            let t_min = track.times.iter().copied().fold(f32::INFINITY, f32::min);
            let t_max = track
                .times
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let (t_off, t_len) = push_f32_slice(&mut bin, &track.times);
            let input_acc = push_buffer_view_and_accessor(
                &mut buffer_views,
                &mut accessors,
                t_off,
                t_len,
                AccessorMeta {
                    target: None,
                    component_type: COMPONENT_FLOAT,
                    count: track.times.len(),
                    kind: "SCALAR",
                    min: Some(vec![t_min]),
                    max: Some(vec![t_max]),
                },
            );

            let out_off = bin.len();
            let (kind, path) = if track.is_translation {
                for v in &track.values {
                    for &c in &v[..3] {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                ("VEC3", "translation")
            } else {
                for v in &track.values {
                    for &c in v {
                        bin.extend_from_slice(&c.to_le_bytes());
                    }
                }
                ("VEC4", "rotation")
            };
            let output_acc = push_buffer_view_and_accessor(
                &mut buffer_views,
                &mut accessors,
                out_off,
                bin.len() - out_off,
                AccessorMeta {
                    target: None,
                    component_type: COMPONENT_FLOAT,
                    count: track.values.len(),
                    kind,
                    min: None,
                    max: None,
                },
            );

            samplers.push(GltfAnimSampler {
                input: input_acc,
                interpolation: "LINEAR",
                output: output_acc,
            });
            channels.push(GltfAnimChannel {
                sampler: si,
                target: GltfAnimTarget {
                    node: track.joint_idx + 1,
                    path,
                },
            });
        }
        animations.push(GltfAnimation {
            name: clip.name.to_string(),
            samplers,
            channels,
        });
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0x00);
    }

    let nodes = vec![
        GltfNode {
            name: spec.style.clone(),
            mesh: Some(0),
            skin: Some(0),
            children: None,
            translation: None,
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_ROOT].to_string(),
            mesh: None,
            skin: None,
            children: Some(vec![JOINT_TORSO + 1, JOINT_LEG_L + 1, JOINT_LEG_R + 1]),
            translation: Some(local_translations[JOINT_ROOT]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_TORSO].to_string(),
            mesh: None,
            skin: None,
            children: Some(vec![JOINT_HEAD + 1, JOINT_ARM_L + 1, JOINT_ARM_R + 1]),
            translation: Some(local_translations[JOINT_TORSO]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_HEAD].to_string(),
            mesh: None,
            skin: None,
            children: None,
            translation: Some(local_translations[JOINT_HEAD]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_ARM_L].to_string(),
            mesh: None,
            skin: None,
            children: None,
            translation: Some(local_translations[JOINT_ARM_L]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_ARM_R].to_string(),
            mesh: None,
            skin: None,
            children: None,
            translation: Some(local_translations[JOINT_ARM_R]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_LEG_L].to_string(),
            mesh: None,
            skin: None,
            children: None,
            translation: Some(local_translations[JOINT_LEG_L]),
        },
        GltfNode {
            name: JOINT_NAMES[JOINT_LEG_R].to_string(),
            mesh: None,
            skin: None,
            children: None,
            translation: Some(local_translations[JOINT_LEG_R]),
        },
    ];

    let (metallic, roughness) = if is_guardian {
        (0.62, 0.36)
    } else {
        (0.18, 0.58)
    };

    let root = GltfRoot {
        asset: GltfAsset {
            version: "2.0",
            generator: "zulvox-anim",
        },
        scene: 0,
        scenes: vec![GltfScene { nodes: vec![0, 1] }],
        nodes,
        skins: vec![GltfSkin {
            name: format!("{}_rig", spec.style),
            inverse_bind_matrices: ibm_acc,
            skeleton: 1,
            joints: (1..=JOINT_COUNT).collect(),
        }],
        materials: vec![GltfMaterial {
            name: format!("{}_mat", spec.style),
            pbr_metallic_roughness: GltfPbr {
                base_color_factor: [1.0, 1.0, 1.0, 1.0],
                metallic_factor: metallic,
                roughness_factor: roughness,
            },
        }],
        meshes: vec![GltfMesh {
            name: spec.style.clone(),
            primitives: vec![GltfPrimitive {
                attributes: GltfAttributes {
                    position: pos_acc,
                    normal: norm_acc,
                    texcoord_0: uv_acc,
                    color_0: col_acc,
                    joints_0: joints_acc,
                    weights_0: weights_acc,
                },
                indices: idx_acc,
                material: 0,
                mode: MODE_TRIANGLES,
            }],
        }],
        animations,
        buffers: vec![GltfBuffer {
            byte_length: bin.len(),
        }],
        buffer_views,
        accessors,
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
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Generates a rigged character `.glb` and writes it to `out_path`, returning the raw bytes.
pub fn write_rigged_character_glb(
    spec: &RiggedCharacterSpec,
    out_path: &Path,
) -> Result<Vec<u8>, AnimError> {
    let bytes = generate_rigged_character_glb(spec)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(out_path, &bytes)?;
    Ok(bytes)
}
