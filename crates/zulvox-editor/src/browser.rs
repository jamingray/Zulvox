//! Prefab & Asset Browser with folder/category filtering, native OS Import dialog,
//! viewport ray-plane drag-and-drop placement, and one-click entity assignment.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use egui::{
    Color32, ColorImage, CornerRadius, Frame, Margin, RichText, ScrollArea, Sense, Stroke,
    TextEdit, TextureHandle, TextureId, TextureOptions, Ui, Vec2,
};
use zulvox_contract::{
    AssetDecl, AssetKind, BUILTIN_ASSETS, Component, EntityDoc, LightComponent, LightKind,
    MeshComponent,
};
use zulvox_query::{CameraBasisInfo, world_ray_from_pixel};

use crate::app::{EditorApp, PendingDialogKind};
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_CARD, BG_CARD_ALT, BG_INPUT, BORDER_SUBTLE, FONT_SM, FONT_XS,
    GREEN, PURPLE, TEAL, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW, pill, toolbar_toggle,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetCategory {
    All,
    Scenes,
    Prefabs,
    Meshes,
    Materials,
    Textures,
    Sequences,
    Behaviors,
    Dialogues,
    SpriteSheets,
    Items,
    Luts,
    Shaders,
    Scripts,
    Audio,
}

/// Caches `48×48` RGBA preview thumbnails for the Asset Browser (`v2.4.0`).
#[derive(Default)]
pub struct ThumbnailCache {
    handles: BTreeMap<String, TextureHandle>,
}

impl ThumbnailCache {
    pub fn clear(&mut self) {
        self.handles.clear();
    }

    pub fn remove(&mut self, key: &str) {
        self.handles.remove(key);
    }

    pub fn len(&self) -> usize {
        self.handles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Generates a deterministic `48×48` RGBA `ColorImage` from raw image bytes (when decodable)
    /// or a crisp shaded procedural category preview icon.
    pub fn build_thumbnail_image(kind: AssetCategory, file_bytes: Option<&[u8]>) -> ColorImage {
        const SZ: u32 = 48;
        if let Some(bytes) = file_bytes
            && let Ok(img) = image::load_from_memory(bytes)
        {
            let thumb = img
                .resize_exact(SZ, SZ, image::imageops::FilterType::Triangle)
                .to_rgba8();
            return ColorImage::from_rgba_unmultiplied([SZ as usize, SZ as usize], thumb.as_raw());
        }

        let (_, accent) = category_style(kind);
        let mut pixels = vec![0u8; (SZ * SZ * 4) as usize];
        for y in 0..SZ {
            for x in 0..SZ {
                let fx = x as f32 / (SZ - 1) as f32;
                let fy = y as f32 / (SZ - 1) as f32;
                let dx = fx - 0.5;
                let dy = fy - 0.5;
                let border = x == 0 || y == 0 || x == SZ - 1 || y == SZ - 1;
                let mut r = 14.0 + fy * 12.0;
                let mut g = 20.0 + fy * 18.0;
                let mut b = 34.0 + fy * 26.0;
                let ar = accent.r() as f32;
                let ag = accent.g() as f32;
                let ab = accent.b() as f32;

                let shape = match kind {
                    AssetCategory::Meshes => {
                        let rad = (dx * dx + dy * dy).sqrt();
                        if rad < 0.30 {
                            let nz = (0.30 * 0.30 - dx * dx - dy * dy).max(0.0).sqrt() / 0.30;
                            let shade =
                                (0.35 + 0.65 * (dx * -0.5 + dy * -0.6 + nz * 0.9)).clamp(0.15, 1.2);
                            Some(shade)
                        } else {
                            None
                        }
                    }
                    AssetCategory::Materials => {
                        let rad = (dx * dx + dy * dy).sqrt();
                        if rad < 0.30 {
                            let nz = (0.30 * 0.30 - dx * dx - dy * dy).max(0.0).sqrt() / 0.30;
                            let rim = (1.0 - nz).powf(2.0) * 0.45;
                            let spec = (dx * -0.5 + dy * -0.6 + nz * 0.9).max(0.0).powf(4.0);
                            Some((0.35 + spec * 0.95 + rim).clamp(0.15, 1.25))
                        } else {
                            None
                        }
                    }
                    AssetCategory::Prefabs => {
                        if dx.abs() < 0.24 && dy.abs() < 0.24 {
                            let shade = if (dx + dy) < 0.0 { 1.05 } else { 0.72 };
                            Some(shade)
                        } else {
                            None
                        }
                    }
                    AssetCategory::Scenes => {
                        if fy > 0.62 || (dx.abs() < 0.22 && (fy - 0.42).abs() < 0.16) {
                            Some(if fy > 0.62 { 0.55 } else { 0.95 })
                        } else {
                            None
                        }
                    }
                    AssetCategory::Sequences => {
                        let bar = (fy > 0.24 && fy < 0.36 && fx > 0.12 && fx < 0.78)
                            || (fy > 0.46 && fy < 0.58 && fx > 0.24 && fx < 0.90)
                            || (fy > 0.68 && fy < 0.80 && fx > 0.14 && fx < 0.64);
                        if bar { Some(0.95) } else { None }
                    }
                    AssetCategory::Behaviors => {
                        let root_node = (fx - 0.5).abs() < 0.12 && (fy - 0.22).abs() < 0.09;
                        let left_node = (fx - 0.26).abs() < 0.11 && (fy - 0.72).abs() < 0.09;
                        let right_node = (fx - 0.74).abs() < 0.11 && (fy - 0.72).abs() < 0.09;
                        let trunk = (fx - 0.5).abs() < 0.03 && fy > 0.30 && fy < 0.50;
                        let branch = (fy - 0.50).abs() < 0.03 && fx > 0.26 && fx < 0.74;
                        let stems = fy > 0.50
                            && fy < 0.64
                            && ((fx - 0.26).abs() < 0.03 || (fx - 0.74).abs() < 0.03);
                        if root_node || left_node || right_node || trunk || branch || stems {
                            Some(0.95)
                        } else {
                            None
                        }
                    }
                    AssetCategory::Dialogues => {
                        let bubble = dx.abs() < 0.34 && fy > 0.22 && fy < 0.66;
                        let tail =
                            fx > 0.24 && fx < 0.42 && fy >= 0.66 && fy < (0.84 - (fx - 0.24) * 1.0);
                        let line = ((fy > 0.34 && fy < 0.40) || (fy > 0.48 && fy < 0.54))
                            && fx > 0.24
                            && fx < 0.76;
                        if tail {
                            Some(0.85)
                        } else if bubble {
                            Some(if line { 0.30 } else { 0.95 })
                        } else {
                            None
                        }
                    }
                    AssetCategory::SpriteSheets => {
                        let cell_x = ((fx * 2.0).fract() - 0.5).abs() < 0.35;
                        let cell_y = ((fy * 2.0).fract() - 0.5).abs() < 0.35;
                        if cell_x && cell_y { Some(0.92) } else { None }
                    }
                    AssetCategory::Items => {
                        let box_body = fx > 0.24 && fx < 0.76 && fy > 0.32 && fy < 0.78;
                        let clasp = fx > 0.44 && fx < 0.56 && fy > 0.44 && fy < 0.58;
                        if box_body && !clasp {
                            Some(0.92)
                        } else if clasp {
                            Some(0.55)
                        } else {
                            None
                        }
                    }
                    AssetCategory::Luts => {
                        if dx.abs() < 0.32 && dy.abs() < 0.32 {
                            r = 40.0 + fx * 200.0;
                            g = 40.0 + fy * 190.0;
                            b = 210.0 - fx * 150.0;
                            None
                        } else {
                            None
                        }
                    }
                    AssetCategory::Audio => {
                        let wave = (fx * 18.0).sin().abs() * 0.32;
                        if dy.abs() < wave.max(0.04) && fx > 0.1 && fx < 0.9 {
                            Some(0.92)
                        } else {
                            None
                        }
                    }
                    AssetCategory::Shaders => {
                        let checker = ((fx * 4.0) as u32 + (fy * 4.0) as u32).is_multiple_of(2);
                        if dx.abs() < 0.34 && dy.abs() < 0.34 {
                            Some(if checker { 1.0 } else { 0.58 })
                        } else {
                            None
                        }
                    }
                    AssetCategory::Scripts => {
                        let line =
                            (y % 8 < 3) && fx > 0.16 && fx < (0.86 - ((y / 8) % 3) as f32 * 0.16);
                        if line && fy > 0.16 && fy < 0.84 {
                            Some(0.92)
                        } else {
                            None
                        }
                    }
                    _ => {
                        if dx.abs() < 0.28 && dy.abs() < 0.28 {
                            Some(0.8)
                        } else {
                            None
                        }
                    }
                };

                if let Some(s) = shape {
                    r = (r * 0.18 + ar * s).clamp(0.0, 255.0);
                    g = (g * 0.18 + ag * s).clamp(0.0, 255.0);
                    b = (b * 0.18 + ab * s).clamp(0.0, 255.0);
                } else if border {
                    r = (ar * 0.48).clamp(0.0, 255.0);
                    g = (ag * 0.48).clamp(0.0, 255.0);
                    b = (ab * 0.48).clamp(0.0, 255.0);
                }
                let off = ((y * SZ + x) * 4) as usize;
                pixels[off] = r as u8;
                pixels[off + 1] = g as u8;
                pixels[off + 2] = b as u8;
                pixels[off + 3] = 255;
            }
        }
        ColorImage::from_rgba_unmultiplied([SZ as usize, SZ as usize], &pixels)
    }

    pub fn get_or_load(
        &mut self,
        ctx: &egui::Context,
        key: &str,
        kind: AssetCategory,
        abs_path: Option<&Path>,
    ) -> TextureId {
        if let Some(handle) = self.handles.get(key) {
            return handle.id();
        }
        let bytes = abs_path
            .filter(|p| kind == AssetCategory::Textures && p.is_file())
            .and_then(|p| std::fs::read(p).ok());
        let image = Self::build_thumbnail_image(kind, bytes.as_deref());
        let handle = ctx.load_texture(format!("thumb:{key}"), image, TextureOptions::LINEAR);
        let id = handle.id();
        self.handles.insert(key.to_string(), handle);
        id
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetCatalogEntry {
    pub kind: AssetCategory,
    pub label: String,
    pub rel_path: String,
    pub asset_key: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrowserDragPayload {
    Prefab {
        rel_path: String,
        label: String,
    },
    Mesh {
        asset_spec: String,
        rel_path: Option<String>,
        label: String,
    },
    Texture {
        rel_path: String,
        label: String,
    },
    Material {
        rel_path: String,
        label: String,
    },
    Shader {
        rel_path: String,
        label: String,
    },
    Behavior {
        rel_path: String,
        label: String,
    },
    Dialogue {
        rel_path: String,
        label: String,
    },
    Script {
        rel_path: String,
        label: String,
    },
}

impl BrowserDragPayload {
    pub fn label(&self) -> &str {
        match self {
            Self::Prefab { label, .. }
            | Self::Mesh { label, .. }
            | Self::Texture { label, .. }
            | Self::Material { label, .. }
            | Self::Shader { label, .. }
            | Self::Behavior { label, .. }
            | Self::Dialogue { label, .. }
            | Self::Script { label, .. } => label,
        }
    }
}

/// Converts normalized viewport UV (`0..=1`, top-left origin) into a world placement point by
/// intersecting the camera ray with the horizontal `y = ground_y` plane (3D) or `z = 0` plane (2D).
pub fn viewport_uv_to_world_pos(
    cam: &CameraBasisInfo,
    uv: [f32; 2],
    is_2d: bool,
    ground_y: f32,
    snap: bool,
) -> [f32; 3] {
    let w = 1000u32;
    let h = 1000u32;
    let px = uv[0].clamp(0.0, 1.0) * (w as f32);
    let py = uv[1].clamp(0.0, 1.0) * (h as f32);
    let (origin, dir) = world_ray_from_pixel(cam, px, py, w, h);

    let mut pos = if is_2d {
        if dir[2].abs() > 1e-4 {
            let t = -origin[2] / dir[2];
            [origin[0] + dir[0] * t, origin[1] + dir[1] * t, 0.0]
        } else {
            [cam.target[0], cam.target[1], 0.0]
        }
    } else if dir[1].abs() > 1e-4 {
        let t = (ground_y - origin[1]) / dir[1];
        if t.is_finite() && t > 0.25 && t < 120.0 {
            [origin[0] + dir[0] * t, ground_y, origin[2] + dir[2] * t]
        } else {
            [
                origin[0] + dir[0] * 10.0,
                ground_y.max(origin[1] + dir[1] * 10.0),
                origin[2] + dir[2] * 10.0,
            ]
        }
    } else {
        [cam.target[0], ground_y, cam.target[2]]
    };

    if snap {
        pos[0] = (pos[0] * 4.0).round() / 4.0;
        pos[1] = (pos[1] * 4.0).round() / 4.0;
        pos[2] = (pos[2] * 4.0).round() / 4.0;
    }
    pos
}

fn sanitize_key(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "asset".to_string()
    } else {
        trimmed
    }
}

fn file_stem_label(rel_path: &str) -> String {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path);
    fname
        .strip_suffix(".scene.json")
        .or_else(|| fname.strip_suffix(".prefab.json"))
        .or_else(|| fname.strip_suffix(".shader.wgsl"))
        .unwrap_or_else(|| {
            Path::new(fname)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(fname)
        })
        .to_string()
}

fn category_style(kind: AssetCategory) -> (&'static str, Color32) {
    match kind {
        AssetCategory::Scenes => ("SCN", Color32::from_rgb(0x60, 0xa5, 0xfa)),
        AssetCategory::Prefabs => ("PFB", AMBER),
        AssetCategory::Meshes => ("GLB", TEAL),
        AssetCategory::Materials => ("MAT", Color32::from_rgb(0xf5, 0x9e, 0x0b)),
        AssetCategory::Textures => ("TEX", PURPLE),
        AssetCategory::Sequences => ("SEQ", Color32::from_rgb(0xc0, 0x84, 0xfc)),
        AssetCategory::Behaviors => ("BT", PURPLE),
        AssetCategory::Dialogues => ("DLG", AMBER),
        AssetCategory::SpriteSheets => ("SPR", GREEN),
        AssetCategory::Items => ("ITM", AMBER),
        AssetCategory::Luts => ("LUT", Color32::from_rgb(0xe8, 0x79, 0xf9)),
        AssetCategory::Shaders => ("WGSL", ACCENT),
        AssetCategory::Scripts => ("TS", Color32::from_rgb(0xf4, 0x72, 0xb6)),
        AssetCategory::Audio => ("AUD", GREEN),
        AssetCategory::All => ("ALL", TEXT_MUTED),
    }
}

fn entry_folder_prefix(rel_path: &str) -> &'static str {
    if rel_path.starts_with("builtin:") {
        "builtin"
    } else if rel_path.starts_with("scenes/") {
        "scenes"
    } else if rel_path.starts_with("prefabs/") {
        "prefabs"
    } else if rel_path.starts_with("assets/") {
        "assets"
    } else if rel_path.starts_with("scripts/") {
        "scripts"
    } else if rel_path.starts_with("shaders/") {
        "shaders"
    } else {
        "root"
    }
}

impl EditorApp {
    pub fn refresh_asset_browser(&mut self) {
        let Some(ws) = self.workspace.as_ref() else {
            self.asset_catalog.clear();
            return;
        };
        let mut entries = Vec::new();

        if let Ok(scenes) = ws.list_scenes() {
            let active = ws.active_scene_path().to_string();
            for rel in scenes {
                let detail = if rel == active {
                    "active scene".to_string()
                } else {
                    "scene".to_string()
                };
                entries.push(AssetCatalogEntry {
                    kind: AssetCategory::Scenes,
                    label: file_stem_label(&rel),
                    rel_path: rel,
                    asset_key: None,
                    detail,
                });
            }
        }

        if let Ok(prefabs) = ws.list_prefabs() {
            for rel in prefabs {
                let count = ws
                    .read_prefab(&rel)
                    .map(|p| format!("{} ent", p.entities.len()))
                    .unwrap_or_else(|_| "prefab".to_string());
                entries.push(AssetCatalogEntry {
                    kind: AssetCategory::Prefabs,
                    label: file_stem_label(&rel),
                    rel_path: rel,
                    asset_key: None,
                    detail: count,
                });
            }
        }

        for &builtin in BUILTIN_ASSETS {
            entries.push(AssetCatalogEntry {
                kind: AssetCategory::Meshes,
                label: builtin
                    .strip_prefix("builtin:")
                    .unwrap_or(builtin)
                    .to_string(),
                rel_path: builtin.to_string(),
                asset_key: Some(builtin.to_string()),
                detail: "built-in".to_string(),
            });
        }

        if let Ok(assets) = ws.list_assets() {
            for rel in assets {
                let lower = rel.to_ascii_lowercase();
                if lower.ends_with(".glb") || lower.ends_with(".gltf") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Meshes,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "mesh".to_string(),
                    });
                } else if lower.ends_with(".mat.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Materials,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "material".to_string(),
                    });
                } else if lower.ends_with(".png")
                    || lower.ends_with(".jpg")
                    || lower.ends_with(".jpeg")
                    || lower.ends_with(".hdr")
                    || lower.ends_with(".ktx2")
                {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Textures,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "texture".to_string(),
                    });
                } else if lower.ends_with(".wav")
                    || lower.ends_with(".ogg")
                    || lower.ends_with(".oga")
                    || lower.ends_with(".mp3")
                {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    let detail = if lower.ends_with(".ogg") || lower.ends_with(".oga") {
                        "OGG"
                    } else if lower.ends_with(".mp3") {
                        "MP3"
                    } else {
                        "WAV"
                    };
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Audio,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: detail.to_string(),
                    });
                } else if lower.ends_with(".seq.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Sequences,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "sequence".to_string(),
                    });
                } else if lower.ends_with(".bt.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Behaviors,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "behavior".to_string(),
                    });
                } else if lower.ends_with(".dialogue.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Dialogues,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "dialogue".to_string(),
                    });
                } else if lower.ends_with(".spritesheet.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::SpriteSheets,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "spritesheet".to_string(),
                    });
                } else if lower.ends_with(".items.json") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Items,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "items".to_string(),
                    });
                } else if lower.ends_with(".cube") {
                    let key = self
                        .scene_doc
                        .assets
                        .iter()
                        .find(|(_, d)| d.path == rel)
                        .map(|(k, _)| k.clone());
                    entries.push(AssetCatalogEntry {
                        kind: AssetCategory::Luts,
                        label: file_stem_label(&rel),
                        rel_path: rel,
                        asset_key: key,
                        detail: "lut".to_string(),
                    });
                }
            }
        }

        if let Ok(shaders) = ws.list_shaders() {
            for rel in shaders {
                let key = self
                    .scene_doc
                    .assets
                    .iter()
                    .find(|(_, d)| d.path == rel)
                    .map(|(k, _)| k.clone());
                entries.push(AssetCatalogEntry {
                    kind: AssetCategory::Shaders,
                    label: file_stem_label(&rel),
                    rel_path: rel,
                    asset_key: key,
                    detail: "WGSL".to_string(),
                });
            }
        }

        if let Ok(scripts) = ws.list_scripts() {
            for rel in scripts {
                entries.push(AssetCatalogEntry {
                    kind: AssetCategory::Scripts,
                    label: file_stem_label(&rel),
                    rel_path: rel,
                    asset_key: None,
                    detail: "script".to_string(),
                });
            }
        }

        self.asset_catalog = entries;
    }

    pub fn add_light_entity(&mut self) {
        if !self.workspace.is_open() {
            return;
        }
        let id = loop {
            let candidate = format!("light_{}", self.prop_counter);
            self.prop_counter += 1;
            if self.scene_doc.entity(&candidate).is_none() {
                break candidate;
            }
        };
        let mut ent = EntityDoc::new(id.clone(), format!("Light {id}"));
        ent.tags.push("light".to_string());
        ent.transform.position = [
            self.orbit_target.x,
            self.orbit_target.y + 2.5,
            self.orbit_target.z,
        ];
        ent.components.insert(Component::Light(LightComponent {
            kind: LightKind::Point,
            color: "#fde68a".to_string(),
            intensity: 5.0,
            range: Some(16.0),
            angle_deg: None,
            cast_shadow: false,
        }));
        let summary = format!("Added light '{id}'");
        if let Ok(rev) = self.commit_entity_add(ent, &summary) {
            self.dirty_temporal_reset = true;
            self.set_status(format!("Added '{id}' ({rev})"), false);
        }
    }

    pub fn save_selected_as_prefab(&mut self) {
        let Some(sel_id) = self.selected_entity.clone() else {
            self.set_status("Select an entity first to save as prefab", true);
            return;
        };
        let stem = sanitize_key(&sel_id);
        let rel_path = format!("prefabs/{stem}.prefab.json");
        let name = self
            .scene_doc
            .entity(&sel_id)
            .map(|e| e.name.clone())
            .unwrap_or_else(|| sel_id.clone());
        if !self.workspace.is_open() {
            return;
        }
        let summary = format!("Saved prefab '{rel_path}' from '{sel_id}'");
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.create_prefab_from_entities(
                &stem,
                &name,
                &rel_path,
                std::slice::from_ref(&sel_id),
                None,
                "human",
                &summary,
                expected.as_deref(),
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .create_prefab_from_entities_with_expected(
                    &stem,
                    &name,
                    &rel_path,
                    std::slice::from_ref(&sel_id),
                    None,
                    "human",
                    &summary,
                    expected.as_deref(),
                )
        };
        match res {
            Ok(out) => {
                self.known_head_revision = Some(out.revision_id.clone());
                self.record_undo_rev(out.revision_id.clone());
                self.selected_revision = Some(out.revision_id.clone());
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                self.set_status(format!("Saved prefab {rel_path}"), false);
            }
            Err(e) => {
                let _ = self.format_and_handle_workspace_error("Save prefab", e);
            }
        }
    }

    pub fn ensure_asset_decl(&mut self, kind: AssetKind, rel_path: &str) -> Result<String, String> {
        if let Some((existing_key, _)) = self
            .scene_doc
            .assets
            .iter()
            .find(|(_, d)| d.kind == kind && d.path == rel_path)
        {
            return Ok(existing_key.clone());
        }
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let base = sanitize_key(&file_stem_label(rel_path));
        let key = if !self.scene_doc.assets.contains_key(&base) {
            base
        } else {
            let mut idx = 1u32;
            loop {
                let cand = format!("{base}_{idx}");
                if !self.scene_doc.assets.contains_key(&cand) {
                    break cand;
                }
                idx += 1;
            }
        };
        let decl = AssetDecl {
            kind,
            path: rel_path.to_string(),
        };
        let pointer_key = key.replace('~', "~0").replace('/', "~1");
        let ops = serde_json::json!([
            { "op": "add", "path": format!("/assets/{pointer_key}"), "value": decl }
        ]);
        let summary = format!("Registered asset '{key}' ({rel_path})");
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.patch_scene_with_expected(
                None,
                &ops,
                "human",
                &summary,
                expected.as_deref(),
                None,
            ))
        } else {
            self.workspace
                .as_mut()
                .unwrap()
                .apply_scene_patch_with_options(
                    "human",
                    None,
                    &ops,
                    &summary,
                    false,
                    &zulvox_workspace::WriteOptions {
                        expected_revision: expected,
                        expected_entity_id: None,
                    },
                )
        };
        match res {
            Ok(outcome) => {
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_revision = Some(outcome.revision_id);
                self.scene_doc.assets.insert(key.clone(), decl.clone());
                self.world.scene.assets.insert(key.clone(), decl);
                self.refresh_supervisor_caches();
                Ok(key)
            }
            Err(e) => {
                Err(self.format_and_handle_workspace_error(&format!("Register asset '{key}'"), e))
            }
        }
    }

    /// Triggers the native OS file picker and imports the chosen asset into the workspace.
    pub fn trigger_native_import(&mut self) -> Result<Option<String>, String> {
        let Some(root) = self.workspace.as_ref().map(|w| w.root().to_path_buf()) else {
            return Err("Open a project before importing assets".to_string());
        };
        let Some(picked) = self
            .dialog_provider
            .pick_import_asset(Some(&root), self.owner_hwnd)
        else {
            return Ok(None);
        };
        let res = self.trigger_native_import_with(&picked, self.import_ground)?;
        Ok(Some(res))
    }

    /// Imports an explicit source file path into the workspace (copying/converting `.ts`/`.js`/`.wgsl`
    /// or invoking `Workspace::import_asset` for meshes/textures/audio) and refreshes catalogs.
    pub fn trigger_native_import_with(
        &mut self,
        source_path: &Path,
        ground_y: bool,
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let ext = source_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let file_name = source_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| format!("Invalid source file path: {}", source_path.display()))?
            .to_string();

        if ext == "ts" || ext == "js" {
            let content = std::fs::read_to_string(source_path)
                .map_err(|e| format!("failed to read script '{}': {e}", source_path.display()))?;
            let rel = format!("scripts/{file_name}");
            self.write_script_asset(&rel, &content, Some(&format!("Imported {rel}")))?;
            self.set_status(format!("Imported script '{rel}'"), false);
            return Ok(rel);
        }
        if ext == "wgsl" {
            let content = std::fs::read_to_string(source_path)
                .map_err(|e| format!("failed to read shader '{}': {e}", source_path.display()))?;
            let rel = format!("assets/shaders/{file_name}");
            self.write_shader_asset(&rel, &content, Some(&format!("Imported {rel}")))?;
            self.ensure_asset_decl(AssetKind::Shader, &rel)?;
            self.dirty_shader_reload = true;
            self.refresh_asset_browser();
            self.refresh_supervisor_caches();
            self.set_status(format!("Imported shader '{rel}'"), false);
            return Ok(rel);
        }

        let stem_key = source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_key)
            .filter(|s| !s.is_empty());
        let opts = zulvox_workspace::ImportAssetOptions {
            source_path: source_path.to_path_buf(),
            ground_y,
            register_asset_key: stem_key,
            ..zulvox_workspace::ImportAssetOptions::default()
        };
        let expected = self.known_head_revision.clone();
        let res = if let (Some(rt), Some(client)) =
            (self.service_rt.as_ref(), self.service_client.as_ref())
        {
            rt.block_on(client.import_asset(&opts, "human", expected.as_deref()))
        } else {
            self.workspace.as_mut().unwrap().import_asset_with_expected(
                &opts,
                "human",
                expected.as_deref(),
            )
        }
        .map_err(|e| self.format_and_handle_workspace_error("Import asset", e))?;
        let out_path = res.out_path.clone();
        self.known_head_revision = Some(res.revision.clone());
        self.record_undo_rev(res.revision.clone());
        self.selected_revision = Some(res.revision.clone());
        self.reload_scene_from_disk();
        self.refresh_asset_browser();
        self.refresh_supervisor_caches();
        self.import_source_path.clear();
        self.set_status(
            format!("Imported '{}' via {}", out_path, res.backend_used),
            false,
        );
        Ok(out_path)
    }

    /// Drops a browser asset/prefab payload at normalized viewport coordinates `[0..=1, 0..=1]`.
    pub fn drop_asset_at_viewport_uv(
        &mut self,
        payload: BrowserDragPayload,
        uv: [f32; 2],
    ) -> Result<String, String> {
        if !self.workspace.is_open() {
            return Err("no active project workspace".to_string());
        }
        let cam_override = self.active_camera_override();
        let cam_basis = zulvox_query::resolve_camera_basis(&self.world, 1.0, cam_override.as_ref());
        let pos = viewport_uv_to_world_pos(&cam_basis, uv, self.is_2d, 0.0, self.snap_enabled);

        match payload {
            BrowserDragPayload::Prefab { rel_path, label } => {
                let stem = sanitize_key(&label);
                let prefix = loop {
                    let cand = format!("{stem}_{}", self.prop_counter);
                    self.prop_counter += 1;
                    if !self
                        .scene_doc
                        .entities
                        .iter()
                        .any(|e| e.id.starts_with(&cand))
                    {
                        break cand;
                    }
                };
                let expected = self.known_head_revision.clone();
                let summary = format!("Instantiated prefab '{label}'");
                let outcome = if let (Some(rt), Some(client)) =
                    (self.service_rt.as_ref(), self.service_client.as_ref())
                {
                    rt.block_on(client.instantiate_prefab(
                        &rel_path,
                        &prefix,
                        pos,
                        None,
                        None,
                        None,
                        None,
                        "human",
                        &summary,
                        expected.as_deref(),
                    ))
                } else {
                    self.workspace
                        .as_mut()
                        .unwrap()
                        .instantiate_prefab_into_scene_with_expected(
                            &rel_path,
                            &prefix,
                            pos,
                            None,
                            None,
                            None,
                            None,
                            "human",
                            &summary,
                            expected.as_deref(),
                        )
                }
                .map_err(|e| self.format_and_handle_workspace_error("Instantiate prefab", e))?;
                let first_id = outcome.entity_ids.first().cloned();
                self.known_head_revision = Some(outcome.revision_id.clone());
                self.record_undo_rev(outcome.revision_id.clone());
                self.selected_entity = first_id.clone();
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.dirty_temporal_reset = true;
                self.set_status(
                    format!("Placed prefab '{label}' ({})", outcome.revision_id),
                    false,
                );
                Ok(first_id.unwrap_or(prefix))
            }
            BrowserDragPayload::Mesh {
                asset_spec,
                rel_path,
                label,
            } => {
                let resolved_asset = if let Some(rel) = rel_path {
                    self.ensure_asset_decl(AssetKind::Mesh, &rel)?
                } else {
                    asset_spec
                };
                let stem = sanitize_key(&label);
                let id = loop {
                    let cand = format!("{stem}_{}", self.prop_counter);
                    self.prop_counter += 1;
                    if self.scene_doc.entity(&cand).is_none() {
                        break cand;
                    }
                };
                let mut ent = EntityDoc::new(id.clone(), format!("{label} {id}"));
                ent.tags.push("prop".to_string());
                ent.transform.position =
                    [pos[0], pos[1] + if self.is_2d { 0.0 } else { 0.5 }, pos[2]];
                ent.components.insert(Component::Mesh(MeshComponent {
                    asset: resolved_asset,
                    material: None,
                    color: Some("#cbd5e1".to_string()),
                    cast_shadow: true,
                    receive_shadow: true,
                    shader: None,
                    shader_params: BTreeMap::new(),
                    albedo_map: None,
                    normal_map: None,
                    metallic_roughness_map: None,
                    emissive_map: None,
                    ao_map: None,
                    metallic: Some(0.1),
                    roughness: Some(0.55),
                    normal_scale: None,
                    emissive: None,
                    emissive_strength: None,
                    alpha_mode: None,
                    alpha_cutoff: None,
                    opacity: None,
                    transmission: None,
                    ior: None,
                    double_sided: None,
                    outline: None,
                }));
                let rev =
                    self.commit_entity_add(ent, &format!("Placed mesh '{label}' as '{id}'"))?;
                self.dirty_temporal_reset = true;
                self.set_status(format!("Placed '{id}' ({rev})"), false);
                Ok(id)
            }
            BrowserDragPayload::Shader { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    self.open_code_file(&rel_path)?;
                    return Ok(rel_path);
                };
                let Some(ent) = self.scene_doc.entity(&sel_id).cloned() else {
                    return Err("selected entity missing".to_string());
                };
                let Some(Component::Mesh(mut mesh)) = ent.components.get("mesh").cloned() else {
                    self.open_code_file(&rel_path)?;
                    return Ok(rel_path);
                };
                let key = self.ensure_asset_decl(AssetKind::Shader, &rel_path)?;
                mesh.shader = Some(key);
                self.commit_entity_component(&sel_id, "mesh", Component::Mesh(mesh))?;
                self.dirty_shader_reload = true;
                self.set_status(format!("Assigned shader '{label}' to '{sel_id}'"), false);
                Ok(sel_id)
            }
            BrowserDragPayload::Material { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    return Err("select a mesh entity to assign material".to_string());
                };
                let Some(ent) = self.scene_doc.entity(&sel_id).cloned() else {
                    return Err("selected entity missing".to_string());
                };
                let Some(Component::Mesh(mut mesh)) = ent.components.get("mesh").cloned() else {
                    return Err("selected entity has no mesh component".to_string());
                };
                let key = self.ensure_asset_decl(AssetKind::Material, &rel_path)?;
                mesh.material = Some(key);
                self.commit_entity_component(&sel_id, "mesh", Component::Mesh(mesh))?;
                self.dirty_temporal_reset = true;
                self.set_status(format!("Assigned material '{label}' to '{sel_id}'"), false);
                Ok(sel_id)
            }
            BrowserDragPayload::Texture { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    return Err("select a mesh or sprite entity to assign texture".to_string());
                };
                let Some(ent) = self.scene_doc.entity(&sel_id).cloned() else {
                    return Err("selected entity missing".to_string());
                };
                let key = self.ensure_asset_decl(AssetKind::Texture, &rel_path)?;
                if let Some(Component::Mesh(mut mesh)) = ent.components.get("mesh").cloned() {
                    mesh.albedo_map = Some(key);
                    self.commit_entity_component(&sel_id, "mesh", Component::Mesh(mesh))?;
                    self.set_status(format!("Assigned texture '{label}' to '{sel_id}'"), false);
                    Ok(sel_id)
                } else if let Some(Component::Sprite(mut spr)) =
                    ent.components.get("sprite").cloned()
                {
                    spr.asset = Some(key);
                    self.commit_entity_component(&sel_id, "sprite", Component::Sprite(spr))?;
                    self.set_status(format!("Assigned sprite '{label}' to '{sel_id}'"), false);
                    Ok(sel_id)
                } else {
                    Err("selected entity has no mesh or sprite component".to_string())
                }
            }
            BrowserDragPayload::Behavior { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    return Err("select an entity to assign behavior tree".to_string());
                };
                let Some(ent) = self.scene_doc.entity(&sel_id).cloned() else {
                    return Err("selected entity missing".to_string());
                };
                let key = self.ensure_asset_decl(AssetKind::Behavior, &rel_path)?;
                let mut beh = match ent.components.get("behavior").cloned() {
                    Some(Component::Behavior(existing)) => existing,
                    _ => zulvox_contract::BehaviorComponent::default(),
                };
                beh.tree = key;
                self.commit_entity_component(&sel_id, "behavior", Component::Behavior(beh))?;
                self.set_status(
                    format!("Assigned behavior tree '{label}' to '{sel_id}'"),
                    false,
                );
                Ok(sel_id)
            }
            BrowserDragPayload::Dialogue { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    return Err("select an entity to assign dialogue graph".to_string());
                };
                let Some(ent) = self.scene_doc.entity(&sel_id).cloned() else {
                    return Err("selected entity missing".to_string());
                };
                let key = self.ensure_asset_decl(AssetKind::Dialogue, &rel_path)?;
                let mut dlg = match ent.components.get("dialogue").cloned() {
                    Some(Component::Dialogue(existing)) => existing,
                    _ => zulvox_contract::DialogueComponent::default(),
                };
                dlg.graph = key;
                self.commit_entity_component(&sel_id, "dialogue", Component::Dialogue(dlg))?;
                self.set_status(format!("Assigned dialogue '{label}' to '{sel_id}'"), false);
                Ok(sel_id)
            }
            BrowserDragPayload::Script { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    self.open_code_file(&rel_path)?;
                    return Ok(rel_path);
                };
                let comp = Component::Script(zulvox_contract::ScriptComponent {
                    module: rel_path,
                    props: BTreeMap::new(),
                    run_while_paused: false,
                });
                self.commit_entity_component(&sel_id, "script", comp)?;
                self.set_status(format!("Attached script '{label}' to '{sel_id}'"), false);
                Ok(sel_id)
            }
        }
    }

    pub(crate) fn draw_assets_prefabs_tab(&mut self, ui: &mut Ui) {
        let mut trigger_refresh = false;
        let mut trigger_save_prefab = false;
        let mut trigger_native_import = false;
        let mut trigger_manual_import = false;
        let mut trigger_open_code: Option<String> = None;
        let mut trigger_open_graph: Option<String> = None;
        let mut trigger_open_timeline: Option<String> = None;
        let trigger_open_scene: Option<String> = None;
        let mut trigger_quick_drop: Option<BrowserDragPayload> = None;

        // Gather distinct folder groups present in the catalog.
        let mut folders: BTreeSet<&'static str> = BTreeSet::new();
        for e in &self.asset_catalog {
            folders.insert(entry_folder_prefix(&e.rel_path));
        }

        ui.horizontal_wrapped(|ui| {
            for (cat, lbl) in [
                (AssetCategory::All, "All"),
                (AssetCategory::Scenes, "Scenes"),
                (AssetCategory::Prefabs, "Prefabs"),
                (AssetCategory::Meshes, "Meshes"),
                (AssetCategory::Materials, "Materials"),
                (AssetCategory::Textures, "Textures"),
                (AssetCategory::Sequences, "Sequences"),
                (AssetCategory::Behaviors, "Behaviors"),
                (AssetCategory::Dialogues, "Dialogues"),
                (AssetCategory::SpriteSheets, "Sprites"),
                (AssetCategory::Items, "Items"),
                (AssetCategory::Luts, "LUTs"),
                (AssetCategory::Shaders, "Shaders"),
                (AssetCategory::Scripts, "Scripts"),
                (AssetCategory::Audio, "Audio"),
            ] {
                if toolbar_toggle(ui, lbl, self.asset_category == cat, ACCENT) {
                    self.asset_category = cat;
                }
            }

            let folder_lbl = if self.asset_folder_filter.is_empty() {
                "All Folders".to_string()
            } else {
                self.asset_folder_filter.clone()
            };
            egui::ComboBox::from_id_salt("asset_folder_filter")
                .selected_text(RichText::new(folder_lbl).size(FONT_XS))
                .width(104.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.asset_folder_filter,
                        String::new(),
                        "All Folders",
                    );
                    for f in &folders {
                        ui.selectable_value(&mut self.asset_folder_filter, (*f).to_string(), *f);
                    }
                });

            ui.add(
                TextEdit::singleline(&mut self.asset_search)
                    .hint_text("Search assets...")
                    .desired_width(140.0),
            );
            if ui
                .button(RichText::new("Refresh").color(TEXT_MUTED).size(FONT_SM))
                .clicked()
            {
                trigger_refresh = true;
            }
            if ui
                .button(RichText::new("+ Save Prefab").color(AMBER).size(FONT_SM))
                .clicked()
            {
                trigger_save_prefab = true;
            }
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Import...")
                            .color(Color32::WHITE)
                            .size(FONT_SM),
                    )
                    .fill(ACCENT_DIM)
                    .stroke(Stroke::new(1.0, TEAL)),
                )
                .on_hover_text("Open native file picker to import 3D/2D/audio/script/shader asset")
                .clicked()
            {
                trigger_native_import = true;
            }
            if toolbar_toggle(ui, "Path", self.import_panel_open, TEAL) {
                self.import_panel_open = !self.import_panel_open;
            }
        });
        if self.import_panel_open {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.add(
                    TextEdit::singleline(&mut self.import_source_path)
                        .hint_text(
                            "Path to .obj / .fbx / .blend / .glb / .ogg / .mp3 / .wav / .png",
                        )
                        .desired_width((ui.available_width() - 320.0).max(180.0)),
                );
                ui.checkbox(&mut self.import_ground, "Ground");
                if ui
                    .button(RichText::new("Import").color(TEAL).size(FONT_SM))
                    .clicked()
                {
                    trigger_manual_import = true;
                }
                let blender_tag = if self.import_tools_status.blender.available {
                    "Blender: ready"
                } else {
                    "Blender: missing"
                };
                ui.label(
                    RichText::new(format!("OBJ/OGG/MP3 native · {blender_tag}"))
                        .color(TEXT_DIM)
                        .size(FONT_XS),
                );
            });
        }
        ui.add_space(4.0);

        let q = self.asset_search.trim().to_ascii_lowercase();
        let cat = self.asset_category;
        let folder_q = self.asset_folder_filter.clone();
        let filtered: Vec<AssetCatalogEntry> = self
            .asset_catalog
            .iter()
            .filter(|e| cat == AssetCategory::All || e.kind == cat)
            .filter(|e| folder_q.is_empty() || entry_folder_prefix(&e.rel_path) == folder_q)
            .filter(|e| {
                q.is_empty()
                    || e.label.to_ascii_lowercase().contains(&q)
                    || e.rel_path.to_ascii_lowercase().contains(&q)
            })
            .cloned()
            .collect();

        let h = ui.available_height().max(70.0);
        ScrollArea::vertical()
            .id_salt("asset_browser_scroll")
            .max_height(h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if filtered.is_empty() {
                    ui.label(
                        RichText::new("No matching assets, scenes, or prefabs in this project.")
                            .color(TEXT_MUTED)
                            .size(FONT_SM),
                    );
                    return;
                }
                let card_w = 188.0;
                let cols = ((ui.available_width() + 6.0) / (card_w + 22.0))
                    .floor()
                    .max(1.0) as usize;
                let ws_root = self.workspace.as_ref().map(|w| w.root().to_path_buf());
                let mut trigger_rename_commit: Option<(String, String)> = None;
                let mut trigger_open_scene_tab: Option<String> = None;
                let mut trigger_open_prefab_stage: Option<String> = None;
                for row in filtered.chunks(cols) {
                    ui.horizontal(|ui| {
                        for entry in row.iter().cloned() {
                            let (badge, col) = category_style(entry.kind);
                            let thumb_abs = ws_root
                                .as_ref()
                                .filter(|_| !entry.rel_path.starts_with("builtin:"))
                                .map(|r| r.join(&entry.rel_path));
                            let thumb_id = self.thumbnail_cache.get_or_load(
                                ui.ctx(),
                                &entry.rel_path,
                                entry.kind,
                                thumb_abs.as_deref(),
                            );
                            Frame::new()
                                .fill(BG_CARD_ALT)
                                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(8, 6))
                                .show(ui, |ui| {
                                    ui.set_width(card_w);
                                    // Keep drag interaction strictly on the upper header/body area
                                    // so egui hit-testing never drops clicks on the action buttons below.
                                    let drag_resp = ui
                                        .horizontal(|ui| {
                                            ui.image((thumb_id, Vec2::splat(48.0)));
                                            ui.vertical(|ui| {
                                                ui.horizontal(|ui| {
                                                    let bg = Color32::from_rgba_unmultiplied(
                                                        col.r(),
                                                        col.g(),
                                                        col.b(),
                                                        36,
                                                    );
                                                    pill(ui, badge, bg, col, col);
                                                    ui.label(
                                                        RichText::new(&entry.detail)
                                                            .color(TEXT_DIM)
                                                            .size(FONT_XS),
                                                    );
                                                });
                                                ui.label(
                                                    RichText::new(&entry.label)
                                                        .color(TEXT_PRIMARY)
                                                        .strong()
                                                        .size(FONT_SM),
                                                );
                                                ui.label(
                                                    RichText::new(entry_folder_prefix(
                                                        &entry.rel_path,
                                                    ))
                                                    .monospace()
                                                    .color(TEXT_DIM)
                                                    .size(FONT_XS),
                                                );
                                            });
                                        })
                                        .response
                                        .interact(Sense::click_and_drag())
                                        .on_hover_cursor(egui::CursorIcon::Grab)
                                        .on_hover_text(format!(
                                            "{}\nDrag into viewport to place/assign",
                                            entry.rel_path
                                        ));
                                    if drag_resp.double_clicked() {
                                        if entry.kind == AssetCategory::Scenes {
                                            trigger_open_scene_tab = Some(entry.rel_path.clone());
                                        } else if entry.kind == AssetCategory::Prefabs {
                                            trigger_open_prefab_stage =
                                                Some(entry.rel_path.clone());
                                        }
                                    }
                                    if drag_resp.drag_started() {
                                        self.active_drag = match entry.kind {
                                            AssetCategory::Prefabs => {
                                                Some(BrowserDragPayload::Prefab {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Meshes => {
                                                let is_builtin =
                                                    entry.rel_path.starts_with("builtin:");
                                                Some(BrowserDragPayload::Mesh {
                                                    asset_spec: entry
                                                        .asset_key
                                                        .clone()
                                                        .unwrap_or_else(|| entry.rel_path.clone()),
                                                    rel_path: (!is_builtin)
                                                        .then(|| entry.rel_path.clone()),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Materials => {
                                                Some(BrowserDragPayload::Material {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Textures => {
                                                Some(BrowserDragPayload::Texture {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Shaders => {
                                                Some(BrowserDragPayload::Shader {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Behaviors => {
                                                Some(BrowserDragPayload::Behavior {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Dialogues => {
                                                Some(BrowserDragPayload::Dialogue {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Scripts => {
                                                Some(BrowserDragPayload::Script {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Audio
                                            | AssetCategory::Sequences
                                            | AssetCategory::SpriteSheets
                                            | AssetCategory::Items
                                            | AssetCategory::Luts
                                            | AssetCategory::Scenes
                                            | AssetCategory::All => None,
                                        };
                                    }
                                    if self.renaming_asset.as_deref()
                                        == Some(entry.rel_path.as_str())
                                    {
                                        ui.horizontal(|ui| {
                                            ui.add(
                                                TextEdit::singleline(&mut self.asset_rename_buffer)
                                                    .desired_width(115.0),
                                            );
                                            if ui.small_button("OK").clicked() {
                                                trigger_rename_commit = Some((
                                                    entry.rel_path.clone(),
                                                    self.asset_rename_buffer.trim().to_string(),
                                                ));
                                            }
                                            if ui.small_button("X").clicked() {
                                                self.renaming_asset = None;
                                            }
                                        });
                                    }
                                    ui.add_space(2.0);
                                    ui.horizontal(|ui| {
                                        if entry.kind == AssetCategory::Scenes
                                            && ui
                                                .small_button(
                                                    RichText::new("Open")
                                                        .color(ACCENT)
                                                        .size(FONT_XS),
                                                )
                                                .clicked()
                                        {
                                            trigger_open_scene_tab = Some(entry.rel_path.clone());
                                        }
                                        if entry.kind == AssetCategory::Prefabs
                                            && ui
                                                .small_button(
                                                    RichText::new("Stage")
                                                        .color(AMBER)
                                                        .size(FONT_XS),
                                                )
                                                .clicked()
                                        {
                                            trigger_open_prefab_stage =
                                                Some(entry.rel_path.clone());
                                        }
                                        let payload = match entry.kind {
                                            AssetCategory::Prefabs => {
                                                Some(BrowserDragPayload::Prefab {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Meshes => {
                                                let is_builtin =
                                                    entry.rel_path.starts_with("builtin:");
                                                Some(BrowserDragPayload::Mesh {
                                                    asset_spec: entry
                                                        .asset_key
                                                        .clone()
                                                        .unwrap_or_else(|| entry.rel_path.clone()),
                                                    rel_path: (!is_builtin)
                                                        .then(|| entry.rel_path.clone()),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Materials => {
                                                Some(BrowserDragPayload::Material {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Textures => {
                                                Some(BrowserDragPayload::Texture {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Shaders => {
                                                Some(BrowserDragPayload::Shader {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Behaviors => {
                                                Some(BrowserDragPayload::Behavior {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Dialogues => {
                                                Some(BrowserDragPayload::Dialogue {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Scripts => {
                                                Some(BrowserDragPayload::Script {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Audio
                                            | AssetCategory::Sequences
                                            | AssetCategory::SpriteSheets
                                            | AssetCategory::Items
                                            | AssetCategory::Luts
                                            | AssetCategory::Scenes
                                            | AssetCategory::All => None,
                                        };
                                        if let Some(p) = payload {
                                            let act = match entry.kind {
                                                AssetCategory::Prefabs | AssetCategory::Meshes => {
                                                    "Place"
                                                }
                                                _ => "Assign",
                                            };
                                            if ui
                                                .small_button(
                                                    RichText::new(act).color(ACCENT).size(FONT_XS),
                                                )
                                                .clicked()
                                            {
                                                trigger_quick_drop = Some(p);
                                            }
                                        }
                                        if matches!(
                                            entry.kind,
                                            AssetCategory::Shaders | AssetCategory::Scripts
                                        ) && ui
                                            .small_button(
                                                RichText::new("Edit").color(YELLOW).size(FONT_XS),
                                            )
                                            .clicked()
                                        {
                                            trigger_open_code = Some(entry.rel_path.clone());
                                        }
                                        if (matches!(
                                            entry.kind,
                                            AssetCategory::Behaviors | AssetCategory::Dialogues
                                        ) || entry.rel_path.ends_with(".anim.json"))
                                            && ui
                                                .small_button(
                                                    RichText::new("Graph")
                                                        .color(PURPLE)
                                                        .size(FONT_XS),
                                                )
                                                .clicked()
                                        {
                                            trigger_open_graph = Some(entry.rel_path.clone());
                                        }
                                        if entry.kind == AssetCategory::Sequences
                                            && ui
                                                .small_button(
                                                    RichText::new("Timeline")
                                                        .color(TEAL)
                                                        .size(FONT_XS),
                                                )
                                                .clicked()
                                        {
                                            trigger_open_timeline = Some(entry.rel_path.clone());
                                        }
                                        if !entry.rel_path.starts_with("builtin:")
                                            && ui
                                                .small_button(
                                                    RichText::new("Rename")
                                                        .color(TEXT_MUTED)
                                                        .size(FONT_XS),
                                                )
                                                .clicked()
                                        {
                                            self.renaming_asset = Some(entry.rel_path.clone());
                                            self.asset_rename_buffer = entry.rel_path.clone();
                                        }
                                    });
                                });
                        }
                    });
                }
                if let Some((old_rel, new_rel)) = trigger_rename_commit {
                    self.renaming_asset = None;
                    let _ = self.rename_asset(&old_rel, &new_rel);
                }
                if let Some(scene_rel) = trigger_open_scene_tab {
                    self.open_scene_in_tab(&scene_rel);
                }
                if let Some(prefab_rel) = trigger_open_prefab_stage {
                    self.open_prefab_in_stage(&prefab_rel);
                }
            });

        if trigger_refresh {
            self.refresh_asset_browser();
            self.set_status("Asset browser refreshed", false);
        }
        if trigger_save_prefab {
            self.save_selected_as_prefab();
        }
        if trigger_native_import {
            self.request_dialog(PendingDialogKind::ImportAsset {
                entity_id: None,
                target_comp: None,
            });
        }
        if trigger_manual_import {
            let trimmed = self.import_source_path.trim().to_string();
            if trimmed.is_empty() {
                self.set_status("Enter a source asset file path to import", true);
            } else if let Err(e) =
                self.trigger_native_import_with(Path::new(&trimmed), self.import_ground)
            {
                self.set_status(e, true);
            }
        }
        if let Some(scene_rel) = trigger_open_scene
            && let Some(root) = self.workspace.as_ref().map(|w| w.root().to_path_buf())
            && let Err(e) = self.open_scene_file_path(&root.join(scene_rel))
        {
            self.set_status(e, true);
        }
        if let Some(path) = trigger_open_code {
            let _ = self.open_code_file(&path);
        }
        if let Some(path) = trigger_open_graph
            && let Err(e) = self.open_node_graph_file(&path)
        {
            self.set_status(e, true);
        }
        if let Some(path) = trigger_open_timeline
            && let Err(e) = self.open_timeline_file(&path)
        {
            self.set_status(e, true);
        }
        if let Some(payload) = trigger_quick_drop
            && let Err(e) = self.drop_asset_at_viewport_uv(payload, [0.5, 0.5])
        {
            self.set_status(e, true);
        }
        let _ = (ACCENT_DIM, BG_CARD, BG_INPUT);
    }
}
