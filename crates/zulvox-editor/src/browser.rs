//! Prefab & Asset Browser with viewport ray-plane drag-and-drop placement and entity assignment.

use std::collections::BTreeMap;
use std::path::Path;

use egui::{
    Color32, CornerRadius, Frame, Margin, RichText, ScrollArea, Sense, Stroke, TextEdit, Ui,
};
use zulvox_contract::{
    AssetDecl, AssetKind, BUILTIN_ASSETS, Component, EntityDoc, LightComponent, LightKind,
    MeshComponent,
};
use zulvox_query::{CameraBasisInfo, world_ray_from_pixel};

use crate::app::EditorApp;
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_CARD, BG_CARD_ALT, BORDER_SUBTLE, GREEN, PURPLE, TEAL, TEXT_DIM,
    TEXT_MUTED, TEXT_PRIMARY, YELLOW, pill, toolbar_toggle,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetCategory {
    All,
    Prefabs,
    Meshes,
    Textures,
    Shaders,
    Scripts,
    Audio,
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
    Shader {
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
            | Self::Shader { label, .. }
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
        .strip_suffix(".prefab.json")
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
        AssetCategory::Prefabs => ("PFB", AMBER),
        AssetCategory::Meshes => ("GLB", TEAL),
        AssetCategory::Textures => ("TEX", PURPLE),
        AssetCategory::Shaders => ("WGSL", ACCENT),
        AssetCategory::Scripts => ("TS", Color32::from_rgb(0xf4, 0x72, 0xb6)),
        AssetCategory::Audio => ("AUD", GREEN),
        AssetCategory::All => ("ALL", TEXT_MUTED),
    }
}

impl EditorApp {
    pub fn refresh_asset_browser(&mut self) {
        let mut entries = Vec::new();

        if let Ok(prefabs) = self.workspace.list_prefabs() {
            for rel in prefabs {
                let count = self
                    .workspace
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

        if let Ok(assets) = self.workspace.list_assets() {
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
                } else if lower.ends_with(".png")
                    || lower.ends_with(".jpg")
                    || lower.ends_with(".jpeg")
                    || lower.ends_with(".hdr")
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
                }
            }
        }

        if let Ok(shaders) = self.workspace.list_shaders() {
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

        if let Ok(scripts) = self.workspace.list_scripts() {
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
        match self
            .workspace
            .entity_add("human", None, ent, Some(&summary))
        {
            Ok(outcome) => {
                self.selected_entity = Some(id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.dirty_temporal_reset = true;
                self.set_status(format!("Added '{id}' ({})", outcome.revision_id), false);
            }
            Err(e) => self.set_status(format!("Add light failed: {e}"), true),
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
        match self.workspace.create_prefab_from_entities(
            &stem,
            &name,
            &rel_path,
            std::slice::from_ref(&sel_id),
            None,
            "human",
            &format!("Saved prefab '{rel_path}' from '{sel_id}'"),
        ) {
            Ok(out) => {
                self.selected_revision = Some(out.revision_id.clone());
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                self.set_status(format!("Saved prefab {rel_path}"), false);
            }
            Err(e) => self.set_status(format!("Save prefab failed: {e}"), true),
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
        self.workspace
            .apply_scene_patch(
                "human",
                None,
                &ops,
                &format!("Registered asset '{key}' ({rel_path})"),
                false,
            )
            .map_err(|e| format!("failed to register asset '{key}': {e}"))?;
        self.scene_doc.assets.insert(key.clone(), decl.clone());
        self.world.scene.assets.insert(key.clone(), decl);
        Ok(key)
    }

    /// Drops a browser asset/prefab payload at normalized viewport coordinates `[0..=1, 0..=1]`.
    pub fn drop_asset_at_viewport_uv(
        &mut self,
        payload: BrowserDragPayload,
        uv: [f32; 2],
    ) -> Result<String, String> {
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
                let outcome = self
                    .workspace
                    .instantiate_prefab_into_scene(
                        &rel_path,
                        &prefix,
                        pos,
                        None,
                        None,
                        None,
                        None,
                        "human",
                        &format!("Instantiated prefab '{label}'"),
                    )
                    .map_err(|e| format!("prefab drop failed: {e}"))?;
                let first_id = outcome.entity_ids.first().cloned();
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
                }));
                let outcome = self
                    .workspace
                    .entity_add(
                        "human",
                        None,
                        ent,
                        Some(&format!("Placed mesh '{label}' as '{id}'")),
                    )
                    .map_err(|e| format!("mesh drop failed: {e}"))?;
                self.selected_entity = Some(id.clone());
                self.selected_revision = Some(outcome.revision_id.clone());
                self.reload_scene_from_disk();
                self.dirty_temporal_reset = true;
                self.set_status(format!("Placed '{id}' ({})", outcome.revision_id), false);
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
            BrowserDragPayload::Script { rel_path, label } => {
                let Some(sel_id) = self.selected_entity.clone() else {
                    self.open_code_file(&rel_path)?;
                    return Ok(rel_path);
                };
                let comp = Component::Script(zulvox_contract::ScriptComponent {
                    module: rel_path,
                    props: BTreeMap::new(),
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
        let mut trigger_import = false;
        let mut trigger_open_code: Option<String> = None;
        let mut trigger_quick_drop: Option<BrowserDragPayload> = None;

        ui.horizontal_wrapped(|ui| {
            for (cat, lbl) in [
                (AssetCategory::All, "All"),
                (AssetCategory::Prefabs, "Prefabs"),
                (AssetCategory::Meshes, "Meshes"),
                (AssetCategory::Textures, "Textures"),
                (AssetCategory::Shaders, "Shaders"),
                (AssetCategory::Scripts, "Scripts"),
                (AssetCategory::Audio, "Audio"),
            ] {
                if toolbar_toggle(ui, lbl, self.asset_category == cat, ACCENT) {
                    self.asset_category = cat;
                }
            }
            ui.add(
                TextEdit::singleline(&mut self.asset_search)
                    .hint_text("Search assets...")
                    .desired_width(135.0),
            );
            if ui
                .button(RichText::new("Refresh").color(TEXT_MUTED).size(10.0))
                .clicked()
            {
                trigger_refresh = true;
            }
            if ui
                .button(RichText::new("+ Save Sel. Prefab").color(AMBER).size(10.0))
                .clicked()
            {
                trigger_save_prefab = true;
            }
            if toolbar_toggle(ui, "+ Import", self.import_panel_open, TEAL) {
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
                        .desired_width((ui.available_width() - 290.0).max(180.0)),
                );
                ui.checkbox(&mut self.import_ground, "Ground");
                if ui
                    .button(RichText::new("Import").color(TEAL).size(10.0))
                    .clicked()
                {
                    trigger_import = true;
                }
                let blender_tag = if self.import_tools_status.blender.available {
                    "Blender: ready"
                } else {
                    "Blender: missing"
                };
                ui.label(
                    RichText::new(format!("OBJ/OGG/MP3 native · {blender_tag}"))
                        .color(TEXT_DIM)
                        .size(9.5),
                );
            });
        }
        ui.add_space(4.0);

        let q = self.asset_search.trim().to_ascii_lowercase();
        let cat = self.asset_category;
        let filtered: Vec<AssetCatalogEntry> = self
            .asset_catalog
            .iter()
            .filter(|e| cat == AssetCategory::All || e.kind == cat)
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
                        RichText::new("No matching assets or prefabs in this project.")
                            .color(TEXT_MUTED)
                            .size(10.5),
                    );
                    return;
                }
                let card_w = 152.0;
                // Frame::show does not reliably trigger egui horizontal_wrapped row breaks,
                // so compute explicit columns from available width (152 content + 14 margin + 6 gap).
                let cols = ((ui.available_width() + 6.0) / (card_w + 20.0))
                    .floor()
                    .max(1.0) as usize;
                for row in filtered.chunks(cols) {
                    ui.horizontal(|ui| {
                        for entry in row.iter().cloned() {
                            let (badge, col) = category_style(entry.kind);
                            let resp = Frame::new()
                                .fill(BG_CARD_ALT)
                                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(7, 5))
                                .show(ui, |ui| {
                                    ui.set_width(card_w);
                                    ui.horizontal(|ui| {
                                        let bg = Color32::from_rgba_unmultiplied(
                                            col.r(),
                                            col.g(),
                                            col.b(),
                                            36,
                                        );
                                        pill(ui, badge, bg, col, col);
                                        ui.label(
                                            RichText::new(&entry.detail).color(TEXT_DIM).size(9.5),
                                        );
                                    });
                                    ui.label(
                                        RichText::new(&entry.label)
                                            .color(TEXT_PRIMARY)
                                            .strong()
                                            .size(10.5),
                                    );
                                    ui.horizontal(|ui| {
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
                                            AssetCategory::Scripts => {
                                                Some(BrowserDragPayload::Script {
                                                    rel_path: entry.rel_path.clone(),
                                                    label: entry.label.clone(),
                                                })
                                            }
                                            AssetCategory::Audio | AssetCategory::All => None,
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
                                                    RichText::new(act).color(ACCENT).size(9.5),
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
                                                RichText::new("Edit").color(YELLOW).size(9.5),
                                            )
                                            .clicked()
                                        {
                                            trigger_open_code = Some(entry.rel_path.clone());
                                        }
                                    });
                                })
                                .response
                                .interact(Sense::drag())
                                .on_hover_text(format!(
                                    "{}\nDrag into viewport to place/assign",
                                    entry.rel_path
                                ));
                            if resp.drag_started() {
                                self.active_drag = match entry.kind {
                                    AssetCategory::Prefabs => Some(BrowserDragPayload::Prefab {
                                        rel_path: entry.rel_path,
                                        label: entry.label,
                                    }),
                                    AssetCategory::Meshes => {
                                        let is_builtin = entry.rel_path.starts_with("builtin:");
                                        Some(BrowserDragPayload::Mesh {
                                            asset_spec: entry
                                                .asset_key
                                                .unwrap_or_else(|| entry.rel_path.clone()),
                                            rel_path: (!is_builtin).then_some(entry.rel_path),
                                            label: entry.label,
                                        })
                                    }
                                    AssetCategory::Textures => Some(BrowserDragPayload::Texture {
                                        rel_path: entry.rel_path,
                                        label: entry.label,
                                    }),
                                    AssetCategory::Shaders => Some(BrowserDragPayload::Shader {
                                        rel_path: entry.rel_path,
                                        label: entry.label,
                                    }),
                                    AssetCategory::Scripts => Some(BrowserDragPayload::Script {
                                        rel_path: entry.rel_path,
                                        label: entry.label,
                                    }),
                                    AssetCategory::Audio | AssetCategory::All => None,
                                };
                            }
                        }
                    });
                }
            });

        if trigger_refresh {
            self.refresh_asset_browser();
            self.set_status("Asset browser refreshed", false);
        }
        if trigger_save_prefab {
            self.save_selected_as_prefab();
        }
        if trigger_import {
            let trimmed = self.import_source_path.trim().to_string();
            if trimmed.is_empty() {
                self.set_status("Enter a source asset file path to import", true);
            } else {
                let src = Path::new(&trimmed).to_path_buf();
                let stem_key = src
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.replace([' ', '-'], "_"))
                    .filter(|s| !s.is_empty());
                let opts = zulvox_workspace::ImportAssetOptions {
                    source_path: src,
                    ground_y: self.import_ground,
                    register_asset_key: stem_key,
                    ..zulvox_workspace::ImportAssetOptions::default()
                };
                match self.workspace.import_asset(&opts, "human") {
                    Ok(res) => {
                        self.reload_scene_from_disk();
                        self.refresh_asset_browser();
                        self.refresh_supervisor_caches();
                        self.import_source_path.clear();
                        self.set_status(
                            format!("Imported '{}' via {}", res.out_path, res.backend_used),
                            false,
                        );
                    }
                    Err(err) => {
                        self.set_status(format!("Import failed: {err}"), true);
                    }
                }
            }
        }
        if let Some(path) = trigger_open_code {
            let _ = self.open_code_file(&path);
        }
        if let Some(payload) = trigger_quick_drop
            && let Err(e) = self.drop_asset_at_viewport_uv(payload, [0.5, 0.5])
        {
            self.set_status(e, true);
        }
        let _ = (ACCENT_DIM, BG_CARD);
    }
}
