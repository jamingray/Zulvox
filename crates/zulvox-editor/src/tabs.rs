//! Multi-scene document tabs and isolated Prefab Stage editing (`v2.4.0`).

use std::collections::BTreeMap;
use std::path::Path;

use egui::{Color32, CornerRadius, Frame, Margin, RichText, Stroke, Ui};
use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, EnvironmentConfig,
    LightComponent, LightKind, PrefabDocument, SceneDocument, SceneKind, SceneMeta, SceneSpace,
};
use zulvox_workspace::{Workspace, WorkspaceError};

use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_CARD, BG_PANEL, BORDER, BORDER_SUBTLE, FONT_SM, FONT_XS, GREEN,
    TEXT_MUTED, TEXT_PRIMARY,
};

#[derive(Debug, Clone)]
pub enum EditorDocumentTab {
    Scene {
        rel_path: String,
        label: String,
    },
    PrefabStage {
        rel_path: String,
        label: String,
        prefab_doc: PrefabDocument,
        dirty: bool,
    },
}

impl EditorDocumentTab {
    pub fn rel_path(&self) -> &str {
        match self {
            Self::Scene { rel_path, .. } | Self::PrefabStage { rel_path, .. } => rel_path,
        }
    }

    pub fn label(&self) -> &str {
        match self {
            Self::Scene { label, .. } | Self::PrefabStage { label, .. } => label,
        }
    }

    pub fn is_prefab_stage(&self) -> bool {
        matches!(self, Self::PrefabStage { .. })
    }

    pub fn is_dirty(&self) -> bool {
        match self {
            Self::Scene { .. } => false,
            Self::PrefabStage { dirty, .. } => *dirty,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EditorTabsState {
    pub tabs: Vec<EditorDocumentTab>,
    pub active_index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TabBarAction {
    None,
    SwitchTo(usize),
    Close(usize),
    SaveActivePrefab,
}

fn tab_label_from_path(rel_path: &str) -> String {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path);
    fname
        .strip_suffix(".scene.json")
        .or_else(|| fname.strip_suffix(".prefab.json"))
        .unwrap_or(fname)
        .to_string()
}

impl EditorTabsState {
    pub fn sync_initial_scene(&mut self, rel_path: &str) {
        self.tabs.clear();
        self.tabs.push(EditorDocumentTab::Scene {
            rel_path: rel_path.to_string(),
            label: tab_label_from_path(rel_path),
        });
        self.active_index = 0;
    }

    pub fn open_scene_tab(&mut self, rel_path: &str) -> usize {
        if let Some(idx) = self.tabs.iter().position(
            |t| matches!(t, EditorDocumentTab::Scene { rel_path: p, .. } if p == rel_path),
        ) {
            self.active_index = idx;
            return idx;
        }
        self.tabs.push(EditorDocumentTab::Scene {
            rel_path: rel_path.to_string(),
            label: tab_label_from_path(rel_path),
        });
        self.active_index = self.tabs.len() - 1;
        self.active_index
    }

    pub fn open_prefab_stage(&mut self, rel_path: &str, prefab_doc: PrefabDocument) -> usize {
        if let Some(idx) = self.tabs.iter().position(
            |t| matches!(t, EditorDocumentTab::PrefabStage { rel_path: p, .. } if p == rel_path),
        ) {
            self.active_index = idx;
            return idx;
        }
        self.tabs.push(EditorDocumentTab::PrefabStage {
            rel_path: rel_path.to_string(),
            label: format!("{} (Prefab)", tab_label_from_path(rel_path)),
            prefab_doc,
            dirty: false,
        });
        self.active_index = self.tabs.len() - 1;
        self.active_index
    }

    pub fn active_tab(&self) -> Option<&EditorDocumentTab> {
        self.tabs.get(self.active_index)
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut EditorDocumentTab> {
        self.tabs.get_mut(self.active_index)
    }

    pub fn close_tab(&mut self, idx: usize) -> Option<usize> {
        if self.tabs.len() <= 1 || idx >= self.tabs.len() {
            return None;
        }
        self.tabs.remove(idx);
        if self.active_index >= self.tabs.len() {
            self.active_index = self.tabs.len() - 1;
        } else if idx < self.active_index {
            self.active_index -= 1;
        }
        Some(self.active_index)
    }

    /// Synthesizes an isolated preview `SceneDocument` for a `PrefabStage` tab, injecting
    /// a preview camera & key light only when the prefab itself does not define them.
    pub fn build_prefab_preview_scene(prefab: &PrefabDocument, is_2d: bool) -> SceneDocument {
        let mut entities = prefab.entities.clone();
        let has_camera = entities.iter().any(|e| {
            e.components
                .0
                .values()
                .any(|c| matches!(c, Component::Camera(_)))
        });
        if !has_camera {
            let mut cam = EntityDoc::new("__prefab_stage_cam", "Stage Camera");
            cam.transform.position = if is_2d {
                [0.0, 0.0, 10.0]
            } else {
                [4.0, 3.0, 6.0]
            };
            cam.components.insert(Component::Camera(CameraComponent {
                kind: if is_2d {
                    CameraKind::Ortho2d
                } else {
                    CameraKind::Fixed
                },
                projection: if is_2d {
                    CameraProjection::Orthographic
                } else {
                    CameraProjection::Perspective
                },
                fov: if is_2d { None } else { Some(50.0) },
                ortho_size: if is_2d { Some(8.0) } else { None },
                pixels_per_unit: if is_2d { Some(16.0) } else { None },
                pixel_snap: None,
                primary: true,
                target: None,
                distance: None,
                near: Some(0.1),
                far: Some(120.0),
                player_index: None,
                target_offset: None,
                collision_pullback: None,
                collision_margin: None,
                mouse_sensitivity: None,
                min_pitch_deg: None,
                max_pitch_deg: None,
                orbit_yaw_deg: None,
                orbit_pitch_deg: None,
                lock_cursor: None,
            }));
            entities.push(cam);
        }

        let has_light = entities.iter().any(|e| {
            e.components
                .0
                .values()
                .any(|c| matches!(c, Component::Light(_)))
        });
        if !has_light && !is_2d {
            let mut sun = EntityDoc::new("__prefab_stage_sun", "Stage Light");
            sun.transform.position = [4.0, 8.0, 5.0];
            sun.components.insert(Component::Light(LightComponent {
                kind: LightKind::Directional,
                color: "#fff8ee".to_string(),
                intensity: 3.0,
                range: None,
                angle_deg: None,
                cast_shadow: false,
            }));
            entities.push(sun);
        }

        SceneDocument {
            schema_version: zulvox_contract::SCHEMA_VERSION,
            meta: SceneMeta {
                name: format!("Prefab Stage: {}", prefab.name),
                space: if is_2d {
                    SceneSpace::TwoD
                } else {
                    SceneSpace::ThreeD
                },
                scene_kind: SceneKind::Gameplay,
                tick_rate: Some(60),
                bounds: None,
                gravity: None,
                environment: Some(EnvironmentConfig::default()),
                strings: BTreeMap::new(),
                input: None,
                budgets: None,
                multiplayer: None,
            },
            assets: prefab.assets.clone(),
            entities,
            ui: None,
        }
    }

    /// Saves the currently active `PrefabStage` tab back to disk via `Workspace::write_prefab`.
    pub fn save_active_prefab(
        &mut self,
        ws: &mut Workspace,
        edited_scene: &SceneDocument,
    ) -> Result<(String, String), String> {
        self.save_active_prefab_with_expected(ws, edited_scene, None)
            .map_err(|e| e.to_string())
    }

    /// Saves the currently active `PrefabStage` tab back to disk with optimistic revision check.
    pub fn save_active_prefab_with_expected(
        &mut self,
        ws: &mut Workspace,
        edited_scene: &SceneDocument,
        expected_revision: Option<&str>,
    ) -> Result<(String, String), WorkspaceError> {
        let Some(EditorDocumentTab::PrefabStage {
            rel_path,
            prefab_doc,
            dirty,
            ..
        }) = self.tabs.get_mut(self.active_index)
        else {
            return Err(WorkspaceError::InvalidPrefab(
                "active tab is not a Prefab Stage".to_string(),
            ));
        };
        let stage_entities: Vec<EntityDoc> = edited_scene
            .entities
            .iter()
            .filter(|e| !e.id.starts_with("__prefab_stage_"))
            .cloned()
            .collect();
        prefab_doc.entities = stage_entities;
        prefab_doc.assets = edited_scene.assets.clone();
        let outcome = ws.write_prefab_with_expected(
            rel_path,
            prefab_doc,
            "human",
            &format!("Saved prefab '{rel_path}'"),
            expected_revision,
        )?;
        *dirty = false;
        Ok((rel_path.clone(), outcome.revision_id))
    }
}

pub fn draw_document_tabs(ui: &mut Ui, state: &EditorTabsState) -> TabBarAction {
    let mut action = TabBarAction::None;
    Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .inner_margin(Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                for (idx, tab) in state.tabs.iter().enumerate() {
                    let active = idx == state.active_index;
                    let is_prefab = tab.is_prefab_stage();
                    let bg = if active {
                        if is_prefab {
                            Color32::from_rgb(0x3a, 0x2a, 0x10)
                        } else {
                            ACCENT_DIM
                        }
                    } else {
                        BG_CARD
                    };
                    let border = if active {
                        if is_prefab { AMBER } else { ACCENT }
                    } else {
                        BORDER
                    };
                    let fg = if active { Color32::WHITE } else { TEXT_MUTED };
                    Frame::new()
                        .fill(bg)
                        .stroke(Stroke::new(1.0, border))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(7, 2))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let prefix = if is_prefab { "PFB " } else { "SCN " };
                                let dirty_mark = if tab.is_dirty() { "*" } else { "" };
                                let text = format!("{prefix}{}{dirty_mark}", tab.label());
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(text).color(fg).size(FONT_XS),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    action = TabBarAction::SwitchTo(idx);
                                }
                                if state.tabs.len() > 1
                                    && ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("x").color(TEXT_MUTED).size(FONT_XS),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text("Close tab")
                                        .clicked()
                                {
                                    action = TabBarAction::Close(idx);
                                }
                            });
                        });
                }

                if let Some(EditorDocumentTab::PrefabStage { rel_path, .. }) = state.active_tab() {
                    ui.separator();
                    ui.label(
                        RichText::new(format!("Isolated Stage: {rel_path}"))
                            .color(AMBER)
                            .size(FONT_XS),
                    );
                    if ui
                        .button(
                            RichText::new("Save Prefab")
                                .color(GREEN)
                                .strong()
                                .size(FONT_SM),
                        )
                        .clicked()
                    {
                        action = TabBarAction::SaveActivePrefab;
                    }
                } else {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Tabs: Scene / Prefab Stage")
                                .color(TEXT_PRIMARY.gamma_multiply(0.45))
                                .size(FONT_XS),
                        );
                    });
                }
            });
        });
    action
}
