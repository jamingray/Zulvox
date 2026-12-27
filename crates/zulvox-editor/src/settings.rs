//! Editor Preferences (`%APPDATA%/Zulvox/editor_prefs.json`), tabbed Project Settings modal
//! (`Workspace::update_manifest`), and live Graphics & Render Settings modal.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, ScrollArea, Stroke, TextEdit,
    Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use zulvox_contract::storage::atomic_replace_file;
use zulvox_contract::{
    BuiltinGraphicsOverlayMode, GraphicsCapabilities, GraphicsQualityPreset, GraphicsSettings,
    InputActionDecl, InputActionKind, LowLatencyMode, PresentMode, ProjectKind, ProjectManifest,
    RayTracingMode, ShadowQuality, UpscalerMode, UpscalerQuality, WindowMode,
};
use zulvox_render::{load_project_settings, save_project_settings};
use zulvox_workspace::WorkspaceError;

use crate::app::EditorApp;
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_CARD, BG_ELEVATED, BG_INPUT, BG_PANEL, BG_SURFACE, BORDER,
    BORDER_SUBTLE, FONT_BODY, FONT_SECTION, FONT_SM, FONT_TITLE, FONT_XS, GREEN, GREEN_BG, RED,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW, card_frame, pill, slider_f32_row, slider_u32_row,
    toolbar_toggle, vec3_grid_row,
};

const MAX_RECENT_PROJECTS: usize = 10;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EditorPreferences {
    pub recent_projects: Vec<String>,
    pub grid_snap: bool,
    pub translate_snap: f32,
    pub rotate_snap_deg: f32,
    pub scale_snap: f32,
    pub viewport_fov_deg: f32,
    pub camera_move_speed: f32,
    pub show_grid: bool,
    pub show_bounds: bool,
    pub show_stats_hud: bool,
    pub ui_scale: f32,
    pub auto_validate_on_save: bool,
}

impl Default for EditorPreferences {
    fn default() -> Self {
        Self {
            recent_projects: Vec::new(),
            grid_snap: false,
            translate_snap: 0.25,
            rotate_snap_deg: 15.0,
            scale_snap: 0.25,
            viewport_fov_deg: 54.0,
            camera_move_speed: 1.0,
            show_grid: true,
            show_bounds: false,
            show_stats_hud: true,
            ui_scale: 1.0,
            auto_validate_on_save: true,
        }
    }
}

impl EditorPreferences {
    /// Resolves `%APPDATA%\Zulvox\editor_prefs.json` on Windows (or `HOME`/temp fallback) without
    /// external `dirs` crate dependencies.
    pub fn prefs_path() -> PathBuf {
        if let Some(appdata) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(appdata)
                .join("Zulvox")
                .join("editor_prefs.json");
        }
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("Zulvox").join("editor_prefs.json");
        }
        if let Some(home) = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .filter(|v| !v.is_empty())
        {
            return PathBuf::from(home)
                .join(".config")
                .join("Zulvox")
                .join("editor_prefs.json");
        }
        std::env::temp_dir()
            .join("Zulvox")
            .join("editor_prefs.json")
    }

    pub fn load() -> Self {
        Self::load_from(&Self::prefs_path())
    }

    pub fn load_from(path: &Path) -> Self {
        let Ok(raw) = fs::read_to_string(path) else {
            return Self::default();
        };
        let mut prefs: Self = serde_json::from_str(&raw).unwrap_or_default();
        prefs.clamp_invariants();
        prefs
    }

    pub fn save(&self) -> Result<PathBuf, String> {
        let path = Self::prefs_path();
        self.save_to(&path)?;
        Ok(path)
    }

    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        let mut clean = self.clone();
        clean.clamp_invariants();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create prefs directory: {e}"))?;
        }
        let json = serde_json::to_string_pretty(&clean)
            .map_err(|e| format!("failed to serialize prefs: {e}"))?;
        atomic_replace_file(path, format!("{json}\n").as_bytes())
            .map_err(|e| format!("failed to commit prefs file: {e}"))?;
        Ok(())
    }

    pub fn clamp_invariants(&mut self) {
        self.translate_snap = self.translate_snap.clamp(0.01, 10.0);
        self.rotate_snap_deg = self.rotate_snap_deg.clamp(1.0, 90.0);
        self.scale_snap = self.scale_snap.clamp(0.01, 5.0);
        self.viewport_fov_deg = self.viewport_fov_deg.clamp(25.0, 110.0);
        self.camera_move_speed = self.camera_move_speed.clamp(0.1, 10.0);
        self.ui_scale = self.ui_scale.clamp(0.8, 2.0);
    }

    pub fn push_recent(&mut self, project_dir: &Path) {
        let normalized = project_dir
            .canonicalize()
            .unwrap_or_else(|_| project_dir.to_path_buf());
        let raw = normalized.to_string_lossy();
        let s = raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_string();
        self.recent_projects.retain(|p| p != &s);
        self.recent_projects.insert(0, s);
        self.recent_projects.truncate(MAX_RECENT_PROJECTS);
    }

    pub fn remove_recent(&mut self, project_dir: &str) {
        self.recent_projects.retain(|p| p != project_dir);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingsModalKind {
    EditorPreferences,
    ProjectSettings,
    GraphicsSettings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectSettingsTab {
    General,
    Physics,
    WindowDisplay,
    Render,
    InputMap,
}

#[derive(Debug, Clone)]
pub struct ProjectSettingsModalState {
    pub tab: ProjectSettingsTab,
    pub draft: ProjectManifest,
    pub selected_context: String,
    pub new_action_name: String,
    pub error: Option<String>,
}

impl ProjectSettingsModalState {
    pub fn from_manifest(manifest: &ProjectManifest) -> Self {
        let selected_context = if manifest
            .input
            .contexts
            .contains_key(&manifest.input.default_context)
        {
            manifest.input.default_context.clone()
        } else {
            manifest
                .input
                .contexts
                .keys()
                .next()
                .cloned()
                .unwrap_or_else(|| "gameplay".to_string())
        };
        Self {
            tab: ProjectSettingsTab::General,
            draft: manifest.clone(),
            selected_context,
            new_action_name: String::new(),
            error: None,
        }
    }
}

impl EditorApp {
    pub fn open_settings_modal(&mut self, kind: SettingsModalKind) {
        match kind {
            SettingsModalKind::EditorPreferences => {
                self.active_settings_modal = Some(SettingsModalKind::EditorPreferences);
            }
            SettingsModalKind::ProjectSettings => {
                if let Some(ws) = self.workspace.as_ref() {
                    self.project_settings_modal =
                        Some(ProjectSettingsModalState::from_manifest(ws.manifest()));
                    self.active_settings_modal = Some(SettingsModalKind::ProjectSettings);
                } else {
                    self.set_status("Open a project before editing Project Settings", true);
                }
            }
            SettingsModalKind::GraphicsSettings => {
                if self.workspace.is_open() {
                    self.active_settings_modal = Some(SettingsModalKind::GraphicsSettings);
                } else {
                    self.set_status("Open a project before editing Graphics Settings", true);
                }
            }
        }
    }

    pub fn close_settings_modal(&mut self) {
        self.active_settings_modal = None;
    }

    pub fn save_editor_preferences(&mut self) -> Result<PathBuf, String> {
        self.snap_enabled = self.prefs.grid_snap;
        self.prefs.save()
    }

    pub fn apply_project_manifest_settings(
        &mut self,
        manifest: ProjectManifest,
    ) -> Result<String, String> {
        let expected = self.known_head_revision.clone();
        let res = {
            let Some(ws) = self.workspace.as_mut() else {
                return Err("no active project workspace".to_string());
            };
            ws.update_manifest_with_expected(
                "human",
                manifest,
                Some("Updated project settings"),
                expected.as_deref(),
            )
        };
        let rev = match res {
            Ok(rev) => rev,
            Err(WorkspaceError::Conflict {
                expected,
                actual,
                detail,
            }) => {
                let msg = format!(
                    "Conflict updating project settings: {detail} (expected {}, actual {}). Refreshed workspace.",
                    expected.as_deref().unwrap_or("none"),
                    actual.as_deref().unwrap_or("none"),
                );
                self.reload_scene_from_disk();
                self.set_status(msg.clone(), true);
                return Err(msg);
            }
            Err(e) => {
                let msg = format!("failed to update project manifest: {e}");
                self.set_status(msg.clone(), true);
                return Err(msg);
            }
        };
        self.known_head_revision = Some(rev.clone());
        self.record_undo_rev(rev.clone());
        let tick_rate = self
            .workspace
            .as_ref()
            .map(|ws| ws.manifest().physics.tick_rate)
            .unwrap_or(60);
        self.world.clock.fixed_dt = 1.0 / (tick_rate.max(1) as f64);
        self.world.clock.tick_rate = tick_rate;
        self.selected_revision = Some(rev.clone());
        self.refresh_supervisor_caches();
        self.set_status(format!("Saved project settings ({rev})"), false);
        Ok(rev)
    }

    pub fn apply_graphics_settings_live(&mut self, settings: GraphicsSettings) {
        self.graphics_preset = Some(settings.quality_preset);
        self.graphics_override = Some(settings);
        self.graphics_dirty = true;
    }

    pub(crate) fn draw_settings_modal(&mut self, ui: &mut Ui) {
        let Some(kind) = self.active_settings_modal else {
            return;
        };
        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        let modal_w = (screen.width() - 48.0).clamp(480.0, 740.0);
        let modal_h = (screen.height() - 48.0).clamp(380.0, 560.0);

        let mut keep_open = true;
        let title = match kind {
            SettingsModalKind::EditorPreferences => "Editor Preferences",
            SettingsModalKind::ProjectSettings => "Project Settings",
            SettingsModalKind::GraphicsSettings => "Graphics & Render Settings",
        };

        let modal_resp = egui::Modal::new(egui::Id::unique("zulvox_settings_modal"))
            .backdrop_color(Color32::from_black_alpha(150))
            .frame(
                Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0, BORDER))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(18)),
            )
            .show(&ctx, |ui| {
                ui.set_width(modal_w);
                ui.set_min_height(modal_h);

                // Modal header row.
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(title)
                            .color(Color32::WHITE)
                            .strong()
                            .size(FONT_TITLE),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .small_button(RichText::new("✕").color(TEXT_MUTED).size(FONT_BODY))
                            .on_hover_text("Close")
                            .clicked()
                        {
                            keep_open = false;
                        }
                    });
                });
                ui.add_space(6.0);

                // Modal switcher header.
                ui.horizontal(|ui| {
                    if toolbar_toggle(
                        ui,
                        "Editor Prefs",
                        kind == SettingsModalKind::EditorPreferences,
                        ACCENT,
                    ) {
                        self.open_settings_modal(SettingsModalKind::EditorPreferences);
                    }
                    let has_ws = self.workspace.is_open();
                    if ui
                        .add_enabled(
                            has_ws,
                            egui::Button::new(
                                RichText::new("Project Settings").size(FONT_SM).color(
                                    if kind == SettingsModalKind::ProjectSettings {
                                        Color32::WHITE
                                    } else {
                                        TEXT_MUTED
                                    },
                                ),
                            )
                            .fill(if kind == SettingsModalKind::ProjectSettings {
                                ACCENT_DIM
                            } else {
                                BG_SURFACE
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if kind == SettingsModalKind::ProjectSettings {
                                    ACCENT
                                } else {
                                    BORDER
                                },
                            )),
                        )
                        .clicked()
                    {
                        self.open_settings_modal(SettingsModalKind::ProjectSettings);
                    }
                    if ui
                        .add_enabled(
                            has_ws,
                            egui::Button::new(
                                RichText::new("Graphics & Render").size(FONT_SM).color(
                                    if kind == SettingsModalKind::GraphicsSettings {
                                        Color32::WHITE
                                    } else {
                                        TEXT_MUTED
                                    },
                                ),
                            )
                            .fill(if kind == SettingsModalKind::GraphicsSettings {
                                ACCENT_DIM
                            } else {
                                BG_SURFACE
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if kind == SettingsModalKind::GraphicsSettings {
                                    ACCENT
                                } else {
                                    BORDER
                                },
                            )),
                        )
                        .clicked()
                    {
                        self.open_settings_modal(SettingsModalKind::GraphicsSettings);
                    }
                });
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                match kind {
                    SettingsModalKind::EditorPreferences => self.draw_editor_prefs_body(ui),
                    SettingsModalKind::ProjectSettings => self.draw_project_settings_body(ui),
                    SettingsModalKind::GraphicsSettings => self.draw_graphics_settings_body(ui),
                }
            });

        if modal_resp.is_top_modal
            && !modal_resp.any_popup_open
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Escape))
        {
            keep_open = false;
        }
        if !keep_open {
            self.active_settings_modal = None;
        }
    }

    fn draw_editor_prefs_body(&mut self, ui: &mut Ui) {
        let body_h = (ui.available_height() - 40.0).max(160.0);
        ScrollArea::vertical()
            .id_salt("editor_prefs_scroll")
            .max_height(body_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("SNAPPING & VIEWPORT")
                            .color(ACCENT)
                            .strong()
                            .size(FONT_SECTION),
                    );
                    if ui
                        .checkbox(&mut self.prefs.grid_snap, "Enable Grid Snap by default")
                        .changed()
                    {
                        self.snap_enabled = self.prefs.grid_snap;
                    }
                    slider_f32_row(ui, "Translate Snap (m)", &mut self.prefs.translate_snap, 0.05..=2.0);
                    slider_f32_row(ui, "Rotate Snap (deg)", &mut self.prefs.rotate_snap_deg, 1.0..=90.0);
                    slider_f32_row(ui, "Scale Snap", &mut self.prefs.scale_snap, 0.05..=2.0);
                    slider_f32_row(ui, "Viewport FOV (deg)", &mut self.prefs.viewport_fov_deg, 30.0..=100.0);
                    slider_f32_row(ui, "Orbit/Move Speed", &mut self.prefs.camera_move_speed, 0.25..=4.0);
                });
                ui.add_space(6.0);

                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("DISPLAY & WORKFLOW")
                            .color(ACCENT)
                            .strong()
                            .size(FONT_SECTION),
                    );
                    ui.checkbox(&mut self.prefs.show_grid, "Show Viewport Ground Grid");
                    ui.checkbox(&mut self.prefs.show_bounds, "Show Selected Entity Bounds");
                    ui.checkbox(&mut self.prefs.show_stats_hud, "Show Viewport Perf HUD Pill");
                    ui.checkbox(&mut self.prefs.auto_validate_on_save, "Auto-Validate Scene on Save");
                    slider_f32_row(ui, "UI Scale", &mut self.prefs.ui_scale, 0.8..=2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Quick Scale:").color(TEXT_MUTED).size(FONT_XS));
                        for (val, lbl) in [
                            (1.0_f32, "100%"),
                            (1.25, "125%"),
                            (1.5, "150%"),
                            (1.75, "175%"),
                            (2.0, "200%"),
                        ] {
                            let active = (self.prefs.ui_scale - val).abs() < 0.02;
                            if toolbar_toggle(ui, lbl, active, ACCENT) {
                                self.prefs.ui_scale = val;
                            }
                        }
                    });
                    let eff = ui.ctx().pixels_per_point() * 100.0;
                    let native = ui.ctx().native_pixels_per_point().unwrap_or(1.0) * 100.0;
                    ui.label(
                        RichText::new(format!(
                            "Effective Scale: {eff:.0}% (OS DPI {native:.0}% × UI {:.0}%) · Ctrl+= / Ctrl+- / Ctrl+0",
                            self.prefs.ui_scale * 100.0
                        ))
                        .color(TEXT_DIM)
                        .size(FONT_XS),
                    );
                });
                ui.add_space(6.0);

                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("PREFERENCES FILE")
                            .color(TEXT_MUTED)
                            .strong()
                            .size(FONT_SM),
                    );
                    ui.label(
                        RichText::new(EditorPreferences::prefs_path().display().to_string())
                            .monospace()
                            .color(TEXT_DIM)
                            .size(FONT_XS),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Recent projects tracked: {}",
                            self.prefs.recent_projects.len()
                        ))
                        .color(TEXT_MUTED)
                        .size(FONT_XS),
                    );
                });
            });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .button(
                    RichText::new("Reset Defaults")
                        .color(TEXT_MUTED)
                        .size(FONT_SM),
                )
                .clicked()
            {
                let recent = self.prefs.recent_projects.clone();
                self.prefs = EditorPreferences::default();
                self.prefs.recent_projects = recent;
                self.snap_enabled = self.prefs.grid_snap;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("Close").color(TEXT_MUTED).size(FONT_SM))
                    .clicked()
                {
                    self.active_settings_modal = None;
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Save Preferences")
                                .color(Color32::WHITE)
                                .strong()
                                .size(FONT_SM),
                        )
                        .fill(ACCENT_DIM)
                        .stroke(Stroke::new(1.0, ACCENT)),
                    )
                    .clicked()
                {
                    match self.save_editor_preferences() {
                        Ok(p) => {
                            self.set_status(format!("Saved {}", p.display()), false);
                            self.active_settings_modal = None;
                        }
                        Err(e) => self.set_status(e, true),
                    }
                }
            });
        });
    }

    fn draw_project_settings_body(&mut self, ui: &mut Ui) {
        let Some(mut state) = self.project_settings_modal.take() else {
            return;
        };

        ui.horizontal_wrapped(|ui| {
            for (tab, label) in [
                (ProjectSettingsTab::General, "General"),
                (ProjectSettingsTab::Physics, "Physics"),
                (ProjectSettingsTab::WindowDisplay, "Window & Display"),
                (ProjectSettingsTab::Render, "Render"),
                (ProjectSettingsTab::InputMap, "Input Map"),
            ] {
                if toolbar_toggle(ui, label, state.tab == tab, ACCENT) {
                    state.tab = tab;
                }
            }
        });
        ui.add_space(6.0);

        let body_h = (ui.available_height() - 42.0).max(120.0);
        ScrollArea::vertical()
            .id_salt("project_settings_scroll")
            .max_height(body_h)
            .auto_shrink([false, false])
            .show(ui, |ui| match state.tab {
                ProjectSettingsTab::General => {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("PROJECT IDENTITY")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SM),
                        );
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Project Name")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.name).desired_width(240.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Project Kind")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            egui::ComboBox::from_id_salt("proj_kind_combo")
                                .selected_text(format!("{:?}", state.draft.kind))
                                .show_ui(ui, |ui| {
                                    for k in [
                                        ProjectKind::ThreeD,
                                        ProjectKind::TwoD,
                                        ProjectKind::Hybrid,
                                    ] {
                                        ui.selectable_value(
                                            &mut state.draft.kind,
                                            k,
                                            format!("{k:?}"),
                                        );
                                    }
                                });
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Startup Scene")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.startup_scene)
                                    .desired_width(240.0),
                            );
                        });
                        ui.separator();
                        ui.label(
                            RichText::new("APPLICATION METADATA")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_XS),
                        );
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Display Name")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.application.display_name)
                                    .desired_width(240.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Bundle / App ID")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.application.id)
                                    .desired_width(240.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Executable").color(TEXT_MUTED).size(FONT_SM));
                            ui.add(
                                TextEdit::singleline(&mut state.draft.application.executable_name)
                                    .desired_width(240.0),
                            );
                        });
                    });
                }
                ProjectSettingsTab::Physics => {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("SIMULATION & GRAVITY")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SM),
                        );
                        egui::Grid::new("proj_physics_grid")
                            .num_columns(4)
                            .spacing(Vec2::new(4.0, 4.0))
                            .show(ui, |ui| {
                                vec3_grid_row(ui, "Gravity", &mut state.draft.physics.gravity, 0.1);
                            });
                        slider_u32_row(
                            ui,
                            "Fixed Tick Rate (Hz)",
                            &mut state.draft.physics.tick_rate,
                            1..=240,
                        );
                    });
                }
                ProjectSettingsTab::WindowDisplay => {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("WINDOW & PRESENTATION")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SM),
                        );
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Window Title")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.window.title)
                                    .desired_width(240.0),
                            );
                        });
                        slider_u32_row(ui, "Width (px)", &mut state.draft.window.width, 64..=7680);
                        slider_u32_row(
                            ui,
                            "Height (px)",
                            &mut state.draft.window.height,
                            64..=4320,
                        );
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Window Mode").color(TEXT_MUTED).size(FONT_SM));
                            egui::ComboBox::from_id_salt("proj_window_mode_combo")
                                .selected_text(match state.draft.window.window_mode {
                                    WindowMode::Windowed => "Windowed",
                                    WindowMode::WindowedFullscreen => "Windowed Fullscreen",
                                    WindowMode::Fullscreen => "Fullscreen",
                                })
                                .show_ui(ui, |ui| {
                                    for (wm, lbl) in [
                                        (WindowMode::Windowed, "Windowed"),
                                        (WindowMode::WindowedFullscreen, "Windowed Fullscreen"),
                                        (WindowMode::Fullscreen, "Fullscreen"),
                                    ] {
                                        ui.selectable_value(
                                            &mut state.draft.window.window_mode,
                                            wm,
                                            lbl,
                                        );
                                    }
                                });
                        });
                        ui.checkbox(&mut state.draft.window.resizable, "Resizable Window");
                        ui.separator();
                        ui.label(
                            RichText::new("DECOUPLED RENDER RESOLUTION")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_XS),
                        );
                        let mut fixed_render = state.draft.window.render_width.is_some()
                            && state.draft.window.render_height.is_some();
                        if ui
                            .checkbox(&mut fixed_render, "Fixed Internal Render Resolution")
                            .changed()
                        {
                            if fixed_render {
                                state.draft.window.render_width =
                                    Some(state.draft.window.width.clamp(64, 7680));
                                state.draft.window.render_height =
                                    Some(state.draft.window.height.clamp(64, 4320));
                            } else {
                                state.draft.window.render_width = None;
                                state.draft.window.render_height = None;
                            }
                        }
                        if let (Some(rw), Some(rh)) = (
                            state.draft.window.render_width.as_mut(),
                            state.draft.window.render_height.as_mut(),
                        ) {
                            slider_u32_row(ui, "Render Width (px)", rw, 64..=7680);
                            slider_u32_row(ui, "Render Height (px)", rh, 64..=4320);
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Presets:").color(TEXT_MUTED).size(FONT_XS));
                            let is_auto = state.draft.window.render_width.is_none();
                            if toolbar_toggle(ui, "Auto", is_auto, ACCENT) {
                                state.draft.window.render_width = None;
                                state.draft.window.render_height = None;
                            }
                            for (pw, ph, lbl) in [
                                (960, 540, "540p"),
                                (1280, 720, "720p"),
                                (1920, 1080, "1080p"),
                                (2560, 1440, "1440p"),
                            ] {
                                let active = state.draft.window.render_width == Some(pw)
                                    && state.draft.window.render_height == Some(ph);
                                if toolbar_toggle(ui, lbl, active, ACCENT) {
                                    state.draft.window.render_width = Some(pw);
                                    state.draft.window.render_height = Some(ph);
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Present Mode")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            egui::ComboBox::from_id_salt("proj_present_combo")
                                .selected_text(format!("{:?}", state.draft.window.present_mode))
                                .show_ui(ui, |ui| {
                                    for pm in [
                                        PresentMode::Vsync,
                                        PresentMode::Mailbox,
                                        PresentMode::Immediate,
                                    ] {
                                        ui.selectable_value(
                                            &mut state.draft.window.present_mode,
                                            pm,
                                            format!("{pm:?}"),
                                        );
                                    }
                                });
                        });
                        let mut cap_on = state.draft.window.fps_cap.is_some();
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut cap_on, "FPS Cap").changed() {
                                state.draft.window.fps_cap = cap_on.then_some(120);
                            }
                            if let Some(ref mut cap) = state.draft.window.fps_cap {
                                ui.add(egui::DragValue::new(cap).range(15..=500));
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("In-Game Gfx Overlay")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            let cur = state
                                .draft
                                .window
                                .builtin_graphics_overlay
                                .unwrap_or_default();
                            egui::ComboBox::from_id_salt("proj_gfx_overlay")
                                .selected_text(format!("{cur:?}"))
                                .show_ui(ui, |ui| {
                                    for m in [
                                        BuiltinGraphicsOverlayMode::Button,
                                        BuiltinGraphicsOverlayMode::HotkeyOnly,
                                        BuiltinGraphicsOverlayMode::Disabled,
                                    ] {
                                        if ui.selectable_label(cur == m, format!("{m:?}")).clicked()
                                        {
                                            state.draft.window.builtin_graphics_overlay = Some(m);
                                        }
                                    }
                                });
                        });
                    });
                }
                ProjectSettingsTab::Render => {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("RENDER PROFILE")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SM),
                        );
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Profile").color(TEXT_MUTED).size(FONT_SM));
                            for prof in ["standard", "hd"] {
                                if toolbar_toggle(
                                    ui,
                                    prof,
                                    state.draft.render.profile == prof,
                                    ACCENT,
                                ) {
                                    state.draft.render.profile = prof.to_string();
                                }
                            }
                        });
                        slider_f32_row(
                            ui,
                            "2D Pixels/Unit",
                            &mut state.draft.render.pixels_per_unit,
                            4.0..=128.0,
                        );
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Clear Color").color(TEXT_MUTED).size(FONT_SM));
                            let mut rgba = [
                                (state.draft.render.clear_color[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (state.draft.render.clear_color[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (state.draft.render.clear_color[2].clamp(0.0, 1.0) * 255.0) as u8,
                                255,
                            ];
                            if ui.color_edit_button_srgba_unmultiplied(&mut rgba).changed() {
                                state.draft.render.clear_color = [
                                    rgba[0] as f32 / 255.0,
                                    rgba[1] as f32 / 255.0,
                                    rgba[2] as f32 / 255.0,
                                    1.0,
                                ];
                            }
                        });
                    });
                }
                ProjectSettingsTab::InputMap => {
                    card_frame(ui, |ui| {
                        ui.label(
                            RichText::new("INPUT CONTEXTS & ACTIONS")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SM),
                        );
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("Default Context")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            );
                            ui.add(
                                TextEdit::singleline(&mut state.draft.input.default_context)
                                    .desired_width(140.0),
                            );
                        });
                        let ctx_names: Vec<String> =
                            state.draft.input.contexts.keys().cloned().collect();
                        ui.horizontal_wrapped(|ui| {
                            for cname in &ctx_names {
                                if toolbar_toggle(
                                    ui,
                                    cname,
                                    &state.selected_context == cname,
                                    ACCENT,
                                ) {
                                    state.selected_context = cname.clone();
                                }
                            }
                        });
                        ui.separator();
                        let actions = state
                            .draft
                            .input
                            .contexts
                            .entry(state.selected_context.clone())
                            .or_insert_with(BTreeMap::new);
                        let mut remove_action: Option<String> = None;
                        for (aname, decl) in actions.iter_mut() {
                            ui.horizontal(|ui| {
                                pill(ui, aname, BG_ELEVATED, BORDER, ACCENT);
                                ui.label(
                                    RichText::new(format!("{:?}", decl.kind))
                                        .color(TEXT_DIM)
                                        .size(FONT_XS),
                                );
                                let mut keys_str = decl.keys.join(", ");
                                if ui
                                    .add(TextEdit::singleline(&mut keys_str).desired_width(160.0))
                                    .changed()
                                {
                                    decl.keys = keys_str
                                        .split(',')
                                        .map(|s| s.trim().to_string())
                                        .filter(|s| !s.is_empty())
                                        .collect();
                                }
                                if let Some(ref m) = decl.mouse {
                                    pill(
                                        ui,
                                        &format!("mouse:{m}"),
                                        BG_INPUT,
                                        BORDER_SUBTLE,
                                        TEXT_MUTED,
                                    );
                                }
                                if let Some(ref g) = decl.gamepad {
                                    pill(
                                        ui,
                                        &format!("pad:{g}"),
                                        BG_INPUT,
                                        BORDER_SUBTLE,
                                        TEXT_MUTED,
                                    );
                                }
                                if ui
                                    .small_button(RichText::new("X").color(RED).size(FONT_XS))
                                    .clicked()
                                {
                                    remove_action = Some(aname.clone());
                                }
                            });
                        }
                        if let Some(rm) = remove_action {
                            actions.remove(&rm);
                        }
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.add(
                                TextEdit::singleline(&mut state.new_action_name)
                                    .hint_text("New action (e.g. sprint)")
                                    .desired_width(160.0),
                            );
                            if ui.button("+ Add Button Action").clicked() {
                                let name = state.new_action_name.trim().to_string();
                                if !name.is_empty() && !actions.contains_key(&name) {
                                    actions.insert(
                                        name,
                                        InputActionDecl {
                                            kind: InputActionKind::Button,
                                            keys: vec!["ShiftLeft".to_string()],
                                            mouse: None,
                                            gamepad: None,
                                        },
                                    );
                                    state.new_action_name.clear();
                                }
                            }
                        });
                    });
                }
            });

        if let Some(ref err) = state.error {
            ui.label(RichText::new(err).color(RED).size(FONT_SM));
        }

        let mut commit = false;
        let mut close = false;
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("Cancel").color(TEXT_MUTED).size(FONT_SM))
                    .clicked()
                {
                    close = true;
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Save Project Settings")
                                .color(Color32::WHITE)
                                .strong()
                                .size(FONT_SM),
                        )
                        .fill(ACCENT_DIM)
                        .stroke(Stroke::new(1.0, ACCENT)),
                    )
                    .clicked()
                {
                    commit = true;
                }
            });
        });

        if commit {
            match self.apply_project_manifest_settings(state.draft.clone()) {
                Ok(_) => {
                    self.active_settings_modal = None;
                    return;
                }
                Err(e) => {
                    state.error = Some(e);
                }
            }
        }
        if close {
            self.active_settings_modal = None;
            return;
        }
        self.project_settings_modal = Some(state);
    }

    fn draw_graphics_settings_body(&mut self, ui: &mut Ui) {
        let mut settings = self
            .graphics_override
            .clone()
            .unwrap_or_else(|| GraphicsSettings::from_preset(GraphicsQualityPreset::High));
        let mut changed = false;
        let mut reset_scene = false;
        let mut save_disk = false;

        let body_h = (ui.available_height() - 40.0).max(120.0);
        ScrollArea::vertical()
            .id_salt("gfx_modal_scroll")
            .max_height(body_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if let Some(ref caps) = self.cached_caps {
                    draw_streamline_banner(ui, caps);
                    ui.add_space(6.0);
                }
                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("QUALITY PRESETS")
                            .color(ACCENT)
                            .strong()
                            .size(FONT_SM),
                    );
                    ui.horizontal_wrapped(|ui| {
                        if toolbar_toggle(
                            ui,
                            "Scene Default",
                            self.graphics_override.is_none(),
                            ACCENT,
                        ) {
                            reset_scene = true;
                        }
                        for (preset, lbl) in [
                            (GraphicsQualityPreset::Low, "Low"),
                            (GraphicsQualityPreset::Medium, "Medium"),
                            (GraphicsQualityPreset::High, "High"),
                            (GraphicsQualityPreset::Ultra, "Ultra"),
                        ] {
                            if toolbar_toggle(ui, lbl, self.graphics_preset == Some(preset), GREEN)
                            {
                                settings = GraphicsSettings::from_preset(preset);
                                self.graphics_preset = Some(preset);
                                changed = true;
                            }
                        }
                    });
                });
                ui.add_space(6.0);

                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("PIPELINE & UPSCALER")
                            .color(ACCENT)
                            .strong()
                            .size(FONT_SM),
                    );
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ray Tracing").color(TEXT_MUTED).size(FONT_SM));
                        egui::ComboBox::from_id_salt("modal_gfx_rt")
                            .selected_text(format!("{:?}", settings.ray_tracing))
                            .show_ui(ui, |ui| {
                                for m in [
                                    RayTracingMode::Off,
                                    RayTracingMode::Shadows,
                                    RayTracingMode::Reflections,
                                    RayTracingMode::RtxLighting,
                                    RayTracingMode::PathTracing,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut settings.ray_tracing,
                                            m,
                                            format!("{m:?}"),
                                        )
                                        .changed()
                                    {
                                        settings.quality_preset = GraphicsQualityPreset::Custom;
                                        changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Upscaler").color(TEXT_MUTED).size(FONT_SM));
                        egui::ComboBox::from_id_salt("modal_gfx_upscaler")
                            .selected_text(format!("{:?}", settings.upscaler))
                            .show_ui(ui, |ui| {
                                for u in [UpscalerMode::Off, UpscalerMode::Tsr, UpscalerMode::Dlss]
                                {
                                    if ui
                                        .selectable_value(
                                            &mut settings.upscaler,
                                            u,
                                            format!("{u:?}"),
                                        )
                                        .changed()
                                    {
                                        settings.quality_preset = GraphicsQualityPreset::Custom;
                                        changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Upscaler Quality")
                                .color(TEXT_MUTED)
                                .size(FONT_SM),
                        );
                        if settings.render_width.is_some() && settings.render_height.is_some() {
                            ui.label(
                                RichText::new("N/A (Fixed Render Res)")
                                    .color(TEXT_DIM)
                                    .size(FONT_XS),
                            );
                        } else if settings.upscaler == UpscalerMode::Off {
                            ui.label(
                                RichText::new("N/A (Upscaler Off)")
                                    .color(TEXT_DIM)
                                    .size(FONT_XS),
                            );
                        } else {
                            egui::ComboBox::from_id_salt("modal_gfx_up_q")
                                .selected_text(format!("{:?}", settings.upscaler_quality))
                                .show_ui(ui, |ui| {
                                    for q in [
                                        UpscalerQuality::Performance,
                                        UpscalerQuality::Balanced,
                                        UpscalerQuality::Quality,
                                        UpscalerQuality::UltraQuality,
                                        UpscalerQuality::Native,
                                    ] {
                                        if ui
                                            .selectable_value(
                                                &mut settings.upscaler_quality,
                                                q,
                                                format!("{q:?}"),
                                            )
                                            .changed()
                                        {
                                            settings.quality_preset = GraphicsQualityPreset::Custom;
                                            changed = true;
                                        }
                                    }
                                });
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Shadow Quality")
                                .color(TEXT_MUTED)
                                .size(FONT_SM),
                        );
                        egui::ComboBox::from_id_salt("modal_gfx_shadow")
                            .selected_text(format!("{:?}", settings.shadow_quality))
                            .show_ui(ui, |ui| {
                                for q in [
                                    ShadowQuality::Off,
                                    ShadowQuality::Low,
                                    ShadowQuality::Medium,
                                    ShadowQuality::High,
                                    ShadowQuality::Ultra,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut settings.shadow_quality,
                                            q,
                                            format!("{q:?}"),
                                        )
                                        .changed()
                                    {
                                        settings.quality_preset = GraphicsQualityPreset::Custom;
                                        changed = true;
                                    }
                                }
                            });
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Reflex Low Latency")
                                .color(TEXT_MUTED)
                                .size(FONT_SM),
                        );
                        egui::ComboBox::from_id_salt("modal_gfx_ll")
                            .selected_text(format!("{:?}", settings.low_latency))
                            .show_ui(ui, |ui| {
                                for l in [
                                    LowLatencyMode::Off,
                                    LowLatencyMode::On,
                                    LowLatencyMode::Boost,
                                ] {
                                    if ui
                                        .selectable_value(
                                            &mut settings.low_latency,
                                            l,
                                            format!("{l:?}"),
                                        )
                                        .changed()
                                    {
                                        settings.quality_preset = GraphicsQualityPreset::Custom;
                                        changed = true;
                                    }
                                }
                            });
                    });
                    ui.add_space(4.0);
                    let mut fixed_res =
                        settings.render_width.is_some() && settings.render_height.is_some();
                    if ui
                        .checkbox(&mut fixed_res, "Override Render Resolution (px)")
                        .changed()
                    {
                        if fixed_res {
                            settings.render_width = Some(1280);
                            settings.render_height = Some(720);
                        } else {
                            settings.render_width = None;
                            settings.render_height = None;
                        }
                        settings.sync_quality_preset();
                        changed = true;
                    }
                    let mut res_slider_changed = false;
                    if let (Some(rw), Some(rh)) = (
                        settings.render_width.as_mut(),
                        settings.render_height.as_mut(),
                    ) {
                        res_slider_changed |= slider_u32_row(ui, "Render Width", rw, 64..=7680);
                        res_slider_changed |= slider_u32_row(ui, "Render Height", rh, 64..=4320);
                    }
                    if res_slider_changed {
                        settings.sync_quality_preset();
                        changed = true;
                    }
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Render Res:").color(TEXT_MUTED).size(FONT_XS));
                        if toolbar_toggle(ui, "Auto", settings.render_width.is_none(), ACCENT) {
                            settings.render_width = None;
                            settings.render_height = None;
                            settings.sync_quality_preset();
                            changed = true;
                        }
                        for (pw, ph, lbl) in [
                            (960, 540, "960x540"),
                            (1280, 720, "1280x720"),
                            (1920, 1080, "1920x1080"),
                            (2560, 1440, "2560x1440"),
                        ] {
                            let active = settings.render_width == Some(pw)
                                && settings.render_height == Some(ph);
                            if toolbar_toggle(ui, lbl, active, ACCENT) {
                                settings.render_width = Some(pw);
                                settings.render_height = Some(ph);
                                settings.sync_quality_preset();
                                changed = true;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    let mut flags_changed = false;
                    ui.horizontal_wrapped(|ui| {
                        flags_changed |= ui.checkbox(&mut settings.ssao, "SSAO").changed();
                        flags_changed |= ui.checkbox(&mut settings.ssr, "SSR").changed();
                        flags_changed |= ui.checkbox(&mut settings.bloom, "Bloom").changed();
                        flags_changed |= ui
                            .checkbox(&mut settings.volumetric_clouds, "Clouds")
                            .changed();
                        flags_changed |= ui.checkbox(&mut settings.ocean, "Ocean").changed();
                        flags_changed |= ui.checkbox(&mut settings.dof, "DoF").changed();
                        flags_changed |= ui
                            .checkbox(&mut settings.motion_blur, "Motion Blur")
                            .changed();
                        flags_changed |= ui
                            .checkbox(&mut settings.frame_gen, "DLSS FrameGen")
                            .changed();
                    });
                    if flags_changed {
                        settings.quality_preset = GraphicsQualityPreset::Custom;
                        changed = true;
                    }
                });
            });

        if changed {
            self.apply_graphics_settings_live(settings.clone());
        }
        if reset_scene {
            self.graphics_preset = None;
            self.graphics_override = None;
            self.graphics_dirty = true;
            self.set_status("Graphics reset to scene defaults", false);
        }

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .button(
                    RichText::new("Reset to Scene")
                        .color(TEXT_MUTED)
                        .size(FONT_SM),
                )
                .clicked()
            {
                self.graphics_preset = None;
                self.graphics_override = None;
                self.graphics_dirty = true;
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("Close").color(TEXT_MUTED).size(FONT_SM))
                    .clicked()
                {
                    self.active_settings_modal = None;
                }
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Save settings.json")
                                .color(Color32::WHITE)
                                .strong()
                                .size(FONT_SM),
                        )
                        .fill(ACCENT_DIM)
                        .stroke(Stroke::new(1.0, ACCENT)),
                    )
                    .clicked()
                {
                    save_disk = true;
                }
            });
        });

        if save_disk && let Some(ws) = self.workspace.as_ref() {
            let mut doc = load_project_settings(Some(ws.root()));
            doc.graphics = Some(
                self.graphics_override
                    .clone()
                    .unwrap_or_else(|| GraphicsSettings::from_preset(GraphicsQualityPreset::High)),
            );
            match save_project_settings(Some(ws.root()), &doc) {
                Ok(p) => self.set_status(format!("Saved {}", p.display()), false),
                Err(e) => self.set_status(format!("Save settings failed: {e}"), true),
            }
        }
    }
}

pub fn draw_streamline_banner(ui: &mut Ui, caps: &GraphicsCapabilities) {
    let sl_tag = if !caps.streamline_bridge_compiled {
        "Stub Build"
    } else if caps.streamline_interposer && caps.dlss_sr_available {
        "Streamline Ready"
    } else if caps.streamline_interposer {
        "Interposer Loaded"
    } else {
        "Fallback"
    };
    let (bg, border, fg) = if caps.streamline_bridge_compiled && caps.streamline_interposer {
        (GREEN_BG, GREEN, GREEN)
    } else {
        (BG_CARD, BORDER, AMBER)
    };
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                pill(ui, sl_tag, BG_PANEL, border, fg);
                ui.label(
                    RichText::new(format!("{} ({})", caps.adapter, caps.backend))
                        .monospace()
                        .color(TEXT_PRIMARY)
                        .size(FONT_SM),
                );
            });
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                for (name, ok) in [
                    ("DXR 1.1", caps.dxr_inline_rt),
                    ("DLSS SR", caps.dlss_sr_available),
                    ("DLSS RR", caps.dlss_rr_available),
                    ("DLSS-G", caps.dlss_fg_available),
                    ("Reflex", caps.reflex_sdk_available),
                ] {
                    let c = if ok { GREEN } else { TEXT_DIM };
                    let b = if ok { GREEN_BG } else { BG_INPUT };
                    pill(ui, name, b, c, c);
                }
            });
            let _ = YELLOW;
        });
}
