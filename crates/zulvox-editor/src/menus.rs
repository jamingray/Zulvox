//! Top Menu Bar, Welcome Overlay, New Project Wizard, and Help Modals for Zulvox Editor.

use std::path::{Path, PathBuf};

use egui::{
    Align, Color32, CornerRadius, CursorIcon, Frame, Layout, Margin, RichText, ScrollArea, Sense,
    Stroke, TextEdit, Ui, Vec2,
};
use zulvox_contract::ProjectTemplate;
use zulvox_contract::manifest::slugify;
use zulvox_workspace::Workspace;

use crate::app::{EditorApp, EditorMode, PendingDialogKind};
use crate::gizmo::GizmoMode;
use crate::settings::{SettingsModalKind, draw_streamline_banner};
use crate::theme::{
    ACCENT, ACCENT_DIM, AMBER, BG_BASE, BG_CARD, BG_ELEVATED, BG_INPUT, BG_PANEL, BG_SURFACE,
    BORDER, BORDER_SUBTLE, FONT_BODY, FONT_HERO, FONT_SECTION, FONT_SM, FONT_TITLE, FONT_XS, GREEN,
    GREEN_BG, RED, RED_BG, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW, card_frame, pill,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpModalKind {
    Controls,
    GpuInfo,
    About,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityCreateKind {
    Empty,
    Box,
    Sphere,
    Capsule,
    PointLight,
    DirectionalLight,
    Camera,
    Trigger,
}

#[derive(Debug, Clone)]
pub struct NewProjectModalState {
    pub open: bool,
    pub project_name: String,
    pub location_dir: PathBuf,
    pub selected_template: String,
    pub error: Option<String>,
}

impl Default for NewProjectModalState {
    fn default() -> Self {
        Self {
            open: false,
            project_name: "My Zulvox Game".to_string(),
            location_dir: default_projects_dir(),
            selected_template: "3d-starter".to_string(),
            error: None,
        }
    }
}

impl NewProjectModalState {
    pub fn computed_slug(&self) -> String {
        slugify(&self.project_name)
    }

    pub fn computed_target_dir(&self) -> PathBuf {
        self.location_dir.join(self.computed_slug())
    }
}

pub fn default_projects_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .filter(|v| !v.is_empty())
    {
        let docs = PathBuf::from(home).join("Documents").join("ZulvoxProjects");
        return docs;
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn template_card_meta(tpl: &str) -> (&'static str, &'static str, &'static str, Color32) {
    match tpl {
        "3d-starter" => (
            "3D Starter",
            "3D",
            "Playable 3D scene with sun, follow camera, floor, player capsule, physics crates & goal.",
            ACCENT,
        ),
        "2d-starter" => (
            "2D Starter",
            "2D",
            "Orthographic 2D platformer/top-down starter with player sprite, floor, crate & goal.",
            GREEN,
        ),
        "3d-empty" => (
            "3D Empty",
            "3D",
            "Minimal 3D workspace with directional sun, fixed camera & player spawn point.",
            AMBER,
        ),
        "2d-empty" => (
            "2D Empty",
            "2D",
            "Minimal 2D workspace with orthographic camera & player spawn point.",
            TEXT_MUTED,
        ),
        _ => (
            "Template",
            "3D",
            "Canonical Zulvox project template.",
            ACCENT,
        ),
    }
}

impl EditorApp {
    pub fn open_new_project_wizard(&mut self) {
        if self
            .new_project_modal
            .computed_target_dir()
            .join("zulvox.project.json")
            .is_file()
        {
            for idx in 2..=999u32 {
                let candidate = format!("My Zulvox Game {idx}");
                let dir = self
                    .new_project_modal
                    .location_dir
                    .join(slugify(&candidate));
                if !dir.join("zulvox.project.json").is_file() {
                    self.new_project_modal.project_name = candidate;
                    break;
                }
            }
        }
        self.new_project_modal.open = true;
        self.new_project_modal.error = None;
    }

    pub fn close_new_project_wizard(&mut self) {
        self.new_project_modal.open = false;
    }

    pub fn create_project_from_wizard(&mut self) -> Result<PathBuf, String> {
        let name = self.new_project_modal.project_name.trim().to_string();
        if name.is_empty() {
            let msg = "Project name must not be empty".to_string();
            self.new_project_modal.error = Some(msg.clone());
            return Err(msg);
        }
        let tpl = self.new_project_modal.selected_template.clone();
        if ProjectTemplate::parse(&tpl).is_none() {
            let msg = format!("Unknown project template '{tpl}'");
            self.new_project_modal.error = Some(msg.clone());
            return Err(msg);
        }
        let target_dir = self.new_project_modal.computed_target_dir();
        if target_dir.join("zulvox.project.json").is_file() {
            let msg = format!(
                "A Zulvox project already exists at {}",
                target_dir.display()
            );
            self.new_project_modal.error = Some(msg.clone());
            return Err(msg);
        }

        Workspace::create(&target_dir, &tpl, Some(&name)).map_err(|e| {
            let msg = format!("Failed to create project: {e}");
            self.new_project_modal.error = Some(msg.clone());
            msg
        })?;

        self.open_workspace(&target_dir).map_err(|e| {
            self.new_project_modal.error = Some(e.clone());
            e
        })?;
        self.new_project_modal.open = false;
        self.new_project_modal.error = None;
        self.set_status(format!("Created & opened '{name}'"), false);
        Ok(target_dir)
    }

    pub fn trigger_wizard_browse_location(&mut self) {
        let initial = self.new_project_modal.location_dir.clone();
        let initial_ref = initial.exists().then_some(initial.as_path());
        if let Some(folder) = self.dialog_provider.pick_folder(
            "Select Project Parent Directory",
            initial_ref,
            self.owner_hwnd,
        ) {
            self.new_project_modal.location_dir = folder;
            self.new_project_modal.error = None;
        }
    }

    pub fn trigger_native_open_project(&mut self) -> Result<bool, String> {
        let Some(picked) = self.dialog_provider.pick_project_file(self.owner_hwnd) else {
            return Ok(false);
        };
        let project_dir = if picked.is_dir() {
            picked
        } else if picked
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("zulvox.project.json"))
        {
            picked.parent().map(Path::to_path_buf).unwrap_or(picked)
        } else {
            picked.parent().map(Path::to_path_buf).unwrap_or(picked)
        };
        self.open_workspace(&project_dir)?;
        Ok(true)
    }

    pub fn trigger_native_open_scene(&mut self) -> Result<bool, String> {
        let Some(root) = self.workspace.as_ref().map(|ws| ws.root().to_path_buf()) else {
            return Err("Open a project before opening a scene".to_string());
        };
        let scenes_dir = root.join("scenes");
        let initial = if scenes_dir.is_dir() {
            scenes_dir
        } else {
            root.clone()
        };
        let Some(picked) = self
            .dialog_provider
            .pick_scene_file(Some(&initial), self.owner_hwnd)
        else {
            return Ok(false);
        };
        self.open_scene_file_path(&picked)?;
        Ok(true)
    }

    pub fn open_scene_file_path(&mut self, scene_path: &Path) -> Result<(), String> {
        let Some(ws) = self.workspace.as_mut() else {
            return Err("no active project workspace".to_string());
        };
        let root_canon = ws
            .root()
            .canonicalize()
            .unwrap_or_else(|_| ws.root().to_path_buf());
        let scene_canon = scene_path
            .canonicalize()
            .unwrap_or_else(|_| scene_path.to_path_buf());
        let rel = scene_canon
            .strip_prefix(&root_canon)
            .or_else(|_| scene_path.strip_prefix(ws.root()))
            .map_err(|_| {
                format!(
                    "Selected scene '{}' must be inside project '{}'",
                    scene_path.display(),
                    ws.root().display()
                )
            })?;
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        ws.set_active_scene(&rel_str)
            .map_err(|e| format!("failed to open scene '{rel_str}': {e}"))?;
        self.reload_scene_from_disk();
        self.frame_scene_camera();
        self.set_status(format!("Opened scene {rel_str}"), false);
        Ok(())
    }

    pub(crate) fn draw_menu_bar(&mut self, ui: &mut Ui) {
        let has_ws = self.workspace.is_open();
        let has_sel = has_ws && self.selected_entity.is_some();
        let has_rev = has_ws && self.selected_revision.is_some();

        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button(
                RichText::new("File").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    if menu_item(ui, "New Project...", "Ctrl+N", true) {
                        ui.close();
                        self.open_new_project_wizard();
                    }
                    if menu_item(ui, "Open Project...", "Ctrl+O", true) {
                        ui.close();
                        self.request_dialog(PendingDialogKind::OpenProject);
                    }
                    ui.menu_button("Open Recent", |ui| {
                        let recents = self.prefs.recent_projects.clone();
                        if recents.is_empty() {
                            ui.label(
                                RichText::new("No recent projects")
                                    .color(TEXT_DIM)
                                    .size(FONT_SM),
                            );
                        } else {
                            for path_str in recents {
                                let label = Path::new(&path_str)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(&path_str);
                                if ui.button(format!("{label}  ({path_str})")).clicked() {
                                    ui.close();
                                    if let Err(e) = self.open_workspace(Path::new(&path_str)) {
                                        self.set_status(e, true);
                                    }
                                }
                            }
                        }
                    });
                    ui.separator();
                    if menu_item(ui, "Open Scene...", "", has_ws) {
                        ui.close();
                        self.request_dialog(PendingDialogKind::OpenScene);
                    }
                    if menu_item(ui, "Save Scene", "Ctrl+S", has_ws) {
                        ui.close();
                        self.save_active_scene();
                    }
                    if menu_item(ui, "Import Asset...", "Ctrl+I", has_ws) {
                        ui.close();
                        self.request_dialog(PendingDialogKind::ImportAsset {
                            entity_id: None,
                            target_comp: None,
                        });
                    }
                    ui.separator();
                    if menu_item(ui, "Welcome Screen", "", true) {
                        ui.close();
                        self.show_welcome_overlay = true;
                    }
                    if menu_item(ui, "Exit", "", true) {
                        ui.close();
                        self.request_exit = true;
                    }
                },
            );

            ui.menu_button(
                RichText::new("Edit").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    let can_undo = !self.undo_stack.is_empty() || has_rev;
                    if menu_item(ui, "Undo / Revert Last Revision", "Ctrl+Z", can_undo) {
                        ui.close();
                        if !self.undo_stack.is_empty() {
                            let _ = self.perform_undo();
                        } else if let Some(rev) = self.selected_revision.clone() {
                            self.revert_revision(&rev);
                        }
                    }
                    if menu_item(ui, "Duplicate Selected", "Ctrl+D", has_sel) {
                        ui.close();
                        self.duplicate_selected_entity();
                    }
                    if menu_item(ui, "Delete Selected", "Del", has_sel) {
                        ui.close();
                        self.delete_selected_entity();
                    }
                    if menu_item(ui, "Focus Camera on Selected", "F", has_sel) {
                        ui.close();
                        self.focus_selected_entity();
                    }
                    ui.separator();
                    if menu_item(ui, "Editor Preferences...", "", true) {
                        ui.close();
                        self.open_settings_modal(SettingsModalKind::EditorPreferences);
                    }
                },
            );

            ui.menu_button(
                RichText::new("View").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    if ui
                        .checkbox(&mut self.show_hierarchy_panel, "Scene Hierarchy")
                        .changed()
                    {
                        ui.close();
                    }
                    if ui
                        .checkbox(&mut self.show_inspector_panel, "Inspector")
                        .changed()
                    {
                        ui.close();
                    }
                    if ui
                        .checkbox(&mut self.show_supervisor_panel, "Supervisor / Browser")
                        .changed()
                    {
                        ui.close();
                    }
                    ui.separator();
                    ui.checkbox(&mut self.prefs.show_grid, "Viewport Grid");
                    ui.checkbox(&mut self.prefs.show_bounds, "Entity Bounds");
                    ui.checkbox(&mut self.prefs.show_stats_hud, "Viewport Perf HUD");
                    ui.separator();
                    if ui
                        .selectable_label(
                            self.gizmo_mode == GizmoMode::Translate,
                            "Gizmo: Move (W)",
                        )
                        .clicked()
                    {
                        self.gizmo_mode = GizmoMode::Translate;
                        ui.close();
                    }
                    if ui
                        .selectable_label(self.gizmo_mode == GizmoMode::Rotate, "Gizmo: Rotate (E)")
                        .clicked()
                    {
                        self.gizmo_mode = GizmoMode::Rotate;
                        ui.close();
                    }
                    if ui
                        .selectable_label(self.gizmo_mode == GizmoMode::Scale, "Gizmo: Scale (R)")
                        .clicked()
                    {
                        self.gizmo_mode = GizmoMode::Scale;
                        ui.close();
                    }
                    if ui
                        .checkbox(&mut self.gizmo_local_space, "Local Gizmo Space")
                        .changed()
                    {
                        ui.close();
                    }
                    if ui.checkbox(&mut self.snap_enabled, "Grid Snap").changed() {
                        self.prefs.grid_snap = self.snap_enabled;
                    }
                    ui.separator();
                    if menu_item(ui, "Reset Layout", "", true) {
                        ui.close();
                        self.reset_layout();
                    }
                },
            );

            ui.menu_button(
                RichText::new("Project").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    if menu_item(ui, "Project Settings...", "", has_ws) {
                        ui.close();
                        self.open_settings_modal(SettingsModalKind::ProjectSettings);
                    }
                    if menu_item(ui, "Graphics & Render Settings...", "", has_ws) {
                        ui.close();
                        self.open_settings_modal(SettingsModalKind::GraphicsSettings);
                    }
                    ui.separator();
                    if menu_item(ui, "Validate Scene", "F7", has_ws) {
                        ui.close();
                        self.run_validation_now();
                    }
                    if menu_item(ui, "Run Automated Playtest", "", has_ws) {
                        ui.close();
                        self.run_scene_playtest();
                    }
                    let play_lbl = if self.mode == EditorMode::Play {
                        "Stop Play Mode"
                    } else {
                        "Enter Play Mode"
                    };
                    if menu_item(ui, play_lbl, "F5", has_ws) {
                        ui.close();
                        self.toggle_play_mode();
                    }
                },
            );

            ui.menu_button(
                RichText::new("Entity").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    for (label, kind) in [
                        ("Empty Entity", EntityCreateKind::Empty),
                        ("Box Mesh", EntityCreateKind::Box),
                        ("Sphere Mesh", EntityCreateKind::Sphere),
                        ("Capsule Mesh", EntityCreateKind::Capsule),
                        ("Point Light", EntityCreateKind::PointLight),
                        ("Directional Light", EntityCreateKind::DirectionalLight),
                        ("Camera", EntityCreateKind::Camera),
                        ("Trigger Volume", EntityCreateKind::Trigger),
                    ] {
                        if menu_item(ui, label, "", has_ws) {
                            ui.close();
                            self.create_entity_preset(kind, None);
                        }
                    }
                },
            );

            ui.menu_button(
                RichText::new("Help").color(TEXT_PRIMARY).size(FONT_SM),
                |ui| {
                    if menu_item(ui, "Controls & Shortcuts", "", true) {
                        ui.close();
                        self.help_modal = Some(HelpModalKind::Controls);
                    }
                    if menu_item(ui, "GPU & Streamline Info", "", true) {
                        ui.close();
                        self.help_modal = Some(HelpModalKind::GpuInfo);
                    }
                    if menu_item(ui, "About Zulvox Editor", "", true) {
                        ui.close();
                        self.help_modal = Some(HelpModalKind::About);
                    }
                },
            );

            // Right-aligned active project/scene status.
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(ws) = self.workspace.as_ref() {
                    pill(
                        ui,
                        ws.active_scene_path(),
                        BG_INPUT,
                        BORDER_SUBTLE,
                        TEXT_MUTED,
                    );
                    ui.label(
                        RichText::new(&ws.manifest().name)
                            .color(ACCENT)
                            .strong()
                            .size(FONT_SM),
                    );
                } else {
                    pill(ui, "No Project Open", BG_INPUT, BORDER_SUBTLE, TEXT_DIM);
                }
                if !self.show_supervisor_panel
                    && let Some((ref msg, is_err)) = self.status_toast
                {
                    let col = if is_err { RED } else { GREEN };
                    let bg = if is_err { RED_BG } else { GREEN_BG };
                    pill(ui, msg, bg, col, col);
                }
            });
        });
    }

    pub(crate) fn draw_welcome_overlay(&mut self, ui: &mut Ui) {
        let rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(rect, 0.0, BG_BASE);

        let card_w = (rect.width() - 48.0).clamp(560.0, 920.0);
        let card_h = (rect.height() - 48.0).clamp(380.0, 620.0);

        let mut open_wizard = false;
        let mut open_picker = false;
        let mut quick_template: Option<String> = None;
        let mut open_recent: Option<PathBuf> = None;
        let mut remove_recent: Option<String> = None;
        let mut dismiss_welcome = false;
        let mut clear_toast = false;

        // Render directly inside CentralPanel (Order::Background) so foreground modals
        // and dropdown menus can never be buried behind the Welcome card.
        ScrollArea::both()
            .id_salt("welcome_center_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let pad_x = ((rect.width() - card_w) * 0.5).max(16.0);
                let pad_y = ((rect.height() - card_h) * 0.5).max(16.0);
                ui.add_space(pad_y);
                ui.horizontal(|ui| {
                    ui.add_space(pad_x);
                    ui.allocate_ui_with_layout(
                        Vec2::new(card_w, card_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            Frame::new()
                                .fill(BG_PANEL)
                                .stroke(Stroke::new(1.0, BORDER))
                                .corner_radius(CornerRadius::same(10))
                                .inner_margin(Margin::same(22))
                                .show(ui, |ui| {
                                    ui.set_width((card_w - 44.0).max(200.0));
                                    ui.set_min_height((card_h - 44.0).max(200.0));

                            ui.horizontal(|ui| {
                                Frame::new()
                                    .fill(ACCENT_DIM)
                                    .stroke(Stroke::new(1.0, ACCENT))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(12, 5))
                                    .show(ui, |ui| {
                                        ui.label(
                                            RichText::new("ZULVOX")
                                                .color(Color32::WHITE)
                                                .strong()
                                                .size(FONT_TITLE),
                                        );
                                    });
                                ui.vertical(|ui| {
                                    ui.label(
                                        RichText::new("Zulvox Studio Editor")
                                            .color(Color32::WHITE)
                                            .strong()
                                            .size(FONT_HERO),
                                    );
                                    ui.label(
                                        RichText::new(
                                            "Deterministic 3D/2D Engine · DXR 1.1 · NVIDIA Streamline · AI Supervisor",
                                        )
                                        .color(TEXT_MUTED)
                                        .size(FONT_SM),
                                    );
                                });
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    if self.workspace.is_open()
                                        && ui
                                            .button(
                                                RichText::new("Return to Editor")
                                                    .color(TEXT_MUTED)
                                                    .size(FONT_SM),
                                            )
                                            .clicked()
                                    {
                                        dismiss_welcome = true;
                                    }
                                });
                            });

                            ui.add_space(12.0);
                            ui.separator();
                            ui.add_space(12.0);

                            ui.columns(2, |cols| {
                                // Left column: Primary actions & templates.
                                cols[0].vertical(|ui| {
                                    ui.label(
                                        RichText::new("START")
                                            .color(ACCENT)
                                            .strong()
                                            .size(FONT_SECTION),
                                    );
                                    ui.add_space(6.0);
                                    ui.horizontal_wrapped(|ui| {
                                        if ui
                                            .add_sized(
                                                Vec2::new(168.0, 38.0),
                                                egui::Button::new(
                                                    RichText::new("+ New Project...")
                                                        .color(Color32::WHITE)
                                                        .strong()
                                                        .size(FONT_BODY),
                                                )
                                                .fill(ACCENT_DIM)
                                                .stroke(Stroke::new(1.0, ACCENT)),
                                            )
                                            .clicked()
                                        {
                                            open_wizard = true;
                                        }
                                        if ui
                                            .add_sized(
                                                Vec2::new(168.0, 38.0),
                                                egui::Button::new(
                                                    RichText::new("Open Project...")
                                                        .color(TEXT_PRIMARY)
                                                        .size(FONT_BODY),
                                                )
                                                .fill(BG_SURFACE)
                                                .stroke(Stroke::new(1.0, BORDER)),
                                            )
                                            .clicked()
                                        {
                                            open_picker = true;
                                        }
                                    });

                                    ui.add_space(14.0);
                                    ui.label(
                                        RichText::new("QUICK TEMPLATES")
                                            .color(TEXT_MUTED)
                                            .strong()
                                            .size(FONT_SM),
                                    );
                                    ui.add_space(6.0);
                                    for &tpl in ProjectTemplate::all() {
                                        let (title, badge, desc, col) = template_card_meta(tpl);
                                        let card_resp = Frame::new()
                                            .fill(BG_SURFACE)
                                            .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                            .corner_radius(CornerRadius::same(6))
                                            .inner_margin(Margin::symmetric(12, 8))
                                            .show(ui, |ui| {
                                                ui.set_min_width(ui.available_width());
                                                ui.horizontal(|ui| {
                                                    let bg = Color32::from_rgba_unmultiplied(
                                                        col.r(),
                                                        col.g(),
                                                        col.b(),
                                                        36,
                                                    );
                                                    pill(ui, badge, bg, col, col);
                                                    ui.label(
                                                        RichText::new(title)
                                                            .color(TEXT_PRIMARY)
                                                            .strong()
                                                            .size(FONT_BODY),
                                                    );
                                                    ui.with_layout(
                                                        Layout::right_to_left(Align::Center),
                                                        |ui| {
                                                            pill(
                                                                ui,
                                                                "Create →",
                                                                ACCENT_DIM,
                                                                ACCENT,
                                                                Color32::WHITE,
                                                            );
                                                        },
                                                    );
                                                });
                                                ui.label(
                                                    RichText::new(desc)
                                                        .color(TEXT_MUTED)
                                                        .size(FONT_XS),
                                                );
                                            })
                                            .response
                                            .interact(Sense::click())
                                            .on_hover_cursor(CursorIcon::PointingHand)
                                            .on_hover_text(
                                                "Click to open New Project Wizard with this template",
                                            );
                                        if card_resp.clicked() {
                                            quick_template = Some(tpl.to_string());
                                        }
                                        ui.add_space(5.0);
                                    }
                                });

                                // Right column: Recent Projects.
                                cols[1].vertical(|ui| {
                                    ui.label(
                                        RichText::new("RECENT PROJECTS")
                                            .color(ACCENT)
                                            .strong()
                                            .size(FONT_SECTION),
                                    );
                                    ui.add_space(6.0);
                                    let recents = self.prefs.recent_projects.clone();
                                    let toast_reserve = if self.status_toast.is_some() {
                                        52.0
                                    } else {
                                        12.0
                                    };
                                    let list_h = (card_h - 140.0 - toast_reserve).max(180.0);
                                    ScrollArea::vertical()
                                        .id_salt("welcome_recent_scroll")
                                        .max_height(list_h)
                                        .auto_shrink([false, false])
                                        .show(ui, |ui| {
                                            if recents.is_empty() {
                                                card_frame(ui, |ui| {
                                                    ui.label(
                                                        RichText::new("No recent projects yet.")
                                                            .color(TEXT_PRIMARY)
                                                            .size(FONT_BODY),
                                                    );
                                                    ui.label(
                                                        RichText::new(
                                                            "Create a new project from a template or open an existing zulvox.project.json.",
                                                        )
                                                        .color(TEXT_MUTED)
                                                        .size(FONT_SM),
                                                    );
                                                });
                                            } else {
                                                for path_str in recents {
                                                    let p = PathBuf::from(&path_str);
                                                    let name = p
                                                        .file_name()
                                                        .and_then(|n| n.to_str())
                                                        .unwrap_or(&path_str);
                                                    let exists =
                                                        p.join("zulvox.project.json").is_file();
                                                    Frame::new()
                                                        .fill(BG_SURFACE)
                                                        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                                                        .corner_radius(CornerRadius::same(6))
                                                        .inner_margin(Margin::symmetric(10, 8))
                                                        .show(ui, |ui| {
                                                            ui.set_min_width(ui.available_width());
                                                            ui.horizontal(|ui| {
                                                                ui.label(
                                                                    RichText::new(name)
                                                                        .color(if exists {
                                                                            Color32::WHITE
                                                                        } else {
                                                                            TEXT_DIM
                                                                        })
                                                                        .strong()
                                                                        .size(FONT_BODY),
                                                                );
                                                                ui.with_layout(
                                                                    Layout::right_to_left(
                                                                        Align::Center,
                                                                    ),
                                                                    |ui| {
                                                                        if ui
                                                                            .small_button(
                                                                                RichText::new(
                                                                                    "Remove",
                                                                                )
                                                                                .color(TEXT_DIM)
                                                                                .size(FONT_XS),
                                                                            )
                                                                            .clicked()
                                                                        {
                                                                            remove_recent = Some(
                                                                                path_str.clone(),
                                                                            );
                                                                        }
                                                                        if exists
                                                                            && ui
                                                                                .small_button(
                                                                                    RichText::new(
                                                                                        "Open",
                                                                                    )
                                                                                    .color(ACCENT)
                                                                                    .size(FONT_SM),
                                                                                )
                                                                                .clicked()
                                                                        {
                                                                            open_recent =
                                                                                Some(p.clone());
                                                                        }
                                                                    },
                                                                );
                                                            });
                                                            ui.label(
                                                                RichText::new(&path_str)
                                                                    .monospace()
                                                                    .color(TEXT_DIM)
                                                                    .size(FONT_XS),
                                                            );
                                                        });
                                                    ui.add_space(5.0);
                                                }
                                            }
                                        });
                                });
                            });

                            if let Some((ref msg, is_err)) = self.status_toast {
                                ui.add_space(10.0);
                                let border = if is_err { RED } else { GREEN };
                                let bg = if is_err { RED_BG } else { GREEN_BG };
                                Frame::new()
                                    .fill(bg)
                                    .stroke(Stroke::new(1.0, border))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(10, 6))
                                    .show(ui, |ui| {
                                        ui.set_min_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                RichText::new(msg)
                                                    .color(if is_err {
                                                        Color32::WHITE
                                                    } else {
                                                        GREEN
                                                    })
                                                    .size(FONT_SM),
                                            );
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    if ui
                                                        .small_button(
                                                            RichText::new("×")
                                                                .color(TEXT_MUTED)
                                                                .size(FONT_SM),
                                                        )
                                                        .clicked()
                                                    {
                                                        clear_toast = true;
                                                    }
                                                },
                                            );
                                        });
                                    });
                            }
                                });
                        },
                    );
                });
                ui.add_space(pad_y);
            });

        if clear_toast {
            self.status_toast = None;
        }
        if dismiss_welcome {
            self.show_welcome_overlay = false;
        }
        if open_wizard {
            self.open_new_project_wizard();
        }
        if let Some(tpl) = quick_template {
            self.new_project_modal.selected_template = tpl;
            self.open_new_project_wizard();
        }
        if open_picker {
            self.request_dialog(PendingDialogKind::OpenProject);
        }
        if let Some(path) = open_recent
            && let Err(e) = self.open_workspace(&path)
        {
            self.set_status(e, true);
        }
        if let Some(rem) = remove_recent {
            self.prefs.remove_recent(&rem);
            let _ = self.prefs.save();
        }
    }

    pub(crate) fn draw_new_project_wizard(&mut self, ui: &mut Ui) {
        if !self.new_project_modal.open {
            return;
        }
        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        let modal_w = (screen.width() - 48.0).clamp(480.0, 720.0);
        let modal_h = (screen.height() - 48.0).clamp(380.0, 560.0);

        let mut keep_open = true;
        let mut trigger_browse = false;
        let mut trigger_create = false;
        let mut trigger_cancel = false;

        let modal_resp = egui::Modal::new(egui::Id::unique("zulvox_new_project_wizard"))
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
                        RichText::new("New Zulvox Project")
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
                ui.separator();
                ui.add_space(8.0);

                let err_reserve = if self.new_project_modal.error.is_some() {
                    44.0
                } else {
                    0.0
                };
                let body_h = (modal_h - 104.0 - err_reserve).max(180.0);
                ScrollArea::vertical()
                    .id_salt("new_project_wizard_scroll")
                    .max_height(body_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        card_frame(ui, |ui| {
                            ui.label(
                                RichText::new("PROJECT DETAILS")
                                    .color(ACCENT)
                                    .strong()
                                    .size(FONT_SECTION),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Project Name")
                                        .color(TEXT_MUTED)
                                        .size(FONT_SM),
                                );
                                let name_resp = ui.add(
                                    TextEdit::singleline(&mut self.new_project_modal.project_name)
                                        .hint_text("My Zulvox Game")
                                        .desired_width((ui.available_width() - 108.0).max(200.0)),
                                );
                                if name_resp.lost_focus()
                                    && ui.input(|i| i.key_pressed(egui::Key::Enter))
                                {
                                    trigger_create = true;
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Location").color(TEXT_MUTED).size(FONT_SM));
                                let mut loc_str = self
                                    .new_project_modal
                                    .location_dir
                                    .to_string_lossy()
                                    .to_string();
                                if ui
                                    .add(
                                        TextEdit::singleline(&mut loc_str).desired_width(
                                            (ui.available_width() - 178.0).max(160.0),
                                        ),
                                    )
                                    .changed()
                                {
                                    self.new_project_modal.location_dir = PathBuf::from(loc_str);
                                    self.new_project_modal.error = None;
                                }
                                if ui
                                    .button(RichText::new("Browse...").color(ACCENT).size(FONT_SM))
                                    .clicked()
                                {
                                    trigger_browse = true;
                                }
                            });
                            let preview = self.new_project_modal.computed_target_dir();
                            let exists = preview.join("zulvox.project.json").is_file();
                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Folder Preview:")
                                        .color(TEXT_DIM)
                                        .size(FONT_XS),
                                );
                                ui.label(
                                    RichText::new(preview.display().to_string())
                                        .monospace()
                                        .color(if exists { AMBER } else { TEXT_PRIMARY })
                                        .size(FONT_XS),
                                );
                                if exists {
                                    pill(ui, "ALREADY EXISTS", RED_BG, RED, RED);
                                }
                            });
                        });

                        ui.add_space(10.0);
                        ui.label(
                            RichText::new("SELECT TEMPLATE")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_SECTION),
                        );
                        ui.add_space(4.0);

                        for &tpl in ProjectTemplate::all() {
                            let (title, badge, desc, col) = template_card_meta(tpl);
                            let selected = self.new_project_modal.selected_template == tpl;
                            let resp = Frame::new()
                                .fill(if selected { BG_ELEVATED } else { BG_SURFACE })
                                .stroke(Stroke::new(
                                    if selected { 1.5 } else { 1.0 },
                                    if selected { ACCENT } else { BORDER_SUBTLE },
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(12, 8))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        let bg = Color32::from_rgba_unmultiplied(
                                            col.r(),
                                            col.g(),
                                            col.b(),
                                            36,
                                        );
                                        pill(ui, badge, bg, col, col);
                                        ui.label(
                                            RichText::new(title)
                                                .color(Color32::WHITE)
                                                .strong()
                                                .size(FONT_BODY),
                                        );
                                        pill(ui, tpl, BG_INPUT, BORDER_SUBTLE, TEXT_DIM);
                                        if selected {
                                            ui.with_layout(
                                                Layout::right_to_left(Align::Center),
                                                |ui| {
                                                    pill(ui, "SELECTED", GREEN_BG, GREEN, GREEN);
                                                },
                                            );
                                        }
                                    });
                                    ui.label(RichText::new(desc).color(TEXT_MUTED).size(FONT_XS));
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_cursor(CursorIcon::PointingHand);
                            if resp.clicked() {
                                self.new_project_modal.selected_template = tpl.to_string();
                                self.new_project_modal.error = None;
                            }
                            ui.add_space(5.0);
                        }
                    });

                // Pinned outside ScrollArea so validation errors are never scrolled out of sight.
                if let Some(ref err) = self.new_project_modal.error {
                    ui.add_space(6.0);
                    Frame::new()
                        .fill(RED_BG)
                        .stroke(Stroke::new(1.0, RED))
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(RichText::new(err).color(Color32::WHITE).size(FONT_SM));
                        });
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .button(RichText::new("Cancel").color(TEXT_MUTED).size(FONT_BODY))
                            .clicked()
                        {
                            trigger_cancel = true;
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Create & Open")
                                        .color(Color32::WHITE)
                                        .strong()
                                        .size(FONT_BODY),
                                )
                                .fill(ACCENT_DIM)
                                .stroke(Stroke::new(1.0, ACCENT)),
                            )
                            .clicked()
                        {
                            trigger_create = true;
                        }
                    });
                });
            });

        if modal_resp.is_top_modal
            && !modal_resp.any_popup_open
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Escape))
        {
            keep_open = false;
        }

        if !keep_open || trigger_cancel {
            self.new_project_modal.open = false;
        }
        if trigger_browse {
            self.request_dialog(PendingDialogKind::BrowseNewProjectLocation);
        }
        if trigger_create {
            let _ = self.create_project_from_wizard();
        }
    }

    pub(crate) fn draw_help_modal(&mut self, ui: &mut Ui) {
        let Some(kind) = self.help_modal else {
            return;
        };
        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        let modal_w = (screen.width() - 48.0).clamp(440.0, 560.0);
        let mut keep_open = true;
        let title = match kind {
            HelpModalKind::Controls => "Editor & Viewport Controls",
            HelpModalKind::GpuInfo => "GPU & NVIDIA Streamline Capabilities",
            HelpModalKind::About => "About Zulvox Studio Editor",
        };
        let modal_resp = egui::Modal::new(egui::Id::unique("zulvox_help_modal"))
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
                            .clicked()
                        {
                            keep_open = false;
                        }
                    });
                });
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(8.0);
                match kind {
                    HelpModalKind::Controls => {
                        for (key, desc) in [
                            ("RMB Drag / Alt+LMB", "Orbit 3D viewport camera"),
                            ("MMB Drag", "Pan viewport camera"),
                            ("Scroll Wheel", "Zoom viewport / ortho size"),
                            ("LMB Click", "Select entity in viewport"),
                            ("Q / W / E / R", "Translate / Rotate / Scale gizmo"),
                            ("F", "Focus camera on selected entity"),
                            ("Ctrl+N / Ctrl+O", "New Project / Open Project"),
                            ("Ctrl+S / Ctrl+I", "Save Scene / Import Asset"),
                            ("Ctrl+Z / Ctrl+D / Del", "Revert / Duplicate / Delete"),
                            ("Ctrl+= / Ctrl+- / Ctrl+0", "Zoom Editor UI Scale / Reset"),
                            ("F5 / F7", "Toggle Play Mode / Validate Scene"),
                            ("Play Mode", "Click or hold RMB to look · WASD move · Esc unlock"),
                        ] {
                            ui.horizontal(|ui| {
                                pill(ui, key, BG_CARD, BORDER, ACCENT);
                                ui.label(RichText::new(desc).color(TEXT_PRIMARY).size(FONT_SM));
                            });
                        }
                    }
                    HelpModalKind::GpuInfo => {
                        if let Some(ref caps) = self.cached_caps {
                            draw_streamline_banner(ui, caps);
                            ui.add_space(6.0);
                            for note in &caps.notes {
                                ui.label(RichText::new(note).color(TEXT_MUTED).size(FONT_SM));
                            }
                        } else {
                            ui.label(
                                RichText::new("GPU probe will populate once a viewport renders.")
                                    .color(TEXT_MUTED)
                                    .size(FONT_BODY),
                            );
                        }
                    }
                    HelpModalKind::About => {
                        ui.label(
                            RichText::new("Zulvox Studio Editor")
                                .color(Color32::WHITE)
                                .strong()
                                .size(FONT_TITLE),
                        );
                        ui.label(
                            RichText::new(format!(
                                "Engine Contract v{}",
                                zulvox_contract::ENGINE_VERSION
                            ))
                            .color(ACCENT)
                            .size(FONT_BODY),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "Deterministic winit + wgpu + egui editor with revisioned Workspace patches, DXR 1.1 hardware ray tracing, SVGF path tracing, NVIDIA Streamline DLSS/Reflex, and live AI supervisor telemetry.",
                            )
                            .color(TEXT_MUTED)
                            .size(FONT_SM),
                        );
                    }
                }
                ui.add_space(10.0);
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui
                        .button(RichText::new("Close").color(TEXT_MUTED).size(FONT_BODY))
                        .clicked()
                    {
                        self.help_modal = None;
                    }
                });
            });
        if modal_resp.is_top_modal
            && !modal_resp.any_popup_open
            && !ctx.egui_wants_keyboard_input()
            && ctx.input(|i| i.key_pressed(egui::Key::Escape))
        {
            keep_open = false;
        }
        if !keep_open {
            self.help_modal = None;
        }
        let _ = (BG_CARD, YELLOW);
    }
}

fn menu_item(ui: &mut Ui, label: &str, shortcut: &str, enabled: bool) -> bool {
    let mut btn = egui::Button::new(RichText::new(label).size(FONT_SM));
    if !shortcut.is_empty() {
        btn = btn.shortcut_text(RichText::new(shortcut).color(TEXT_DIM).size(FONT_XS));
    }
    ui.add_enabled(enabled, btn).clicked()
}
