//! Embedded TypeScript script & WGSL surface shader editor with live diagnostics and hot-reload.

use egui::{
    Align, Color32, CornerRadius, Frame, Layout, Margin, RichText, ScrollArea, Sense, Stroke,
    TextEdit, Ui,
};
use zulvox_contract::{RuleSeverity, list_shader_templates, shader_template_source};
use zulvox_critic::validate_wgsl_source;
use zulvox_script::{transpile_ts, typecheck_project};

use crate::app::{EditorApp, SupervisorTab};
use crate::theme::{
    ACCENT, ACCENT_DIM, BG_CARD, BG_CARD_ALT, BORDER_SUBTLE, FONT_SECTION, FONT_SM, FONT_XS, GREEN,
    GREEN_BG, RED, RED_BG, TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, YELLOW, pill,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeFileKind {
    Shader,
    Script,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeDiagnostic {
    pub line: Option<usize>,
    pub col: Option<usize>,
    pub severity: RuleSeverity,
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct CodeEditorState {
    pub open_path: Option<String>,
    pub kind: CodeFileKind,
    pub buffer: String,
    pub saved_buffer: String,
    pub diagnostics: Vec<CodeDiagnostic>,
    pub last_check_ok: Option<bool>,
    pub last_check_summary: String,
    pub new_file_name: String,
    pub selected_template: String,
}

impl Default for CodeEditorState {
    fn default() -> Self {
        Self {
            open_path: None,
            kind: CodeFileKind::Shader,
            buffer: String::new(),
            saved_buffer: String::new(),
            diagnostics: Vec::new(),
            last_check_ok: None,
            last_check_summary: "Select a script or shader file".to_string(),
            new_file_name: String::new(),
            selected_template: "crystal_pulse".to_string(),
        }
    }
}

impl CodeEditorState {
    pub fn is_dirty(&self) -> bool {
        self.open_path.is_some() && self.buffer != self.saved_buffer
    }
}

fn classify_code_file(rel_path: &str) -> CodeFileKind {
    let lower = rel_path.to_ascii_lowercase();
    if lower.ends_with(".wgsl") {
        CodeFileKind::Shader
    } else {
        CodeFileKind::Script
    }
}

fn sanitize_stem(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch == ' ' && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches(['_', '-']).to_string();
    if trimmed.is_empty() {
        "custom_item".to_string()
    } else {
        trimmed
    }
}

impl EditorApp {
    /// Opens a project-relative `.ts`/`.js` script or `*.wgsl` shader in the embedded Code Editor,
    /// switches to `SupervisorTab::CodeEditor`, and runs live validation.
    pub fn open_code_file(&mut self, rel_path: &str) -> Result<(), String> {
        let content = self
            .workspace
            .read_text_file(rel_path)
            .map_err(|e| format!("failed to read '{rel_path}': {e}"))?;
        let kind = classify_code_file(rel_path);
        self.code_editor.open_path = Some(rel_path.to_string());
        self.code_editor.kind = kind;
        self.code_editor.buffer = content.clone();
        self.code_editor.saved_buffer = content;
        self.supervisor_tab = SupervisorTab::CodeEditor;
        self.bottom_panel_expanded = true;
        self.check_open_code();
        Ok(())
    }

    /// Runs live syntax/sandbox validation on the open buffer (`naga` for WGSL, `oxc` + `tsc` for TS).
    pub fn check_open_code(&mut self) -> bool {
        let Some(path) = self.code_editor.open_path.clone() else {
            self.code_editor.diagnostics.clear();
            self.code_editor.last_check_ok = None;
            self.code_editor.last_check_summary = "No file open".to_string();
            return true;
        };

        match self.code_editor.kind {
            CodeFileKind::Shader => {
                let report = validate_wgsl_source(&self.code_editor.buffer, Some(&path));
                self.code_editor.diagnostics = report
                    .findings
                    .into_iter()
                    .map(|f| CodeDiagnostic {
                        line: None,
                        col: None,
                        severity: f.severity,
                        code: f.code,
                        message: f.message,
                    })
                    .collect();
                self.code_editor.last_check_ok = Some(report.ok);
                self.code_editor.last_check_summary = if report.ok {
                    format!(
                        "WGSL OK ({} warnings, {} exprs)",
                        report.warnings, report.expression_count
                    )
                } else {
                    format!("{} err, {} wrn", report.errors, report.warnings)
                };
                report.ok
            }
            CodeFileKind::Script => {
                let mut diags = Vec::new();
                match transpile_ts(&path, &self.code_editor.buffer) {
                    Ok(_) => {
                        if !self.code_editor.is_dirty() {
                            let tc = typecheck_project(self.workspace.root(), false);
                            for d in tc.diagnostics {
                                diags.push(CodeDiagnostic {
                                    line: Some(d.line),
                                    col: Some(d.col),
                                    severity: if d.severity == "error" {
                                        RuleSeverity::Error
                                    } else {
                                        RuleSeverity::Warning
                                    },
                                    code: d.code,
                                    message: format!("{}: {}", d.file, d.message),
                                });
                            }
                        }
                    }
                    Err(errors) => {
                        for e in errors {
                            diags.push(CodeDiagnostic {
                                line: Some(e.line),
                                col: Some(e.col),
                                severity: RuleSeverity::Error,
                                code: e.code,
                                message: e.message,
                            });
                        }
                    }
                }
                let err_count = diags
                    .iter()
                    .filter(|d| d.severity == RuleSeverity::Error)
                    .count();
                let wrn_count = diags
                    .iter()
                    .filter(|d| d.severity == RuleSeverity::Warning)
                    .count();
                let ok = err_count == 0;
                self.code_editor.diagnostics = diags;
                self.code_editor.last_check_ok = Some(ok);
                self.code_editor.last_check_summary = if ok {
                    if self.code_editor.is_dirty() {
                        "TS Syntax OK (unsaved)".to_string()
                    } else {
                        format!("TS OK ({wrn_count} wrn)")
                    }
                } else {
                    format!("{err_count} err, {wrn_count} wrn")
                };
                ok
            }
        }
    }

    /// Validates, atomically writes (as a revertible revision), and hot-reloads the open shader/script.
    pub fn save_and_reload_open_code(&mut self) -> Result<String, String> {
        let Some(path) = self.code_editor.open_path.clone() else {
            return Err("no code file open".to_string());
        };
        let kind = self.code_editor.kind;
        let content = self.code_editor.buffer.clone();

        match kind {
            CodeFileKind::Shader => {
                if !self.check_open_code() {
                    self.set_status("Shader save blocked by WGSL diagnostics", true);
                    return Err("WGSL validation failed".to_string());
                }
                let out = self
                    .workspace
                    .write_shader(
                        "human",
                        &path,
                        &content,
                        Some(&format!("Edited shader '{path}'")),
                    )
                    .map_err(|e| format!("failed to write shader '{path}': {e}"))?;
                self.code_editor.saved_buffer = content;
                self.selected_revision = Some(out.revision_id.clone());
                self.dirty_shader_reload = true;
                self.dirty_temporal_reset = true;
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                self.set_status(
                    format!("Saved & reloaded shader ({})", out.revision_id),
                    false,
                );
                Ok(out.revision_id)
            }
            CodeFileKind::Script => {
                if let Err(errors) = transpile_ts(&path, &content) {
                    self.code_editor.diagnostics = errors
                        .into_iter()
                        .map(|e| CodeDiagnostic {
                            line: Some(e.line),
                            col: Some(e.col),
                            severity: RuleSeverity::Error,
                            code: e.code,
                            message: e.message,
                        })
                        .collect();
                    self.code_editor.last_check_ok = Some(false);
                    self.code_editor.last_check_summary = "TS syntax errors".to_string();
                    self.set_status("Script save blocked by TS errors", true);
                    return Err("TypeScript syntax/sandbox check failed".to_string());
                }
                let out = self
                    .workspace
                    .write_script(
                        "human",
                        &path,
                        &content,
                        Some(&format!("Edited script '{path}'")),
                    )
                    .map_err(|e| format!("failed to write script '{path}': {e}"))?;
                self.code_editor.saved_buffer = content;
                self.selected_revision = Some(out.revision_id.clone());
                self.reload_script_engine();
                self.check_open_code();
                self.refresh_asset_browser();
                self.refresh_supervisor_caches();
                self.set_status(
                    format!("Saved & reloaded script ({})", out.revision_id),
                    false,
                );
                Ok(out.revision_id)
            }
        }
    }

    pub fn create_shader_from_template(
        &mut self,
        file_stem: &str,
        template_id: &str,
    ) -> Result<String, String> {
        let stem = sanitize_stem(file_stem);
        let rel_path = format!("assets/shaders/{stem}.shader.wgsl");
        let source = shader_template_source(template_id)
            .ok_or_else(|| format!("unknown shader template '{template_id}'"))?;
        self.workspace
            .write_shader(
                "human",
                &rel_path,
                source,
                Some(&format!("Created shader '{rel_path}' from '{template_id}'")),
            )
            .map_err(|e| format!("failed to create shader: {e}"))?;
        self.refresh_asset_browser();
        self.open_code_file(&rel_path)?;
        self.set_status(format!("Created {rel_path}"), false);
        Ok(rel_path)
    }

    pub fn create_new_script(&mut self, file_stem: &str) -> Result<String, String> {
        let stem = sanitize_stem(file_stem);
        let rel_path = format!("scripts/{stem}.ts");
        let skeleton = "import type { ScriptContext } from \"@zulvox/api\";\n\ninterface State extends Record<string, unknown> {\n  elapsed: number;\n}\n\nexport function init(ctx: ScriptContext<State>): void {\n  ctx.state.elapsed = 0;\n}\n\nexport function update(ctx: ScriptContext<State>, dt: number): void {\n  ctx.state.elapsed += dt;\n}\n";
        self.workspace
            .write_script(
                "human",
                &rel_path,
                skeleton,
                Some(&format!("Created script '{rel_path}'")),
            )
            .map_err(|e| format!("failed to create script: {e}"))?;
        self.refresh_asset_browser();
        self.open_code_file(&rel_path)?;
        self.set_status(format!("Created {rel_path}"), false);
        Ok(rel_path)
    }

    pub(crate) fn draw_code_editor_tab(&mut self, ui: &mut Ui) {
        let total_h = ui.available_height().max(90.0);
        let shaders = self.workspace.list_shaders().unwrap_or_default();
        let scripts = self.workspace.list_scripts().unwrap_or_default();

        let mut open_req: Option<String> = None;
        let mut check_req = false;
        let mut save_req = false;
        let mut revert_req = false;
        let mut new_shader_req: Option<(String, String)> = None;
        let mut new_script_req: Option<String> = None;

        // Keyboard shortcut Ctrl+S inside Code & Shaders tab.
        if self.code_editor.open_path.is_some()
            && ui.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::S))
        {
            save_req = true;
        }

        ui.horizontal_top(|ui| {
            // Left file tree.
            ui.vertical(|ui| {
                ui.set_width(196.0);
                let tree_h = (total_h - 68.0).max(40.0);
                ScrollArea::vertical()
                    .id_salt("code_tree_scroll")
                    .max_height(tree_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new("SHADERS")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_XS),
                        );
                        if shaders.is_empty() {
                            ui.label(RichText::new("(none)").color(TEXT_DIM).size(FONT_XS));
                        }
                        for path in &shaders {
                            let active = self.code_editor.open_path.as_deref() == Some(path.as_str());
                            let resp = Frame::new()
                                .fill(if active { ACCENT_DIM } else { BG_CARD_ALT })
                                .stroke(Stroke::new(1.0, if active { ACCENT } else { BORDER_SUBTLE }))
                                .corner_radius(CornerRadius::same(3))
                                .inner_margin(Margin::symmetric(5, 2))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new(short_path(path))
                                            .monospace()
                                            .color(if active { Color32::WHITE } else { TEXT_PRIMARY })
                                            .size(FONT_XS),
                                    );
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_text(path);
                            if resp.clicked() {
                                open_req = Some(path.clone());
                            }
                        }

                        ui.add_space(4.0);
                        ui.label(
                            RichText::new("SCRIPTS")
                                .color(Color32::from_rgb(0xf4, 0x72, 0xb6))
                                .strong()
                                .size(FONT_XS),
                        );
                        if scripts.is_empty() {
                            ui.label(RichText::new("(none)").color(TEXT_DIM).size(FONT_XS));
                        }
                        for path in &scripts {
                            let active = self.code_editor.open_path.as_deref() == Some(path.as_str());
                            let resp = Frame::new()
                                .fill(if active { ACCENT_DIM } else { BG_CARD_ALT })
                                .stroke(Stroke::new(1.0, if active { ACCENT } else { BORDER_SUBTLE }))
                                .corner_radius(CornerRadius::same(3))
                                .inner_margin(Margin::symmetric(5, 2))
                                .show(ui, |ui| {
                                    ui.set_min_width(ui.available_width());
                                    ui.label(
                                        RichText::new(short_path(path))
                                            .monospace()
                                            .color(if active { Color32::WHITE } else { TEXT_PRIMARY })
                                            .size(FONT_XS),
                                    );
                                })
                                .response
                                .interact(Sense::click())
                                .on_hover_text(path);
                            if resp.clicked() {
                                open_req = Some(path.clone());
                            }
                        }
                    });

                ui.add_space(3.0);
                ui.add(
                    TextEdit::singleline(&mut self.code_editor.new_file_name)
                        .hint_text("new_file_name")
                        .desired_width(188.0),
                );
                ui.horizontal(|ui| {
                    let templates = list_shader_templates();
                    egui::ComboBox::from_id_salt("code_shader_template")
                        .selected_text(RichText::new(&self.code_editor.selected_template).size(FONT_XS))
                        .width(86.0)
                        .show_ui(ui, |ui| {
                            for tmpl in &templates {
                                ui.selectable_value(
                                    &mut self.code_editor.selected_template,
                                    tmpl.name.to_string(),
                                    tmpl.name,
                                );
                            }
                        });
                    if ui
                        .small_button(RichText::new("+WGSL").color(ACCENT).size(FONT_XS))
                        .clicked()
                    {
                        new_shader_req = Some((
                            self.code_editor.new_file_name.clone(),
                            self.code_editor.selected_template.clone(),
                        ));
                    }
                    if ui
                        .small_button(
                            RichText::new("+TS")
                                .color(Color32::from_rgb(0xf4, 0x72, 0xb6))
                                .size(FONT_XS),
                        )
                        .clicked()
                    {
                        new_script_req = Some(self.code_editor.new_file_name.clone());
                    }
                });
            });

            ui.separator();

            // Right code editor + diagnostics strip.
            ui.vertical(|ui| {
                if self.code_editor.open_path.is_none() {
                    ui.label(
                        RichText::new("Select a shader (*.shader.wgsl) or script (*.ts) on the left, or create a new one from a built-in template.")
                            .color(TEXT_MUTED)
                            .size(FONT_SM),
                    );
                    return;
                }

                // Header bar.
                ui.horizontal(|ui| {
                    let path_lbl = self.code_editor.open_path.as_deref().unwrap_or("");
                    let dirty = if self.code_editor.is_dirty() { " *" } else { "" };
                    ui.label(
                        RichText::new(format!("{path_lbl}{dirty}"))
                            .monospace()
                            .color(TEXT_PRIMARY)
                            .strong()
                            .size(FONT_SECTION),
                    );
                    if let Some(ok) = self.code_editor.last_check_ok {
                        let (bg, fg) = if ok {
                            (GREEN_BG, GREEN)
                        } else {
                            (RED_BG, RED)
                        };
                        pill(ui, &self.code_editor.last_check_summary, bg, fg, fg);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui
                            .small_button(RichText::new("Revert").color(TEXT_MUTED).size(FONT_XS))
                            .clicked()
                        {
                            revert_req = true;
                        }
                        if ui
                            .small_button(
                                RichText::new("Save & Reload")
                                    .color(Color32::WHITE)
                                    .size(FONT_XS),
                            )
                            .clicked()
                        {
                            save_req = true;
                        }
                        if ui
                            .small_button(RichText::new("Check").color(ACCENT).size(FONT_XS))
                            .clicked()
                        {
                            check_req = true;
                        }
                    });
                });

                let diag_h = if self.code_editor.diagnostics.is_empty() {
                    0.0
                } else {
                    58.0
                };
                let ed_h = (total_h - 38.0 - diag_h).max(52.0);
                ScrollArea::vertical()
                    .id_salt("code_buffer_scroll")
                    .max_height(ed_h)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_sized(
                            [ui.available_width().max(200.0), ed_h],
                            TextEdit::multiline(&mut self.code_editor.buffer)
                                .code_editor()
                                .desired_width(f32::INFINITY)
                                .font(egui::FontId::monospace(13.0)),
                        );
                    });

                if !self.code_editor.diagnostics.is_empty() {
                    ScrollArea::vertical()
                        .id_salt("code_diag_scroll")
                        .max_height(diag_h)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            for d in &self.code_editor.diagnostics {
                                let (tag, bg, col) = match d.severity {
                                    RuleSeverity::Error => ("ERR", RED_BG, RED),
                                    RuleSeverity::Warning => ("WRN", BG_CARD, YELLOW),
                                    RuleSeverity::Info => ("INF", ACCENT_DIM, ACCENT),
                                };
                                let loc = match (d.line, d.col) {
                                    (Some(l), Some(c)) => format!("{l}:{c} "),
                                    _ => String::new(),
                                };
                                ui.horizontal_wrapped(|ui| {
                                    pill(ui, tag, bg, col, col);
                                    ui.label(
                                        RichText::new(format!("{loc}[{}] {}", d.code, d.message))
                                            .monospace()
                                            .color(TEXT_PRIMARY)
                                            .size(FONT_XS),
                                    );
                                });
                            }
                        });
                }
            });
        });

        if let Some(p) = open_req
            && let Err(e) = self.open_code_file(&p)
        {
            self.set_status(e, true);
        }
        if check_req {
            self.check_open_code();
        }
        if revert_req {
            self.code_editor.buffer = self.code_editor.saved_buffer.clone();
            self.check_open_code();
            self.set_status("Code buffer reverted to saved file", false);
        }
        if save_req {
            let _ = self.save_and_reload_open_code();
        }
        if let Some((stem, tmpl)) = new_shader_req {
            let _ = self.create_shader_from_template(&stem, &tmpl);
        }
        if let Some(stem) = new_script_req {
            let _ = self.create_new_script(&stem);
        }
    }
}

fn short_path(rel: &str) -> &str {
    rel.rsplit('/').next().unwrap_or(rel)
}
