//! Rich interactive component, scene Environment, and live Graphics Settings inspector tabs.

use std::collections::BTreeMap;

use egui::{Align, Color32, Layout, RichText, ScrollArea, TextEdit, Ui, Vec2};
use zulvox_contract::{
    AssetKind, AudioComponent, BUILTIN_ASSETS, BloomConfig, CameraComponent, CameraKind,
    CameraProjection, ColliderComponent, ColliderShape, Component, ControllerComponent,
    ControllerKind, DeferredConfig, DofConfig, DxrConfig, FogConfig, GraphicsCapabilities,
    GraphicsQualityPreset, GraphicsSettings, IblConfig, IblPreset, LightComponent, LightKind,
    LowLatencyMode, MeshComponent, MotionBlurConfig, OceanConfig, PostFxConfig, PresentMode,
    RayTracingMode, RigidBodyComponent, RigidBodyKind, RtGiConfig, ScriptComponent, ShadowConfig,
    ShadowQuality, SpriteComponent, SsaoConfig, SsrConfig, TransformDoc, UpscalerMode,
    UpscalerQuality, VfxEmitterComponent, VirtualGeometryConfig, VolumetricCloudsConfig,
};
use zulvox_render::{load_project_settings, save_project_settings};

use crate::app::{EditorApp, InspectorTab, euler_deg_to_quat};
use crate::theme::{
    ACCENT, ACCENT_DIM, BG_CARD, BG_INPUT, BORDER, GREEN, GREEN_BG, RED, TEXT_DIM, TEXT_MUTED,
    TEXT_PRIMARY, card_frame, component_badge, hex_color_row, opt_hex_color_row,
    opt_slider_f32_row, pill, slider_f32_row, slider_u32_row, toolbar_toggle, vec3_grid_row,
};

pub const ADDABLE_COMPONENTS: &[&str] = &[
    "mesh",
    "light",
    "camera",
    "script",
    "audio",
    "vfx",
    "collider",
    "rigidbody",
    "controller",
    "sprite",
];

fn default_component_for_key(key: &str, is_2d: bool) -> Component {
    match key {
        "mesh" => Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#38bdf8".to_string()),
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
        }),
        "light" => Component::Light(LightComponent {
            kind: LightKind::Point,
            color: "#fff3d6".to_string(),
            intensity: 4.0,
            range: Some(16.0),
            angle_deg: None,
            cast_shadow: false,
        }),
        "camera" => Component::Camera(CameraComponent {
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
            fov: if is_2d { None } else { Some(55.0) },
            ortho_size: if is_2d { Some(12.0) } else { None },
            pixels_per_unit: if is_2d { Some(16.0) } else { None },
            pixel_snap: if is_2d { Some(true) } else { None },
            primary: false,
            target: None,
            distance: None,
            near: Some(0.1),
            far: Some(160.0),
            player_index: None,
        }),
        "script" => Component::Script(ScriptComponent {
            module: "scripts/main.ts".to_string(),
            props: BTreeMap::new(),
        }),
        "audio" => Component::Audio(AudioComponent {
            asset: "audio_default".to_string(),
            spatial: !is_2d,
            looped: false,
            volume: 0.8,
            autoplay: false,
            range: Some(18.0),
        }),
        "vfx" => Component::Vfx(VfxEmitterComponent {
            preset: Some("sparks".to_string()),
            rate: 12.0,
            burst: 0,
            lifetime_s: [0.3, 0.9],
            speed: [1.0, 3.0],
            size: [0.1, 0.25],
            gravity: -2.5,
            spread_deg: 25.0,
            color_start: "#fde68a".to_string(),
            color_end: "#f97316".to_string(),
            max_particles: 128,
            looped: true,
            playing: true,
            seed: 1,
        }),
        "collider" => Component::Collider(ColliderComponent {
            shape: if is_2d {
                ColliderShape::Rect2d
            } else {
                ColliderShape::Box
            },
            size: Some(if is_2d {
                [1.0, 1.0, 0.0]
            } else {
                [1.0, 1.0, 1.0]
            }),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: Some(0.6),
            restitution: Some(0.1),
        }),
        "rigidbody" => Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Static,
            mass: None,
            friction: Some(0.6),
            restitution: Some(0.1),
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }),
        "controller" => Component::Controller(ControllerComponent {
            kind: if is_2d {
                ControllerKind::Topdown2d
            } else {
                ControllerKind::Character3d
            },
            speed: 5.5,
            jump: if is_2d { 0.0 } else { 7.5 },
            gravity: None,
            max_fall_speed: None,
            accel: None,
            decel: None,
            step_height: Some(0.4),
            slope_limit_deg: Some(45.0),
            player_index: None,
        }),
        _ => Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#38bdf8".to_string()),
            size: [1.0, 1.0],
            pixels_per_unit: None,
            anchor: [0.5, 0.5],
            sort_layer: 0,
            order: 0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            visible: true,
        }),
    }
}

impl EditorApp {
    pub(crate) fn draw_inspector_panel(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("INSPECTOR")
                    .color(TEXT_MUTED)
                    .strong()
                    .size(10.5),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if toolbar_toggle(
                    ui,
                    "Graphics",
                    self.inspector_tab == InspectorTab::Graphics,
                    ACCENT,
                ) {
                    self.inspector_tab = InspectorTab::Graphics;
                }
                if toolbar_toggle(
                    ui,
                    "Env",
                    self.inspector_tab == InspectorTab::Environment,
                    ACCENT,
                ) {
                    self.inspector_tab = InspectorTab::Environment;
                }
                if toolbar_toggle(
                    ui,
                    "Entity",
                    self.inspector_tab == InspectorTab::Entity,
                    ACCENT,
                ) {
                    self.inspector_tab = InspectorTab::Entity;
                }
            });
        });
        ui.add_space(4.0);
        ui.separator();

        match self.inspector_tab {
            InspectorTab::Entity => self.draw_entity_inspector_tab(ui),
            InspectorTab::Environment => self.draw_environment_inspector_tab(ui),
            InspectorTab::Graphics => self.draw_graphics_inspector_tab(ui),
        }
    }

    fn draw_entity_inspector_tab(&mut self, ui: &mut Ui) {
        let Some(sel_id) = self.selected_entity.clone() else {
            ui.label(
                RichText::new("Select an entity in the hierarchy or viewport.").color(TEXT_MUTED),
            );
            return;
        };
        let Some(ent_snapshot) = self.world.entities.get(&sel_id).cloned() else {
            ui.label(RichText::new("Selected entity no longer exists.").color(TEXT_MUTED));
            return;
        };

        let mut mesh_assets: Vec<String> =
            BUILTIN_ASSETS.iter().map(|s| (*s).to_string()).collect();
        let mut tex_assets: Vec<String> = Vec::new();
        let mut shader_assets: Vec<(String, String)> = Vec::new();
        for (k, decl) in &self.scene_doc.assets {
            match decl.kind {
                AssetKind::Mesh => mesh_assets.push(k.clone()),
                AssetKind::Texture => tex_assets.push(k.clone()),
                AssetKind::Shader => shader_assets.push((k.clone(), decl.path.clone())),
                _ => {}
            }
        }
        mesh_assets.sort();
        tex_assets.sort();
        shader_assets.sort_by(|a, b| a.0.cmp(&b.0));

        let mut pending_commit: Option<(String, Component)> = None;
        let mut pending_remove: Option<String> = None;
        let mut pending_open_code: Option<String> = None;
        let mut pending_save_prefab = false;

        ScrollArea::vertical()
            .id_salt("entity_inspector_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Header card.
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(&ent_snapshot.name)
                                .color(Color32::WHITE)
                                .strong()
                                .size(12.5),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let mut vis = ent_snapshot.visible;
                            if ui.checkbox(&mut vis, "Vis").changed()
                                && let Some(e) = self.world.entities.get_mut(&sel_id)
                            {
                                e.visible = vis;
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("id: {}", ent_snapshot.id))
                                .monospace()
                                .color(ACCENT)
                                .size(10.0),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button(RichText::new("Save Prefab").color(ACCENT).size(10.0))
                                .clicked()
                            {
                                pending_save_prefab = true;
                            }
                        });
                    });
                    if !ent_snapshot.tags.is_empty() {
                        ui.horizontal_wrapped(|ui| {
                            for tag in &ent_snapshot.tags {
                                pill(ui, tag, BG_INPUT, BORDER, TEXT_MUTED);
                            }
                        });
                    }
                });

                ui.add_space(5.0);

                // Transform card.
                let mut transform_changed = false;
                let mut commit_transform = false;
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("TRANSFORM").color(ACCENT).strong().size(10.0));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button(
                                    RichText::new("Commit").color(Color32::WHITE).size(10.0),
                                )
                                .clicked()
                            {
                                commit_transform = true;
                            }
                        });
                    });
                    egui::Grid::new("zulvox_transform_grid")
                        .num_columns(4)
                        .spacing(Vec2::new(4.0, 4.0))
                        .show(ui, |ui| {
                            transform_changed |=
                                vec3_grid_row(ui, "Position", &mut self.pos_draft, 0.05);
                            transform_changed |=
                                vec3_grid_row(ui, "Rotation", &mut self.rot_deg_draft, 1.0);
                            transform_changed |=
                                vec3_grid_row(ui, "Scale", &mut self.scale_draft, 0.05);
                        });
                });

                if transform_changed {
                    let next = TransformDoc {
                        position: self.pos_draft,
                        rotation: euler_deg_to_quat(self.rot_deg_draft),
                        scale: [
                            self.scale_draft[0].max(0.05),
                            self.scale_draft[1].max(0.05),
                            self.scale_draft[2].max(0.05),
                        ],
                    };
                    if let Some(ent) = self.world.entities.get_mut(&sel_id) {
                        ent.prev_transform = next;
                        ent.transform = next;
                    }
                    self.dirty_temporal_reset = true;
                }
                if commit_transform {
                    let next = TransformDoc {
                        position: self.pos_draft,
                        rotation: euler_deg_to_quat(self.rot_deg_draft),
                        scale: [
                            self.scale_draft[0].max(0.05),
                            self.scale_draft[1].max(0.05),
                            self.scale_draft[2].max(0.05),
                        ],
                    };
                    self.commit_entity_transform(
                        &sel_id,
                        next,
                        &format!("Updated transform for '{sel_id}'"),
                    );
                }

                ui.add_space(5.0);

                // Interactive component cards.
                let comp_keys: Vec<String> = ent_snapshot.components.keys().cloned().collect();
                for key in comp_keys {
                    let Some(orig_comp) = ent_snapshot.components.get(&key).cloned() else {
                        continue;
                    };
                    let mut edited = orig_comp.clone();
                    let mut live_changed = false;
                    let mut commit_comp = false;
                    let mut remove_comp = false;
                    let (badge, col) = component_badge(&key);

                    card_frame(ui, |ui| {
                        ui.horizontal(|ui| {
                            let bg = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36);
                            pill(ui, badge, bg, col, col);
                            ui.label(RichText::new(&key).color(TEXT_PRIMARY).strong().size(11.0));
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .small_button(RichText::new("X").color(RED).size(9.5))
                                    .on_hover_text("Remove component")
                                    .clicked()
                                {
                                    remove_comp = true;
                                }
                                if is_editable_component(&edited)
                                    && ui
                                        .small_button(
                                            RichText::new("Commit").color(Color32::WHITE).size(9.5),
                                        )
                                        .clicked()
                                {
                                    commit_comp = true;
                                }
                            });
                        });
                        ui.add_space(2.0);
                        match &mut edited {
                            Component::Mesh(m) => {
                                live_changed |= draw_mesh_editor(
                                    ui,
                                    &sel_id,
                                    m,
                                    &mesh_assets,
                                    &tex_assets,
                                    &shader_assets,
                                    &mut pending_open_code,
                                );
                            }
                            Component::Light(l) => {
                                live_changed |= draw_light_editor(ui, &sel_id, l)
                            }
                            Component::Camera(c) => {
                                live_changed |= draw_camera_editor(ui, &sel_id, c);
                            }
                            Component::Script(s) => {
                                live_changed |= draw_script_editor(ui, s, &mut pending_open_code);
                            }
                            Component::Audio(a) => live_changed |= draw_audio_editor(ui, a),
                            Component::Vfx(v) => live_changed |= draw_vfx_editor(ui, v),
                            Component::Controller(c) => {
                                live_changed |= draw_controller_editor(ui, &sel_id, c);
                            }
                            Component::RigidBody(r) => {
                                live_changed |= draw_rigidbody_editor(ui, &sel_id, r);
                            }
                            Component::Collider(c) => {
                                live_changed |= draw_collider_editor(ui, &sel_id, c);
                            }
                            Component::Sprite(s) => live_changed |= draw_sprite_editor(ui, s),
                            other => render_readonly_component_summary(ui, other),
                        }
                    });

                    if live_changed {
                        if let Some(ent) = self.world.entities.get_mut(&sel_id) {
                            ent.components.insert(key.clone(), edited.clone());
                        }
                        self.dirty_temporal_reset = true;
                    }
                    if commit_comp {
                        pending_commit = Some((key.clone(), edited));
                    }
                    if remove_comp {
                        pending_remove = Some(key);
                    }
                    ui.add_space(4.0);
                }

                // + Add Component bar.
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("ADD COMPONENT")
                                .color(TEXT_MUTED)
                                .strong()
                                .size(9.5),
                        );
                        egui::ComboBox::from_id_salt("zulvox_add_component_combo")
                            .selected_text(RichText::new(&self.add_component_key).size(10.5))
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for &k in ADDABLE_COMPONENTS {
                                    ui.selectable_value(
                                        &mut self.add_component_key,
                                        k.to_string(),
                                        k,
                                    );
                                }
                            });
                        if ui
                            .button(RichText::new("+ Add").color(ACCENT).size(10.5))
                            .clicked()
                        {
                            let k = self.add_component_key.clone();
                            let comp = default_component_for_key(&k, self.is_2d);
                            pending_commit = Some((k, comp));
                        }
                    });
                });
            });

        if pending_save_prefab {
            self.save_selected_as_prefab();
        }
        if let Some(path) = pending_open_code {
            let _ = self.open_code_file(&path);
        }
        if let Some((key, comp)) = pending_commit {
            let _ = self.commit_entity_component(&sel_id, &key, comp);
        }
        if let Some(key) = pending_remove {
            let _ = self.remove_entity_component(&sel_id, &key);
        }
    }

    fn draw_environment_inspector_tab(&mut self, ui: &mut Ui) {
        let mut changed = false;
        let mut commit_env = false;
        let mut reset_env = false;

        ui.horizontal(|ui| {
            let dirty_lbl = if self.env_dirty {
                "Environment *"
            } else {
                "Environment"
            };
            ui.label(RichText::new(dirty_lbl).color(ACCENT).strong().size(11.0));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("Reset").color(TEXT_MUTED).size(10.0))
                    .clicked()
                {
                    reset_env = true;
                }
                if ui
                    .button(RichText::new("Commit Env").color(Color32::WHITE).size(10.0))
                    .clicked()
                {
                    commit_env = true;
                }
            });
        });
        ui.add_space(4.0);

        ScrollArea::vertical()
            .id_salt("env_inspector_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let env = &mut self.env_draft;

                // Sky, Ambient & Fog.
                egui::CollapsingHeader::new(
                    RichText::new("Sky, Ambient & Fog")
                        .color(TEXT_PRIMARY)
                        .strong(),
                )
                .default_open(true)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        changed |=
                            opt_hex_color_row(ui, "Sky Color", &mut env.sky_color, "#101828");
                        changed |= opt_hex_color_row(
                            ui,
                            "Ambient Color",
                            &mut env.ambient_color,
                            "#64748b",
                        );
                        changed |= opt_slider_f32_row(
                            ui,
                            "Ambient Int.",
                            &mut env.ambient_intensity,
                            0.35,
                            0.0..=3.0,
                        );
                        let mut fog_on = env.fog.is_some();
                        if ui.checkbox(&mut fog_on, "Fog Enabled").changed() {
                            env.fog = fog_on.then(|| FogConfig {
                                color: "#1e293b".to_string(),
                                density: 0.015,
                            });
                            changed = true;
                        }
                        if let Some(ref mut fog) = env.fog {
                            changed |= hex_color_row(ui, "Fog Color", &mut fog.color);
                            changed |=
                                slider_f32_row(ui, "Fog Density", &mut fog.density, 0.0..=0.2);
                        }
                    });
                });

                // Shadows & CSM.
                egui::CollapsingHeader::new(
                    RichText::new("Shadows & CSM").color(TEXT_PRIMARY).strong(),
                )
                .default_open(true)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        let mut on = env.shadows.is_some();
                        if ui.checkbox(&mut on, "Shadows Enabled").changed() {
                            env.shadows = on.then(ShadowConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut sh) = env.shadows {
                            changed |= ui.checkbox(&mut sh.enabled, "Active").changed();
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Resolution").color(TEXT_MUTED).size(10.5));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    egui::ComboBox::from_id_salt("env_shadow_res")
                                        .selected_text(format!("{}", sh.resolution))
                                        .width(74.0)
                                        .show_ui(ui, |ui| {
                                            for res in [512u32, 1024, 2048, 4096] {
                                                changed |= ui
                                                    .selectable_value(
                                                        &mut sh.resolution,
                                                        res,
                                                        format!("{res}"),
                                                    )
                                                    .changed();
                                            }
                                        });
                                });
                            });
                            changed |= slider_u32_row(ui, "Cascades", &mut sh.cascades, 1..=3);
                            changed |=
                                slider_f32_row(ui, "Lambda", &mut sh.cascade_lambda, 0.0..=1.0);
                            changed |=
                                slider_f32_row(ui, "Max Dist.", &mut sh.max_distance, 5.0..=200.0);
                            changed |= slider_f32_row(ui, "Softness", &mut sh.softness, 0.2..=4.0);
                            changed |= slider_f32_row(ui, "Strength", &mut sh.strength, 0.0..=1.0);
                            changed |= slider_f32_row(ui, "Bias", &mut sh.bias, 0.0..=0.02);
                            changed |=
                                slider_f32_row(ui, "Normal Bias", &mut sh.normal_bias, 0.0..=0.2);
                        }
                    });
                });

                // IBL & Skybox.
                egui::CollapsingHeader::new(
                    RichText::new("IBL & Skybox").color(TEXT_PRIMARY).strong(),
                )
                .default_open(false)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        let mut on = env.ibl.is_some();
                        if ui.checkbox(&mut on, "IBL Configured").changed() {
                            env.ibl = on.then(IblConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut ibl) = env.ibl {
                            changed |= ui.checkbox(&mut ibl.enabled, "Enabled").changed();
                            changed |= ui.checkbox(&mut ibl.skybox, "Show Skybox").changed();
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Preset").color(TEXT_MUTED).size(10.5));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    egui::ComboBox::from_id_salt("env_ibl_preset")
                                        .selected_text(format!("{:?}", ibl.preset))
                                        .width(105.0)
                                        .show_ui(ui, |ui| {
                                            for p in [
                                                IblPreset::ProceduralSky,
                                                IblPreset::Studio,
                                                IblPreset::Sunset,
                                                IblPreset::Night,
                                                IblPreset::Equirect,
                                            ] {
                                                changed |= ui
                                                    .selectable_value(
                                                        &mut ibl.preset,
                                                        p,
                                                        format!("{p:?}"),
                                                    )
                                                    .changed();
                                            }
                                        });
                                });
                            });
                            changed |=
                                slider_f32_row(ui, "Intensity", &mut ibl.intensity, 0.0..=4.0);
                            changed |=
                                slider_f32_row(ui, "Rotation", &mut ibl.rotation_deg, 0.0..=360.0);
                            changed |=
                                slider_u32_row(ui, "Resolution", &mut ibl.resolution, 32..=512);
                        }
                    });
                });

                // Post-FX, Bloom, SSAO, SSR, DoF & Motion Blur.
                egui::CollapsingHeader::new(
                    RichText::new("Post-FX & Screen Space")
                        .color(TEXT_PRIMARY)
                        .strong(),
                )
                .default_open(false)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        let mut on = env.post_fx.is_some();
                        if ui.checkbox(&mut on, "Post-FX Configured").changed() {
                            env.post_fx = on.then(PostFxConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut pfx) = env.post_fx {
                            changed |= ui.checkbox(&mut pfx.enabled, "Enabled").changed();
                            changed |= slider_f32_row(ui, "Exposure", &mut pfx.exposure, 0.1..=4.0);
                            changed |= slider_f32_row(ui, "Contrast", &mut pfx.contrast, 0.5..=2.0);
                            changed |=
                                slider_f32_row(ui, "Saturation", &mut pfx.saturation, 0.0..=2.5);
                            changed |= slider_f32_row(ui, "Vignette", &mut pfx.vignette, 0.0..=1.0);
                            changed |= slider_f32_row(
                                ui,
                                "Chroma Ab.",
                                &mut pfx.chromatic_aberration,
                                0.0..=0.05,
                            );

                            let mut b_on = pfx.bloom.is_some();
                            if ui.checkbox(&mut b_on, "Bloom").changed() {
                                pfx.bloom = b_on.then(BloomConfig::default);
                                changed = true;
                            }
                            if let Some(ref mut b) = pfx.bloom {
                                changed |= ui.checkbox(&mut b.enabled, "Bloom Active").changed();
                                changed |=
                                    slider_f32_row(ui, "Threshold", &mut b.threshold, 0.1..=5.0);
                                changed |=
                                    slider_f32_row(ui, "Intensity", &mut b.intensity, 0.0..=2.0);
                                changed |= slider_f32_row(ui, "Radius", &mut b.radius, 0.2..=4.0);
                            }

                            let mut ao_on = pfx.ssao.is_some();
                            if ui.checkbox(&mut ao_on, "SSAO").changed() {
                                pfx.ssao = ao_on.then(SsaoConfig::default);
                                changed = true;
                            }
                            if let Some(ref mut ao) = pfx.ssao {
                                changed |= ui.checkbox(&mut ao.enabled, "SSAO Active").changed();
                                changed |= slider_f32_row(ui, "Radius", &mut ao.radius, 0.1..=3.0);
                                changed |=
                                    slider_f32_row(ui, "Intensity", &mut ao.intensity, 0.0..=3.0);
                                changed |= slider_u32_row(ui, "Samples", &mut ao.samples, 4..=32);
                            }

                            let mut ssr_on = pfx.ssr.is_some();
                            if ui.checkbox(&mut ssr_on, "SSR").changed() {
                                pfx.ssr = ssr_on.then(SsrConfig::default);
                                changed = true;
                            }
                            if let Some(ref mut ssr) = pfx.ssr {
                                changed |= ui.checkbox(&mut ssr.enabled, "SSR Active").changed();
                                changed |=
                                    slider_f32_row(ui, "Intensity", &mut ssr.intensity, 0.0..=2.0);
                                changed |= slider_f32_row(
                                    ui,
                                    "Max Rough.",
                                    &mut ssr.max_roughness,
                                    0.05..=1.0,
                                );
                                changed |= slider_u32_row(ui, "Steps", &mut ssr.max_steps, 8..=96);
                            }

                            let mut dof_on = pfx.dof.is_some();
                            if ui.checkbox(&mut dof_on, "Depth of Field").changed() {
                                pfx.dof = dof_on.then(DofConfig::default);
                                changed = true;
                            }
                            if let Some(ref mut dof) = pfx.dof {
                                changed |= ui.checkbox(&mut dof.enabled, "DoF Active").changed();
                                changed |= slider_f32_row(
                                    ui,
                                    "Focus Dist.",
                                    &mut dof.focus_distance,
                                    0.5..=80.0,
                                );
                                changed |= slider_f32_row(
                                    ui,
                                    "Focus Range",
                                    &mut dof.focus_range,
                                    0.5..=40.0,
                                );
                                changed |=
                                    slider_f32_row(ui, "Max Blur", &mut dof.max_blur, 0.0..=24.0);
                            }

                            let mut mb_on = pfx.motion_blur.is_some();
                            if ui.checkbox(&mut mb_on, "Motion Blur").changed() {
                                pfx.motion_blur = mb_on.then(MotionBlurConfig::default);
                                changed = true;
                            }
                            if let Some(ref mut mb) = pfx.motion_blur {
                                changed |= ui.checkbox(&mut mb.enabled, "MB Active").changed();
                                changed |=
                                    slider_f32_row(ui, "Intensity", &mut mb.intensity, 0.0..=2.0);
                                changed |= slider_u32_row(ui, "Samples", &mut mb.samples, 2..=16);
                            }
                        }
                    });
                });

                // HD Renderer Tier.
                egui::CollapsingHeader::new(
                    RichText::new("HD Renderer Tier")
                        .color(TEXT_PRIMARY)
                        .strong(),
                )
                .default_open(false)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        let mut def_on = env.deferred.is_some();
                        if ui.checkbox(&mut def_on, "Deferred PBR").changed() {
                            env.deferred = def_on.then(DeferredConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut d) = env.deferred {
                            changed |= ui.checkbox(&mut d.enabled, "Deferred Active").changed();
                            changed |= slider_u32_row(ui, "Max Lights", &mut d.max_lights, 1..=64);
                        }

                        let mut vg_on = env.virtual_geometry.is_some();
                        if ui.checkbox(&mut vg_on, "Virtual Geometry").changed() {
                            env.virtual_geometry = vg_on.then(VirtualGeometryConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut vg) = env.virtual_geometry {
                            changed |= ui.checkbox(&mut vg.enabled, "VG Active").changed();
                            changed |= slider_f32_row(ui, "LOD Bias", &mut vg.lod_bias, -2.0..=2.0);
                        }

                        let mut gi_on = env.gi.is_some();
                        if ui.checkbox(&mut gi_on, "Voxel RT GI").changed() {
                            env.gi = gi_on.then(RtGiConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut gi) = env.gi {
                            changed |= ui.checkbox(&mut gi.enabled, "GI Active").changed();
                            changed |=
                                slider_f32_row(ui, "Intensity", &mut gi.intensity, 0.0..=3.0);
                            changed |= slider_u32_row(ui, "Bounces", &mut gi.bounces, 1..=4);
                        }

                        let mut cl_on = env.clouds.is_some();
                        if ui.checkbox(&mut cl_on, "Volumetric Clouds").changed() {
                            env.clouds = cl_on.then(VolumetricCloudsConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut cl) = env.clouds {
                            changed |= ui.checkbox(&mut cl.enabled, "Clouds Active").changed();
                            changed |= slider_f32_row(ui, "Coverage", &mut cl.coverage, 0.0..=1.0);
                            changed |= slider_f32_row(ui, "Density", &mut cl.density, 0.0..=2.0);
                            changed |= slider_u32_row(ui, "Steps", &mut cl.steps, 4..=64);
                        }

                        let mut oc_on = env.ocean.is_some();
                        if ui.checkbox(&mut oc_on, "Gerstner Ocean").changed() {
                            env.ocean = oc_on.then(OceanConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut oc) = env.ocean {
                            changed |= ui.checkbox(&mut oc.enabled, "Ocean Active").changed();
                            changed |= slider_f32_row(
                                ui,
                                "Water Level",
                                &mut oc.water_level,
                                -20.0..=20.0,
                            );
                            changed |=
                                slider_f32_row(ui, "Wave Amp.", &mut oc.wave_amplitude, 0.0..=3.0);
                            changed |= hex_color_row(ui, "Deep Color", &mut oc.deep_color);
                            changed |= hex_color_row(ui, "Shallow Col.", &mut oc.shallow_color);
                        }
                    });
                });

                // Hardware DXR 1.1 & SVGF Path Tracing.
                egui::CollapsingHeader::new(
                    RichText::new("DXR 1.1 & SVGF Path Tracing")
                        .color(TEXT_PRIMARY)
                        .strong(),
                )
                .default_open(true)
                .show(ui, |ui| {
                    card_frame(ui, |ui| {
                        let mut dxr_on = env.dxr.is_some();
                        if ui.checkbox(&mut dxr_on, "DXR Configured").changed() {
                            env.dxr = dxr_on.then(DxrConfig::default);
                            changed = true;
                        }
                        if let Some(ref mut dxr) = env.dxr {
                            changed |= ui.checkbox(&mut dxr.enabled, "Enabled").changed();
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Mode").color(TEXT_MUTED).size(10.5));
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    egui::ComboBox::from_id_salt("env_dxr_mode")
                                        .selected_text(format!("{:?}", dxr.mode))
                                        .width(105.0)
                                        .show_ui(ui, |ui| {
                                            for m in [
                                                RayTracingMode::Off,
                                                RayTracingMode::Shadows,
                                                RayTracingMode::Reflections,
                                                RayTracingMode::RtxLighting,
                                                RayTracingMode::PathTracing,
                                            ] {
                                                changed |= ui
                                                    .selectable_value(
                                                        &mut dxr.mode,
                                                        m,
                                                        format!("{m:?}"),
                                                    )
                                                    .changed();
                                            }
                                        });
                                });
                            });
                            ui.horizontal(|ui| {
                                changed |= ui.checkbox(&mut dxr.shadows, "Shad").changed();
                                changed |= ui.checkbox(&mut dxr.reflections, "Refl").changed();
                                changed |= ui.checkbox(&mut dxr.gi, "GI").changed();
                            });
                            changed |=
                                slider_f32_row(ui, "GI Int.", &mut dxr.gi_intensity, 0.0..=3.0);
                            changed |= slider_f32_row(
                                ui,
                                "Refl. Rough.",
                                &mut dxr.reflection_max_roughness,
                                0.05..=1.0,
                            );
                            changed |=
                                slider_f32_row(ui, "Max Dist.", &mut dxr.max_distance, 5.0..=150.0);
                            changed |= ui
                                .checkbox(&mut dxr.svgf_enabled, "SVGF Denoiser")
                                .changed();
                            changed |=
                                slider_u32_row(ui, "SVGF Passes", &mut dxr.svgf_passes, 0..=5);
                            changed |= ui
                                .checkbox(&mut dxr.mis_emissive_sampling, "MIS Emissive NEE")
                                .changed();
                            changed |= slider_u32_row(
                                ui,
                                "PT Bounces",
                                &mut dxr.path_trace_bounces,
                                1..=8,
                            );
                            changed |=
                                slider_u32_row(ui, "PT SPP", &mut dxr.path_trace_spp, 1..=16);
                        }
                    });
                });
            });

        if changed {
            self.env_dirty = true;
            self.world.scene.meta.environment = Some(self.env_draft.clone());
            self.dirty_temporal_reset = true;
        }
        if reset_env {
            self.env_draft = self.scene_doc.meta.environment.clone().unwrap_or_default();
            self.env_dirty = false;
            self.world.scene.meta.environment = self.scene_doc.meta.environment.clone();
            self.dirty_temporal_reset = true;
            self.set_status("Environment draft reset", false);
        }
        if commit_env {
            let env = self.env_draft.clone();
            let _ = self.commit_environment(env);
        }
    }

    fn draw_graphics_inspector_tab(&mut self, ui: &mut Ui) {
        let mut settings = self
            .graphics_override
            .clone()
            .unwrap_or_else(|| GraphicsSettings::from_preset(GraphicsQualityPreset::High));
        let mut changed = false;
        let mut reset_scene = false;
        let mut save_disk = false;

        ScrollArea::vertical()
            .id_salt("gfx_inspector_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("QUALITY PRESETS")
                            .color(ACCENT)
                            .strong()
                            .size(10.0),
                    );
                    ui.horizontal_wrapped(|ui| {
                        let scene_active = self.graphics_override.is_none();
                        if toolbar_toggle(ui, "Scene", scene_active, ACCENT) {
                            reset_scene = true;
                        }
                        for (preset, lbl) in [
                            (GraphicsQualityPreset::Low, "Low"),
                            (GraphicsQualityPreset::Medium, "Med"),
                            (GraphicsQualityPreset::High, "High"),
                            (GraphicsQualityPreset::Ultra, "Ultra"),
                        ] {
                            let active = self.graphics_preset == Some(preset);
                            if toolbar_toggle(ui, lbl, active, GREEN) {
                                settings = GraphicsSettings::from_preset(preset);
                                self.graphics_preset = Some(preset);
                                changed = true;
                            }
                        }
                    });
                });

                ui.add_space(5.0);

                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("RUNTIME OVERRIDES")
                            .color(ACCENT)
                            .strong()
                            .size(10.0),
                    );
                    if self.graphics_override.is_none() {
                        ui.label(
                            RichText::new("Scene defaults active (edit to override)")
                                .color(TEXT_DIM)
                                .size(9.5),
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ray Tracing").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_rt_mode")
                                .selected_text(format!("{:?}", settings.ray_tracing))
                                .width(108.0)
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
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Upscaler").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_upscaler")
                                .selected_text(format!("{:?}", settings.upscaler))
                                .width(108.0)
                                .show_ui(ui, |ui| {
                                    for u in
                                        [UpscalerMode::Off, UpscalerMode::Tsr, UpscalerMode::Dlss]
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
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Up. Quality").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_up_qual")
                                .selected_text(format!("{:?}", settings.upscaler_quality))
                                .width(108.0)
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
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Shadows").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_shadow_q")
                                .selected_text(format!("{:?}", settings.shadow_quality))
                                .width(108.0)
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
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Reflex / LL").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_low_latency")
                                .selected_text(format!("{:?}", settings.low_latency))
                                .width(108.0)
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
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Present").color(TEXT_MUTED).size(10.5));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt("gfx_present")
                                .selected_text(format!("{:?}", settings.present_mode))
                                .width(108.0)
                                .show_ui(ui, |ui| {
                                    for p in [
                                        PresentMode::Vsync,
                                        PresentMode::Mailbox,
                                        PresentMode::Immediate,
                                    ] {
                                        if ui
                                            .selectable_value(
                                                &mut settings.present_mode,
                                                p,
                                                format!("{p:?}"),
                                            )
                                            .changed()
                                        {
                                            settings.quality_preset = GraphicsQualityPreset::Custom;
                                            changed = true;
                                        }
                                    }
                                });
                        });
                    });

                    ui.add_space(3.0);
                    let mut flag_changed = false;
                    ui.horizontal_wrapped(|ui| {
                        flag_changed |= ui.checkbox(&mut settings.ssao, "SSAO").changed();
                        flag_changed |= ui.checkbox(&mut settings.ssr, "SSR").changed();
                        flag_changed |= ui.checkbox(&mut settings.bloom, "Bloom").changed();
                        flag_changed |= ui
                            .checkbox(&mut settings.volumetric_clouds, "Clouds")
                            .changed();
                        flag_changed |= ui.checkbox(&mut settings.ocean, "Ocean").changed();
                        flag_changed |= ui.checkbox(&mut settings.dof, "DoF").changed();
                        flag_changed |= ui.checkbox(&mut settings.motion_blur, "M.Blur").changed();
                        flag_changed |= ui.checkbox(&mut settings.frame_gen, "FrameGen").changed();
                    });
                    if flag_changed {
                        settings.quality_preset = GraphicsQualityPreset::Custom;
                        changed = true;
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .button(
                                RichText::new("Save settings.json")
                                    .color(Color32::WHITE)
                                    .size(10.5),
                            )
                            .clicked()
                        {
                            save_disk = true;
                        }
                        if ui
                            .button(RichText::new("Reset to Scene").color(TEXT_MUTED).size(10.5))
                            .clicked()
                        {
                            reset_scene = true;
                        }
                    });
                });

                ui.add_space(5.0);

                // GPU & Streamline Capabilities Card.
                card_frame(ui, |ui| {
                    ui.label(
                        RichText::new("GPU & STREAMLINE CAPABILITIES")
                            .color(ACCENT)
                            .strong()
                            .size(10.0),
                    );
                    if let Some(ref caps) = self.cached_caps {
                        draw_caps_rows(ui, caps);
                    } else {
                        ui.label(
                            RichText::new("Initializing GPU adapter probe...")
                                .color(TEXT_MUTED)
                                .size(10.0),
                        );
                    }
                });
            });

        if changed {
            self.graphics_preset = Some(settings.quality_preset);
            self.graphics_override = Some(settings);
            self.graphics_dirty = true;
        }
        if reset_scene {
            self.graphics_preset = None;
            self.graphics_override = None;
            self.graphics_dirty = true;
            self.set_status("Graphics reset to scene defaults", false);
        }
        if save_disk {
            let mut doc = load_project_settings(Some(self.workspace.root()));
            doc.graphics = Some(
                self.graphics_override
                    .clone()
                    .unwrap_or_else(|| GraphicsSettings::from_preset(GraphicsQualityPreset::High)),
            );
            match save_project_settings(Some(self.workspace.root()), &doc) {
                Ok(path) => self.set_status(format!("Saved {}", path.display()), false),
                Err(e) => self.set_status(format!("Save settings failed: {e}"), true),
            }
        }
    }
}

fn draw_caps_rows(ui: &mut Ui, caps: &GraphicsCapabilities) {
    ui.label(
        RichText::new(format!("{} ({})", caps.adapter, caps.backend))
            .color(TEXT_PRIMARY)
            .monospace()
            .size(10.0),
    );
    ui.horizontal(|ui| {
        cap_pill(ui, "DXR 1.1", caps.dxr_inline_rt);
        cap_pill(ui, "SL Compiled", caps.streamline_bridge_compiled);
        cap_pill(ui, "Interposer", caps.streamline_interposer);
    });
    ui.horizontal(|ui| {
        cap_pill(ui, "DLSS SR", caps.dlss_sr_available);
        cap_pill(ui, "DLSS RR", caps.dlss_rr_available);
        cap_pill(ui, "DLSS-G", caps.dlss_fg_available);
        cap_pill(ui, "Reflex", caps.reflex_sdk_available);
    });
    for (k, v) in [
        ("RT", caps.active_ray_tracing.as_str()),
        ("Upscaler", caps.active_upscaler.as_str()),
        ("Latency", caps.active_low_latency.as_str()),
        ("FrameGen", caps.active_frame_gen.as_str()),
    ] {
        ui.label(
            RichText::new(format!("{k}: {v}"))
                .monospace()
                .color(TEXT_MUTED)
                .size(9.5),
        );
    }
    for note in &caps.notes {
        ui.label(RichText::new(note).color(TEXT_DIM).size(9.5));
    }
}

fn cap_pill(ui: &mut Ui, label: &str, ok: bool) {
    if ok {
        pill(ui, label, GREEN_BG, GREEN, GREEN);
    } else {
        pill(ui, label, BG_CARD, BORDER, TEXT_DIM);
    }
}

fn is_editable_component(comp: &Component) -> bool {
    matches!(
        comp,
        Component::Mesh(_)
            | Component::Light(_)
            | Component::Camera(_)
            | Component::Script(_)
            | Component::Audio(_)
            | Component::Vfx(_)
            | Component::Controller(_)
            | Component::RigidBody(_)
            | Component::Collider(_)
            | Component::Sprite(_)
    )
}

fn draw_mesh_editor(
    ui: &mut Ui,
    sel_id: &str,
    m: &mut MeshComponent,
    mesh_assets: &[String],
    tex_assets: &[String],
    shader_assets: &[(String, String)],
    pending_open_code: &mut Option<String>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Asset").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("mesh_asset", sel_id))
                .selected_text(RichText::new(&m.asset).monospace().size(10.0))
                .width(142.0)
                .show_ui(ui, |ui| {
                    for a in mesh_assets {
                        changed |= ui.selectable_value(&mut m.asset, a.clone(), a).changed();
                    }
                });
        });
    });
    changed |= opt_hex_color_row(ui, "Color", &mut m.color, "#cbd5e1");
    changed |= opt_slider_f32_row(ui, "Metallic", &mut m.metallic, 0.0, 0.0..=1.0);
    changed |= opt_slider_f32_row(ui, "Roughness", &mut m.roughness, 0.5, 0.04..=1.0);
    changed |= opt_slider_f32_row(ui, "Normal Scale", &mut m.normal_scale, 1.0, 0.0..=4.0);
    changed |= opt_hex_color_row(ui, "Emissive", &mut m.emissive, "#38bdf8");
    changed |= opt_slider_f32_row(
        ui,
        "Em. Strength",
        &mut m.emissive_strength,
        2.0,
        0.0..=16.0,
    );

    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut m.cast_shadow, "Cast Shad.").changed();
        changed |= ui.checkbox(&mut m.receive_shadow, "Recv Shad.").changed();
    });

    egui::CollapsingHeader::new(RichText::new("PBR Maps").color(TEXT_MUTED).size(10.0))
        .id_salt(("mesh_pbr_maps", sel_id))
        .default_open(
            m.albedo_map.is_some()
                || m.normal_map.is_some()
                || m.metallic_roughness_map.is_some()
                || m.emissive_map.is_some()
                || m.ao_map.is_some(),
        )
        .show(ui, |ui| {
            changed |= opt_asset_combo(
                ui,
                ("pbr_albedo", sel_id),
                "Albedo",
                &mut m.albedo_map,
                tex_assets,
            );
            changed |= opt_asset_combo(
                ui,
                ("pbr_normal", sel_id),
                "Normal",
                &mut m.normal_map,
                tex_assets,
            );
            changed |= opt_asset_combo(
                ui,
                ("pbr_mr", sel_id),
                "Metal/Rough",
                &mut m.metallic_roughness_map,
                tex_assets,
            );
            changed |= opt_asset_combo(
                ui,
                ("pbr_emissive", sel_id),
                "Emissive",
                &mut m.emissive_map,
                tex_assets,
            );
            changed |= opt_asset_combo(ui, ("pbr_ao", sel_id), "AO", &mut m.ao_map, tex_assets);
        });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Shader").color(TEXT_MUTED).size(10.0));
        let cur = m.shader.as_deref().unwrap_or("(Standard PBR)");
        egui::ComboBox::from_id_salt(("mesh_shader", sel_id))
            .selected_text(RichText::new(cur).monospace().size(10.0))
            .width(110.0)
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(&mut m.shader, None, "(Standard PBR)")
                    .changed();
                for (k, _) in shader_assets {
                    changed |= ui
                        .selectable_value(&mut m.shader, Some(k.clone()), k)
                        .changed();
                }
            });
        if let Some(ref sk) = m.shader
            && let Some((_, path)) = shader_assets.iter().find(|(k, _)| k == sk)
            && ui
                .small_button(RichText::new("Edit").color(ACCENT).size(9.5))
                .clicked()
        {
            *pending_open_code = Some(path.clone());
        }
    });

    if !m.shader_params.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Shader Params").color(TEXT_MUTED).size(10.0))
            .id_salt(("mesh_sh_params", sel_id))
            .default_open(false)
            .show(ui, |ui| {
                for (pname, vals) in &mut m.shader_params {
                    ui.label(RichText::new(pname).monospace().color(TEXT_DIM).size(9.5));
                    ui.horizontal(|ui| {
                        for v in vals.iter_mut() {
                            changed |= ui
                                .add_sized(
                                    Vec2::new(44.0, 17.0),
                                    egui::DragValue::new(v).speed(0.05).max_decimals(2),
                                )
                                .changed();
                        }
                    });
                }
            });
    }
    changed
}

fn opt_asset_combo(
    ui: &mut Ui,
    salt: (&str, &str),
    label: &str,
    slot: &mut Option<String>,
    options: &[String],
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).color(TEXT_MUTED).size(9.5));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let cur = slot.as_deref().unwrap_or("(none)");
            egui::ComboBox::from_id_salt(salt)
                .selected_text(RichText::new(cur).monospace().size(9.5))
                .width(118.0)
                .show_ui(ui, |ui| {
                    changed |= ui.selectable_value(slot, None, "(none)").changed();
                    for opt in options {
                        changed |= ui.selectable_value(slot, Some(opt.clone()), opt).changed();
                    }
                });
        });
    });
    changed
}

fn draw_light_editor(ui: &mut Ui, sel_id: &str, l: &mut LightComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("light_kind", sel_id))
                .selected_text(format!("{:?}", l.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [LightKind::Directional, LightKind::Point, LightKind::Spot] {
                        changed |= ui
                            .selectable_value(&mut l.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= hex_color_row(ui, "Color", &mut l.color);
    changed |= slider_f32_row(ui, "Intensity", &mut l.intensity, 0.0..=30.0);
    if l.kind != LightKind::Directional {
        changed |= opt_slider_f32_row(ui, "Range", &mut l.range, 16.0, 0.5..=120.0);
    }
    if l.kind == LightKind::Spot {
        changed |= opt_slider_f32_row(ui, "Angle Deg", &mut l.angle_deg, 45.0, 5.0..=175.0);
    }
    changed |= ui.checkbox(&mut l.cast_shadow, "Cast Shadow").changed();
    changed
}

fn draw_camera_editor(ui: &mut Ui, sel_id: &str, c: &mut CameraComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("cam_kind", sel_id))
                .selected_text(format!("{:?}", c.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [
                        CameraKind::Fixed,
                        CameraKind::Follow,
                        CameraKind::FirstPerson,
                        CameraKind::ThirdPerson,
                        CameraKind::Orbit,
                        CameraKind::Ortho2d,
                    ] {
                        changed |= ui
                            .selectable_value(&mut c.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= ui.checkbox(&mut c.primary, "Primary").changed();
    changed |= opt_slider_f32_row(ui, "FOV", &mut c.fov, 55.0, 20.0..=110.0);
    changed |= opt_slider_f32_row(ui, "Ortho Size", &mut c.ortho_size, 12.0, 2.0..=60.0);
    changed |= opt_slider_f32_row(ui, "Near", &mut c.near, 0.1, 0.01..=5.0);
    changed |= opt_slider_f32_row(ui, "Far", &mut c.far, 150.0, 10.0..=1000.0);
    changed |= draw_player_index_row(ui, ("cam_pidx", sel_id), &mut c.player_index);
    changed
}

fn draw_player_index_row(
    ui: &mut Ui,
    salt: impl std::hash::Hash + std::fmt::Debug,
    player_index: &mut Option<u8>,
) -> bool {
    let mut changed = false;
    let label = match *player_index {
        None => "Default (P1)",
        Some(0) => "P1 (0)",
        Some(1) => "P2 (1)",
        Some(2) => "P3 (2)",
        Some(3) => "P4 (3)",
        Some(_) => "Custom",
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new("Player Slot").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(salt)
                .selected_text(label)
                .width(108.0)
                .show_ui(ui, |ui| {
                    for (val, text) in [
                        (None, "Default (P1)"),
                        (Some(0), "P1 (0)"),
                        (Some(1), "P2 (1)"),
                        (Some(2), "P3 (2)"),
                        (Some(3), "P4 (3)"),
                    ] {
                        changed |= ui.selectable_value(player_index, val, text).changed();
                    }
                });
        });
    });
    changed
}

fn draw_script_editor(
    ui: &mut Ui,
    s: &mut ScriptComponent,
    pending_open_code: &mut Option<String>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Module").color(TEXT_MUTED).size(10.0));
        changed |= ui
            .add(TextEdit::singleline(&mut s.module).desired_width(126.0))
            .changed();
        if ui
            .small_button(RichText::new("Edit").color(ACCENT).size(9.5))
            .clicked()
        {
            *pending_open_code = Some(s.module.clone());
        }
    });
    if !s.props.is_empty() {
        ui.label(
            RichText::new(format!("props: {} entries", s.props.len()))
                .monospace()
                .color(TEXT_DIM)
                .size(9.5),
        );
    }
    changed
}

fn draw_audio_editor(ui: &mut Ui, a: &mut AudioComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Asset").color(TEXT_MUTED).size(10.0));
        changed |= ui
            .add(TextEdit::singleline(&mut a.asset).desired_width(145.0))
            .changed();
    });
    changed |= slider_f32_row(ui, "Volume", &mut a.volume, 0.0..=1.5);
    changed |= opt_slider_f32_row(ui, "Range", &mut a.range, 18.0, 1.0..=100.0);
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut a.spatial, "Spatial").changed();
        changed |= ui.checkbox(&mut a.looped, "Loop").changed();
        changed |= ui.checkbox(&mut a.autoplay, "Auto").changed();
    });
    changed
}

fn draw_vfx_editor(ui: &mut Ui, v: &mut VfxEmitterComponent) -> bool {
    let mut changed = false;
    changed |= slider_f32_row(ui, "Rate /s", &mut v.rate, 0.0..=100.0);
    changed |= slider_f32_row(ui, "Gravity", &mut v.gravity, -20.0..=20.0);
    changed |= slider_f32_row(ui, "Spread Deg", &mut v.spread_deg, 0.0..=180.0);
    changed |= hex_color_row(ui, "Start Col.", &mut v.color_start);
    changed |= hex_color_row(ui, "End Col.", &mut v.color_end);
    changed |= slider_u32_row(ui, "Max Part.", &mut v.max_particles, 8..=1024);
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut v.playing, "Playing").changed();
        changed |= ui.checkbox(&mut v.looped, "Loop").changed();
    });
    changed
}

fn draw_controller_editor(ui: &mut Ui, sel_id: &str, c: &mut ControllerComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("ctrl_kind", sel_id))
                .selected_text(format!("{:?}", c.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [
                        ControllerKind::Character3d,
                        ControllerKind::Character2d,
                        ControllerKind::Topdown2d,
                    ] {
                        changed |= ui
                            .selectable_value(&mut c.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= slider_f32_row(ui, "Speed", &mut c.speed, 0.0..=25.0);
    changed |= slider_f32_row(ui, "Jump", &mut c.jump, 0.0..=25.0);
    changed |= opt_slider_f32_row(ui, "Step H.", &mut c.step_height, 0.4, 0.0..=2.0);
    changed |= draw_player_index_row(ui, ("ctrl_pidx", sel_id), &mut c.player_index);
    changed
}

fn draw_rigidbody_editor(ui: &mut Ui, sel_id: &str, r: &mut RigidBodyComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("rb_kind", sel_id))
                .selected_text(format!("{:?}", r.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [
                        RigidBodyKind::Static,
                        RigidBodyKind::Dynamic,
                        RigidBodyKind::Kinematic,
                    ] {
                        changed |= ui
                            .selectable_value(&mut r.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= opt_slider_f32_row(ui, "Mass", &mut r.mass, 1.0, 0.05..=200.0);
    changed |= slider_f32_row(ui, "Grav. Scale", &mut r.gravity_scale, -2.0..=4.0);
    changed |= ui.checkbox(&mut r.ccd, "CCD").changed();
    changed
}

fn draw_collider_editor(ui: &mut Ui, sel_id: &str, c: &mut ColliderComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(10.0));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("col_shape", sel_id))
                .selected_text(format!("{:?}", c.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [
                        ColliderShape::Box,
                        ColliderShape::Sphere,
                        ColliderShape::Capsule,
                        ColliderShape::Cylinder,
                        ColliderShape::Rect2d,
                        ColliderShape::Circle2d,
                        ColliderShape::Capsule2d,
                    ] {
                        changed |= ui
                            .selectable_value(&mut c.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= ui.checkbox(&mut c.is_trigger, "Is Trigger").changed();
    changed |= opt_slider_f32_row(ui, "Radius", &mut c.radius, 0.5, 0.05..=10.0);
    changed |= opt_slider_f32_row(ui, "Height", &mut c.height, 1.0, 0.1..=20.0);
    changed |= opt_slider_f32_row(ui, "Friction", &mut c.friction, 0.6, 0.0..=2.0);
    changed
}

fn draw_sprite_editor(ui: &mut Ui, s: &mut SpriteComponent) -> bool {
    let mut changed = false;
    changed |= opt_hex_color_row(ui, "Color", &mut s.color, "#ffffff");
    changed |= slider_f32_row(ui, "Opacity", &mut s.opacity, 0.0..=1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Size").color(TEXT_MUTED).size(10.0));
        changed |= ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut s.size[0])
                    .speed(0.1)
                    .max_decimals(2),
            )
            .changed();
        changed |= ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut s.size[1])
                    .speed(0.1)
                    .max_decimals(2),
            )
            .changed();
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut s.flip_x, "Flip X").changed();
        changed |= ui.checkbox(&mut s.flip_y, "Flip Y").changed();
        changed |= ui.checkbox(&mut s.visible, "Visible").changed();
    });
    changed
}

fn render_readonly_component_summary(ui: &mut Ui, comp: &Component) {
    let lines: Vec<String> = match comp {
        Component::Tilemap(t) => vec![format!(
            "layers: {}  cell: [{:.2}, {:.2}]",
            t.layers.len(),
            t.cell_size[0],
            t.cell_size[1]
        )],
        Component::Terrain(t) => vec![
            format!(
                "grid: {}x{}  size: [{:.1}, {:.1}]",
                t.width, t.depth, t.size[0], t.size[1]
            ),
            format!("ops: {}  seed: {}", t.ops.len(), t.seed),
        ],
        Component::Animator(a) => vec![
            format!("clip: {}  speed: {:.2}x", a.clip, a.speed),
            format!("loop: {}  autoLocomotion: {}", a.looped, a.auto_locomotion),
        ],
        Component::NavAgent(n) => vec![
            format!("mode: {:?}  speed: {:.2} m/s", n.mode, n.speed),
            format!("radius: {:.2}m  waypoints: {}", n.radius, n.waypoints.len()),
        ],
        Component::Goal(g) => vec![format!("id: {}  order: {:?}", g.id, g.order)],
        Component::Spawn(s) => vec![format!("for: {}", s.for_kind)],
        Component::Trigger(t) => vec![format!("event: {}  once: {}", t.event, t.once)],
        Component::Hud(h) => vec![format!("element: {}  textKey: {:?}", h.element, h.text_key)],
        _ => vec![],
    };
    for line in lines {
        ui.label(RichText::new(line).monospace().color(TEXT_MUTED).size(10.0));
    }
    let _ = ACCENT_DIM;
}
