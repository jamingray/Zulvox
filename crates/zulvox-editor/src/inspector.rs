//! Rich interactive component, scene Environment, and live Graphics Settings inspector tabs.

use std::collections::BTreeMap;

use egui::{Align, Color32, Layout, RichText, ScrollArea, TextEdit, Ui, Vec2};
use zulvox_contract::{
    AdaptiveMusicComponent, AnimatorComponent, AssetKind, AudioAttenuation, AudioBus,
    AudioComponent, AudioZoneComponent, AudioZoneShape, BUILTIN_ASSETS, BehaviorComponent,
    BloomConfig, BoneSocketComponent, CameraBlendCurve, CameraComponent, CameraKind,
    CameraProjection, ColliderComponent, ColliderShape, Component, ControllerComponent,
    ControllerKind, DecalComponent, DeferredConfig, DestructibleComponent, DialogueComponent,
    DofConfig, DxrConfig, FogConfig, FogVolumeComponent, FogVolumeShape, FoliageAreaShape,
    FoliageScatterComponent, ForceVolumeComponent, ForceVolumeKind, ForceVolumeShape,
    GpuParticlePreset, GpuParticlesComponent, GraphicsCapabilities, GraphicsQualityPreset,
    GraphicsSettings, HitboxComponent, HurtboxComponent, IblConfig, IblPreset, InventoryComponent,
    JointComponent, JointKind, Light2dComponent, Light2dKind, LightComponent, LightKind,
    LowLatencyMode, MeshComponent, MotionBlurConfig, MovementSpace, NavCostZoneComponent,
    NavCostZoneShape, NavLinkComponent, NavLinkKind, NavObstacleComponent, NavObstacleShape,
    OceanConfig, OutlineConfig, Parallax2dComponent, PostFxConfig, PostFxVolumeComponent,
    PostFxVolumeShape, PresentMode, RayTracingMode, ReflectionProbeComponent, ReflectionProbeShape,
    ReverbPreset, RigidBodyComponent, RigidBodyKind, RtGiConfig, ScriptComponent,
    SequencerComponent, ShadowConfig, ShadowQuality, SplineComponent, SplineKind,
    SpriteAnimatorComponent, SpriteComponent, SsaoConfig, SsrConfig, StatsComponent,
    StreamVolumeComponent, StreamVolumeShape, TerrainComponent, TrailComponent, TransformDoc,
    UpscalerMode, UpscalerQuality, VehicleComponent, VfxEmitterComponent, VirtualCameraComponent,
    VirtualCameraMode, VirtualGeometryConfig, VolumetricCloudsConfig,
};
use zulvox_render::{load_project_settings, save_project_settings};

use crate::app::{EditorApp, InspectorTab, PendingDialogKind, euler_deg_to_quat};
use crate::theme::{
    ACCENT, ACCENT_DIM, BG_CARD, BG_INPUT, BORDER, FONT_SM, FONT_XS, GREEN, GREEN_BG, RED,
    TEXT_DIM, TEXT_MUTED, TEXT_PRIMARY, card_frame, component_badge, hex_color_row,
    opt_hex_color_row, opt_slider_f32_row, pill, slider_f32_row, slider_u32_row, toolbar_toggle,
    vec3_grid_row,
};

pub const ADDABLE_COMPONENTS: &[&str] = &[
    "mesh",
    "light",
    "camera",
    "script",
    "audio",
    "vfx",
    "gpuParticles",
    "light2d",
    "parallax2d",
    "joint",
    "decal",
    "reflectionProbe",
    "sequencer",
    "audioZone",
    "adaptiveMusic",
    "trail",
    "fogVolume",
    "postFxVolume",
    "behavior",
    "navObstacle",
    "navLink",
    "navCostZone",
    "spline",
    "foliage",
    "dialogue",
    "virtualCamera",
    "boneSocket",
    "streamVolume",
    "spriteAnimator",
    "stats",
    "hitbox",
    "hurtbox",
    "inventory",
    "forceVolume",
    "vehicle",
    "destructible",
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
            alpha_mode: None,
            alpha_cutoff: None,
            opacity: None,
            transmission: None,
            ior: None,
            double_sided: None,
            outline: None,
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
            target_offset: None,
            collision_pullback: None,
            collision_margin: None,
            mouse_sensitivity: None,
            min_pitch_deg: None,
            max_pitch_deg: None,
            orbit_yaw_deg: None,
            orbit_pitch_deg: None,
            lock_cursor: None,
        }),
        "script" => Component::Script(ScriptComponent {
            module: "scripts/main.ts".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        }),
        "audio" => Component::Audio(AudioComponent {
            asset: "audio_default".to_string(),
            spatial: !is_2d,
            looped: false,
            volume: 0.8,
            autoplay: false,
            range: Some(18.0),
            bus: zulvox_contract::AudioBus::Sfx,
            attenuation: zulvox_contract::AudioAttenuation::Linear,
            ref_distance: None,
            rolloff: None,
            loop_start_s: None,
            loop_end_s: None,
            loop_start_sample: None,
            loop_end_sample: None,
            persistent: false,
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
            collision_layer: 1,
            collision_mask: u32::MAX,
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
            turn_speed_deg: None,
            face_movement: None,
            movement_space: None,
            carry_on_moving_platforms: true,
            coyote_time_s: 0.0,
            jump_buffer_s: 0.0,
        }),
        "light2d" => Component::Light2d(Light2dComponent {
            kind: Light2dKind::Point,
            color: "#ffb347".to_string(),
            intensity: 1.8,
            radius: 7.0,
            cone_angle_deg: None,
            direction: None,
            cast_shadows: true,
            shadow_softness: Some(0.1),
            height: Some(1.2),
        }),
        "parallax2d" => Component::Parallax2d(Parallax2dComponent {
            scroll_scale: [0.4, 0.2],
            repeat_size: None,
            autoscroll: None,
            offset: None,
            screen_anchor: None,
            screen_offset_px: None,
        }),
        "joint" => Component::Joint(JointComponent {
            kind: JointKind::Hinge,
            target_entity: String::new(),
            local_anchor_a: [0.0; 3],
            local_anchor_b: [0.0; 3],
            axis: if is_2d { None } else { Some([0.0, 1.0, 0.0]) },
            limits: None,
            motor_target_velocity: None,
            motor_target_position: None,
            motor_stiffness: None,
            motor_damping: None,
            motor_max_force: None,
            rest_length: None,
            stiffness: None,
            damping: None,
            contacts_enabled: false,
            enabled: true,
        }),
        "decal" => Component::Decal(DecalComponent {
            texture: None,
            color: "#ffffff".to_string(),
            opacity: 1.0,
            metallic: None,
            roughness: None,
            normal_angle_fade_deg: 65.0,
            sort_order: 0,
        }),
        "reflectionProbe" => Component::ReflectionProbe(ReflectionProbeComponent {
            shape: ReflectionProbeShape::Box,
            extents: [6.0, 4.0, 6.0],
            radius: 6.0,
            blend_distance: 1.5,
            intensity: 1.0,
            priority: 0,
            preset: IblPreset::Studio,
            tint: None,
            box_projection: true,
            rotation_deg: 0.0,
            resolution: 128,
            enabled: true,
        }),
        "sequencer" => Component::Sequencer(SequencerComponent {
            sequence: String::new(),
            playing: true,
            looped: false,
            speed: 1.0,
            start_time_s: 0.0,
        }),
        "audioZone" => Component::AudioZone(AudioZoneComponent::default()),
        "adaptiveMusic" => Component::AdaptiveMusic(AdaptiveMusicComponent::default()),
        "trail" => Component::Trail(TrailComponent::default()),
        "fogVolume" => Component::FogVolume(FogVolumeComponent::default()),
        "behavior" => Component::Behavior(BehaviorComponent::default()),
        "navObstacle" => Component::NavObstacle(NavObstacleComponent::default()),
        "navLink" => Component::NavLink(NavLinkComponent::default()),
        "navCostZone" => Component::NavCostZone(NavCostZoneComponent::default()),
        "spline" => Component::Spline(SplineComponent::default()),
        "foliage" => Component::Foliage(FoliageScatterComponent::default()),
        "dialogue" => Component::Dialogue(DialogueComponent::default()),
        "virtualCamera" => Component::VirtualCamera(VirtualCameraComponent::default()),
        "boneSocket" => Component::BoneSocket(BoneSocketComponent::default()),
        "streamVolume" => Component::StreamVolume(StreamVolumeComponent::default()),
        "spriteAnimator" => Component::SpriteAnimator(SpriteAnimatorComponent::default()),
        "stats" => Component::Stats(StatsComponent::default()),
        "hitbox" => Component::Hitbox(HitboxComponent::default()),
        "hurtbox" => Component::Hurtbox(HurtboxComponent::default()),
        "inventory" => Component::Inventory(InventoryComponent::default()),
        "forceVolume" => Component::ForceVolume(ForceVolumeComponent::default()),
        "vehicle" => Component::Vehicle(VehicleComponent::default()),
        "destructible" => Component::Destructible(DestructibleComponent::default()),
        "gpuParticles" => Component::GpuParticles(GpuParticlesComponent::default()),
        "postFxVolume" => Component::PostFxVolume(PostFxVolumeComponent::default()),
        _ => Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#38bdf8".to_string()),
            ..SpriteComponent::default()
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
                    .size(FONT_SM),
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
        let mut material_assets: Vec<String> = Vec::new();
        let mut behavior_assets: Vec<String> = Vec::new();
        let mut dialogue_assets: Vec<String> = Vec::new();
        let mut shader_assets: Vec<(String, String)> = Vec::new();
        for (k, decl) in &self.scene_doc.assets {
            match decl.kind {
                AssetKind::Mesh => mesh_assets.push(k.clone()),
                AssetKind::Texture => tex_assets.push(k.clone()),
                AssetKind::Material => material_assets.push(k.clone()),
                AssetKind::Behavior => behavior_assets.push(k.clone()),
                AssetKind::Dialogue => dialogue_assets.push(k.clone()),
                AssetKind::Shader => shader_assets.push((k.clone(), decl.path.clone())),
                _ => {}
            }
        }
        let mut spline_entities: Vec<String> = self
            .scene_doc
            .entities
            .iter()
            .filter(|e| e.components.contains_key("spline"))
            .map(|e| e.id.clone())
            .collect();
        mesh_assets.sort();
        tex_assets.sort();
        material_assets.sort();
        behavior_assets.sort();
        dialogue_assets.sort();
        spline_entities.sort();
        shader_assets.sort_by(|a, b| a.0.cmp(&b.0));
        let live_dlg_node = self.world.dialogue_state.active_node.clone();
        let live_dlg_flags_len = self.world.dialogue_state.flags.len();
        let live_bt_running = ent_snapshot
            .behavior_state
            .as_ref()
            .and_then(|s| s.running_node.clone());
        let live_bt_bb_len = ent_snapshot
            .behavior_state
            .as_ref()
            .map(|s| s.blackboard.len())
            .unwrap_or(0);

        let mut pending_commit: Option<(String, Component)> = None;
        let mut pending_remove: Option<String> = None;
        let mut pending_open_code: Option<String> = None;
        let mut pending_save_prefab = false;
        let mut pending_rename: Option<String> = None;
        let mut pending_import_target: Option<&'static str> = None;

        ScrollArea::vertical()
            .id_salt("entity_inspector_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                // Header card with inline editable name & visibility.
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        let name_resp = ui.add(
                            TextEdit::singleline(&mut self.name_draft)
                                .desired_width((ui.available_width() - 56.0).max(110.0)),
                        );
                        if name_resp.lost_focus()
                            && ui.input(|i| i.key_pressed(egui::Key::Enter))
                            && self.name_draft.trim() != ent_snapshot.name
                            && !self.name_draft.trim().is_empty()
                        {
                            pending_rename = Some(self.name_draft.trim().to_string());
                        }
                        if self.name_draft.trim() != ent_snapshot.name
                            && !self.name_draft.trim().is_empty()
                            && ui
                                .small_button(RichText::new("Set").color(ACCENT).size(FONT_XS))
                                .clicked()
                        {
                            pending_rename = Some(self.name_draft.trim().to_string());
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let mut vis = ent_snapshot.visible;
                            if ui.checkbox(&mut vis, "Vis").changed()
                                && let Some(e) = self.world.entities.get_mut(&sel_id)
                            {
                                e.visible = vis;
                            }
                            let mut pers = ent_snapshot.persistent;
                            if ui.checkbox(&mut pers, "Persistent").changed()
                                && let Some(e) = self.world.entities.get_mut(&sel_id)
                            {
                                e.persistent = pers;
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("id: {}", ent_snapshot.id))
                                .monospace()
                                .color(ACCENT)
                                .size(FONT_XS),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button(
                                    RichText::new("Save Prefab").color(ACCENT).size(FONT_XS),
                                )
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
                let mut reset_transform = false;
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("TRANSFORM")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_XS),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .small_button(
                                    RichText::new("Commit").color(Color32::WHITE).size(FONT_XS),
                                )
                                .clicked()
                            {
                                commit_transform = true;
                            }
                            if ui
                                .small_button(
                                    RichText::new("Reset").color(TEXT_MUTED).size(FONT_XS),
                                )
                                .on_hover_text("Reset local transform to origin/identity")
                                .clicked()
                            {
                                reset_transform = true;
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

                if reset_transform {
                    self.pos_draft = [0.0, 0.0, 0.0];
                    self.rot_deg_draft = [0.0, 0.0, 0.0];
                    self.scale_draft = [1.0, 1.0, 1.0];
                    transform_changed = true;
                }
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

                // Collapsible interactive component cards.
                let comp_keys: Vec<String> = ent_snapshot.components.keys().cloned().collect();
                for key in comp_keys {
                    let Some(orig_comp) = ent_snapshot.components.get(&key).cloned() else {
                        continue;
                    };
                    let mut edited = orig_comp.clone();
                    let mut live_changed = false;
                    let mut commit_comp = false;
                    let mut remove_comp = false;
                    let mut reset_comp = false;
                    let (badge, col) = component_badge(&key);
                    let collapsed = self.collapsed_components.contains(&key);

                    card_frame(ui, |ui| {
                        ui.horizontal(|ui| {
                            let arrow = if collapsed { ">" } else { "v" };
                            if ui
                                .small_button(
                                    RichText::new(arrow)
                                        .monospace()
                                        .color(TEXT_MUTED)
                                        .size(FONT_XS),
                                )
                                .clicked()
                            {
                                if collapsed {
                                    self.collapsed_components.remove(&key);
                                } else {
                                    self.collapsed_components.insert(key.clone());
                                }
                            }
                            let bg = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 36);
                            pill(ui, badge, bg, col, col);
                            ui.label(
                                RichText::new(&key)
                                    .color(TEXT_PRIMARY)
                                    .strong()
                                    .size(FONT_SM),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .small_button(RichText::new("X").color(RED).size(FONT_XS))
                                    .on_hover_text("Remove component")
                                    .clicked()
                                {
                                    remove_comp = true;
                                }
                                if is_editable_component(&edited) {
                                    if ui
                                        .small_button(
                                            RichText::new("Commit")
                                                .color(Color32::WHITE)
                                                .size(FONT_XS),
                                        )
                                        .clicked()
                                    {
                                        commit_comp = true;
                                    }
                                    if ui
                                        .small_button(
                                            RichText::new("Reset").color(TEXT_MUTED).size(FONT_XS),
                                        )
                                        .on_hover_text("Reset component to defaults")
                                        .clicked()
                                    {
                                        reset_comp = true;
                                    }
                                }
                            });
                        });
                        if !collapsed {
                            ui.add_space(3.0);
                            match &mut edited {
                                Component::Mesh(m) => {
                                    live_changed |= draw_mesh_editor(
                                        ui,
                                        &sel_id,
                                        m,
                                        &mesh_assets,
                                        &material_assets,
                                        &tex_assets,
                                        &shader_assets,
                                        &mut pending_open_code,
                                        &mut pending_import_target,
                                    );
                                }
                                Component::Light(l) => {
                                    live_changed |= draw_light_editor(ui, &sel_id, l)
                                }
                                Component::Camera(c) => {
                                    live_changed |= draw_camera_editor(ui, &sel_id, c);
                                }
                                Component::Script(s) => {
                                    live_changed |= draw_script_editor(
                                        ui,
                                        s,
                                        &mut pending_open_code,
                                        &mut pending_import_target,
                                    );
                                }
                                Component::Audio(a) => {
                                    live_changed |= draw_audio_editor(
                                        ui,
                                        &sel_id,
                                        a,
                                        &mut pending_import_target,
                                    )
                                }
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
                                Component::Sprite(s) => {
                                    live_changed |= draw_sprite_editor(ui, s, &tex_assets);
                                }
                                Component::Light2d(l) => {
                                    live_changed |= draw_light2d_editor(ui, &sel_id, l);
                                }
                                Component::Parallax2d(p) => {
                                    live_changed |= draw_parallax2d_editor(ui, p);
                                }
                                Component::Joint(j) => {
                                    live_changed |= draw_joint_editor(ui, &sel_id, j);
                                }
                                Component::Decal(d) => {
                                    live_changed |= draw_decal_editor(ui, d, &tex_assets);
                                }
                                Component::ReflectionProbe(rp) => {
                                    live_changed |= draw_reflection_probe_editor(ui, &sel_id, rp);
                                }
                                Component::Sequencer(seq) => {
                                    live_changed |= draw_sequencer_editor(ui, &sel_id, seq);
                                }
                                Component::Animator(a) => {
                                    live_changed |= draw_animator_editor(ui, &sel_id, a);
                                }
                                Component::AudioZone(az) => {
                                    live_changed |= draw_audio_zone_editor(ui, &sel_id, az);
                                }
                                Component::AdaptiveMusic(am) => {
                                    live_changed |= draw_adaptive_music_editor(ui, &sel_id, am);
                                }
                                Component::Trail(t) => {
                                    live_changed |= draw_trail_editor(ui, t);
                                }
                                Component::FogVolume(fv) => {
                                    live_changed |= draw_fog_volume_editor(ui, &sel_id, fv);
                                }
                                Component::Behavior(b) => {
                                    live_changed |= draw_behavior_editor(
                                        ui,
                                        &sel_id,
                                        b,
                                        &behavior_assets,
                                        live_bt_running.as_deref(),
                                        live_bt_bb_len,
                                    );
                                }
                                Component::NavObstacle(o) => {
                                    live_changed |= draw_nav_obstacle_editor(ui, &sel_id, o);
                                }
                                Component::NavLink(l) => {
                                    live_changed |= draw_nav_link_editor(ui, &sel_id, l);
                                }
                                Component::NavCostZone(z) => {
                                    live_changed |= draw_nav_cost_zone_editor(ui, &sel_id, z);
                                }
                                Component::Spline(sp) => {
                                    live_changed |= draw_spline_editor(ui, &sel_id, sp);
                                }
                                Component::Foliage(f) => {
                                    live_changed |= draw_foliage_editor(
                                        ui,
                                        &sel_id,
                                        f,
                                        &mesh_assets,
                                        &material_assets,
                                        &spline_entities,
                                    );
                                }
                                Component::Dialogue(d) => {
                                    live_changed |= draw_dialogue_editor(
                                        ui,
                                        &sel_id,
                                        d,
                                        &dialogue_assets,
                                        live_dlg_node.as_deref(),
                                        live_dlg_flags_len,
                                    );
                                }
                                Component::VirtualCamera(vc) => {
                                    live_changed |= draw_virtual_camera_editor(
                                        ui,
                                        &sel_id,
                                        vc,
                                        &spline_entities,
                                    );
                                }
                                Component::BoneSocket(bs) => {
                                    live_changed |= draw_bone_socket_editor(ui, &sel_id, bs);
                                }
                                Component::StreamVolume(sv) => {
                                    live_changed |= draw_stream_volume_editor(ui, &sel_id, sv);
                                }
                                Component::SpriteAnimator(sa) => {
                                    live_changed |= draw_sprite_animator_editor(ui, &sel_id, sa);
                                }
                                Component::Stats(st) => {
                                    live_changed |= draw_stats_editor(ui, st);
                                }
                                Component::Hitbox(hb) => {
                                    live_changed |= draw_hitbox_editor(ui, hb);
                                }
                                Component::Hurtbox(hb) => {
                                    live_changed |= draw_hurtbox_editor(ui, hb);
                                }
                                Component::Inventory(inv) => {
                                    live_changed |= draw_inventory_editor(ui, inv);
                                }
                                Component::ForceVolume(fv) => {
                                    live_changed |= draw_force_volume_editor(ui, fv);
                                }
                                Component::Vehicle(veh) => {
                                    live_changed |= draw_vehicle_editor(ui, veh);
                                }
                                Component::Destructible(dest) => {
                                    live_changed |= draw_destructible_editor(ui, dest);
                                }
                                Component::GpuParticles(gp) => {
                                    live_changed |= draw_gpu_particles_editor(ui, &sel_id, gp);
                                }
                                Component::PostFxVolume(pv) => {
                                    live_changed |= draw_postfx_volume_editor(ui, &sel_id, pv);
                                }
                                Component::Terrain(tc) => {
                                    live_changed |= draw_terrain_editor(ui, tc);
                                }
                                other => render_readonly_component_summary(ui, other),
                            }
                        }
                    });

                    if reset_comp {
                        edited = default_component_for_key(&key, self.is_2d);
                        live_changed = true;
                        commit_comp = true;
                    }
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

                // Searchable + Add Component card.
                card_frame(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("+ ADD COMPONENT")
                                .color(ACCENT)
                                .strong()
                                .size(FONT_XS),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if toolbar_toggle(
                                ui,
                                if self.add_component_popup_open {
                                    "Hide"
                                } else {
                                    "Browse"
                                },
                                self.add_component_popup_open,
                                ACCENT,
                            ) {
                                self.add_component_popup_open = !self.add_component_popup_open;
                            }
                        });
                    });
                    if self.add_component_popup_open {
                        ui.add_space(3.0);
                        ui.add(
                            TextEdit::singleline(&mut self.add_component_filter)
                                .hint_text("Search component...")
                                .desired_width(f32::INFINITY),
                        );
                        ui.add_space(3.0);
                        let q = self.add_component_filter.trim().to_ascii_lowercase();
                        ui.horizontal_wrapped(|ui| {
                            for &k in ADDABLE_COMPONENTS {
                                if !q.is_empty() && !k.contains(&q) {
                                    continue;
                                }
                                let (badge, col) = component_badge(k);
                                if ui
                                    .button(
                                        RichText::new(format!("{badge} {k}"))
                                            .color(col)
                                            .size(FONT_XS),
                                    )
                                    .clicked()
                                {
                                    let comp = default_component_for_key(k, self.is_2d);
                                    pending_commit = Some((k.to_string(), comp));
                                    self.add_component_popup_open = false;
                                }
                            }
                        });
                    } else {
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("zulvox_add_component_combo")
                                .selected_text(RichText::new(&self.add_component_key).size(FONT_SM))
                                .width(115.0)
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
                                .button(RichText::new("+ Add").color(ACCENT).size(FONT_SM))
                                .clicked()
                            {
                                let k = self.add_component_key.clone();
                                let comp = default_component_for_key(&k, self.is_2d);
                                pending_commit = Some((k, comp));
                            }
                        });
                    }
                });
            });

        if pending_save_prefab {
            self.save_selected_as_prefab();
        }
        if let Some(new_name) = pending_rename {
            let _ = self.rename_entity(&sel_id, &new_name);
        }
        if let Some(target_comp) = pending_import_target {
            self.request_dialog(PendingDialogKind::ImportAsset {
                entity_id: Some(sel_id.clone()),
                target_comp: Some(target_comp),
            });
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
            ui.label(
                RichText::new(dirty_lbl)
                    .color(ACCENT)
                    .strong()
                    .size(FONT_SM),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .button(RichText::new("Reset").color(TEXT_MUTED).size(FONT_XS))
                    .clicked()
                {
                    reset_env = true;
                }
                if ui
                    .button(
                        RichText::new("Commit Env")
                            .color(Color32::WHITE)
                            .size(FONT_XS),
                    )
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
                                ui.label(
                                    RichText::new("Resolution").color(TEXT_MUTED).size(FONT_SM),
                                );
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
                                ui.label(RichText::new("Preset").color(TEXT_MUTED).size(FONT_SM));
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
                                ui.label(RichText::new("Mode").color(TEXT_MUTED).size(FONT_SM));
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
                            .size(FONT_XS),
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
                            .size(FONT_XS),
                    );
                    if self.graphics_override.is_none() {
                        ui.label(
                            RichText::new("Scene defaults active (edit to override)")
                                .color(TEXT_DIM)
                                .size(FONT_XS),
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Ray Tracing").color(TEXT_MUTED).size(FONT_SM));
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
                        ui.label(RichText::new("Upscaler").color(TEXT_MUTED).size(FONT_SM));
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
                        ui.label(RichText::new("Up. Quality").color(TEXT_MUTED).size(FONT_SM));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if settings.render_width.is_some() && settings.render_height.is_some() {
                                ui.label(
                                    RichText::new("N/A (Fixed Res)")
                                        .color(TEXT_DIM)
                                        .size(FONT_XS),
                                );
                            } else if settings.upscaler == UpscalerMode::Off {
                                ui.label(RichText::new("N/A").color(TEXT_DIM).size(FONT_XS));
                            } else {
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
                                                settings.quality_preset =
                                                    GraphicsQualityPreset::Custom;
                                                changed = true;
                                            }
                                        }
                                    });
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Shadows").color(TEXT_MUTED).size(FONT_SM));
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
                        ui.label(RichText::new("Reflex / LL").color(TEXT_MUTED).size(FONT_SM));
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
                        ui.label(RichText::new("Present").color(TEXT_MUTED).size(FONT_SM));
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
                                    .size(FONT_SM),
                            )
                            .clicked()
                        {
                            save_disk = true;
                        }
                        if ui
                            .button(
                                RichText::new("Reset to Scene")
                                    .color(TEXT_MUTED)
                                    .size(FONT_SM),
                            )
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
                            .size(FONT_XS),
                    );
                    if let Some(ref caps) = self.cached_caps {
                        draw_caps_rows(ui, caps);
                    } else {
                        ui.label(
                            RichText::new("Initializing GPU adapter probe...")
                                .color(TEXT_MUTED)
                                .size(FONT_XS),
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
        if save_disk && let Some(ws) = self.workspace.as_ref() {
            let mut doc = load_project_settings(Some(ws.root()));
            doc.graphics = Some(
                self.graphics_override
                    .clone()
                    .unwrap_or_else(|| GraphicsSettings::from_preset(GraphicsQualityPreset::High)),
            );
            match save_project_settings(Some(ws.root()), &doc) {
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
            .size(FONT_XS),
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
                .size(FONT_XS),
        );
    }
    for note in &caps.notes {
        ui.label(RichText::new(note).color(TEXT_DIM).size(FONT_XS));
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
            | Component::Light2d(_)
            | Component::Parallax2d(_)
            | Component::Joint(_)
            | Component::Decal(_)
            | Component::ReflectionProbe(_)
            | Component::Sequencer(_)
            | Component::Animator(_)
            | Component::AudioZone(_)
            | Component::AdaptiveMusic(_)
            | Component::Trail(_)
            | Component::FogVolume(_)
            | Component::Behavior(_)
            | Component::NavObstacle(_)
            | Component::NavLink(_)
            | Component::NavCostZone(_)
            | Component::Spline(_)
            | Component::Foliage(_)
            | Component::Dialogue(_)
            | Component::VirtualCamera(_)
            | Component::BoneSocket(_)
            | Component::StreamVolume(_)
            | Component::SpriteAnimator(_)
            | Component::Stats(_)
            | Component::Hitbox(_)
            | Component::Hurtbox(_)
            | Component::Inventory(_)
            | Component::ForceVolume(_)
            | Component::Vehicle(_)
            | Component::Destructible(_)
            | Component::GpuParticles(_)
            | Component::PostFxVolume(_)
            | Component::Terrain(_)
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_mesh_editor(
    ui: &mut Ui,
    sel_id: &str,
    m: &mut MeshComponent,
    mesh_assets: &[String],
    material_assets: &[String],
    tex_assets: &[String],
    shader_assets: &[(String, String)],
    pending_open_code: &mut Option<String>,
    pending_import_target: &mut Option<&'static str>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Asset").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui
                .small_button(RichText::new("Import...").color(ACCENT).size(FONT_XS))
                .on_hover_text("Import mesh via native file picker")
                .clicked()
            {
                *pending_import_target = Some("mesh");
            }
            egui::ComboBox::from_id_salt(("mesh_asset", sel_id))
                .selected_text(RichText::new(&m.asset).monospace().size(FONT_XS))
                .width(106.0)
                .show_ui(ui, |ui| {
                    for a in mesh_assets {
                        changed |= ui.selectable_value(&mut m.asset, a.clone(), a).changed();
                    }
                });
        });
    });
    changed |= opt_asset_combo(
        ui,
        ("mesh_material", sel_id),
        "Material",
        &mut m.material,
        material_assets,
    );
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
    changed |= draw_outline_editor(ui, ("mesh_outline", sel_id), &mut m.outline);

    egui::CollapsingHeader::new(RichText::new("PBR Maps").color(TEXT_MUTED).size(FONT_XS))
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
        ui.label(RichText::new("Shader").color(TEXT_MUTED).size(FONT_XS));
        let cur = m.shader.as_deref().unwrap_or("(Standard PBR)");
        egui::ComboBox::from_id_salt(("mesh_shader", sel_id))
            .selected_text(RichText::new(cur).monospace().size(FONT_XS))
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
                .small_button(RichText::new("Edit").color(ACCENT).size(FONT_XS))
                .clicked()
        {
            *pending_open_code = Some(path.clone());
        }
    });

    if !m.shader_params.is_empty() {
        egui::CollapsingHeader::new(
            RichText::new("Shader Params")
                .color(TEXT_MUTED)
                .size(FONT_XS),
        )
        .id_salt(("mesh_sh_params", sel_id))
        .default_open(false)
        .show(ui, |ui| {
            for (pname, vals) in &mut m.shader_params {
                ui.label(
                    RichText::new(pname)
                        .monospace()
                        .color(TEXT_DIM)
                        .size(FONT_XS),
                );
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
        ui.label(RichText::new(label).color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let cur = slot.as_deref().unwrap_or("(none)");
            egui::ComboBox::from_id_salt(salt)
                .selected_text(RichText::new(cur).monospace().size(FONT_XS))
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
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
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
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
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
    ui.horizontal(|ui| {
        ui.label(RichText::new("Target").color(TEXT_MUTED).size(FONT_XS));
        let mut tgt = c.target.clone().unwrap_or_default();
        if ui
            .add(
                TextEdit::singleline(&mut tgt)
                    .hint_text("entity id (e.g. player)")
                    .desired_width(136.0),
            )
            .changed()
        {
            c.target = (!tgt.trim().is_empty()).then(|| tgt.trim().to_string());
            changed = true;
        }
    });
    changed |= opt_slider_f32_row(ui, "Distance", &mut c.distance, 6.0, 0.5..=40.0);
    changed |= opt_slider_f32_row(ui, "FOV", &mut c.fov, 55.0, 20.0..=110.0);
    changed |= opt_slider_f32_row(ui, "Ortho Size", &mut c.ortho_size, 12.0, 2.0..=60.0);
    changed |= opt_slider_f32_row(ui, "Near", &mut c.near, 0.1, 0.01..=5.0);
    changed |= opt_slider_f32_row(ui, "Far", &mut c.far, 150.0, 10.0..=1000.0);
    changed |= draw_player_index_row(ui, ("cam_pidx", sel_id), &mut c.player_index);

    egui::CollapsingHeader::new(
        RichText::new("Controls & Orbit")
            .color(TEXT_MUTED)
            .size(FONT_XS),
    )
    .id_salt(("cam_controls", sel_id))
    .default_open(matches!(
        c.kind,
        CameraKind::FirstPerson | CameraKind::ThirdPerson | CameraKind::Orbit
    ))
    .show(ui, |ui| {
        let mut pb = c.collision_pullback.unwrap_or(true);
        if ui.checkbox(&mut pb, "Spring-Arm Pullback").changed() {
            c.collision_pullback = Some(pb);
            changed = true;
        }
        let mut lock = c.lock_cursor.unwrap_or(c.kind == CameraKind::FirstPerson);
        if ui.checkbox(&mut lock, "Lock Cursor in Play").changed() {
            c.lock_cursor = Some(lock);
            changed = true;
        }
        changed |= opt_slider_f32_row(
            ui,
            "Mouse Sens.",
            &mut c.mouse_sensitivity,
            0.15,
            0.02..=1.5,
        );
        changed |= opt_slider_f32_row(ui, "Min Pitch", &mut c.min_pitch_deg, -55.0, -89.0..=0.0);
        changed |= opt_slider_f32_row(ui, "Max Pitch", &mut c.max_pitch_deg, 75.0, 0.0..=89.0);
        changed |= opt_slider_f32_row(ui, "Orbit Yaw", &mut c.orbit_yaw_deg, 0.0, -180.0..=180.0);
        changed |= opt_slider_f32_row(
            ui,
            "Orbit Pitch",
            &mut c.orbit_pitch_deg,
            22.0,
            -80.0..=80.0,
        );
        let mut off_on = c.target_offset.is_some();
        if ui.checkbox(&mut off_on, "Target Offset").changed() {
            c.target_offset = off_on.then_some([0.0, 1.4, 0.0]);
            changed = true;
        }
        if let Some(ref mut off) = c.target_offset {
            egui::Grid::new(("cam_target_off", sel_id))
                .num_columns(4)
                .spacing(Vec2::new(3.0, 3.0))
                .show(ui, |ui| {
                    changed |= vec3_grid_row(ui, "Offset", off, 0.05);
                });
        }
    });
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
        ui.label(RichText::new("Player Slot").color(TEXT_MUTED).size(FONT_XS));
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
    pending_import_target: &mut Option<&'static str>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Module").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut s.module).desired_width(105.0))
            .changed();
        if ui
            .small_button(RichText::new("Edit").color(ACCENT).size(FONT_XS))
            .clicked()
        {
            *pending_open_code = Some(s.module.clone());
        }
        if ui
            .small_button(RichText::new("Import...").color(ACCENT).size(FONT_XS))
            .clicked()
        {
            *pending_import_target = Some("script");
        }
    });
    if !s.props.is_empty() {
        ui.label(
            RichText::new(format!("props: {} entries", s.props.len()))
                .monospace()
                .color(TEXT_DIM)
                .size(FONT_XS),
        );
    }
    changed
}

fn draw_audio_editor(
    ui: &mut Ui,
    sel_id: &str,
    a: &mut AudioComponent,
    pending_import_target: &mut Option<&'static str>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Asset").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut a.asset).desired_width(115.0))
            .changed();
        if ui
            .small_button(RichText::new("Import...").color(ACCENT).size(FONT_XS))
            .clicked()
        {
            *pending_import_target = Some("audio");
        }
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Bus").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("audio_bus", sel_id))
                .selected_text(format!("{:?}", a.bus))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for b in [
                        AudioBus::Master,
                        AudioBus::Music,
                        AudioBus::Sfx,
                        AudioBus::Ambient,
                        AudioBus::Ui,
                    ] {
                        changed |= ui
                            .selectable_value(&mut a.bus, b, format!("{b:?}"))
                            .changed();
                    }
                });
        });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Attenuation").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("audio_atten", sel_id))
                .selected_text(format!("{:?}", a.attenuation))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for m in [
                        AudioAttenuation::Linear,
                        AudioAttenuation::Inverse,
                        AudioAttenuation::Exponential,
                    ] {
                        changed |= ui
                            .selectable_value(&mut a.attenuation, m, format!("{m:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= slider_f32_row(ui, "Volume", &mut a.volume, 0.0..=1.5);
    changed |= opt_slider_f32_row(ui, "Range", &mut a.range, 18.0, 1.0..=100.0);
    changed |= opt_slider_f32_row(ui, "Ref Dist.", &mut a.ref_distance, 1.0, 0.1..=50.0);
    changed |= opt_slider_f32_row(ui, "Rolloff", &mut a.rolloff, 1.0, 0.0..=8.0);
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
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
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
    changed |= opt_slider_f32_row(
        ui,
        "Turn deg/s",
        &mut c.turn_speed_deg,
        720.0,
        60.0..=1440.0,
    );
    ui.horizontal(|ui| {
        ui.label(RichText::new("Move Space").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let ms = c.movement_space.unwrap_or(MovementSpace::Auto);
            egui::ComboBox::from_id_salt(("ctrl_mspace", sel_id))
                .selected_text(format!("{ms:?}"))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for sp in [
                        MovementSpace::Auto,
                        MovementSpace::CameraRelative,
                        MovementSpace::World,
                    ] {
                        if ui.selectable_label(ms == sp, format!("{sp:?}")).clicked() {
                            c.movement_space = Some(sp);
                            changed = true;
                        }
                    }
                });
        });
    });
    ui.horizontal(|ui| {
        let mut face = c.face_movement.unwrap_or(true);
        if ui.checkbox(&mut face, "Face Movement").changed() {
            c.face_movement = Some(face);
            changed = true;
        }
    });
    changed |= ui
        .checkbox(
            &mut c.carry_on_moving_platforms,
            "Carry on Moving Platforms",
        )
        .changed();
    changed |= slider_f32_row(ui, "Coyote Time (s)", &mut c.coyote_time_s, 0.0..=0.5);
    changed |= slider_f32_row(ui, "Jump Buffer (s)", &mut c.jump_buffer_s, 0.0..=0.5);
    changed |= draw_player_index_row(ui, ("ctrl_pidx", sel_id), &mut c.player_index);
    changed
}

fn draw_sequencer_editor(ui: &mut Ui, sel_id: &str, s: &mut SequencerComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sequence").color(TEXT_MUTED).size(FONT_XS));
        let resp = ui.add(
            TextEdit::singleline(&mut s.sequence)
                .id(egui::Id::unique(("seq_asset", sel_id)))
                .hint_text("asset key (e.g. skylift_seq)")
                .desired_width(145.0),
        );
        changed |= resp.changed();
    });
    changed |= ui.checkbox(&mut s.playing, "Playing").changed();
    changed |= ui.checkbox(&mut s.looped, "Looped").changed();
    changed |= slider_f32_row(ui, "Speed", &mut s.speed, -4.0..=4.0);
    changed |= slider_f32_row(ui, "Start s", &mut s.start_time_s, 0.0..=60.0);
    changed
}

fn draw_rigidbody_editor(ui: &mut Ui, sel_id: &str, r: &mut RigidBodyComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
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
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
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
    ui.horizontal(|ui| {
        ui.label(RichText::new("Layer").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add_sized(
                Vec2::new(62.0, 18.0),
                egui::DragValue::new(&mut c.collision_layer).range(1..=u32::MAX),
            )
            .changed();
        ui.label(
            RichText::new(format!("0x{:X}", c.collision_layer))
                .monospace()
                .color(TEXT_DIM)
                .size(FONT_XS),
        );
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Mask").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add_sized(
                Vec2::new(72.0, 18.0),
                egui::DragValue::new(&mut c.collision_mask),
            )
            .changed();
        ui.label(
            RichText::new(format!("0x{:X}", c.collision_mask))
                .monospace()
                .color(TEXT_DIM)
                .size(FONT_XS),
        );
    });
    changed
}

fn draw_sprite_editor(ui: &mut Ui, s: &mut SpriteComponent, tex_assets: &[String]) -> bool {
    let mut changed = false;
    changed |= opt_hex_color_row(ui, "Color", &mut s.color, "#ffffff");
    changed |= slider_f32_row(ui, "Opacity", &mut s.opacity, 0.0..=1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Size").color(TEXT_MUTED).size(FONT_XS));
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
        ui.label(RichText::new("Normal Map").color(TEXT_MUTED).size(FONT_XS));
        let cur = s.normal_map.as_deref().unwrap_or("(none)").to_string();
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt("sprite_normal_map_combo")
                .selected_text(cur)
                .width(120.0)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(s.normal_map.is_none(), "(none)")
                        .clicked()
                    {
                        s.normal_map = None;
                        changed = true;
                    }
                    for key in tex_assets {
                        if ui
                            .selectable_label(s.normal_map.as_deref() == Some(key.as_str()), key)
                            .clicked()
                        {
                            s.normal_map = Some(key.clone());
                            changed = true;
                        }
                    }
                });
        });
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut s.flip_x, "Flip X").changed();
        changed |= ui.checkbox(&mut s.flip_y, "Flip Y").changed();
        changed |= ui.checkbox(&mut s.visible, "Visible").changed();
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut s.lit, "Lit 2D").changed();
        changed |= ui.checkbox(&mut s.occluder, "Occluder").changed();
    });
    changed |= draw_outline_editor(ui, ("sprite_outline", "sel"), &mut s.outline);
    changed
}

fn draw_light2d_editor(ui: &mut Ui, sel_id: &str, l: &mut Light2dComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("light2d_kind", sel_id))
                .selected_text(format!("{:?}", l.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [
                        Light2dKind::Point,
                        Light2dKind::Spot,
                        Light2dKind::Directional,
                    ] {
                        changed |= ui
                            .selectable_value(&mut l.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= hex_color_row(ui, "Color", &mut l.color);
    changed |= slider_f32_row(ui, "Intensity", &mut l.intensity, 0.0..=8.0);
    if l.kind != Light2dKind::Directional {
        changed |= slider_f32_row(ui, "Radius", &mut l.radius, 0.2..=40.0);
    }
    if l.kind == Light2dKind::Spot {
        changed |= opt_slider_f32_row(ui, "Cone°", &mut l.cone_angle_deg, 60.0, 5.0..=360.0);
    }
    changed |= opt_slider_f32_row(ui, "Height", &mut l.height, 1.2, 0.0..=10.0);
    changed |= ui
        .checkbox(&mut l.cast_shadows, "Cast 2D Shadows")
        .changed();
    if l.cast_shadows {
        changed |= opt_slider_f32_row(ui, "Softness", &mut l.shadow_softness, 0.1, 0.0..=1.5);
    }
    changed
}

fn draw_parallax2d_editor(ui: &mut Ui, p: &mut Parallax2dComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Scroll Scale")
                .color(TEXT_MUTED)
                .size(FONT_XS),
        );
        changed |= ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut p.scroll_scale[0])
                    .speed(0.05)
                    .max_decimals(2),
            )
            .changed();
        changed |= ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut p.scroll_scale[1])
                    .speed(0.05)
                    .max_decimals(2),
            )
            .changed();
    });
    let mut rep = p.repeat_size.unwrap_or([0.0, 0.0]);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Repeat Size").color(TEXT_MUTED).size(FONT_XS));
        let r0 = ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut rep[0])
                    .speed(0.5)
                    .range(0.0..=200.0)
                    .max_decimals(2),
            )
            .changed();
        let r1 = ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut rep[1])
                    .speed(0.5)
                    .range(0.0..=200.0)
                    .max_decimals(2),
            )
            .changed();
        if r0 || r1 {
            p.repeat_size = if rep[0] > 0.0 || rep[1] > 0.0 {
                Some(rep)
            } else {
                None
            };
            changed = true;
        }
    });
    let mut auto = p.autoscroll.unwrap_or([0.0, 0.0]);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Autoscroll").color(TEXT_MUTED).size(FONT_XS));
        let a0 = ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut auto[0])
                    .speed(0.05)
                    .max_decimals(2),
            )
            .changed();
        let a1 = ui
            .add_sized(
                Vec2::new(50.0, 18.0),
                egui::DragValue::new(&mut auto[1])
                    .speed(0.05)
                    .max_decimals(2),
            )
            .changed();
        if a0 || a1 {
            p.autoscroll = if auto[0].abs() > 1e-4 || auto[1].abs() > 1e-4 {
                Some(auto)
            } else {
                None
            };
            changed = true;
        }
    });
    changed
}

fn draw_joint_editor(ui: &mut Ui, sel_id: &str, j: &mut JointComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("joint_kind", sel_id))
                .selected_text(format!("{:?}", j.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [
                        JointKind::Fixed,
                        JointKind::Hinge,
                        JointKind::Slider,
                        JointKind::Spring,
                    ] {
                        changed |= ui
                            .selectable_value(&mut j.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Target").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut j.target_entity).desired_width(120.0))
            .changed();
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut j.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut j.contacts_enabled, "Contacts").changed();
    });
    changed |= vec3_grid_row(ui, "Anchor A", &mut j.local_anchor_a, 0.05);
    changed |= vec3_grid_row(ui, "Anchor B", &mut j.local_anchor_b, 0.05);
    if matches!(j.kind, JointKind::Hinge | JointKind::Slider) {
        let mut ax = j.axis.unwrap_or(if j.kind == JointKind::Hinge {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        });
        if vec3_grid_row(ui, "Axis", &mut ax, 0.05) {
            j.axis = Some(ax);
            changed = true;
        }
        changed |= opt_slider_f32_row(
            ui,
            "Motor Vel",
            &mut j.motor_target_velocity,
            0.0,
            -20.0..=20.0,
        );
        changed |= opt_slider_f32_row(
            ui,
            "Motor Pos",
            &mut j.motor_target_position,
            0.0,
            -std::f32::consts::PI..=std::f32::consts::PI,
        );
        changed |= opt_slider_f32_row(ui, "Max Force", &mut j.motor_max_force, 50.0, 0.0..=500.0);
    }
    if j.kind == JointKind::Spring {
        changed |= opt_slider_f32_row(ui, "Rest Len", &mut j.rest_length, 1.5, 0.0..=20.0);
        changed |= opt_slider_f32_row(ui, "Stiffness", &mut j.stiffness, 20.0, 0.0..=200.0);
        changed |= opt_slider_f32_row(ui, "Damping", &mut j.damping, 2.0, 0.0..=50.0);
    }
    changed
}

fn draw_decal_editor(ui: &mut Ui, d: &mut DecalComponent, tex_assets: &[String]) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Texture").color(TEXT_MUTED).size(FONT_XS));
        let mut tex_str = d.texture.clone().unwrap_or_default();
        if ui
            .add(TextEdit::singleline(&mut tex_str).desired_width(130.0))
            .changed()
        {
            d.texture = if tex_str.trim().is_empty() {
                None
            } else {
                Some(tex_str.trim().to_string())
            };
            changed = true;
        }
    });
    if !tex_assets.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for t in tex_assets.iter().take(4) {
                if ui.small_button(RichText::new(t).size(FONT_XS)).clicked() {
                    d.texture = Some(t.clone());
                    changed = true;
                }
            }
        });
    }
    changed |= hex_color_row(ui, "Color", &mut d.color);
    changed |= slider_f32_row(ui, "Opacity", &mut d.opacity, 0.0..=1.0);
    changed |= opt_slider_f32_row(ui, "Metallic", &mut d.metallic, 0.0, 0.0..=1.0);
    changed |= opt_slider_f32_row(ui, "Roughness", &mut d.roughness, 0.5, 0.0..=1.0);
    changed |= slider_f32_row(ui, "Angle Fade", &mut d.normal_angle_fade_deg, 1.0..=89.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sort Order").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(egui::DragValue::new(&mut d.sort_order).speed(1))
            .changed();
    });
    changed
}

fn draw_audio_zone_editor(ui: &mut Ui, sel_id: &str, az: &mut AudioZoneComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut az.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("az_shape", sel_id))
                .selected_text(format!("{:?}", az.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [AudioZoneShape::Sphere, AudioZoneShape::Box] {
                        changed |= ui
                            .selectable_value(&mut az.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    if az.shape == AudioZoneShape::Box {
        changed |= vec3_grid_row(ui, "Extents", &mut az.extents, 0.1);
    } else {
        changed |= slider_f32_row(ui, "Radius", &mut az.radius, 0.5..=64.0);
    }
    changed |= slider_f32_row(ui, "Blend Dist", &mut az.blend_distance, 0.0..=16.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Priority").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(egui::DragValue::new(&mut az.priority).speed(1))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Reverb").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("az_reverb", sel_id))
                .selected_text(format!("{:?}", az.reverb_preset))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for p in [
                        ReverbPreset::Off,
                        ReverbPreset::Room,
                        ReverbPreset::Hall,
                        ReverbPreset::Cavern,
                        ReverbPreset::Sanctum,
                        ReverbPreset::Cathedral,
                    ] {
                        changed |= ui
                            .selectable_value(&mut az.reverb_preset, p, format!("{p:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= slider_f32_row(ui, "Reverb Wet", &mut az.reverb_wet, 0.0..=1.0);
    changed |= opt_slider_f32_row(
        ui,
        "Low-Pass Hz",
        &mut az.low_pass_hz,
        6500.0,
        80.0..=20000.0,
    );
    changed |= opt_slider_f32_row(
        ui,
        "High-Pass Hz",
        &mut az.high_pass_hz,
        120.0,
        20.0..=4000.0,
    );
    changed |= opt_slider_f32_row(ui, "Ducking dB", &mut az.bus_ducking_db, -6.0, -24.0..=0.0);
    changed
}

fn draw_trail_editor(ui: &mut Ui, t: &mut TrailComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut t.emitting, "Emitting").changed();
    changed |= slider_f32_row(ui, "Width Start", &mut t.width_start, 0.0..=4.0);
    changed |= slider_f32_row(ui, "Width End", &mut t.width_end, 0.0..=4.0);
    changed |= slider_f32_row(ui, "Lifetime (s)", &mut t.lifetime_s, 0.05..=5.0);
    changed |= slider_f32_row(ui, "Min Dist", &mut t.min_vertex_distance, 0.0..=1.0);
    changed |= slider_u32_row(ui, "Max Points", &mut t.max_points, 2..=256);
    changed |= hex_color_row(ui, "Color Start", &mut t.color_start);
    changed |= hex_color_row(ui, "Color End", &mut t.color_end);
    changed
}

fn draw_fog_volume_editor(ui: &mut Ui, sel_id: &str, fv: &mut FogVolumeComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut fv.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("fog_shape", sel_id))
                .selected_text(format!("{:?}", fv.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [FogVolumeShape::Box, FogVolumeShape::Sphere] {
                        changed |= ui
                            .selectable_value(&mut fv.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    if fv.shape == FogVolumeShape::Box {
        changed |= vec3_grid_row(ui, "Extents", &mut fv.extents, 0.1);
    } else {
        changed |= slider_f32_row(ui, "Radius", &mut fv.radius, 0.2..=64.0);
    }
    changed |= slider_f32_row(ui, "Density", &mut fv.density, 0.0..=2.0);
    changed |= hex_color_row(ui, "Color", &mut fv.color);
    changed |= opt_hex_color_row(ui, "Emission", &mut fv.emission, "#38bdf8");
    changed |= slider_f32_row(ui, "Falloff", &mut fv.falloff, 0.0..=1.0);
    changed |= slider_f32_row(ui, "Height Fade", &mut fv.height_fade, 0.0..=1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Priority").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(egui::DragValue::new(&mut fv.priority).speed(1))
            .changed();
    });
    changed
}

fn draw_behavior_editor(
    ui: &mut Ui,
    sel_id: &str,
    b: &mut BehaviorComponent,
    behavior_assets: &[String],
    running_node: Option<&str>,
    blackboard_len: usize,
) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut b.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Tree").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut b.tree).desired_width(110.0))
            .changed();
        if !behavior_assets.is_empty() {
            egui::ComboBox::from_id_salt(("bt_tree_asset", sel_id))
                .selected_text(RichText::new("Pick").size(FONT_XS))
                .width(64.0)
                .show_ui(ui, |ui| {
                    for k in behavior_assets {
                        changed |= ui.selectable_value(&mut b.tree, k.clone(), k).changed();
                    }
                });
        }
    });
    changed |= slider_u32_row(ui, "Tick Interval", &mut b.tick_interval_ticks, 1..=60);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Running Node:")
                .color(TEXT_MUTED)
                .size(FONT_XS),
        );
        if let Some(node_id) = running_node {
            pill(ui, node_id, GREEN_BG, GREEN, GREEN);
        } else {
            pill(ui, "(idle)", BG_CARD, BORDER, TEXT_DIM);
        }
    });
    ui.label(
        RichText::new(format!("Blackboard: {blackboard_len} entries"))
            .monospace()
            .color(TEXT_DIM)
            .size(FONT_XS),
    );
    changed
}

fn draw_nav_obstacle_editor(ui: &mut Ui, sel_id: &str, o: &mut NavObstacleComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut o.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut o.carve, "Carve").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("nav_obs_shape", sel_id))
                .selected_text(format!("{:?}", o.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [NavObstacleShape::Box, NavObstacleShape::Cylinder] {
                        changed |= ui
                            .selectable_value(&mut o.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    if o.shape == NavObstacleShape::Box {
        changed |= vec3_grid_row(ui, "Extents", &mut o.extents, 0.1);
    } else {
        changed |= slider_f32_row(ui, "Radius", &mut o.radius, 0.1..=32.0);
        changed |= slider_f32_row(ui, "Height", &mut o.height, 0.1..=32.0);
    }
    changed
}

fn draw_nav_link_editor(ui: &mut Ui, sel_id: &str, l: &mut NavLinkComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut l.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut l.bidirectional, "Bidirectional").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("nav_link_kind", sel_id))
                .selected_text(format!("{:?}", l.kind))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for k in [NavLinkKind::Jump, NavLinkKind::Drop, NavLinkKind::Portal] {
                        changed |= ui
                            .selectable_value(&mut l.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= slider_f32_row(ui, "Cost", &mut l.cost, 0.05..=20.0);
    egui::Grid::new(("nav_link_pts", sel_id))
        .num_columns(4)
        .spacing(Vec2::new(3.0, 3.0))
        .show(ui, |ui| {
            changed |= vec3_grid_row(ui, "Start", &mut l.start, 0.1);
            changed |= vec3_grid_row(ui, "End", &mut l.end, 0.1);
        });
    changed
}

fn draw_nav_cost_zone_editor(ui: &mut Ui, sel_id: &str, z: &mut NavCostZoneComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut z.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("nav_cost_shape", sel_id))
                .selected_text(format!("{:?}", z.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [NavCostZoneShape::Box, NavCostZoneShape::Sphere] {
                        changed |= ui
                            .selectable_value(&mut z.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    if z.shape == NavCostZoneShape::Box {
        changed |= vec3_grid_row(ui, "Extents", &mut z.extents, 0.1);
    } else {
        changed |= slider_f32_row(ui, "Radius", &mut z.radius, 0.2..=48.0);
    }
    changed |= slider_f32_row(ui, "Cost Mult", &mut z.cost_multiplier, 0.1..=20.0);
    changed
}

fn draw_spline_editor(ui: &mut Ui, sel_id: &str, sp: &mut SplineComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("spline_kind", sel_id))
                .selected_text(format!("{:?}", sp.kind))
                .width(118.0)
                .show_ui(ui, |ui| {
                    for k in [SplineKind::CatmullRom, SplineKind::Bezier] {
                        changed |= ui
                            .selectable_value(&mut sp.kind, k, format!("{k:?}"))
                            .changed();
                    }
                });
        });
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut sp.closed, "Closed").changed();
        changed |= ui.checkbox(&mut sp.world_space, "World Space").changed();
    });
    changed |= slider_u32_row(ui, "Samples/Seg", &mut sp.samples_per_segment, 2..=64);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(format!("Points ({})", sp.points.len()))
                .color(ACCENT)
                .size(FONT_XS),
        );
        if ui.small_button("+ Point").clicked() {
            let next = sp
                .points
                .last()
                .map(|p| [p[0] + 1.0, p[1], p[2]])
                .unwrap_or([0.0, 0.0, 0.0]);
            sp.points.push(next);
            changed = true;
        }
    });
    let points_len = sp.points.len();
    let mut remove_idx: Option<usize> = None;
    for (idx, pt) in sp.points.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("#{idx}"))
                    .monospace()
                    .color(TEXT_DIM)
                    .size(FONT_XS),
            );
            for axis in pt.iter_mut() {
                changed |= ui
                    .add_sized(
                        Vec2::new(42.0, 18.0),
                        egui::DragValue::new(axis).speed(0.1).max_decimals(2),
                    )
                    .changed();
            }
            if points_len > 2
                && ui
                    .small_button(RichText::new("-").color(RED).size(FONT_XS))
                    .clicked()
            {
                remove_idx = Some(idx);
            }
        });
    }
    if let Some(i) = remove_idx {
        sp.points.remove(i);
        changed = true;
    }
    changed
}

fn draw_foliage_editor(
    ui: &mut Ui,
    sel_id: &str,
    f: &mut FoliageScatterComponent,
    mesh_assets: &[String],
    material_assets: &[String],
    spline_entities: &[String],
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut f.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut f.random_yaw, "Random Yaw").changed();
        changed |= ui.checkbox(&mut f.cast_shadow, "Shadow").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Asset").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("foliage_asset", sel_id))
                .selected_text(RichText::new(&f.asset).monospace().size(FONT_XS))
                .width(120.0)
                .show_ui(ui, |ui| {
                    for a in mesh_assets {
                        changed |= ui.selectable_value(&mut f.asset, a.clone(), a).changed();
                    }
                });
        });
    });
    changed |= opt_asset_combo(
        ui,
        ("foliage_mat", sel_id),
        "Material",
        &mut f.material,
        material_assets,
    );
    changed |= opt_hex_color_row(ui, "Color", &mut f.color, "#22c55e");
    ui.horizontal(|ui| {
        ui.label(RichText::new("Area Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("foliage_shape", sel_id))
                .selected_text(format!("{:?}", f.area_shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [
                        FoliageAreaShape::Box,
                        FoliageAreaShape::Disc,
                        FoliageAreaShape::Spline,
                        FoliageAreaShape::Terrain,
                    ] {
                        changed |= ui
                            .selectable_value(&mut f.area_shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    match f.area_shape {
        FoliageAreaShape::Box => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Extents").color(TEXT_MUTED).size(FONT_XS));
                changed |= ui
                    .add_sized(
                        Vec2::new(50.0, 18.0),
                        egui::DragValue::new(&mut f.extents[0])
                            .speed(0.2)
                            .range(0.1..=200.0),
                    )
                    .changed();
                changed |= ui
                    .add_sized(
                        Vec2::new(50.0, 18.0),
                        egui::DragValue::new(&mut f.extents[1])
                            .speed(0.2)
                            .range(0.1..=200.0),
                    )
                    .changed();
            });
        }
        FoliageAreaShape::Disc => {
            changed |= slider_f32_row(ui, "Radius", &mut f.radius, 0.2..=200.0);
        }
        FoliageAreaShape::Spline => {
            changed |= opt_asset_combo(
                ui,
                ("foliage_spline_ent", sel_id),
                "Spline",
                &mut f.spline_entity,
                spline_entities,
            );
            changed |= slider_f32_row(ui, "Width", &mut f.spline_width, 0.05..=24.0);
        }
        FoliageAreaShape::Terrain => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Terrain").color(TEXT_MUTED).size(FONT_XS));
                let mut t_str = f.terrain_entity.clone().unwrap_or_default();
                if ui
                    .add(TextEdit::singleline(&mut t_str).desired_width(120.0))
                    .changed()
                {
                    f.terrain_entity = (!t_str.trim().is_empty()).then(|| t_str.trim().to_string());
                    changed = true;
                }
            });
        }
    }
    changed |= slider_u32_row(ui, "Count", &mut f.count, 0..=4096);
    changed |= slider_f32_row(ui, "Min Spacing", &mut f.min_spacing, 0.0..=10.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Scale Range").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add_sized(
                Vec2::new(48.0, 18.0),
                egui::DragValue::new(&mut f.scale_range[0])
                    .speed(0.05)
                    .range(0.05..=10.0),
            )
            .changed();
        changed |= ui
            .add_sized(
                Vec2::new(48.0, 18.0),
                egui::DragValue::new(&mut f.scale_range[1])
                    .speed(0.05)
                    .range(0.05..=10.0),
            )
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Seed").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui.add(egui::DragValue::new(&mut f.seed).speed(1)).changed();
    });
    changed
}

fn draw_adaptive_music_editor(ui: &mut Ui, sel_id: &str, am: &mut AdaptiveMusicComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut am.playing, "Playing").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Bus").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("am_bus", sel_id))
                .selected_text(format!("{:?}", am.bus))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for b in [
                        AudioBus::Music,
                        AudioBus::Ambient,
                        AudioBus::Sfx,
                        AudioBus::Ui,
                        AudioBus::Master,
                    ] {
                        changed |= ui
                            .selectable_value(&mut am.bus, b, format!("{b:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= slider_f32_row(ui, "BPM", &mut am.bpm, 40.0..=240.0);
    changed |= slider_u32_row(ui, "Beats / Bar", &mut am.beats_per_bar, 1..=12);
    changed |= slider_f32_row(ui, "Fade Beats", &mut am.crossfade_beats, 0.0..=16.0);
    changed |= slider_f32_row(ui, "Volume", &mut am.volume, 0.0..=1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("State").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut am.active_state).desired_width(120.0))
            .changed();
    });
    ui.label(
        RichText::new(format!("Stems ({})", am.stems.len()))
            .color(ACCENT)
            .size(FONT_XS),
    );
    for (idx, stem) in am.stems.iter_mut().enumerate() {
        ui.push_id((sel_id, "am_stem", idx), |ui| {
            ui.label(
                RichText::new(format!("{} -> {}", stem.name, stem.asset))
                    .color(TEXT_MUTED)
                    .size(FONT_XS),
            );
        });
    }
    changed
}

fn draw_reflection_probe_editor(
    ui: &mut Ui,
    sel_id: &str,
    rp: &mut ReflectionProbeComponent,
) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut rp.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("probe_shape", sel_id))
                .selected_text(format!("{:?}", rp.shape))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for s in [ReflectionProbeShape::Box, ReflectionProbeShape::Sphere] {
                        changed |= ui
                            .selectable_value(&mut rp.shape, s, format!("{s:?}"))
                            .changed();
                    }
                });
        });
    });
    if rp.shape == ReflectionProbeShape::Box {
        changed |= vec3_grid_row(ui, "Extents", &mut rp.extents, 0.1);
    } else {
        changed |= slider_f32_row(ui, "Radius", &mut rp.radius, 0.5..=64.0);
    }
    changed |= slider_f32_row(ui, "Blend Dist", &mut rp.blend_distance, 0.0..=16.0);
    changed |= slider_f32_row(ui, "Intensity", &mut rp.intensity, 0.0..=4.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Priority").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(egui::DragValue::new(&mut rp.priority).speed(1))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Preset").color(TEXT_MUTED).size(FONT_XS));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            egui::ComboBox::from_id_salt(("probe_preset", sel_id))
                .selected_text(format!("{:?}", rp.preset))
                .width(108.0)
                .show_ui(ui, |ui| {
                    for p in [
                        IblPreset::ProceduralSky,
                        IblPreset::Studio,
                        IblPreset::Sunset,
                        IblPreset::Night,
                    ] {
                        changed |= ui
                            .selectable_value(&mut rp.preset, p, format!("{p:?}"))
                            .changed();
                    }
                });
        });
    });
    changed |= opt_hex_color_row(ui, "Tint", &mut rp.tint, "#ffe4b5");
    changed |= ui
        .checkbox(&mut rp.box_projection, "Box Projection")
        .changed();
    changed |= slider_f32_row(ui, "Rotation", &mut rp.rotation_deg, -180.0..=180.0);
    changed |= slider_u32_row(ui, "Resolution", &mut rp.resolution, 32..=512);
    changed
}

fn draw_dialogue_editor(
    ui: &mut Ui,
    sel_id: &str,
    d: &mut DialogueComponent,
    dialogue_assets: &[String],
    live_active_node: Option<&str>,
    live_flags_len: usize,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut d.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut d.auto_start, "Auto Start").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Graph").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("dlg_graph", sel_id))
            .selected_text(if d.graph.is_empty() {
                "(none)"
            } else {
                &d.graph
            })
            .width(120.0)
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(&mut d.graph, String::new(), "(none)")
                    .changed();
                for a in dialogue_assets {
                    changed |= ui.selectable_value(&mut d.graph, a.clone(), a).changed();
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Graph ID").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut d.graph).desired_width(132.0))
            .changed();
    });
    ui.label(
        RichText::new(format!(
            "Active Node: {} | Flags: {}",
            live_active_node.unwrap_or("idle"),
            live_flags_len
        ))
        .monospace()
        .color(TEXT_DIM)
        .size(FONT_XS),
    );
    changed
}

fn draw_virtual_camera_editor(
    ui: &mut Ui,
    sel_id: &str,
    vc: &mut VirtualCameraComponent,
    spline_entities: &[String],
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut vc.enabled, "Enabled").changed();
        ui.label(RichText::new("Priority").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(egui::DragValue::new(&mut vc.priority).speed(1))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Mode").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("vcam_mode", sel_id))
            .selected_text(format!("{:?}", vc.mode))
            .width(108.0)
            .show_ui(ui, |ui| {
                for m in [
                    VirtualCameraMode::Follow,
                    VirtualCameraMode::Orbit,
                    VirtualCameraMode::Rail,
                    VirtualCameraMode::Dolly,
                ] {
                    changed |= ui
                        .selectable_value(&mut vc.mode, m, format!("{m:?}"))
                        .changed();
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Target").color(TEXT_MUTED).size(FONT_XS));
        let mut tgt = vc.target.clone().unwrap_or_default();
        if ui
            .add(TextEdit::singleline(&mut tgt).desired_width(132.0))
            .changed()
        {
            vc.target = (!tgt.trim().is_empty()).then(|| tgt.trim().to_string());
            changed = true;
        }
    });
    egui::Grid::new(("vcam_vecs", sel_id))
        .num_columns(4)
        .spacing(Vec2::new(4.0, 4.0))
        .show(ui, |ui| {
            changed |= vec3_grid_row(ui, "Offset", &mut vc.offset, 0.1);
            changed |= vec3_grid_row(ui, "Target Off", &mut vc.target_offset, 0.1);
        });
    changed |= slider_f32_row(ui, "Distance", &mut vc.distance, 0.5..=60.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Rail Spline").color(TEXT_MUTED).size(FONT_XS));
        let cur = vc.rail_spline.as_deref().unwrap_or("(none)");
        egui::ComboBox::from_id_salt(("vcam_rail", sel_id))
            .selected_text(cur)
            .width(116.0)
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(&mut vc.rail_spline, None, "(none)")
                    .changed();
                for s in spline_entities {
                    changed |= ui
                        .selectable_value(&mut vc.rail_spline, Some(s.clone()), s)
                        .changed();
                }
            });
    });
    if vc.mode == VirtualCameraMode::Rail || vc.mode == VirtualCameraMode::Dolly {
        changed |= slider_f32_row(ui, "Rail t", &mut vc.rail_progress, 0.0..=1.0);
    }
    ui.horizontal(|ui| {
        ui.label(RichText::new("Blend").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("vcam_blend", sel_id))
            .selected_text(format!("{:?}", vc.blend_curve))
            .width(108.0)
            .show_ui(ui, |ui| {
                for c in [
                    CameraBlendCurve::Linear,
                    CameraBlendCurve::Cubic,
                    CameraBlendCurve::EaseInOut,
                ] {
                    changed |= ui
                        .selectable_value(&mut vc.blend_curve, c, format!("{c:?}"))
                        .changed();
                }
            });
    });
    changed |= slider_f32_row(ui, "Blend Dur", &mut vc.blend_duration_s, 0.0..=5.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Deadzone").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add_sized(
                Vec2::new(48.0, 18.0),
                egui::DragValue::new(&mut vc.deadzone[0])
                    .speed(0.05)
                    .range(0.0..=10.0),
            )
            .changed();
        changed |= ui
            .add_sized(
                Vec2::new(48.0, 18.0),
                egui::DragValue::new(&mut vc.deadzone[1])
                    .speed(0.05)
                    .range(0.0..=10.0),
            )
            .changed();
    });
    changed |= slider_f32_row(ui, "Look Ahead", &mut vc.look_ahead, 0.0..=5.0);
    changed |= opt_slider_f32_row(ui, "FOV", &mut vc.fov, 55.0, 15.0..=120.0);
    changed |= opt_slider_f32_row(ui, "Ortho Size", &mut vc.ortho_size, 10.0, 1.0..=80.0);
    changed
}

fn draw_bone_socket_editor(ui: &mut Ui, sel_id: &str, bs: &mut BoneSocketComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut bs.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Target Ent").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut bs.target_entity).desired_width(132.0))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Bone").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("socket_bone", sel_id))
            .selected_text(if bs.bone.is_empty() {
                "(none)"
            } else {
                &bs.bone
            })
            .width(108.0)
            .show_ui(ui, |ui| {
                for b in [
                    "hand_r", "hand_l", "head", "torso", "back", "foot_l", "foot_r", "hips",
                ] {
                    changed |= ui
                        .selectable_value(&mut bs.bone, b.to_string(), b)
                        .changed();
                }
            });
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Bone Name").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut bs.bone).desired_width(120.0))
            .changed();
    });
    egui::Grid::new(("socket_vecs", sel_id))
        .num_columns(4)
        .spacing(Vec2::new(4.0, 4.0))
        .show(ui, |ui| {
            changed |= vec3_grid_row(ui, "Offset", &mut bs.offset, 0.02);
            changed |= vec3_grid_row(ui, "Rot Deg", &mut bs.rotation_euler_deg, 1.0);
            changed |= vec3_grid_row(ui, "Scale", &mut bs.scale, 0.05);
        });
    changed
}

fn draw_stream_volume_editor(ui: &mut Ui, sel_id: &str, sv: &mut StreamVolumeComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut sv.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut sv.auto_stream, "Auto Stream").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sub-Scene").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut sv.sub_scene).desired_width(140.0))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Prefix").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut sv.prefix).desired_width(100.0))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("stream_shape", sel_id))
            .selected_text(format!("{:?}", sv.shape))
            .width(100.0)
            .show_ui(ui, |ui| {
                for sh in [StreamVolumeShape::Box, StreamVolumeShape::Sphere] {
                    changed |= ui
                        .selectable_value(&mut sv.shape, sh, format!("{sh:?}"))
                        .changed();
                }
            });
    });
    changed |= slider_f32_row(ui, "Load R", &mut sv.load_radius, 0.5..=200.0);
    changed |= slider_f32_row(ui, "Unload R", &mut sv.unload_radius, 0.5..=300.0);
    if sv.shape == StreamVolumeShape::Sphere {
        changed |= slider_f32_row(ui, "Radius", &mut sv.radius, 0.5..=100.0);
    } else {
        egui::Grid::new(("stream_ext", sel_id))
            .num_columns(4)
            .spacing(Vec2::new(4.0, 4.0))
            .show(ui, |ui| {
                changed |= vec3_grid_row(ui, "Extents", &mut sv.extents, 0.25);
            });
    }
    changed
}

fn draw_sprite_animator_editor(
    ui: &mut Ui,
    _sel_id: &str,
    sa: &mut SpriteAnimatorComponent,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Sheet").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut sa.sheet).desired_width(130.0))
            .changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Clip").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut sa.clip).desired_width(110.0))
            .changed();
    });
    changed |= slider_f32_row(ui, "Speed", &mut sa.speed, 0.0..=4.0);
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut sa.playing, "Playing").changed();
        changed |= ui.checkbox(&mut sa.looped, "Loop").changed();
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut sa.auto_locomotion, "Auto Loco").changed();
        changed |= ui
            .checkbox(&mut sa.flip_x_from_velocity, "FlipX Vel")
            .changed();
    });
    changed
}

fn draw_stats_editor(ui: &mut Ui, st: &mut StatsComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Team").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut st.team).desired_width(110.0))
            .changed();
    });
    changed |= slider_f32_row(ui, "HP", &mut st.hp, 0.0..=1000.0);
    changed |= slider_f32_row(ui, "Max HP", &mut st.max_hp, 1.0..=1000.0);
    changed |= slider_f32_row(ui, "Stamina", &mut st.stamina, 0.0..=1000.0);
    changed |= slider_f32_row(ui, "Mana", &mut st.mana, 0.0..=1000.0);
    changed |= ui
        .checkbox(&mut st.destroy_on_zero_hp, "Destroy at 0 HP")
        .changed();
    changed
}

fn draw_hitbox_editor(ui: &mut Ui, hb: &mut HitboxComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Team").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut hb.team).desired_width(110.0))
            .changed();
        changed |= ui.checkbox(&mut hb.active, "Active").changed();
    });
    changed |= slider_f32_row(ui, "Damage", &mut hb.damage, 0.0..=500.0);
    changed |= slider_f32_row(ui, "Radius", &mut hb.radius, 0.05..=10.0);
    changed
}

fn draw_hurtbox_editor(ui: &mut Ui, hb: &mut HurtboxComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Team").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut hb.team).desired_width(110.0))
            .changed();
        changed |= ui.checkbox(&mut hb.enabled, "Enabled").changed();
    });
    changed |= slider_f32_row(ui, "iFrames (s)", &mut hb.i_frames_s, 0.0..=5.0);
    changed |= slider_f32_row(ui, "Dmg Mult", &mut hb.damage_multiplier, 0.0..=5.0);
    changed
}

fn draw_inventory_editor(ui: &mut Ui, inv: &mut InventoryComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Database").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut inv.database).desired_width(130.0))
            .changed();
    });
    changed |= slider_u32_row(ui, "Capacity", &mut inv.capacity, 1..=256);
    changed
}

fn draw_force_volume_editor(ui: &mut Ui, fv: &mut ForceVolumeComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Kind").color(TEXT_MUTED).size(FONT_XS));
        for (k, lbl) in [
            (ForceVolumeKind::Wind, "Wind"),
            (ForceVolumeKind::Buoyancy, "Buoy"),
            (ForceVolumeKind::Gravity, "Grav"),
            (ForceVolumeKind::JumpPad, "Jump"),
        ] {
            if toolbar_toggle(ui, lbl, fv.kind == k, ACCENT) {
                fv.kind = k;
                changed = true;
            }
        }
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut fv.enabled, "Enabled").changed();
        for (s, lbl) in [
            (ForceVolumeShape::Box, "Box"),
            (ForceVolumeShape::Sphere, "Sphere"),
        ] {
            if toolbar_toggle(ui, lbl, fv.shape == s, ACCENT) {
                fv.shape = s;
                changed = true;
            }
        }
    });
    changed |= vec3_grid_row(ui, "Force", &mut fv.force, 0.25);
    changed |= slider_f32_row(ui, "Drag", &mut fv.drag, 0.0..=5.0);
    changed
}

fn draw_vehicle_editor(ui: &mut Ui, veh: &mut VehicleComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut veh.enabled, "Enabled").changed();
        changed |= ui
            .checkbox(&mut veh.driver_controlled, "Driver Input")
            .changed();
    });
    changed |= slider_f32_row(ui, "Max Speed", &mut veh.max_speed, 1.0..=60.0);
    changed |= slider_f32_row(ui, "Engine", &mut veh.engine_force, 0.0..=80.0);
    changed |= slider_f32_row(ui, "Stiffness", &mut veh.suspension_stiffness, 1.0..=100.0);
    changed
}

fn draw_destructible_editor(ui: &mut Ui, dest: &mut DestructibleComponent) -> bool {
    let mut changed = false;
    changed |= slider_f32_row(ui, "HP", &mut dest.hp, 0.0..=500.0);
    changed |= slider_f32_row(ui, "Max HP", &mut dest.max_hp, 1.0..=500.0);
    changed |= slider_u32_row(ui, "Shards", &mut dest.shard_count, 1..=32);
    changed |= slider_f32_row(ui, "Impulse", &mut dest.shard_impulse, 0.0..=25.0);
    changed |= ui.checkbox(&mut dest.broken, "Broken").changed();
    changed
}

fn draw_outline_editor(
    ui: &mut Ui,
    salt: (&str, &str),
    outline: &mut Option<OutlineConfig>,
) -> bool {
    let mut changed = false;
    let mut enabled = outline.as_ref().is_some_and(|o| o.enabled);
    if ui.checkbox(&mut enabled, "Outline").changed() {
        if enabled {
            let mut cfg = outline.clone().unwrap_or_default();
            cfg.enabled = true;
            *outline = Some(cfg);
        } else if let Some(ref mut cfg) = *outline {
            cfg.enabled = false;
        }
        changed = true;
    }
    if let Some(ref mut cfg) = *outline
        && cfg.enabled
    {
        ui.push_id(salt, |ui| {
            changed |= hex_color_row(ui, "Color", &mut cfg.color);
            changed |= slider_f32_row(ui, "Width px", &mut cfg.width_px, 0.5..=16.0);
        });
    }
    changed
}

fn draw_gpu_particles_editor(ui: &mut Ui, sel_id: &str, gp: &mut GpuParticlesComponent) -> bool {
    let mut changed = false;
    changed |= ui.checkbox(&mut gp.enabled, "Enabled").changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new("Preset").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("gp_preset", sel_id))
            .selected_text(format!("{:?}", gp.preset))
            .width(100.0)
            .show_ui(ui, |ui| {
                for p in [
                    GpuParticlePreset::Embers,
                    GpuParticlePreset::Rain,
                    GpuParticlePreset::Snow,
                    GpuParticlePreset::Spores,
                    GpuParticlePreset::Dust,
                    GpuParticlePreset::Custom,
                ] {
                    changed |= ui
                        .selectable_value(&mut gp.preset, p, format!("{p:?}"))
                        .changed();
                }
            });
    });
    changed |= slider_u32_row(ui, "Count", &mut gp.count, 1..=65_536);
    changed |= slider_f32_row(ui, "Gravity", &mut gp.gravity, -20.0..=10.0);
    changed |= slider_f32_row(ui, "Turbulence", &mut gp.turbulence_strength, 0.0..=8.0);
    changed |= slider_f32_row(ui, "Soft Fade", &mut gp.soft_depth_fade, 0.0..=4.0);
    changed |= hex_color_row(ui, "Start Col", &mut gp.color_start);
    changed |= hex_color_row(ui, "End Col", &mut gp.color_end);
    changed
}

fn draw_postfx_volume_editor(ui: &mut Ui, sel_id: &str, pv: &mut PostFxVolumeComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut pv.enabled, "Enabled").changed();
        changed |= ui.checkbox(&mut pv.global, "Global").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Shape").color(TEXT_MUTED).size(FONT_XS));
        egui::ComboBox::from_id_salt(("pfx_shape", sel_id))
            .selected_text(format!("{:?}", pv.shape))
            .width(90.0)
            .show_ui(ui, |ui| {
                for s in [PostFxVolumeShape::Box, PostFxVolumeShape::Sphere] {
                    changed |= ui
                        .selectable_value(&mut pv.shape, s, format!("{s:?}"))
                        .changed();
                }
            });
    });
    changed |= slider_f32_row(ui, "Blend Dist", &mut pv.blend_distance, 0.0..=32.0);
    changed |= opt_slider_f32_row(ui, "Exposure", &mut pv.exposure, 1.0, 0.1..=4.0);
    changed |= opt_slider_f32_row(ui, "Temperature", &mut pv.temperature, 0.0, -1.0..=1.0);
    changed |= opt_slider_f32_row(ui, "Tint", &mut pv.tint, 0.0, -1.0..=1.0);
    changed |= slider_f32_row(ui, "LUT Blend", &mut pv.lut_intensity, 0.0..=1.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new("LUT Asset").color(TEXT_MUTED).size(FONT_XS));
        let mut s = pv.lut_asset.clone().unwrap_or_default();
        if ui
            .add(TextEdit::singleline(&mut s).desired_width(120.0))
            .changed()
        {
            pv.lut_asset = if s.trim().is_empty() {
                None
            } else {
                Some(s.trim().to_string())
            };
            changed = true;
        }
    });
    changed
}

fn draw_terrain_editor(ui: &mut Ui, tc: &mut TerrainComponent) -> bool {
    let mut changed = false;
    ui.label(
        RichText::new(format!(
            "Grid {}x{}  size [{:.1}, {:.1}]",
            tc.width, tc.depth, tc.size[0], tc.size[1]
        ))
        .monospace()
        .color(TEXT_MUTED)
        .size(FONT_XS),
    );
    ui.label(
        RichText::new(format!(
            "Ops: {}  Splat layers: {}  Brush ops: {}",
            tc.ops.len(),
            tc.splat_layers.len(),
            tc.splat_ops.len()
        ))
        .monospace()
        .color(TEXT_DIM)
        .size(FONT_XS),
    );
    changed |= ui
        .checkbox(&mut tc.triplanar_enabled, "Triplanar Cliffs")
        .changed();
    if tc.triplanar_enabled {
        changed |= slider_f32_row(
            ui,
            "Slope Deg",
            &mut tc.triplanar_slope_threshold_deg,
            5.0..=85.0,
        );
    }
    changed
}

fn draw_animator_editor(ui: &mut Ui, sel_id: &str, a: &mut AnimatorComponent) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Clip").color(TEXT_MUTED).size(FONT_XS));
        changed |= ui
            .add(TextEdit::singleline(&mut a.clip).desired_width(120.0))
            .changed();
    });
    changed |= slider_f32_row(ui, "Speed", &mut a.speed, 0.0..=4.0);
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut a.playing, "Playing").changed();
        changed |= ui.checkbox(&mut a.looped, "Loop").changed();
        changed |= ui.checkbox(&mut a.auto_locomotion, "Auto Loco").changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Graph").color(TEXT_MUTED).size(FONT_XS));
        let mut graph_str = a.graph.clone().unwrap_or_default();
        if ui
            .add(TextEdit::singleline(&mut graph_str).desired_width(130.0))
            .changed()
        {
            a.graph = if graph_str.trim().is_empty() {
                None
            } else {
                Some(graph_str.trim().to_string())
            };
            changed = true;
        }
    });
    if !a.ik_chains.is_empty() {
        ui.add_space(2.0);
        ui.label(
            RichText::new(format!("IK Chains ({})", a.ik_chains.len()))
                .color(ACCENT)
                .size(FONT_XS),
        );
        for (idx, chain) in a.ik_chains.iter_mut().enumerate() {
            ui.push_id((sel_id, "ik_chain", idx), |ui| {
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut chain.enabled, &chain.name).changed();
                });
                changed |= slider_f32_row(ui, "Weight", &mut chain.weight, 0.0..=1.0);
                let mut has_target = chain.target.is_some();
                if ui.checkbox(&mut has_target, "Static Target").changed() {
                    chain.target = if has_target { Some([0.0; 3]) } else { None };
                    changed = true;
                }
                if let Some(ref mut tgt) = chain.target {
                    changed |= vec3_grid_row(ui, "Target", tgt, 0.05);
                }
            });
        }
    }
    changed
}

fn render_readonly_component_summary(ui: &mut Ui, comp: &Component) {
    let lines: Vec<String> = match comp {
        Component::Tilemap(t) => vec![
            format!(
                "layers: {}  cell: [{:.2}, {:.2}]",
                t.layers.len(),
                t.cell_size[0],
                t.cell_size[1]
            ),
            format!(
                "lit: {}  occluders: {}  normal: {:?}",
                t.lit, t.occluders, t.normal_tileset
            ),
        ],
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
        ui.label(
            RichText::new(line)
                .monospace()
                .color(TEXT_MUTED)
                .size(FONT_XS),
        );
    }
    let _ = ACCENT_DIM;
}
