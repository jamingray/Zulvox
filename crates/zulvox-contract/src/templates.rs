use std::collections::BTreeMap;

use crate::SCHEMA_VERSION;
use crate::components::{
    CameraComponent, CameraKind, CameraProjection, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, GoalComponent, LightComponent, LightKind, MeshComponent,
    RigidBodyComponent, RigidBodyKind, SpawnComponent, SpriteComponent, TriggerComponent,
};
use crate::manifest::{ProjectKind, ProjectManifest};
use crate::scene::{
    Bounds3, EntityDoc, EnvironmentConfig, SceneDocument, SceneKind, SceneMeta, SceneSpace,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectTemplate {
    ThreeDStarter,
    TwoDStarter,
    ThreeDEmpty,
    TwoDEmpty,
}

impl ProjectTemplate {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "3d-starter" => Some(Self::ThreeDStarter),
            "2d-starter" => Some(Self::TwoDStarter),
            "3d-empty" => Some(Self::ThreeDEmpty),
            "2d-empty" => Some(Self::TwoDEmpty),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeDStarter => "3d-starter",
            Self::TwoDStarter => "2d-starter",
            Self::ThreeDEmpty => "3d-empty",
            Self::TwoDEmpty => "2d-empty",
        }
    }

    pub fn all() -> &'static [&'static str] {
        &["3d-starter", "2d-starter", "3d-empty", "2d-empty"]
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedProject {
    pub manifest: ProjectManifest,
    pub scene_path: String,
    pub scene: SceneDocument,
}

pub fn generate_template(template: ProjectTemplate, name: &str) -> GeneratedProject {
    let scene_path = "scenes/main.scene.json".to_string();
    match template {
        ProjectTemplate::ThreeDStarter => {
            let mut manifest = ProjectManifest::new(name, ProjectKind::ThreeD, &scene_path);
            manifest.window.title = name.to_string();
            let mut strings = BTreeMap::new();
            strings.insert("goal.finish".to_string(), "Reach the Goal".to_string());
            let scene = SceneDocument {
                schema_version: SCHEMA_VERSION,
                meta: SceneMeta {
                    name: format!("{name} Main"),
                    space: SceneSpace::ThreeD,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: None,
                    bounds: Some(Bounds3 {
                        min: [-50.0, -20.0, -50.0],
                        max: [50.0, 50.0, 50.0],
                    }),
                    gravity: None,
                    environment: Some(EnvironmentConfig {
                        sky_color: Some("#1d2b44".to_string()),
                        ambient_color: Some("#c8d8f0".to_string()),
                        ambient_intensity: Some(0.35),
                        fog: None,
                        shadows: None,
                        post_fx: None,
                        ibl: None,
                        deferred: None,
                        virtual_geometry: None,
                        gi: None,
                        clouds: None,
                        ocean: None,
                        dxr: None,
                    }),
                    strings,
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities: vec![
                    EntityDoc::new("sun", "Sun Light")
                        .with_position([0.0, 12.0, 0.0])
                        .with_component(Component::Light(LightComponent {
                            kind: LightKind::Directional,
                            color: "#fff6e5".to_string(),
                            intensity: 2.5,
                            range: None,
                            angle_deg: None,
                            cast_shadow: true,
                        })),
                    EntityDoc::new("main_camera", "Main Camera")
                        .with_position([0.0, 5.0, 10.0])
                        .with_component(Component::Camera(CameraComponent {
                            kind: CameraKind::Follow,
                            projection: CameraProjection::Perspective,
                            fov: Some(60.0),
                            ortho_size: None,
                            pixels_per_unit: None,
                            pixel_snap: None,
                            primary: true,
                            target: Some("player".to_string()),
                            distance: Some(10.0),
                            near: Some(0.1),
                            far: Some(500.0),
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
                        })),
                    floor_3d(),
                    player_3d([0.0, 1.0, 0.0]),
                    crate_3d("crate_01", [2.5, 2.0, -3.0]),
                    goal_3d("goal_finish", "finish", "goal.finish", [0.0, 1.0, -6.0]),
                ],
                ui: None,
            };
            GeneratedProject {
                manifest,
                scene_path,
                scene,
            }
        }
        ProjectTemplate::TwoDStarter => {
            let mut manifest = ProjectManifest::new(name, ProjectKind::TwoD, &scene_path);
            manifest.window.title = name.to_string();
            let mut strings = BTreeMap::new();
            strings.insert("goal.finish".to_string(), "Reach the Flag".to_string());
            let scene = SceneDocument {
                schema_version: SCHEMA_VERSION,
                meta: SceneMeta {
                    name: format!("{name} Main"),
                    space: SceneSpace::TwoD,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: None,
                    bounds: Some(Bounds3 {
                        min: [-50.0, -20.0, -10.0],
                        max: [50.0, 50.0, 10.0],
                    }),
                    gravity: None,
                    environment: Some(EnvironmentConfig {
                        sky_color: Some("#182032".to_string()),
                        ambient_color: None,
                        ambient_intensity: None,
                        fog: None,
                        shadows: None,
                        post_fx: None,
                        ibl: None,
                        deferred: None,
                        virtual_geometry: None,
                        gi: None,
                        clouds: None,
                        ocean: None,
                        dxr: None,
                    }),
                    strings,
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities: vec![
                    EntityDoc::new("main_camera", "Main Camera")
                        .with_position([0.0, 2.0, 10.0])
                        .with_component(Component::Camera(CameraComponent {
                            kind: CameraKind::Ortho2d,
                            projection: CameraProjection::Orthographic,
                            fov: None,
                            ortho_size: Some(12.0),
                            pixels_per_unit: Some(16.0),
                            pixel_snap: Some(true),
                            primary: true,
                            target: Some("player".to_string()),
                            distance: None,
                            near: Some(0.1),
                            far: Some(100.0),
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
                        })),
                    floor_2d(),
                    player_2d([0.0, 1.0, 0.0]),
                    crate_2d("crate_01", [2.5, 2.5, 0.0]),
                    goal_2d("goal_finish", "finish", "goal.finish", [5.0, 1.0, 0.0]),
                ],
                ui: None,
            };
            GeneratedProject {
                manifest,
                scene_path,
                scene,
            }
        }
        ProjectTemplate::ThreeDEmpty => {
            let mut manifest = ProjectManifest::new(name, ProjectKind::ThreeD, &scene_path);
            manifest.window.title = name.to_string();
            let scene = SceneDocument {
                schema_version: SCHEMA_VERSION,
                meta: SceneMeta {
                    name: format!("{name} Main"),
                    space: SceneSpace::ThreeD,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: None,
                    bounds: Some(Bounds3 {
                        min: [-50.0, -20.0, -50.0],
                        max: [50.0, 50.0, 50.0],
                    }),
                    gravity: None,
                    environment: None,
                    strings: BTreeMap::new(),
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities: vec![
                    EntityDoc::new("sun", "Sun Light")
                        .with_position([0.0, 10.0, 0.0])
                        .with_component(Component::Light(LightComponent {
                            kind: LightKind::Directional,
                            color: "#ffffff".to_string(),
                            intensity: 2.0,
                            range: None,
                            angle_deg: None,
                            cast_shadow: true,
                        })),
                    EntityDoc::new("main_camera", "Main Camera")
                        .with_position([0.0, 3.0, 8.0])
                        .with_component(Component::Camera(CameraComponent {
                            kind: CameraKind::Fixed,
                            projection: CameraProjection::Perspective,
                            fov: Some(60.0),
                            ortho_size: None,
                            pixels_per_unit: None,
                            pixel_snap: None,
                            primary: true,
                            target: None,
                            distance: None,
                            near: Some(0.1),
                            far: Some(500.0),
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
                        })),
                    EntityDoc::new("player_spawn", "Player Spawn")
                        .with_position([0.0, 0.0, 0.0])
                        .with_component(Component::Spawn(SpawnComponent {
                            for_kind: "player".to_string(),
                            player_index: None,
                        })),
                ],
                ui: None,
            };
            GeneratedProject {
                manifest,
                scene_path,
                scene,
            }
        }
        ProjectTemplate::TwoDEmpty => {
            let mut manifest = ProjectManifest::new(name, ProjectKind::TwoD, &scene_path);
            manifest.window.title = name.to_string();
            let scene = SceneDocument {
                schema_version: SCHEMA_VERSION,
                meta: SceneMeta {
                    name: format!("{name} Main"),
                    space: SceneSpace::TwoD,
                    scene_kind: SceneKind::Gameplay,
                    tick_rate: None,
                    bounds: Some(Bounds3 {
                        min: [-50.0, -20.0, -10.0],
                        max: [50.0, 50.0, 10.0],
                    }),
                    gravity: None,
                    environment: None,
                    strings: BTreeMap::new(),
                    input: None,
                    budgets: None,
                    multiplayer: None,
                },
                assets: BTreeMap::new(),
                entities: vec![
                    EntityDoc::new("main_camera", "Main Camera")
                        .with_position([0.0, 0.0, 10.0])
                        .with_component(Component::Camera(CameraComponent {
                            kind: CameraKind::Ortho2d,
                            projection: CameraProjection::Orthographic,
                            fov: None,
                            ortho_size: Some(12.0),
                            pixels_per_unit: Some(16.0),
                            pixel_snap: Some(true),
                            primary: true,
                            target: None,
                            distance: None,
                            near: Some(0.1),
                            far: Some(100.0),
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
                        })),
                    EntityDoc::new("player_spawn", "Player Spawn")
                        .with_position([0.0, 0.0, 0.0])
                        .with_component(Component::Spawn(SpawnComponent {
                            for_kind: "player".to_string(),
                            player_index: None,
                        })),
                ],
                ui: None,
            };
            GeneratedProject {
                manifest,
                scene_path,
                scene,
            }
        }
    }
}

fn floor_3d() -> EntityDoc {
    EntityDoc::new("floor", "Floor")
        .with_position([0.0, -0.5, 0.0])
        .with_tag("ground")
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#2b3a4a".to_string()),
            cast_shadow: false,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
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
        }))
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Static,
            mass: None,
            friction: Some(0.8),
            restitution: Some(0.0),
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([40.0, 1.0, 40.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.8),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

fn player_3d(pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new("player", "Player")
        .with_position(pos)
        .with_tag("player")
        .with_component(Component::Spawn(SpawnComponent {
            for_kind: "player".to_string(),
            player_index: None,
        }))
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:capsule".to_string(),
            material: None,
            color: Some("#4cc9f0".to_string()),
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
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
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Capsule,
            size: None,
            radius: Some(0.4),
            height: Some(1.8),
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.0),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Controller(ControllerComponent {
            kind: ControllerKind::Character3d,
            speed: 6.0,
            jump: 7.0,
            gravity: None,
            max_fall_speed: Some(40.0),
            accel: Some(30.0),
            decel: Some(25.0),
            step_height: Some(0.35),
            slope_limit_deg: Some(45.0),
            player_index: None,
            turn_speed_deg: None,
            face_movement: None,
            movement_space: None,
            carry_on_moving_platforms: true,
            coyote_time_s: 0.0,
            jump_buffer_s: 0.0,
        }))
}

fn crate_3d(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, "Crate")
        .with_position(pos)
        .with_tag("prop")
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some("#f4a261".to_string()),
            cast_shadow: true,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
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
        }))
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(2.0),
            friction: Some(0.6),
            restitution: Some(0.1),
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([1.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.6),
            restitution: Some(0.1),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

fn goal_3d(entity_id: &str, goal_id: &str, label_key: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(entity_id, "Goal")
        .with_position(pos)
        .with_tag("goal")
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:cylinder".to_string(),
            material: None,
            color: Some("#52b788".to_string()),
            cast_shadow: false,
            receive_shadow: true,
            shader: None,
            shader_params: BTreeMap::new(),
            albedo_map: None,
            normal_map: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            metallic: None,
            roughness: None,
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
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Cylinder,
            size: None,
            radius: Some(1.0),
            height: Some(2.0),
            center: [0.0, 0.0, 0.0],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Trigger(TriggerComponent {
            event: "goal-reached".to_string(),
            once: true,
        }))
        .with_component(Component::Goal(GoalComponent {
            id: goal_id.to_string(),
            label_key: label_key.to_string(),
            order: Some(1),
        }))
}

fn floor_2d() -> EntityDoc {
    EntityDoc::new("floor", "Floor")
        .with_position([0.0, -0.5, 0.0])
        .with_tag("ground")
        .with_component(Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#2b3a4a".to_string()),
            size: [40.0, 1.0],
            pixels_per_unit: None,
            anchor: [0.5, 0.5],
            sort_layer: 0,
            order: 0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            visible: true,
            normal_map: None,
            lit: false,
            occluder: false,
            outline: None,
            ..SpriteComponent::default()
        }))
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Static,
            mass: None,
            friction: Some(0.8),
            restitution: Some(0.0),
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Rect2d,
            size: Some([40.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.8),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

fn player_2d(pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new("player", "Player")
        .with_position(pos)
        .with_tag("player")
        .with_component(Component::Spawn(SpawnComponent {
            for_kind: "player".to_string(),
            player_index: None,
        }))
        .with_component(Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#4cc9f0".to_string()),
            size: [0.8, 1.6],
            pixels_per_unit: None,
            anchor: [0.5, 0.5],
            sort_layer: 2,
            order: 0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            visible: true,
            normal_map: None,
            lit: false,
            occluder: false,
            outline: None,
            ..SpriteComponent::default()
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Capsule2d,
            size: None,
            radius: Some(0.4),
            height: Some(1.6),
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.0),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Controller(ControllerComponent {
            kind: ControllerKind::Character2d,
            speed: 6.0,
            jump: 9.0,
            gravity: None,
            max_fall_speed: Some(30.0),
            accel: Some(35.0),
            decel: Some(30.0),
            step_height: Some(0.25),
            slope_limit_deg: Some(45.0),
            player_index: None,
            turn_speed_deg: None,
            face_movement: None,
            movement_space: None,
            carry_on_moving_platforms: true,
            coyote_time_s: 0.0,
            jump_buffer_s: 0.0,
        }))
}

fn crate_2d(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, "Crate")
        .with_position(pos)
        .with_tag("prop")
        .with_component(Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#f4a261".to_string()),
            size: [1.0, 1.0],
            pixels_per_unit: None,
            anchor: [0.5, 0.5],
            sort_layer: 1,
            order: 0,
            flip_x: false,
            flip_y: false,
            opacity: 1.0,
            visible: true,
            normal_map: None,
            lit: false,
            occluder: false,
            outline: None,
            ..SpriteComponent::default()
        }))
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(2.0),
            friction: Some(0.6),
            restitution: Some(0.1),
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Rect2d,
            size: Some([1.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: false,
            friction: Some(0.6),
            restitution: Some(0.1),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

fn goal_2d(entity_id: &str, goal_id: &str, label_key: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(entity_id, "Goal")
        .with_position(pos)
        .with_tag("goal")
        .with_component(Component::Sprite(SpriteComponent {
            asset: None,
            color: Some("#52b788".to_string()),
            size: [1.2, 2.0],
            pixels_per_unit: None,
            anchor: [0.5, 0.5],
            sort_layer: 1,
            order: 1,
            flip_x: false,
            flip_y: false,
            opacity: 0.9,
            visible: true,
            normal_map: None,
            lit: false,
            occluder: false,
            outline: None,
            ..SpriteComponent::default()
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Rect2d,
            size: Some([1.2, 2.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0, 0.0, 0.0],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Trigger(TriggerComponent {
            event: "goal-reached".to_string(),
            once: true,
        }))
        .with_component(Component::Goal(GoalComponent {
            id: goal_id.to_string(),
            label_key: label_key.to_string(),
            order: Some(1),
        }))
}
