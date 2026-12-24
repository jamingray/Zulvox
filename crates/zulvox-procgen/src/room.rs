use std::collections::BTreeMap;

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use zulvox_contract::{
    AssetDecl, Bounds3, ColliderComponent, ColliderShape, Component, ControllerComponent,
    ControllerKind, EntityDoc, GoalComponent, MeshComponent, RigidBodyComponent, RigidBodyKind,
    SceneSpace, SpawnComponent, SpriteComponent, TriggerComponent,
};

use crate::rng_range;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoomGenSpec {
    pub space: SceneSpace,
    #[serde(default = "default_dim")]
    pub width: f32,
    #[serde(default = "default_dim")]
    pub depth: f32,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub obstacle_count: usize,
    #[serde(default = "default_true")]
    pub include_goal: bool,
}

impl Default for RoomGenSpec {
    fn default() -> Self {
        Self {
            space: SceneSpace::ThreeD,
            width: default_dim(),
            depth: default_dim(),
            seed: 1,
            obstacle_count: 4,
            include_goal: true,
        }
    }
}

fn default_dim() -> f32 {
    16.0
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeneratedRoom {
    pub entities: Vec<EntityDoc>,
    pub assets: BTreeMap<String, AssetDecl>,
    pub bounds: Bounds3,
}

pub fn generate_room(spec: &RoomGenSpec) -> GeneratedRoom {
    let width = if spec.width.is_finite() {
        spec.width.max(4.0)
    } else {
        default_dim()
    };
    let depth = if spec.depth.is_finite() {
        spec.depth.max(4.0)
    } else {
        default_dim()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(spec.seed);

    match spec.space {
        SceneSpace::ThreeD => generate_room_3d(
            width,
            depth,
            spec.obstacle_count,
            spec.include_goal,
            &mut rng,
        ),
        SceneSpace::TwoD => generate_room_2d(
            width,
            depth,
            spec.obstacle_count,
            spec.include_goal,
            &mut rng,
        ),
    }
}

fn generate_room_3d(
    width: f32,
    depth: f32,
    obstacle_count: usize,
    include_goal: bool,
    rng: &mut ChaCha8Rng,
) -> GeneratedRoom {
    let hw = width * 0.5;
    let hd = depth * 0.5;
    let wall_t = 0.5;
    let wall_h = 2.5;
    let outer_w = width + wall_t * 2.0;
    let outer_d = depth + wall_t * 2.0;

    let bounds = Bounds3 {
        min: [-hw - 2.0, -4.0, -hd - 2.0],
        max: [hw + 2.0, 12.0, hd + 2.0],
    };

    let mut entities = Vec::with_capacity(6 + obstacle_count + usize::from(include_goal));
    entities.push(static_box_3d(
        "floor",
        "Floor",
        "ground",
        [0.0, -0.5, 0.0],
        [outer_w, 1.0, outer_d],
        "#2f3c4c",
    ));
    entities.push(static_box_3d(
        "wall_north",
        "North Wall",
        "wall",
        [0.0, wall_h * 0.5, -hd - wall_t * 0.5],
        [outer_w, wall_h, wall_t],
        "#485568",
    ));
    entities.push(static_box_3d(
        "wall_south",
        "South Wall",
        "wall",
        [0.0, wall_h * 0.5, hd + wall_t * 0.5],
        [outer_w, wall_h, wall_t],
        "#485568",
    ));
    entities.push(static_box_3d(
        "wall_west",
        "West Wall",
        "wall",
        [-hw - wall_t * 0.5, wall_h * 0.5, 0.0],
        [wall_t, wall_h, depth],
        "#485568",
    ));
    entities.push(static_box_3d(
        "wall_east",
        "East Wall",
        "wall",
        [hw + wall_t * 0.5, wall_h * 0.5, 0.0],
        [wall_t, wall_h, depth],
        "#485568",
    ));

    let spawn_z = (hd - 1.5).max(0.5);
    let spawn_pos = [0.0, 0.9, spawn_z];
    entities.push(
        EntityDoc::new("player", "Player")
            .with_position(spawn_pos)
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
                shader_params: std::collections::BTreeMap::new(),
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
            })),
    );

    let mut occupied: Vec<([f32; 2], f32)> = vec![([spawn_pos[0], spawn_pos[2]], 1.4)];
    let goal_pos = if include_goal {
        let gx = rng_range(rng, -hw * 0.3, hw * 0.3);
        let gz = (-hd + 1.5).min(-0.5);
        occupied.push(([gx, gz], 1.6));
        Some([gx, 1.0, gz])
    } else {
        None
    };

    let min_x = (-hw + 1.2).min(-0.2);
    let max_x = (hw - 1.2).max(0.2);
    let min_z = (-hd + 1.8).min(-0.2);
    let max_z = (hd - 1.8).max(0.2);

    let mut placed = 0usize;
    let max_attempts = obstacle_count.saturating_mul(24).max(32);
    for _ in 0..max_attempts {
        if placed >= obstacle_count {
            break;
        }
        let sx = rng_range(rng, 0.85, 1.65);
        let sy = rng_range(rng, 0.90, 2.10);
        let sz = rng_range(rng, 0.85, 1.65);
        let x = rng_range(rng, min_x, max_x);
        let z = rng_range(rng, min_z, max_z);
        let r = 0.5 * sx.hypot(sz) + 0.35;
        if occupied
            .iter()
            .any(|&(c, cr)| (x - c[0]).hypot(z - c[1]) < r + cr)
        {
            continue;
        }
        occupied.push(([x, z], r));
        placed += 1;
        let id = format!("obstacle_{placed:02}");
        let name = format!("Obstacle {placed}");
        entities.push(static_box_3d(
            &id,
            &name,
            "obstacle",
            [x, sy * 0.5, z],
            [sx, sy, sz],
            "#e09f5e",
        ));
    }

    if let Some(pos) = goal_pos {
        entities.push(
            EntityDoc::new("goal_finish", "Goal")
                .with_position(pos)
                .with_tag("goal")
                .with_component(Component::Mesh(MeshComponent {
                    asset: "builtin:cylinder".to_string(),
                    material: None,
                    color: Some("#52b788".to_string()),
                    cast_shadow: false,
                    receive_shadow: true,
                    shader: None,
                    shader_params: std::collections::BTreeMap::new(),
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
                    radius: Some(0.8),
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
                    id: "finish".to_string(),
                    label_key: "goal.finish".to_string(),
                    order: Some(1),
                })),
        );
    }

    GeneratedRoom {
        entities,
        assets: BTreeMap::new(),
        bounds,
    }
}

fn generate_room_2d(
    width: f32,
    height: f32,
    obstacle_count: usize,
    include_goal: bool,
    rng: &mut ChaCha8Rng,
) -> GeneratedRoom {
    let hw = width * 0.5;
    let hh = height * 0.5;
    let wall_t = 0.5;
    let outer_w = width + wall_t * 2.0;

    let bounds = Bounds3 {
        min: [-hw - 2.0, -hh - 2.0, -5.0],
        max: [hw + 2.0, hh + 2.0, 5.0],
    };

    let mut entities = Vec::with_capacity(6 + obstacle_count + usize::from(include_goal));
    entities.push(static_rect_2d(
        "floor",
        "Floor",
        "ground",
        [0.0, -hh - wall_t * 0.5, 0.0],
        [outer_w, wall_t],
        "#2f3c4c",
    ));
    entities.push(static_rect_2d(
        "wall_north",
        "North Wall",
        "wall",
        [0.0, hh + wall_t * 0.5, 0.0],
        [outer_w, wall_t],
        "#485568",
    ));
    entities.push(static_rect_2d(
        "wall_west",
        "West Wall",
        "wall",
        [-hw - wall_t * 0.5, 0.0, 0.0],
        [wall_t, height],
        "#485568",
    ));
    entities.push(static_rect_2d(
        "wall_east",
        "East Wall",
        "wall",
        [hw + wall_t * 0.5, 0.0, 0.0],
        [wall_t, height],
        "#485568",
    ));

    let spawn_pos = [(-hw + 1.5).min(-0.5), 0.0, 0.0];
    entities.push(
        EntityDoc::new("player", "Player")
            .with_position(spawn_pos)
            .with_tag("player")
            .with_component(Component::Spawn(SpawnComponent {
                for_kind: "player".to_string(),
                player_index: None,
            }))
            .with_component(Component::Sprite(SpriteComponent {
                asset: None,
                color: Some("#4cc9f0".to_string()),
                size: [0.8, 0.8],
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
                shape: ColliderShape::Circle2d,
                size: None,
                radius: Some(0.4),
                height: None,
                center: [0.0, 0.0, 0.0],
                is_trigger: false,
                friction: Some(0.0),
                restitution: Some(0.0),
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Topdown2d,
                speed: 6.0,
                jump: 0.0,
                gravity: None,
                max_fall_speed: None,
                accel: Some(35.0),
                decel: Some(30.0),
                step_height: None,
                slope_limit_deg: None,
                player_index: None,
                turn_speed_deg: None,
                face_movement: None,
                movement_space: None,
                carry_on_moving_platforms: true,
                coyote_time_s: 0.0,
                jump_buffer_s: 0.0,
            })),
    );

    let mut occupied: Vec<([f32; 2], f32)> = vec![([spawn_pos[0], spawn_pos[1]], 1.4)];
    let goal_pos = if include_goal {
        let gx = (hw - 1.5).max(0.5);
        let gy = rng_range(rng, -hh * 0.3, hh * 0.3);
        occupied.push(([gx, gy], 1.5));
        Some([gx, gy, 0.0])
    } else {
        None
    };

    let min_x = (-hw + 1.8).min(-0.2);
    let max_x = (hw - 1.8).max(0.2);
    let min_y = (-hh + 1.2).min(-0.2);
    let max_y = (hh - 1.2).max(0.2);

    let mut placed = 0usize;
    let max_attempts = obstacle_count.saturating_mul(24).max(32);
    for _ in 0..max_attempts {
        if placed >= obstacle_count {
            break;
        }
        let sx = rng_range(rng, 0.85, 1.55);
        let sy = rng_range(rng, 0.85, 1.55);
        let x = rng_range(rng, min_x, max_x);
        let y = rng_range(rng, min_y, max_y);
        let r = 0.5 * sx.hypot(sy) + 0.35;
        if occupied
            .iter()
            .any(|&(c, cr)| (x - c[0]).hypot(y - c[1]) < r + cr)
        {
            continue;
        }
        occupied.push(([x, y], r));
        placed += 1;
        let id = format!("obstacle_{placed:02}");
        let name = format!("Obstacle {placed}");
        entities.push(static_rect_2d(
            &id,
            &name,
            "obstacle",
            [x, y, 0.0],
            [sx, sy],
            "#e09f5e",
        ));
    }

    if let Some(pos) = goal_pos {
        entities.push(
            EntityDoc::new("goal_finish", "Goal")
                .with_position(pos)
                .with_tag("goal")
                .with_component(Component::Sprite(SpriteComponent {
                    asset: None,
                    color: Some("#52b788".to_string()),
                    size: [1.1, 1.1],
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
                    size: Some([1.1, 1.1, 1.0]),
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
                    id: "finish".to_string(),
                    label_key: "goal.finish".to_string(),
                    order: Some(1),
                })),
        );
    }

    GeneratedRoom {
        entities,
        assets: BTreeMap::new(),
        bounds,
    }
}

fn static_box_3d(
    id: &str,
    name: &str,
    tag: &str,
    pos: [f32; 3],
    size: [f32; 3],
    color: &str,
) -> EntityDoc {
    EntityDoc::new(id, name)
        .with_position(pos)
        .with_tag(tag)
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            color: Some(color.to_string()),
            cast_shadow: tag != "ground",
            receive_shadow: true,
            shader: None,
            shader_params: std::collections::BTreeMap::new(),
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
            size: Some(size),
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

fn static_rect_2d(
    id: &str,
    name: &str,
    tag: &str,
    pos: [f32; 3],
    size: [f32; 2],
    color: &str,
) -> EntityDoc {
    EntityDoc::new(id, name)
        .with_position(pos)
        .with_tag(tag)
        .with_component(Component::Sprite(SpriteComponent {
            asset: None,
            color: Some(color.to_string()),
            size,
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
            size: Some([size[0], size[1], 1.0]),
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
