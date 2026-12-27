use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::json;
use zulvox_contract::{
    AudioAttenuation, AudioBus, Bounds3, ColliderComponent, ColliderShape, Component,
    ControllerComponent, ControllerKind, DestructibleComponent, EntityDoc, HurtboxComponent,
    MeshComponent, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, TriggerComponent,
};
use zulvox_sim::combat::{CombatRuntimeState, MAX_HIT_DEDUPE_PER_ENTITY};
use zulvox_sim::world::{DEFAULT_TOMBSTONE_RETENTION_TICKS, MAX_HEADLESS_QUEUE_LEN};
use zulvox_sim::{AudioDspCommand, GraphicsCommand, InputCommand, World};

fn base_3d_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Sim3Cleanup".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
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
            EntityDoc::new("floor", "Floor")
                .with_position([0.0, -0.5, 0.0])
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
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.8),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                })),
            EntityDoc::new("hero", "Hero")
                .with_position([0.0, 1.0, 0.0])
                .with_tag("player")
                .with_component(Component::Collider(ColliderComponent {
                    shape: ColliderShape::Capsule,
                    size: None,
                    radius: Some(0.4),
                    height: Some(1.6),
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.0),
                    restitution: Some(0.0),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ControllerKind::Character3d,
                    speed: 6.0,
                    jump: 6.0,
                    gravity: None,
                    max_fall_speed: Some(40.0),
                    accel: None,
                    decel: None,
                    step_height: Some(0.3),
                    slope_limit_deg: Some(45.0),
                    player_index: None,
                    turn_speed_deg: None,
                    face_movement: None,
                    movement_space: None,
                    carry_on_moving_platforms: true,
                    coyote_time_s: 0.2,
                    jump_buffer_s: 0.2,
                })),
        ],
        ui: None,
    }
}

fn spawn_projectile_doc(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Dynamic,
            mass: Some(1.0),
            friction: Some(0.1),
            restitution: Some(0.2),
            ccd: false,
            lock_axes: None,
            gravity_scale: 0.2,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Sphere,
            size: None,
            radius: Some(0.25),
            height: None,
            center: [0.0; 3],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Trigger(TriggerComponent {
            event: "proj-hit".to_string(),
            once: true,
        }))
        .with_component(Component::Mesh(MeshComponent::default()))
}

fn spawn_crate_doc(id: &str, pos: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Static,
            mass: None,
            friction: None,
            restitution: None,
            ccd: false,
            lock_axes: None,
            gravity_scale: 1.0,
        }))
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([0.8, 0.8, 0.8]),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: false,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Destructible(DestructibleComponent {
            hp: 10.0,
            max_hp: 10.0,
            shard_count: 6,
            shard_lifetime_s: 0.30,
            ..Default::default()
        }))
}

fn percentile_us(sorted_us: &[u64], pct: f64) -> u64 {
    if sorted_us.is_empty() {
        return 0;
    }
    let idx = (((sorted_us.len() - 1) as f64) * pct).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

#[test]
fn sim3_long_run_projectile_destructible_vfx_stabilizes_counts_bytes_and_tick_time() {
    let mut world = World::from_scene(base_3d_scene(), None, 77);
    assert_eq!(
        world.tombstone_retention_ticks(),
        DEFAULT_TOMBSTONE_RETENTION_TICKS
    );
    world.set_tombstone_retention_ticks(32);

    let mut active_projectiles: Vec<(String, u64)> = Vec::new();
    let mut active_crates: Vec<(String, u64)> = Vec::new();

    let mut max_entities_a = 0usize;
    let mut max_entities_b = 0usize;
    let mut max_tombstones_a = 0usize;
    let mut max_tombstones_b = 0usize;
    let mut max_vfx_a = 0usize;
    let mut max_vfx_b = 0usize;
    let mut max_bytes_a = 0usize;
    let mut max_bytes_b = 0usize;
    let mut times_a_us: Vec<u64> = Vec::new();
    let mut times_b_us: Vec<u64> = Vec::new();

    for tick in 0..1800u64 {
        // Spawn a projectile touching hero sensor periodically, plus a destructible crate.
        if tick.is_multiple_of(4) {
            let pid = format!("proj_{tick}");
            world
                .spawn_entity(spawn_projectile_doc(&pid, [0.0, 1.0, 0.0]))
                .unwrap();
            active_projectiles.push((pid, tick));

            world.emit_event(
                "vfx-burst",
                Some("hero".to_string()),
                None,
                json!({
                    "id": format!("burst_{tick}"),
                    "position": [0.0, 1.2, 0.0],
                    "preset": "burst",
                    "count": 8,
                    "seed": tick + 1
                }),
            );
        }
        if tick.is_multiple_of(12) {
            let cid = format!("crate_{tick}");
            world
                .spawn_entity(spawn_crate_doc(&cid, [4.0, 0.5, 0.0]))
                .unwrap();
            assert!(world.destructible_damage(&cid, 25.0));
            active_crates.push((cid, tick));
        }

        // Despawn aged projectiles & shattered crates after a short lifetime.
        active_projectiles.retain(|(pid, born)| {
            if tick.saturating_sub(*born) >= 10 {
                let _ = world.despawn_entity(pid);
                false
            } else {
                true
            }
        });
        active_crates.retain(|(cid, born)| {
            if tick.saturating_sub(*born) >= 20 {
                let _ = world.despawn_entity(cid);
                false
            } else {
                true
            }
        });

        let t0 = Instant::now();
        world.step_tick();
        let elapsed_us = t0.elapsed().as_micros() as u64;

        // Warmup ticks 0..1000 (saturates MAX_EVENT_HISTORY=512, tombstone window, and 4-digit IDs);
        // compare window A (1000..1400) vs window B (1400..1800).
        if tick >= 1000 {
            let ent_count = world.entities.len();
            let tomb_count = world.dead_tombstones().len();
            let vfx_count = world.vfx.emitters().len();
            let snap_bytes = serde_json::to_vec(&world.snapshot().unwrap())
                .unwrap()
                .len();
            if tick < 1400 {
                max_entities_a = max_entities_a.max(ent_count);
                max_tombstones_a = max_tombstones_a.max(tomb_count);
                max_vfx_a = max_vfx_a.max(vfx_count);
                max_bytes_a = max_bytes_a.max(snap_bytes);
                times_a_us.push(elapsed_us);
            } else {
                max_entities_b = max_entities_b.max(ent_count);
                max_tombstones_b = max_tombstones_b.max(tomb_count);
                max_vfx_b = max_vfx_b.max(vfx_count);
                max_bytes_b = max_bytes_b.max(snap_bytes);
                times_b_us.push(elapsed_us);
            }
        }
    }

    assert!(max_entities_a < 40, "entities A too high: {max_entities_a}");
    assert!(
        max_entities_b <= max_entities_a + 2,
        "entities grew: A={max_entities_a}, B={max_entities_b}"
    );
    assert!(
        max_tombstones_b <= max_tombstones_a + 8,
        "tombstones grew: A={max_tombstones_a}, B={max_tombstones_b}"
    );
    assert!(max_vfx_a <= 12, "VFX emitters A too high: {max_vfx_a}");
    assert!(
        max_vfx_b <= max_vfx_a,
        "VFX emitters grew: A={max_vfx_a}, B={max_vfx_b}"
    );
    assert!(
        max_bytes_b <= max_bytes_a + 2048,
        "snapshot bytes grew: A={max_bytes_a}, B={max_bytes_b}"
    );

    times_a_us.sort_unstable();
    times_b_us.sort_unstable();
    let p95_a = percentile_us(&times_a_us, 0.95);
    let p99_a = percentile_us(&times_a_us, 0.99);
    let p95_b = percentile_us(&times_b_us, 0.95);
    let p99_b = percentile_us(&times_b_us, 0.99);
    // Allow generous OS scheduling headroom while guaranteeing no linear/quadratic blowup.
    assert!(
        p95_b <= p95_a.saturating_mul(3).max(5_000),
        "p95 tick time degraded: A={p95_a}us, B={p95_b}us"
    );
    assert!(
        p99_b <= p99_a.saturating_mul(4).max(10_000),
        "p99 tick time degraded: A={p99_a}us, B={p99_b}us"
    );
}

#[test]
fn sim3_oldest_retained_tick_restore_matches_uninterrupted_during_cleanup() {
    let mut world = World::from_scene(base_3d_scene(), None, 99);
    world.set_tombstone_retention_ticks(32);

    // Spawn a subscene-prefixed entity with a `::` ID and trigger to verify `rsplit_once(':')` pruning.
    let mut sub_trig = EntityDoc::new("zone_a::door", "Door")
        .with_position([0.0, 1.0, 0.0])
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Sphere,
            size: None,
            radius: Some(1.0),
            height: None,
            center: [0.0; 3],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Trigger(TriggerComponent {
            event: "open".to_string(),
            once: true,
        }));
    sub_trig.tags.push("sub".to_string());
    world.spawn_entity(sub_trig).unwrap();

    // Run ticks 1..=30 to fire trigger, spawn/break crates, and start shard/burst cleanup.
    for tick in 1..=30u64 {
        if tick == 5 {
            assert!(world.despawn_entity("zone_a::door"));
            assert!(world.is_entity_dead_or_tombstoned("zone_a::door"));
        }
        if tick == 10 || tick == 22 {
            let cid = format!("crate_{tick}");
            world
                .spawn_entity(spawn_crate_doc(&cid, [3.0, 0.5, 0.0]))
                .unwrap();
            assert!(world.destructible_damage(&cid, 20.0));
        }
        if tick == 25 {
            world.emit_event(
                "vfx-burst",
                Some("hero".to_string()),
                None,
                json!({
                    "id": "mid_burst",
                    "position": [0.0, 1.5, 0.0],
                    "preset": "burst",
                    "count": 6,
                    "seed": 42
                }),
            );
        }
        world.step_tick();
    }

    // Capture oldest retained snapshot while shards, tombstones, and one-shot VFX are mid-cleanup.
    let oldest_snap = world.snapshot().unwrap();
    assert!(world.is_entity_dead_or_tombstoned("zone_a::door"));

    let mut uninterrupted_digests = Vec::new();
    let mut uninterrupted_snaps = Vec::new();
    let drive_tick = |w: &mut World, t: u64| {
        if t == 35 {
            w.apply_input(InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([0.5, 0.0]),
                frames: Some(10),
            });
        }
        if t == 40 {
            let _ = w.spawn_entity(EntityDoc::new("", "AnonProjectile"));
            w.emit_event(
                "vfx-burst",
                None,
                None,
                json!({
                    "id": "post_snap_burst",
                    "position": [1.0, 1.0, 0.0],
                    "preset": "burst",
                    "count": 4,
                    "seed": 101
                }),
            );
        }
        if t == 50 {
            let _ = w.despawn_entity("spawn_1");
        }
        w.step_tick();
    };

    for t in 31..=110u64 {
        drive_tick(&mut world, t);
        uninterrupted_digests.push(world.digest());
        uninterrupted_snaps.push(serde_json::to_vec(&world.snapshot().unwrap()).unwrap());
    }

    // After retention expires, tombstones and expired subscene triggers are cleanly pruned.
    assert!(!world.is_entity_dead_or_tombstoned("zone_a::door"));
    assert!(!world.is_entity_dead_or_tombstoned("spawn_1"));

    // Restore from oldest retained snapshot and step identically: must match bit-for-bit.
    world.restore(&oldest_snap).unwrap();
    for (idx, t) in (31..=110u64).enumerate() {
        drive_tick(&mut world, t);
        assert_eq!(
            world.digest(),
            uninterrupted_digests[idx],
            "digest mismatch at tick {t}"
        );
        let restored_bytes = serde_json::to_vec(&world.snapshot().unwrap()).unwrap();
        assert_eq!(
            restored_bytes, uninterrupted_snaps[idx],
            "snapshot bytes mismatch at tick {t}"
        );
    }

    // Explicit respawn clears tombstone immediately; paused barrier retires dead entities too.
    assert!(world.despawn_entity("crate_10"));
    world.clock.simulation_paused = true;
    world.step_tick();
    assert!(!world.entities.contains_key("crate_10"));
    assert!(world.is_entity_dead_or_tombstoned("crate_10"));
    world
        .spawn_entity(spawn_crate_doc("crate_10", [3.0, 0.5, 0.0]))
        .unwrap();
    assert!(!world.is_entity_dead_or_tombstoned("crate_10"));
}

#[test]
fn sim3_hit_dedupe_and_queues_remain_bounded() {
    // 1. Direct CombatRuntimeState FIFO eviction at MAX_HIT_DEDUPE_PER_ENTITY.
    let mut cb = CombatRuntimeState::default();
    for i in 0..(MAX_HIT_DEDUPE_PER_ENTITY + 40) {
        assert!(cb.record_hit(&format!("hit_{i}")));
    }
    assert_eq!(cb.hit_dedupe.len(), MAX_HIT_DEDUPE_PER_ENTITY);
    assert_eq!(cb.hit_dedupe_order.len(), MAX_HIT_DEDUPE_PER_ENTITY);
    assert!(!cb.record_hit(&format!("hit_{}", MAX_HIT_DEDUPE_PER_ENTITY + 39)));
    assert!(cb.record_hit("hit_0")); // evicted oldest can be recorded again

    // 2. Through World::combat_apply_damage.
    let mut scene = base_3d_scene();
    scene.entities.push(
        EntityDoc::new("target", "Target")
            .with_position([2.0, 1.0, 0.0])
            .with_component(Component::Hurtbox(HurtboxComponent {
                enabled: true,
                team: "enemy".to_string(),
                layer: 1,
                damage_multiplier: 1.0,
                i_frames_s: 0.0,
                ..Default::default()
            })),
    );
    let mut world = World::from_scene(scene, None, 1);
    for i in 0..(MAX_HIT_DEDUPE_PER_ENTITY + 50) {
        assert!(world.combat_apply_damage("target", 1.0, None, Some(&format!("h_{i}")), None));
    }
    let t_cb = world.entities["target"].combat_state.as_ref().unwrap();
    assert_eq!(t_cb.hit_dedupe.len(), MAX_HIT_DEDUPE_PER_ENTITY);
    assert_eq!(t_cb.hit_dedupe_order.len(), MAX_HIT_DEDUPE_PER_ENTITY);
    assert!(!world.combat_apply_damage(
        "target",
        1.0,
        None,
        Some(&format!("h_{}", MAX_HIT_DEDUPE_PER_ENTITY + 49)),
        None
    ));

    // 3. Headless queues bounded at MAX_HEADLESS_QUEUE_LEN (1024), dropping oldest.
    let total_push = MAX_HEADLESS_QUEUE_LEN + 200;
    for i in 0..total_push {
        world.play_sound_with_options(
            format!("sfx_{i}"),
            None,
            1.0,
            false,
            false,
            AudioBus::Sfx,
            AudioAttenuation::Inverse,
            None,
            None,
        );
        world.enqueue_graphics_command(GraphicsCommand::SetUiScale(Some(0.5 + (i as f32) * 0.001)));
        world.queue_rumble(0, 0.5, 0.5, (i as u32) + 1);
        world.enqueue_audio_dsp_command(AudioDspCommand::SetMusicState {
            state: format!("st_{i}"),
        });
        world.dispatch_ui_widget_change(
            "vol_slider",
            Some("ui-audio-bus:sfx"),
            Some(((i % 100) as f32) / 100.0),
            None,
            None,
            None,
            None,
        );
    }

    let audio = world.drain_audio_cues();
    assert_eq!(audio.len(), MAX_HEADLESS_QUEUE_LEN);
    assert_eq!(audio.first().unwrap().asset, "sfx_200");
    assert_eq!(
        audio.last().unwrap().asset,
        format!("sfx_{}", total_push - 1)
    );

    let gfx = world.drain_graphics_commands();
    assert_eq!(gfx.len(), MAX_HEADLESS_QUEUE_LEN);

    let rumbles = world.drain_rumble_commands();
    assert_eq!(rumbles.len(), MAX_HEADLESS_QUEUE_LEN);
    assert_eq!(rumbles.first().unwrap().duration_ms, 201);
    assert_eq!(rumbles.last().unwrap().duration_ms, total_push as u32);

    let dsp = world.drain_audio_dsp_commands();
    assert_eq!(dsp.len(), MAX_HEADLESS_QUEUE_LEN);
    assert!(matches!(
        dsp.first().unwrap(),
        AudioDspCommand::SetMusicState { state } if state == "st_200"
    ));

    let bus_vols = world.drain_audio_bus_volumes();
    assert_eq!(bus_vols.len(), MAX_HEADLESS_QUEUE_LEN);
}
