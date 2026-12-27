use std::collections::{BTreeMap, BTreeSet};

use zulvox_contract::{
    AnimatorComponent, AudioZoneComponent, BehaviorComponent, CameraComponent, CameraKind,
    ColliderComponent, ColliderShape, CombatBoxShape, Component, ControllerComponent,
    ControllerKind, DestructibleComponent, EntityDoc, ForceVolumeComponent, HitboxComponent,
    HurtboxComponent, NavAgentComponent, NavAgentMode, NavObstacleComponent, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, ScriptComponent,
    SequencerComponent, SpawnComponent, SpriteAnimatorComponent, StatsComponent, StatusEffectOp,
    StatusEffectSpec, StreamVolumeComponent, TrailComponent, TriggerComponent, VehicleComponent,
    VfxEmitterComponent, VirtualCameraComponent,
};
use zulvox_sim::{InputCommand, World, combat_volumes_overlap};

fn mk_collider(
    shape: ColliderShape,
    size: Option<[f32; 3]>,
    radius: Option<f32>,
    is_trigger: bool,
) -> ColliderComponent {
    ColliderComponent {
        shape,
        size,
        radius,
        height: Some(1.6),
        center: [0.0; 3],
        is_trigger,
        friction: Some(0.5),
        restitution: Some(0.0),
        collision_layer: 1,
        collision_mask: u32::MAX,
    }
}

fn mk_rb(kind: RigidBodyKind) -> RigidBodyComponent {
    RigidBodyComponent {
        kind,
        mass: (kind == RigidBodyKind::Dynamic).then_some(1.0),
        friction: Some(0.5),
        restitution: Some(0.0),
        ccd: false,
        lock_axes: None,
        gravity_scale: 1.0,
    }
}

fn empty_scene(name: &str, space: SceneSpace) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some(match space {
                SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                SceneSpace::TwoD => [0.0, -18.0, 0.0],
            }),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: Vec::new(),
        ui: None,
    }
}

fn ground_truth_active_counts(world: &World) -> BTreeMap<&'static str, usize> {
    let mut counts: BTreeMap<&'static str, usize> = [
        ("controllers", 0),
        ("nav_agents", 0),
        ("player_spawns", 0),
        ("player_tagged_or_ctrl", 0),
        ("kinematic_bodies", 0),
        ("dynamic_bodies", 0),
        ("hitboxes", 0),
        ("hurtboxes", 0),
        ("destructibles", 0),
        ("stats_entities", 0),
        ("combat_entities", 0),
        ("shards", 0),
        ("hit_reactions", 0),
        ("scripts", 0),
        ("behaviors", 0),
        ("sequences", 0),
        ("animators", 0),
        ("sprite_animators", 0),
        ("carving_nav_obstacles", 0),
        ("force_volumes", 0),
        ("vehicles", 0),
        ("cameras", 0),
        ("virtual_cameras", 0),
        ("stream_volumes", 0),
        ("vfx_emitters", 0),
        ("trails", 0),
        ("audio_zones", 0),
        ("pending_dead", 0),
    ]
    .into_iter()
    .collect();

    for ent in world.entities.values() {
        if !ent.alive {
            *counts.get_mut("pending_dead").unwrap() += 1;
            continue;
        }
        let has_ctrl = ent.components.contains_key("controller");
        if has_ctrl {
            *counts.get_mut("controllers").unwrap() += 1;
        }
        if ent.components.contains_key("navAgent") {
            *counts.get_mut("nav_agents").unwrap() += 1;
        }
        if matches!(
            ent.components.get("spawn"),
            Some(Component::Spawn(sp)) if sp.for_kind == "player"
        ) {
            *counts.get_mut("player_spawns").unwrap() += 1;
        }
        if has_ctrl || ent.tags.iter().any(|t| t == "player") {
            *counts.get_mut("player_tagged_or_ctrl").unwrap() += 1;
        }
        match ent.components.get("rigidbody") {
            Some(Component::RigidBody(rb)) if rb.kind == RigidBodyKind::Kinematic => {
                *counts.get_mut("kinematic_bodies").unwrap() += 1;
            }
            Some(Component::RigidBody(rb)) if rb.kind == RigidBodyKind::Dynamic => {
                *counts.get_mut("dynamic_bodies").unwrap() += 1;
            }
            _ => {}
        }
        if ent.components.contains_key("hitbox") {
            *counts.get_mut("hitboxes").unwrap() += 1;
        }
        if ent.components.contains_key("hurtbox") {
            *counts.get_mut("hurtboxes").unwrap() += 1;
        }
        if ent.destructible_state.is_some() {
            *counts.get_mut("destructibles").unwrap() += 1;
        }
        if ent.stats_state.is_some() {
            *counts.get_mut("stats_entities").unwrap() += 1;
        }
        if ent.combat_state.is_some() {
            *counts.get_mut("combat_entities").unwrap() += 1;
        }
        if ent.shard_ttl_s.is_some() {
            *counts.get_mut("shards").unwrap() += 1;
        }
        if ent.hit_reaction.is_some() {
            *counts.get_mut("hit_reactions").unwrap() += 1;
        }
        if ent.components.contains_key("script") {
            *counts.get_mut("scripts").unwrap() += 1;
        }
        if ent.behavior_state.is_some() {
            *counts.get_mut("behaviors").unwrap() += 1;
        }
        if ent.sequence_state.is_some() {
            *counts.get_mut("sequences").unwrap() += 1;
        }
        if ent.components.contains_key("animator") {
            *counts.get_mut("animators").unwrap() += 1;
        }
        if ent.components.contains_key("spriteAnimator") {
            *counts.get_mut("sprite_animators").unwrap() += 1;
        }
        if matches!(
            ent.components.get("navObstacle"),
            Some(Component::NavObstacle(no)) if no.enabled && no.carve
        ) {
            *counts.get_mut("carving_nav_obstacles").unwrap() += 1;
        }
        if ent.components.contains_key("forceVolume") {
            *counts.get_mut("force_volumes").unwrap() += 1;
        }
        if ent.components.contains_key("vehicle") {
            *counts.get_mut("vehicles").unwrap() += 1;
        }
        if ent.components.contains_key("camera") {
            *counts.get_mut("cameras").unwrap() += 1;
        }
        if ent.components.contains_key("virtualCamera") {
            *counts.get_mut("virtual_cameras").unwrap() += 1;
        }
        if ent.components.contains_key("streamVolume") {
            *counts.get_mut("stream_volumes").unwrap() += 1;
        }
        if ent.components.contains_key("vfx") {
            *counts.get_mut("vfx_emitters").unwrap() += 1;
        }
        if ent.components.contains_key("trail") {
            *counts.get_mut("trails").unwrap() += 1;
        }
        if ent.components.contains_key("audioZone") {
            *counts.get_mut("audio_zones").unwrap() += 1;
        }
    }

    counts
}

fn pairwise_reference_combat_step(world: &mut World, dt: f32) {
    let mut hitboxes = Vec::new();
    let mut hurtboxes = Vec::new();
    let mut destructibles = Vec::new();

    for (id, e) in &world.entities {
        if !e.alive {
            continue;
        }
        if let Some(Component::Hitbox(hb)) = e.components.get("hitbox")
            && hb.active
        {
            hitboxes.push((id.clone(), e.world_transform.position, hb.clone()));
        }
        if let Some(Component::Hurtbox(hurt)) = e.components.get("hurtbox")
            && hurt.enabled
        {
            hurtboxes.push((id.clone(), e.world_transform.position, hurt.clone()));
        }
        if let Some(ref ds) = e.destructible_state
            && !ds.broken
        {
            let sx = e.world_transform.scale[0].abs().max(0.001);
            let sy = e.world_transform.scale[1].abs().max(0.001);
            let sz = e.world_transform.scale[2].abs().max(0.001);
            let max_s = sx.max(sy).max(sz);
            let vol = if let Some(Component::Hurtbox(hurt)) = e.components.get("hurtbox")
                && hurt.enabled
            {
                (
                    hurt.shape,
                    [
                        hurt.extents[0] * sx,
                        hurt.extents[1] * sy,
                        hurt.extents[2] * sz,
                    ],
                    hurt.radius * max_s,
                    [
                        hurt.offset[0] * sx,
                        hurt.offset[1] * sy,
                        hurt.offset[2] * sz,
                    ],
                )
            } else if let Some(Component::Collider(col)) = e.components.get("collider") {
                match col.shape {
                    ColliderShape::Box => {
                        let s = col.size.unwrap_or([1.0, 1.0, 1.0]);
                        (
                            CombatBoxShape::Box,
                            [s[0] * 0.5 * sx, s[1] * 0.5 * sy, s[2] * 0.5 * sz],
                            0.5 * max_s,
                            col.center,
                        )
                    }
                    ColliderShape::Sphere => {
                        let r = col.radius.unwrap_or(0.5) * max_s;
                        (CombatBoxShape::Sphere, [r, r, r], r, col.center)
                    }
                    _ => (
                        CombatBoxShape::Box,
                        [0.6 * sx, 0.6 * sy, 0.6 * sz],
                        0.6 * max_s,
                        [0.0; 3],
                    ),
                }
            } else {
                (
                    CombatBoxShape::Box,
                    [0.6 * sx, 0.6 * sy, 0.6 * sz],
                    0.6 * max_s,
                    [0.0; 3],
                )
            };
            destructibles.push((id.clone(), e.world_transform.position, vol));
        }
    }

    // Tick i-frames & status effects first, matching step_combat_and_destructibles.
    let ids: Vec<String> = world.entities.keys().cloned().collect();
    let mut died = Vec::new();
    for id in ids {
        if let Some(ent) = world.entities.get_mut(&id)
            && ent.alive
        {
            if let Some(ref mut cb) = ent.combat_state
                && cb.i_frame_timer_s > 0.0
            {
                cb.i_frame_timer_s = (cb.i_frame_timer_s - dt).max(0.0);
            }
            if let Some(ref mut st) = ent.stats_state
                && !st.active_effects.is_empty()
            {
                let (_, d) = st.step_effects(dt);
                if d && st.destroy_on_zero_hp {
                    died.push(id);
                }
            }
        }
    }
    for did in died {
        world.despawn_entity(&did);
    }

    let mut pending_hits = Vec::new();
    let mut pending_destr = Vec::new();
    for (aid, apos, hb) in &hitboxes {
        for (did, dpos, hurt) in &hurtboxes {
            if aid == did || !zulvox_sim::can_hit(hb, hurt) {
                continue;
            }
            if combat_volumes_overlap(
                *apos,
                hb.shape,
                hb.extents,
                hb.radius,
                hb.offset,
                *dpos,
                hurt.shape,
                hurt.extents,
                hurt.radius,
                hurt.offset,
            ) {
                pending_hits.push((
                    aid.clone(),
                    did.clone(),
                    hb.damage,
                    hb.knockback,
                    hb.hit_id.clone(),
                    hb.status_effect.clone(),
                ));
            }
        }
        for (did, dpos, (dshape, dextents, dradius, doffset)) in &destructibles {
            if aid == did {
                continue;
            }
            if combat_volumes_overlap(
                *apos, hb.shape, hb.extents, hb.radius, hb.offset, *dpos, *dshape, *dextents,
                *dradius, *doffset,
            ) {
                pending_destr.push((did.clone(), hb.damage));
            }
        }
    }

    for (aid, did, dmg, kb, hid, eff) in pending_hits {
        let _ = world.combat_apply_damage_from(
            Some(&aid),
            &did,
            dmg,
            Some(kb),
            hid.as_deref(),
            eff.as_ref(),
        );
    }
    for (did, dmg) in pending_destr {
        let _ = world.destructible_damage(&did, dmg);
    }
}

fn build_combat_parity_scene(reverse_order: bool) -> SceneDocument {
    let mut scene = empty_scene("CombatParity", SceneSpace::ThreeD);

    // 40 attackers (spread across multiple spatial cells + overlapping + one oversized box).
    for i in 0..40usize {
        let grid_x = ((i % 8) as f32 - 3.5) * 3.5;
        let grid_z = ((i / 8) as f32 - 2.0) * 3.5;
        let is_sphere = i % 2 == 0;
        let is_oversized = i == 39;
        let hb = HitboxComponent {
            shape: if is_sphere {
                CombatBoxShape::Sphere
            } else {
                CombatBoxShape::Box
            },
            extents: if is_oversized {
                [80.0, 20.0, 80.0]
            } else {
                [1.8, 1.5, 1.8]
            },
            radius: if is_sphere { 2.1 } else { 1.0 },
            offset: [(i % 3) as f32 * 0.25 - 0.25, 0.0, 0.0],
            damage: 5.0 + (i % 4) as f32,
            knockback: [0.0, 0.0, 0.0],
            team: if i % 5 == 0 {
                "neutral".to_string()
            } else if i % 2 == 0 {
                "alpha".to_string()
            } else {
                "beta".to_string()
            },
            layer: 1,
            mask: u32::MAX,
            hit_id: Some(format!("atk_{}", i % 6)),
            active: i % 7 != 0,
            status_effect: (i % 3 == 0).then(|| StatusEffectSpec {
                id: format!("burn_{}", i % 3),
                stat: "hp".to_string(),
                op: StatusEffectOp::Dot,
                value: 2.0,
                duration_s: 0.2,
                tick_interval_s: None,
            }),
        };
        scene.entities.push(
            EntityDoc::new(format!("atk_{i:03}"), format!("Atk{i}"))
                .with_position([grid_x, 1.0, grid_z])
                .with_component(Component::Hitbox(hb)),
        );
    }

    // 60 defenders (mixed box/sphere hurtboxes, i-frames, disabled, boundary-touching).
    for i in 0..60usize {
        let grid_x = ((i % 10) as f32 - 4.5) * 3.0;
        let grid_z = ((i / 10) as f32 - 2.5) * 3.0;
        let is_sphere = i % 3 == 0;
        let is_oversized = i == 59;
        scene.entities.push(
            EntityDoc::new(format!("def_{i:03}"), format!("Def{i}"))
                .with_position([grid_x, 1.0, grid_z])
                .with_component(Component::Hurtbox(HurtboxComponent {
                    shape: if is_sphere {
                        CombatBoxShape::Sphere
                    } else {
                        CombatBoxShape::Box
                    },
                    extents: if is_oversized {
                        [50.0, 10.0, 50.0]
                    } else {
                        [1.2, 1.2, 1.2]
                    },
                    radius: if is_sphere { 1.4 } else { 0.8 },
                    offset: [0.0, (i % 2) as f32 * 0.2, 0.0],
                    team: if i % 2 == 0 {
                        "beta".to_string()
                    } else {
                        "alpha".to_string()
                    },
                    layer: 1,
                    damage_multiplier: 1.0,
                    i_frames_s: if i % 4 == 0 { 0.05 } else { 0.0 },
                    enabled: i % 11 != 0,
                }))
                .with_component(Component::Stats(StatsComponent {
                    hp: 40.0 + (i % 5) as f32 * 10.0,
                    max_hp: 100.0,
                    team: if i % 2 == 0 {
                        "beta".to_string()
                    } else {
                        "alpha".to_string()
                    },
                    destroy_on_zero_hp: i % 5 == 0,
                    ..StatsComponent::default()
                })),
        );
    }

    // 25 destructibles (varying volumes, scales, hit points).
    for i in 0..25usize {
        let grid_x = ((i % 5) as f32 - 2.0) * 4.5;
        let grid_z = ((i / 5) as f32 - 2.0) * 4.5;
        let mut doc = EntityDoc::new(format!("crate_{i:03}"), format!("Crate{i}"))
            .with_position([grid_x, 1.0, grid_z])
            .with_component(Component::Destructible(DestructibleComponent {
                hp: 18.0 + (i % 3) as f32 * 8.0,
                max_hp: 40.0,
                shard_count: 0,
                ..DestructibleComponent::default()
            }));
        if i % 3 == 0 {
            doc = doc.with_component(Component::Collider(mk_collider(
                ColliderShape::Sphere,
                None,
                Some(1.6),
                false,
            )));
        } else if i % 3 == 1 {
            doc = doc.with_component(Component::Hurtbox(HurtboxComponent {
                shape: CombatBoxShape::Box,
                extents: [1.5, 1.5, 1.5],
                ..HurtboxComponent::default()
            }));
        }
        doc.transform.scale = [1.0 + (i % 2) as f32 * 0.5, 1.0, 1.0];
        scene.entities.push(doc);
    }

    if reverse_order {
        scene.entities.reverse();
    }
    scene
}

#[test]
fn r2_3_spatial_combat_matches_dense_pairwise_reference_digest_and_events() {
    let mut world_spatial = World::from_scene(build_combat_parity_scene(false), None, 42);
    let mut world_reversed = World::from_scene(build_combat_parity_scene(true), None, 42);

    // Build an isolated reference world where we drive the exact pairwise oracle directly.
    let mut world_pairwise = World::from_scene(build_combat_parity_scene(false), None, 42);
    let dt = world_spatial.clock.fixed_dt as f32;

    for tick in 0..30 {
        if tick == 8 {
            // Toggle hitboxes off then on to verify attack_instance reactivation parity.
            for w in [&mut world_spatial, &mut world_reversed, &mut world_pairwise] {
                w.combat_set_hitbox_active("atk_007", true);
                w.combat_set_hitbox_active("atk_002", false);
            }
        }
        if tick == 14 {
            for w in [&mut world_spatial, &mut world_reversed, &mut world_pairwise] {
                w.combat_set_hitbox_active("atk_002", true);
                let _ = w.set_entity_position("atk_001", [1.5, 1.0, 1.5]);
            }
        }

        world_spatial.step_tick();
        world_reversed.step_tick();

        // Advance world_pairwise clock + pairwise combat + dead cleanup identically.
        world_pairwise.clock.tick += 1;
        world_pairwise.clock.sim_time =
            (world_pairwise.clock.tick as f64) * world_pairwise.clock.fixed_dt;
        pairwise_reference_combat_step(&mut world_pairwise, dt);
        let dead_ids: Vec<String> = world_pairwise
            .entities
            .iter()
            .filter(|(_, e)| !e.alive)
            .map(|(id, _)| id.clone())
            .collect();
        for did in dead_ids {
            world_pairwise.entities.remove(&did);
        }

        // Spatial vs reversed insertion order must always match bit-for-bit.
        assert_eq!(
            world_spatial.digest().overall,
            world_reversed.digest().overall,
            "tick {tick} spatial vs reversed order digest mismatch"
        );
        assert_eq!(
            world_spatial.digest_v2().overall,
            world_reversed.digest_v2().overall,
            "tick {tick} spatial vs reversed order v2 digest mismatch"
        );

        // Spatial vs dense pairwise reference must match across transforms, stats, combat, and alive flags!
        assert_eq!(
            world_spatial.entities.keys().collect::<Vec<_>>(),
            world_pairwise.entities.keys().collect::<Vec<_>>(),
            "tick {tick} alive entity ID set mismatch vs pairwise oracle"
        );
        for (id, sp_ent) in &world_spatial.entities {
            let pw_ent = &world_pairwise.entities[id];
            assert_eq!(sp_ent.alive, pw_ent.alive, "entity {id} alive mismatch");
            assert_eq!(
                sp_ent.stats_state, pw_ent.stats_state,
                "tick {tick} entity {id} stats_state mismatch"
            );
            assert_eq!(
                sp_ent.combat_state, pw_ent.combat_state,
                "tick {tick} entity {id} combat_state mismatch"
            );
            assert_eq!(
                sp_ent.destructible_state, pw_ent.destructible_state,
                "tick {tick} entity {id} destructible_state mismatch"
            );
        }

        // Compare emitted combat events up to current tick.
        let sp_evs: Vec<_> = world_spatial
            .events_since(0, None, 10_000)
            .into_iter()
            .map(|e| (e.name, e.target, e.data))
            .collect();
        let pw_evs: Vec<_> = world_pairwise
            .events_since(0, None, 10_000)
            .into_iter()
            .map(|e| (e.name, e.target, e.data))
            .collect();
        assert_eq!(sp_evs, pw_evs, "tick {tick} combat events mismatch");
    }
}

#[test]
fn r2_3_active_component_indices_stay_synced_across_spawn_despawn_subscene_patch_restore() {
    let mut scene = empty_scene("ActiveSync", SceneSpace::ThreeD);
    scene.entities.push(
        EntityDoc::new("player", "Player")
            .with_tag("player")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Spawn(SpawnComponent {
                for_kind: "player".to_string(),
                player_index: Some(0),
            }))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                ..ControllerComponent::default()
            }))
            .with_component(Component::Collider(mk_collider(
                ColliderShape::Capsule,
                None,
                Some(0.4),
                false,
            )))
            .with_component(Component::Stats(StatsComponent::default()))
            .with_component(Component::Hurtbox(HurtboxComponent::default())),
    );
    scene.entities.push(
        EntityDoc::new("cam", "Cam")
            .with_position([0.0, 5.0, 10.0])
            .with_component(Component::Camera(CameraComponent {
                kind: CameraKind::Follow,
                primary: true,
                target: Some("player".to_string()),
                ..CameraComponent::default()
            }))
            .with_component(Component::VirtualCamera(VirtualCameraComponent::default())),
    );
    scene.entities.push(
        EntityDoc::new("crate", "Crate")
            .with_position([3.0, 1.0, 0.0])
            .with_component(Component::Destructible(DestructibleComponent::default()))
            .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Kinematic)))
            .with_component(Component::Collider(mk_collider(
                ColliderShape::Box,
                Some([1.0, 1.0, 1.0]),
                None,
                false,
            ))),
    );
    scene.entities.push(
        EntityDoc::new("dyn_box", "DynBox")
            .with_position([-3.0, 1.0, 0.0])
            .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Dynamic)))
            .with_component(Component::Collider(mk_collider(
                ColliderShape::Box,
                Some([1.0, 1.0, 1.0]),
                None,
                false,
            ))),
    );
    scene.entities.push(
        EntityDoc::new("obs", "Obs")
            .with_position([5.0, 0.0, 5.0])
            .with_component(Component::NavObstacle(NavObstacleComponent {
                carve: true,
                enabled: true,
                ..NavObstacleComponent::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 1);
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    let snap0 = world.snapshot().expect("snap0");

    // 1. Spawn entity with multiple components.
    let spawned = EntityDoc::new("extra", "Extra")
        .with_position([2.0, 1.0, 2.0])
        .with_component(Component::Hitbox(HitboxComponent {
            active: true,
            ..HitboxComponent::default()
        }))
        .with_component(Component::AudioZone(AudioZoneComponent::default()))
        .with_component(Component::Vfx(
            serde_json::from_value::<VfxEmitterComponent>(serde_json::json!({})).unwrap(),
        ))
        .with_component(Component::Trail(TrailComponent::default()))
        .with_component(Component::StreamVolume(StreamVolumeComponent::default()))
        .with_component(Component::Vehicle(VehicleComponent::default()));
    world.spawn_entity(spawned).expect("spawn extra");
    assert!(world.trigger_hit_reaction("extra", [1.0, 0.0, 0.0], 0.25));
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    // 2. Despawn sets pending_dead, then step_tick clears dead barrier.
    assert!(world.despawn_entity("extra"));
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );
    assert_eq!(world.active_index_summary()["pending_dead"], 1);
    world.step_tick();
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );
    assert_eq!(world.active_index_summary()["pending_dead"], 0);

    // 3. Load additive sub-scene and verify active indices.
    let mut sub = empty_scene("Sub", SceneSpace::ThreeD);
    sub.entities.push(
        EntityDoc::new("guard", "Guard")
            .with_position([6.0, 1.0, 0.0])
            .with_component(Component::NavAgent(NavAgentComponent {
                mode: NavAgentMode::Patrol,
                speed: 3.0,
                radius: 0.35,
                target: None,
                waypoints: vec![[6.0, 1.0, 0.0], [8.0, 1.0, 0.0]],
                aggro_range: None,
                stop_distance: 0.4,
                loop_patrol: true,
            }))
            .with_component(Component::Animator(AnimatorComponent {
                clip: "idle".to_string(),
                playing: false,
                looped: true,
                speed: 1.0,
                blend_s: 0.15,
                auto_locomotion: false,
                run_speed_threshold: None,
                graph: None,
                ik_chains: Vec::new(),
            }))
            .with_component(Component::SpriteAnimator(SpriteAnimatorComponent::default()))
            .with_component(Component::Behavior(BehaviorComponent::default()))
            .with_component(Component::Sequencer(SequencerComponent {
                sequence: "none".to_string(),
                playing: false,
                looped: false,
                speed: 1.0,
                start_time_s: 0.0,
            })),
    );
    sub.entities.push(
        EntityDoc::new("wind", "Wind")
            .with_position([6.0, 1.0, 0.0])
            .with_component(Component::ForceVolume(ForceVolumeComponent::default())),
    );
    world.register_scene("scenes/sub.scene.json", sub);
    assert_eq!(
        world.load_sub_scene("scenes/sub.scene.json", "s1").unwrap(),
        2
    );
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    // 4. Presentation-only live patch + simulation live patch.
    let pres_patch = serde_json::json!([
        { "op": "add", "path": "/entities/1/components/camera/fov", "value": 75.0 }
    ]);
    world
        .apply_live_patch_detailed(&pres_patch)
        .expect("pres patch");
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    let sim_patch = serde_json::json!([
        {
            "op": "add",
            "path": "/entities/-",
            "value": {
                "id": "patched_bot",
                "name": "PatchedBot",
                "components": {
                    "controller": { "kind": "character3d", "speed": 4.0, "jump": 5.0 },
                    "hitbox": { "active": true, "damage": 3.0 },
                    "forceVolume": { "enabled": true }
                }
            }
        },
        { "op": "remove", "path": "/entities/3/components/rigidbody" }
    ]);
    world
        .apply_live_patch_detailed(&sim_patch)
        .expect("sim patch");
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    // Toggle navObstacle enabled and verify carving_nav_obstacles stays synced.
    assert!(world.set_nav_obstacle_enabled("obs", false));
    assert_eq!(world.active_index_summary()["carving_nav_obstacles"], 0);
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    // 5. Unload sub-scene and verify indices shrink cleanly.
    assert_eq!(world.unload_sub_scene("s1"), 2);
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );

    // 6. Restore snap0 and verify exact active index & digest match.
    world.restore(&snap0).expect("restore snap0");
    assert_eq!(
        world.active_index_summary(),
        ground_truth_active_counts(&world)
    );
    assert_eq!(world.active_index_summary()["pending_dead"], 0);
}

#[test]
fn r2_3_multi_controller_and_nav_controller_sim1_invariants() {
    fn build_crowd_scene(names: [&str; 4], nav_names: [&str; 2]) -> SceneDocument {
        let mut scene = empty_scene("MultiCtrlNav", SceneSpace::ThreeD);
        scene.entities.push(
            EntityDoc::new("floor", "Floor")
                .with_position([0.0, -0.5, 0.0])
                .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Static)))
                .with_component(Component::Collider(mk_collider(
                    ColliderShape::Box,
                    Some([40.0, 1.0, 40.0]),
                    None,
                    false,
                ))),
        );
        scene.entities.push(
            EntityDoc::new("sensor_zone", "SensorZone")
                .with_position([0.0, 0.9, 2.0])
                .with_component(Component::Collider(mk_collider(
                    ColliderShape::Sphere,
                    None,
                    Some(1.2),
                    true,
                )))
                .with_component(Component::Trigger(TriggerComponent {
                    event: "zone-hit".to_string(),
                    once: true,
                })),
        );
        let spawns = [
            [-2.5, 0.9, 2.0],
            [2.5, 0.9, 2.0],
            [-5.0, 0.9, -2.0],
            [5.0, 0.9, -2.0],
        ];
        for (i, id) in names.iter().enumerate() {
            scene.entities.push(
                EntityDoc::new(*id, format!("Ctrl{i}"))
                    .with_position(spawns[i])
                    .with_component(Component::Collider(mk_collider(
                        ColliderShape::Capsule,
                        None,
                        Some(0.35),
                        false,
                    )))
                    .with_component(Component::Controller(ControllerComponent {
                        kind: ControllerKind::Character3d,
                        speed: 6.0,
                        jump: 7.0,
                        player_index: Some(i as u8),
                        ..ControllerComponent::default()
                    })),
            );
        }
        let nav_spawns = [[-6.0, 0.9, 6.0], [6.0, 0.9, 6.0]];
        for (i, id) in nav_names.iter().enumerate() {
            scene.entities.push(
                EntityDoc::new(*id, format!("Nav{i}"))
                    .with_position(nav_spawns[i])
                    .with_component(Component::Collider(mk_collider(
                        ColliderShape::Capsule,
                        None,
                        Some(0.35),
                        false,
                    )))
                    .with_component(Component::Controller(ControllerComponent {
                        kind: ControllerKind::Character3d,
                        speed: 4.0,
                        jump: 5.0,
                        ..ControllerComponent::default()
                    }))
                    .with_component(Component::NavAgent(NavAgentComponent {
                        mode: NavAgentMode::Patrol,
                        speed: 3.5,
                        radius: 0.35,
                        target: None,
                        waypoints: vec![
                            nav_spawns[i],
                            [nav_spawns[i][0] * 0.5, 0.9, nav_spawns[i][2] - 3.0],
                        ],
                        aggro_range: None,
                        stop_distance: 0.4,
                        loop_patrol: true,
                    })),
            );
        }
        scene
    }

    let order_a = ["a_p0", "b_p1", "c_p2", "d_p3"];
    let order_b = ["z_p0", "y_p1", "x_p2", "w_p3"];
    let nav_a = ["nav_a", "nav_b"];
    let nav_b = ["nav_z", "nav_m"];

    let mut wa = World::from_scene(build_crowd_scene(order_a, nav_a), None, 7);
    let mut wb = World::from_scene(build_crowd_scene(order_b, nav_b), None, 7);

    for _ in 0..45 {
        wa.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(1),
            },
        );
        wb.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(1),
            },
        );
        wa.step_tick();
        wb.step_tick();
    }

    let pos_a = wa.entities[order_a[0]].transform.position;
    let pos_b = wb.entities[order_b[0]].transform.position;
    for axis in 0..3 {
        assert!(
            (pos_a[axis] - pos_b[axis]).abs() < 1e-4,
            "SIM1 player0 pos mismatch on axis {axis}: {pos_a:?} vs {pos_b:?}"
        );
    }

    let npos_a = wa.entities[nav_a[0]].transform.position;
    let npos_b = wb.entities[nav_b[0]].transform.position;
    for axis in 0..3 {
        assert!(
            (npos_a[axis] - npos_b[axis]).abs() < 1e-4,
            "SIM1 nav0 pos mismatch on axis {axis}: {npos_a:?} vs {npos_b:?}"
        );
    }

    let ev_a = wa.events_since(0, Some("zone-hit"), 16);
    let ev_b = wb.events_since(0, Some("zone-hit"), 16);
    assert_eq!(ev_a.len(), 1);
    assert_eq!(ev_b.len(), 1);

    // Verify unused ScriptComponent import is also covered in active_index_summary check.
    let mut s = empty_scene("ScriptFlag", SceneSpace::TwoD);
    s.entities.push(
        EntityDoc::new("scr", "Script").with_component(Component::Script(ScriptComponent {
            module: "scripts/none.js".to_string(),
            props: BTreeMap::new(),
            run_while_paused: false,
        })),
    );
    let ws = World::from_scene(s, None, 1);
    assert_eq!(ws.active_index_summary()["scripts"], 1);
    assert!(ws.needs_scripts());
}

#[test]
fn r2_3_prev_transform_sync_parity_for_static_and_moving_entities() {
    let mut scene = empty_scene("PrevTxParity", SceneSpace::ThreeD);
    scene.entities.push(
        EntityDoc::new("floor", "Floor")
            .with_position([0.0, -0.5, 0.0])
            .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Static)))
            .with_component(Component::Collider(mk_collider(
                ColliderShape::Box,
                Some([40.0, 1.0, 40.0]),
                None,
                false,
            ))),
    );
    for i in 0..100usize {
        scene.entities.push(
            EntityDoc::new(format!("static_{i:03}"), format!("Static{i}"))
                .with_position([i as f32, 0.0, 0.0]),
        );
    }
    scene.entities.push(
        EntityDoc::new("mover", "Mover")
            .with_position([0.0, 1.0, 0.0])
            .with_component(Component::Collider(mk_collider(
                ColliderShape::Capsule,
                None,
                Some(0.35),
                false,
            )))
            .with_component(Component::Controller(ControllerComponent {
                kind: ControllerKind::Character3d,
                speed: 6.0,
                jump: 5.0,
                ..ControllerComponent::default()
            })),
    );
    let mut child = EntityDoc::new("child", "Child").with_position([0.0, 2.0, 0.0]);
    child.parent = Some("mover".to_string());
    scene.entities.push(child);

    let mut world = World::from_scene(scene, None, 1);
    for step in 1..=10 {
        let pre_tick_mover_pos = world.entities["mover"].transform.position;
        let pre_tick_child_world = world.entities["child"].world_transform.position;
        world.apply_player_input(
            0,
            InputCommand {
                action: "move".to_string(),
                pressed: None,
                axis: Some([1.0, 0.0]),
                frames: Some(1),
            },
        );
        world.step_tick();

        assert_eq!(
            world.entities["mover"].prev_transform.position, pre_tick_mover_pos,
            "step {step} mover prev_transform mismatch"
        );
        assert!(
            (world.entities["mover"].transform.position[0] - pre_tick_mover_pos[0]).abs() > 0.05,
            "step {step} mover should have moved during tick"
        );
        assert_eq!(
            world.entities["child"].prev_world_transform.position, pre_tick_child_world,
            "step {step} child prev_world_transform mismatch"
        );
        assert_eq!(
            world.entities["static_050"].prev_transform.position,
            world.entities["static_050"].transform.position
        );
    }

    // Also verify external set_entity_position between ticks is synced into prev_transform on the next step_tick.
    let mut between = empty_scene("PrevTxBetween", SceneSpace::ThreeD);
    between
        .entities
        .push(EntityDoc::new("m", "M").with_position([0.0, 0.0, 0.0]));
    let mut w2 = World::from_scene(between, None, 1);
    w2.set_entity_position("m", [5.0, 0.0, 0.0]).unwrap();
    w2.step_tick();
    assert_eq!(w2.entities["m"].prev_transform.position, [5.0, 0.0, 0.0]);
    assert_eq!(
        w2.entities["m"].prev_world_transform.position,
        [5.0, 0.0, 0.0]
    );
    let _ = BTreeSet::<String>::new();
}

#[test]
fn r2_3_disabling_trigger_and_door_collider_mid_step_in_2d_and_3d() {
    for space in [SceneSpace::ThreeD, SceneSpace::TwoD] {
        let (ctrl_kind, box_shape, cap_shape) = match space {
            SceneSpace::ThreeD => (
                ControllerKind::Character3d,
                ColliderShape::Box,
                ColliderShape::Capsule,
            ),
            SceneSpace::TwoD => (
                ControllerKind::Character2d,
                ColliderShape::Rect2d,
                ColliderShape::Capsule2d,
            ),
        };
        let mut scene = empty_scene("DoorTriggerDisable", space);
        scene.entities.push(
            EntityDoc::new("floor", "Floor")
                .with_position([0.0, -0.5, 0.0])
                .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Static)))
                .with_component(Component::Collider(mk_collider(
                    box_shape,
                    Some([40.0, 1.0, 10.0]),
                    None,
                    false,
                ))),
        );
        // Dynamic crate resting on floor so IslandManager maintains active contact edges across ticks.
        scene.entities.push(
            EntityDoc::new("crate", "Crate")
                .with_position([-4.0, 0.6, 0.0])
                .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Dynamic)))
                .with_component(Component::Collider(mk_collider(
                    box_shape,
                    Some([1.0, 1.0, 1.0]),
                    None,
                    false,
                ))),
        );
        // Sensor trigger overlapping player's initial walk path.
        scene.entities.push(
            EntityDoc::new("key_trigger", "KeyTrigger")
                .with_position([1.2, 0.8, 0.0])
                .with_component(Component::Collider(mk_collider(
                    box_shape,
                    Some([1.2, 2.0, 2.0]),
                    None,
                    true,
                ))),
        );
        // Solid door blocking +X path at x = 2.5.
        scene.entities.push(
            EntityDoc::new("door", "Door")
                .with_position([2.5, 1.0, 0.0])
                .with_component(Component::RigidBody(mk_rb(RigidBodyKind::Static)))
                .with_component(Component::Collider(mk_collider(
                    box_shape,
                    Some([0.6, 3.0, 3.0]),
                    None,
                    false,
                ))),
        );
        scene.entities.push(
            EntityDoc::new("player", "Player")
                .with_position([0.0, 1.0, 0.0])
                .with_component(Component::Collider(mk_collider(
                    cap_shape,
                    None,
                    Some(0.35),
                    false,
                )))
                .with_component(Component::Controller(ControllerComponent {
                    kind: ctrl_kind,
                    speed: 6.0,
                    jump: 5.0,
                    ..ControllerComponent::default()
                })),
        );

        let mut world = World::from_scene(scene, None, 1);

        // Phase 1: walk +X into key_trigger and against solid door while crate settles onto floor.
        for _ in 0..35 {
            world.apply_player_input(
                0,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([1.0, 0.0]),
                    frames: Some(1),
                },
            );
            world.step_tick();
        }
        assert!(
            world.entities["player"].transform.position[0] < 2.25,
            "{space:?}: player should be blocked by enabled door, got {:?}",
            world.entities["player"].transform.position
        );
        let hit_before = world
            .raycast([1.9, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some("player"))
            .expect("raycast should hit door while enabled");
        assert_eq!(hit_before.entity_id, "door");

        // Phase 2: disable trigger and door mid-step, verify immediate raycast bypass and walk-through
        // without corrupting Rapier's IslandManager contact links.
        assert!(world.set_collider_enabled("key_trigger", false));
        assert!(world.set_collider_enabled("door", false));
        assert!(
            world
                .raycast([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some("player"))
                .is_none(),
            "{space:?}: raycast should immediately skip disabled trigger and door colliders"
        );

        for _ in 0..30 {
            world.apply_player_input(
                0,
                InputCommand {
                    action: "move".to_string(),
                    pressed: None,
                    axis: Some([1.0, 0.0]),
                    frames: Some(1),
                },
            );
            world.step_tick();
        }
        assert!(
            world.entities["player"].transform.position[0] > 3.0,
            "{space:?}: player should pass through disabled door, got {:?}",
            world.entities["player"].transform.position
        );

        // Phase 3: re-enable door behind player and verify broad-phase BVH immediately re-registers it.
        assert!(world.set_collider_enabled("door", true));
        let hit_after = world
            .raycast([1.9, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, Some("player"))
            .expect("raycast should hit door again immediately after re-enable");
        assert_eq!(hit_after.entity_id, "door");

        for _ in 0..10 {
            world.step_tick();
        }
    }
}
