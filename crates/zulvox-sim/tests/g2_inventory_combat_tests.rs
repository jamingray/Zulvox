//! G2 Core unit & subsystem tests for inventory ownership/equip invariants,
//! bounded scoped hit identity (`{attacker}#{attack_instance}:{hit_id}`),
//! pro-rated periodic `Dot`/`Regen` effects, and conditional `attack_instance` digesting.
//!
//! Note: `World`-level wiring (`inventory_equip`, `combat_set_hitbox_active`, destructible
//! volumes, and full `World` G2 integration tests) is completed in M8.5.

use std::collections::BTreeMap;

use zulvox_contract::{
    Bounds3, ColliderComponent, ColliderShape, CombatBoxShape, Component, DestructibleComponent,
    EntityDoc, HitboxComponent, HurtboxComponent, InventoryComponent, ItemDatabaseDocument,
    SceneDocument, SceneKind, SceneMeta, SceneSpace, StatsComponent, StatusEffectOp,
    StatusEffectSpec, parse_items_json,
};
use zulvox_sim::combat::{CombatRuntimeState, MAX_HIT_DEDUPE_PER_ENTITY, StatsRuntimeState};
use zulvox_sim::inventory::InventoryRuntimeState;
use zulvox_sim::{World, compute_digest, compute_digest_v2};

fn sample_item_db() -> ItemDatabaseDocument {
    parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "g2_items",
            "name": "G2 Items",
            "items": [
                {
                    "id": "iron_sword",
                    "nameKey": "@item.iron_sword",
                    "stackable": true,
                    "maxStack": 3,
                    "equipSlot": "hand_r",
                    "statModifiers": { "attack": 7.5 }
                },
                {
                    "id": "oak_shield",
                    "nameKey": "@item.oak_shield",
                    "stackable": false,
                    "maxStack": 1,
                    "equipSlot": "hand_l",
                    "statModifiers": { "defense": 4.0 }
                },
                {
                    "id": "healing_herb",
                    "nameKey": "@item.healing_herb",
                    "stackable": true,
                    "maxStack": 5
                }
            ]
        }"##,
    )
    .expect("parse sample item db")
}

#[test]
fn g2_inventory_ownership_and_slot_compatibility_enforced() {
    let db = sample_item_db();
    let mut inv = InventoryRuntimeState::from_component(&InventoryComponent {
        database: "g2_items".to_string(),
        capacity: 4,
        ..Default::default()
    });

    // Reject blank slot or item ID.
    assert!(!inv.equip("", "iron_sword", Some(&db)));
    assert!(!inv.equip("  ", "iron_sword", Some(&db)));
    assert!(!inv.equip("hand_r", "", Some(&db)));
    assert!(!inv.equip("hand_r", "  ", Some(&db)));

    // Reject unowned item even when slot matches db definition.
    assert!(!inv.can_equip("hand_r", "iron_sword", Some(&db)));
    assert!(!inv.equip("hand_r", "iron_sword", Some(&db)));
    assert!(inv.equipped.is_empty());

    // Grant herb (no equip_slot) and shield (wrong slot): both must be rejected for hand_r.
    assert_eq!(inv.add("healing_herb", 2, Some(&db)), 2);
    assert!(!inv.equip("hand_r", "healing_herb", Some(&db)));
    assert_eq!(inv.add("oak_shield", 1, Some(&db)), 1);
    assert!(!inv.equip("hand_r", "oak_shield", Some(&db)));

    // Reject unknown item when database is loaded even if added manually.
    assert_eq!(inv.add("mystery_charm", 1, None), 1);
    assert!(!inv.equip("hand_r", "mystery_charm", Some(&db)));
    assert!(inv.equipped.is_empty());

    // Valid equip when owned and slot matches. Item remains in inv.items.
    assert_eq!(inv.add("iron_sword", 1, Some(&db)), 1);
    assert!(inv.equip("hand_r", "iron_sword", Some(&db)));
    assert_eq!(inv.count("iron_sword"), 1);
    assert_eq!(
        inv.equipped.get("hand_r").map(String::as_str),
        Some("iron_sword")
    );
    assert!((inv.stat_bonus("attack", Some(&db)) - 7.5).abs() < 1e-6);

    // Explicit grant_and_equip respects slot compatibility and capacity.
    assert!(!inv.grant_and_equip("head", "oak_shield", 1, Some(&db)));
    assert!(!inv.equipped.contains_key("head"));
    // Add 1 more iron_sword via grant_and_equip into compatible slot.
    assert!(inv.grant_and_equip("hand_r", "iron_sword", 1, Some(&db)));
    assert_eq!(inv.count("iron_sword"), 2);
    assert!((inv.stat_bonus("attack", Some(&db)) - 7.5).abs() < 1e-6);

    // When capacity is full, grant_and_equip of an unowned item fails ownership check.
    let mut full_inv = InventoryRuntimeState::from_component(&InventoryComponent {
        database: "g2_items".to_string(),
        capacity: 1,
        ..Default::default()
    });
    assert_eq!(full_inv.add("healing_herb", 1, Some(&db)), 1);
    assert!(!full_inv.grant_and_equip("hand_r", "iron_sword", 1, Some(&db)));
    assert_eq!(full_inv.count("iron_sword"), 0);
    assert!(full_inv.equipped.is_empty());
}

#[test]
fn g2_inventory_last_stack_removal_cleans_up_equipped_slots_and_bonuses() {
    let db = sample_item_db();
    let mut inv = InventoryRuntimeState::from_component(&InventoryComponent {
        database: "g2_items".to_string(),
        capacity: 4,
        ..Default::default()
    });

    assert_eq!(inv.add("iron_sword", 2, Some(&db)), 2);
    assert_eq!(inv.add("oak_shield", 1, Some(&db)), 1);
    assert!(inv.equip("hand_r", "iron_sword", Some(&db)));
    assert!(inv.equip("hand_l", "oak_shield", Some(&db)));
    assert!((inv.stat_bonus("attack", Some(&db)) - 7.5).abs() < 1e-6);
    assert!((inv.stat_bonus("defense", Some(&db)) - 4.0).abs() < 1e-6);

    // Removing 1 of 2 leaves 1 sword owned, so hand_r stays equipped.
    let (removed, unequipped) = inv.remove_and_cleanup("iron_sword", 1);
    assert_eq!(removed, 1);
    assert!(unequipped.is_empty());
    assert_eq!(inv.count("iron_sword"), 1);
    assert_eq!(
        inv.equipped.get("hand_r").map(String::as_str),
        Some("iron_sword")
    );
    assert!((inv.stat_bonus("attack", Some(&db)) - 7.5).abs() < 1e-6);

    // Removing the last sword automatically unequips hand_r and drops its stat bonus.
    let (removed, unequipped) = inv.remove_and_cleanup("iron_sword", 1);
    assert_eq!(removed, 1);
    assert_eq!(
        unequipped,
        vec![("hand_r".to_string(), "iron_sword".to_string())]
    );
    assert_eq!(inv.count("iron_sword"), 0);
    assert!(!inv.equipped.contains_key("hand_r"));
    assert!((inv.stat_bonus("attack", Some(&db)) - 0.0).abs() < 1e-6);
    // Shield in hand_l remains equipped and unaffected.
    assert_eq!(
        inv.equipped.get("hand_l").map(String::as_str),
        Some("oak_shield")
    );
    assert!((inv.stat_bonus("defense", Some(&db)) - 4.0).abs() < 1e-6);

    // Direct `remove` also enforces the last-stack unequip invariant.
    assert_eq!(inv.remove("oak_shield", 5), 1);
    assert!(!inv.equipped.contains_key("hand_l"));
    assert!((inv.stat_bonus("defense", Some(&db)) - 0.0).abs() < 1e-6);
}

#[test]
fn g2_inventory_remove_preserves_other_preauthored_equipped_slots_until_pruned() {
    let db = sample_item_db();
    let mut inv = InventoryRuntimeState::from_component(&InventoryComponent {
        database: "g2_items".to_string(),
        capacity: 4,
        items: vec![zulvox_contract::InventoryStack {
            item: "healing_herb".to_string(),
            count: 1,
        }],
        equipped: [("hand_r".to_string(), "iron_sword".to_string())]
            .into_iter()
            .collect(),
        ..Default::default()
    });

    // Removing an unrelated item does not strip pre-authored equipment.
    assert_eq!(inv.remove("healing_herb", 1), 1);
    assert_eq!(
        inv.equipped.get("hand_r").map(String::as_str),
        Some("iron_sword")
    );
    assert!((inv.stat_bonus("attack", Some(&db)) - 7.5).abs() < 1e-6);

    // Explicit prune_unowned_equipped audits and strips unowned slots deterministically.
    let pruned = inv.prune_unowned_equipped();
    assert_eq!(
        pruned,
        vec![("hand_r".to_string(), "iron_sword".to_string())]
    );
    assert!(inv.equipped.is_empty());

    // Explicit unequip helper returns the removed item ID if present.
    assert_eq!(inv.add("iron_sword", 1, Some(&db)), 1);
    assert!(inv.equip("hand_r", "iron_sword", Some(&db)));
    assert_eq!(inv.unequip("hand_r").as_deref(), Some("iron_sword"));
    assert_eq!(inv.unequip("hand_r"), None);
}

#[test]
fn g2_combat_scoped_hit_identity_and_attack_instance_ring() {
    let mut attacker_a = CombatRuntimeState::default();
    let mut attacker_b = CombatRuntimeState::default();
    let mut target = CombatRuntimeState::default();

    assert_eq!(attacker_a.attack_instance, 0);
    assert_eq!(
        CombatRuntimeState::canonical_hit_key("hero", 1, None),
        "hero#1:default"
    );
    assert_eq!(
        CombatRuntimeState::canonical_hit_key("hero", 1, Some("")),
        "hero#1:default"
    );
    assert_eq!(
        CombatRuntimeState::canonical_hit_key("hero", 2, Some("slash")),
        "hero#2:slash"
    );

    // Swing 1 for attacker_a and attacker_b with identical raw hit_id "slash":
    // neither suppresses the other, while duplicate hits within the same swing are suppressed.
    let swing_a1 = attacker_a.begin_attack();
    let swing_b1 = attacker_b.begin_attack();
    assert_eq!(swing_a1, 1);
    assert_eq!(swing_b1, 1);

    assert!(target.record_scoped_hit("attacker_a", swing_a1, Some("slash")));
    assert!(!target.record_scoped_hit("attacker_a", swing_a1, Some("slash")));
    assert!(target.record_scoped_hit("attacker_b", swing_b1, Some("slash")));
    assert!(!target.record_scoped_hit("attacker_b", swing_b1, Some("slash")));

    // Reactivating attacker_a's hitbox starts swing 2, allowing the same raw hit_id to connect again.
    let swing_a2 = attacker_a.begin_attack();
    assert_eq!(swing_a2, 2);
    assert!(target.record_scoped_hit("attacker_a", swing_a2, Some("slash")));
    assert!(!target.record_scoped_hit("attacker_a", swing_a2, Some("slash")));

    // Bounded FIFO ring eviction preserves capacity MAX_HIT_DEDUPE_PER_ENTITY.
    for i in 0..(MAX_HIT_DEDUPE_PER_ENTITY + 16) {
        let inst = attacker_a.begin_attack();
        assert!(target.record_scoped_hit("attacker_a", inst, Some(&format!("combo_{i}"))));
    }
    assert_eq!(target.hit_dedupe.len(), MAX_HIT_DEDUPE_PER_ENTITY);
    assert_eq!(target.hit_dedupe_order.len(), MAX_HIT_DEDUPE_PER_ENTITY);

    // Backwards-compatible deserialization when `attackInstance` is omitted from older snapshots.
    let legacy: CombatRuntimeState = serde_json::from_str(r#"{"iFrameTimerS":0.25}"#).unwrap();
    assert_eq!(legacy.attack_instance, 0);
    assert!((legacy.i_frame_timer_s - 0.25).abs() < 1e-6);

    // Zero attack_instance is omitted in serialized JSON; non-zero is preserved.
    let zero_json = serde_json::to_string(&CombatRuntimeState::default()).unwrap();
    assert!(!zero_json.contains("attackInstance"));
    let active_json = serde_json::to_string(&attacker_a).unwrap();
    assert!(active_json.contains("attackInstance"));
    let roundtrip: CombatRuntimeState = serde_json::from_str(&active_json).unwrap();
    assert_eq!(roundtrip, attacker_a);
}

#[test]
fn g2_pro_rated_periodic_effects_continuous_and_discrete() {
    // 1. Continuous Dot whose duration is 0.25 * dt must apply 0.25 * dt * value (not full dt * value).
    let dt = 0.1f32;
    let mut stats = StatsRuntimeState::from_component(&StatsComponent {
        hp: 100.0,
        max_hp: 100.0,
        ..Default::default()
    });
    stats.apply_effect(&StatusEffectSpec {
        id: "short_burn".to_string(),
        stat: "hp".to_string(),
        op: StatusEffectOp::Dot,
        value: 40.0,
        duration_s: 0.25 * dt,
        tick_interval_s: None,
    });
    let (hp_delta, died) = stats.step_effects(dt);
    assert!(!died);
    assert!(
        (hp_delta - (-1.0)).abs() < 1e-5,
        "expected -1.0 pro-rated HP delta (40 * 0.025), got {hp_delta}"
    );
    assert!((stats.hp - 99.0).abs() < 1e-5);
    assert!(stats.active_effects.is_empty());

    // 2. Multi-tick continuous Regen spanning a partial final tick sums to exact total value * duration_s.
    let mut regen_stats = StatsRuntimeState::from_component(&StatsComponent {
        hp: 50.0,
        max_hp: 100.0,
        ..Default::default()
    });
    regen_stats.apply_effect(&StatusEffectSpec {
        id: "regen".to_string(),
        stat: "hp".to_string(),
        op: StatusEffectOp::Regen,
        value: 20.0,
        duration_s: 0.15,
        tick_interval_s: None,
    });
    let (d1, _) = regen_stats.step_effects(0.1);
    assert!((d1 - 2.0).abs() < 1e-5);
    assert_eq!(regen_stats.active_effects.len(), 1);
    let (d2, _) = regen_stats.step_effects(0.1);
    assert!((d2 - 1.0).abs() < 1e-5);
    assert!(regen_stats.active_effects.is_empty());
    assert!((regen_stats.hp - 53.0).abs() < 1e-5);

    // 3. Discrete tick_interval_s clips tick_accum_s to active_dt so short-lived effects don't over-tick.
    let mut discrete_stats = StatsRuntimeState::from_component(&StatsComponent {
        hp: 100.0,
        max_hp: 100.0,
        ..Default::default()
    });
    discrete_stats.apply_effect(&StatusEffectSpec {
        id: "poison_pulse".to_string(),
        stat: "hp".to_string(),
        op: StatusEffectOp::Dot,
        value: 15.0,
        duration_s: 0.25,
        tick_interval_s: Some(0.2),
    });
    // Single large dt=0.5 should only fire 1 discrete tick (0.25s active lifetime / 0.2s interval), not 2.
    let (d_disc, _) = discrete_stats.step_effects(0.5);
    assert!(
        (d_disc - (-15.0)).abs() < 1e-5,
        "expected exactly 1 discrete tick (-15.0), got {d_disc}"
    );
    assert!(discrete_stats.active_effects.is_empty());

    // 4. Fatal pro-rated Dot reports died = true when HP hits 0.
    let mut lethal_stats = StatsRuntimeState::from_component(&StatsComponent {
        hp: 1.0,
        max_hp: 100.0,
        ..Default::default()
    });
    lethal_stats.apply_effect(&StatusEffectSpec {
        id: "lethal".to_string(),
        stat: "hp".to_string(),
        op: StatusEffectOp::Dot,
        value: 40.0,
        duration_s: 0.05,
        tick_interval_s: None,
    });
    let (d_lethal, died_lethal) = lethal_stats.step_effects(0.1);
    assert!(died_lethal);
    assert!((d_lethal - (-1.0)).abs() < 1e-5);
    assert!((lethal_stats.hp - 0.0).abs() < 1e-6);
}

#[test]
fn g2_digest_hashes_attack_instance_conditionally_when_nonzero() {
    let scene_non_combat = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "NonCombat".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-10.0, -5.0, -10.0],
                max: [10.0, 10.0, 10.0],
            }),
            gravity: None,
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![EntityDoc::new("prop", "Prop").with_position([1.0, 0.0, 2.0])],
        ui: None,
    };
    let w_nc = World::from_scene(scene_non_combat, None, 11);
    let d1_nc = w_nc.digest();
    let d2_nc = w_nc.digest_v2();
    assert_eq!(
        d1_nc,
        compute_digest(
            w_nc.seed,
            w_nc.clock.tick,
            &w_nc.entities,
            &w_nc.goals_reached
        )
    );
    assert_eq!(d2_nc, compute_digest_v2(&w_nc));

    // Combat entity with attack_instance == 0 matches baseline digest without extra attack_instance bytes,
    // while attack_instance != 0 perturbs both V1 and V2 digests deterministically.
    let combat_scene = SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "CombatDigest".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![
            EntityDoc::new("hero", "Hero")
                .with_component(Component::Hitbox(HitboxComponent::default()))
                .with_component(Component::Hurtbox(HurtboxComponent::default())),
        ],
        ui: None,
    };
    let w_idle = World::from_scene(combat_scene.clone(), None, 99);
    let mut w_swung = World::from_scene(combat_scene, None, 99);
    assert_eq!(
        w_idle.entities["hero"]
            .combat_state
            .as_ref()
            .unwrap()
            .attack_instance,
        0
    );
    assert_eq!(w_idle.digest(), w_swung.digest());
    assert_eq!(w_idle.digest_v2(), w_swung.digest_v2());

    w_swung
        .entities
        .get_mut("hero")
        .unwrap()
        .combat_state
        .as_mut()
        .unwrap()
        .begin_attack();
    assert_ne!(w_idle.digest(), w_swung.digest());
    assert_ne!(w_idle.digest_v2(), w_swung.digest_v2());

    // Snapshot roundtrip preserves attack_instance and yields identical V1/V2 digests.
    let snap = w_swung.snapshot().unwrap();
    let mut w_restored = World::from_scene(w_idle.scene.clone(), None, 99);
    w_restored.reset_to_snapshot(&snap).unwrap();
    assert_eq!(w_restored.digest(), w_swung.digest());
    assert_eq!(w_restored.digest_v2(), w_swung.digest_v2());
}

fn empty_3d_scene(name: &str, tick_rate: u32) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(tick_rate),
            bounds: Some(Bounds3 {
                min: [-20.0, -5.0, -20.0],
                max: [20.0, 20.0, 20.0],
            }),
            gravity: None,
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

fn sample_item_db_with_sockets() -> ItemDatabaseDocument {
    parse_items_json(
        r##"{
            "schemaVersion": 1,
            "id": "g2_items",
            "name": "G2 Items",
            "items": [
                {
                    "id": "iron_sword",
                    "nameKey": "@item.iron_sword",
                    "stackable": true,
                    "maxStack": 3,
                    "equipSlot": "hand_r",
                    "meshAsset": "builtin:box",
                    "statModifiers": { "attack": 7.5 }
                },
                {
                    "id": "oak_shield",
                    "nameKey": "@item.oak_shield",
                    "stackable": false,
                    "maxStack": 1,
                    "equipSlot": "hand_l",
                    "meshAsset": "builtin:sphere",
                    "statModifiers": { "defense": 4.0 }
                },
                {
                    "id": "healing_herb",
                    "nameKey": "@item.healing_herb",
                    "stackable": true,
                    "maxStack": 5
                }
            ],
            "lootTables": [
                {
                    "id": "crate_loot",
                    "rolls": 3,
                    "entries": [
                        { "item": "healing_herb", "weight": 1.0, "minCount": 2, "maxCount": 2 }
                    ]
                }
            ]
        }"##,
    )
    .expect("parse sample item db with sockets")
}

#[test]
fn g2_world_inventory_equip_ownership_slot_and_last_stack_socket_cleanup() {
    let mut scene = empty_3d_scene("WorldG2Inv", 60);
    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                attributes: [("attack".to_string(), 10.0), ("defense".to_string(), 2.0)]
                    .into_iter()
                    .collect(),
                ..Default::default()
            }))
            .with_component(Component::Inventory(InventoryComponent {
                database: "g2_items".to_string(),
                capacity: 4,
                ..Default::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 101);
    world.register_item_database("g2_items".to_string(), sample_item_db_with_sockets());

    // Unowned equip must fail cleanly with no socket and no stat bonus.
    assert!(!world.inventory_equip("hero", "hand_r", "iron_sword"));
    assert!(!world.entities.contains_key("hero::equip_hand_r"));
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 10.0).abs() < 1e-5);

    // Wrong equipSlot must fail even when item is owned.
    assert_eq!(world.inventory_add("hero", "oak_shield", 1), 1);
    assert!(!world.inventory_equip("hero", "hand_r", "oak_shield"));
    assert!(!world.entities.contains_key("hero::equip_hand_r"));
    assert!(!world.inventory_grant_and_equip("hero", "head", "oak_shield", 1));
    assert!(!world.entities.contains_key("hero::equip_head"));

    // Valid grant_and_equip adds items, equips slot, spawns socket, and updates effective stat.
    assert!(world.inventory_grant_and_equip("hero", "hand_r", "iron_sword", 2));
    assert_eq!(world.inventory_count("hero", "iron_sword"), 2);
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 17.5).abs() < 1e-5);

    // Removing 1 of 2 keeps socket and stat bonus intact.
    assert_eq!(world.inventory_remove("hero", "iron_sword", 1), 1);
    assert_eq!(world.inventory_count("hero", "iron_sword"), 1);
    assert!(world.entities.contains_key("hero::equip_hand_r"));
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 17.5).abs() < 1e-5);

    // Removing the last stack unequips hand_r, despawns socket, emits event, and reverts stat.
    assert_eq!(world.inventory_remove("hero", "iron_sword", 1), 1);
    assert_eq!(world.inventory_count("hero", "iron_sword"), 0);
    assert!(
        !world.entities["hero"]
            .inventory_state
            .as_ref()
            .unwrap()
            .equipped
            .contains_key("hand_r")
    );
    assert!(!world.entities["hero::equip_hand_r"].alive);
    assert!(!world.entities["hero::equip_hand_r"].visible);
    assert!((world.combat_get_stat("hero", "attack").unwrap() - 10.0).abs() < 1e-5);
    assert!(
        !world
            .events_since(0, Some("inventory-unequipped"), 10)
            .is_empty(),
        "expected inventory-unequipped event on last-stack removal"
    );
    world.step_tick();
    assert!(!world.entities.contains_key("hero::equip_hand_r"));
}

#[test]
fn g2_world_two_attackers_same_hit_id_and_hitbox_reactivation() {
    let mut scene = empty_3d_scene("WorldG2Combat", 60);
    scene.entities.push(
        EntityDoc::new("target", "Target")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                team: "enemy".to_string(),
                ..Default::default()
            }))
            .with_component(Component::Hurtbox(HurtboxComponent {
                team: "enemy".to_string(),
                i_frames_s: 0.0,
                ..Default::default()
            })),
    );
    for aid in ["attacker_a", "attacker_b"] {
        scene.entities.push(
            EntityDoc::new(aid, aid)
                .with_position([0.0, 0.0, 0.0])
                .with_component(Component::Hitbox(HitboxComponent {
                    team: "player".to_string(),
                    damage: 15.0,
                    hit_id: Some("slash".to_string()),
                    active: true,
                    ..Default::default()
                })),
        );
    }

    let mut world = World::from_scene(scene.clone(), None, 42);
    // Tick 1: both attackers connect once with identical hitId "slash".
    world.step_tick();
    let hp_after_1 = world.combat_get_stat("target", "hp").unwrap();
    assert!(
        (hp_after_1 - 70.0).abs() < 1e-5,
        "expected both attackers with hitId 'slash' to deal 15 each -> 70 HP, got {hp_after_1}"
    );

    // Tick 2: while hitboxes remain continuously active, neither deals duplicate damage.
    world.step_tick();
    assert!(
        (world.combat_get_stat("target", "hp").unwrap() - 70.0).abs() < 1e-5,
        "continuous overlap within same swing must deduplicate"
    );

    // Deactivate and reactivate attacker_a's hitbox -> increments attack_instance and hits again!
    assert!(world.combat_set_hitbox_active("attacker_a", false));
    assert!(world.combat_set_hitbox_active("attacker_a", true));
    assert_eq!(
        world.entities["attacker_a"]
            .combat_state
            .as_ref()
            .unwrap()
            .attack_instance,
        1
    );
    world.step_tick();
    let hp_after_reactivate = world.combat_get_stat("target", "hp").unwrap();
    assert!(
        (hp_after_reactivate - 55.0).abs() < 1e-5,
        "expected reactivated hitbox swing to deal 15 -> 55 HP, got {hp_after_reactivate}"
    );

    // Save/restore parity mid-combat: snapshot after swing 1, begin another attack on w1 vs restored w2.
    let snap = world.snapshot().unwrap();
    let mut world_restored = World::from_scene(scene, None, 42);
    world_restored.restore(&snap).unwrap();
    assert_eq!(world_restored.digest(), world.digest());
    assert_eq!(world_restored.digest_v2(), world.digest_v2());

    assert!(world.combat_begin_attack("attacker_b").is_some());
    assert!(world_restored.combat_begin_attack("attacker_b").is_some());
    world.step_n(4);
    world_restored.step_n(4);
    assert!((world.combat_get_stat("target", "hp").unwrap() - 40.0).abs() < 1e-5);
    assert_eq!(world_restored.digest(), world.digest());
    assert_eq!(world_restored.digest_v2(), world.digest_v2());
}

#[test]
fn g2_world_subtick_prorating_destructible_volumes_and_full_loot() {
    let mut scene = empty_3d_scene("WorldG2Vols", 10); // dt = 0.1s
    // 1. Hero with capacity=1 and 1 herb already occupying the single slot (inventory full).
    scene.entities.push(
        EntityDoc::new("hero", "Hero")
            .with_position([0.0, 0.0, 0.0])
            .with_component(Component::Stats(StatsComponent {
                hp: 100.0,
                max_hp: 100.0,
                team: "player".to_string(),
                ..Default::default()
            }))
            .with_component(Component::Inventory(InventoryComponent {
                database: "g2_items".to_string(),
                capacity: 1,
                ..Default::default()
            })),
    );
    // 2. Attacker hitbox at x=2.0 with box half-extents [0.5, 0.5, 0.5].
    scene.entities.push(
        EntityDoc::new("attacker", "Attacker")
            .with_position([2.0, 0.0, 0.0])
            .with_component(Component::Hitbox(HitboxComponent {
                shape: CombatBoxShape::Box,
                extents: [0.5, 0.5, 0.5],
                damage: 25.0,
                active: true,
                ..Default::default()
            })),
    );
    // 3. Destructible with wide enabled hurtbox reaching attacker from x=4.0 (extents [1.6, 0.5, 0.5]).
    scene.entities.push(
        EntityDoc::new("crate_hurtbox", "HurtboxCrate")
            .with_position([4.0, 0.0, 0.0])
            .with_component(Component::Hurtbox(HurtboxComponent {
                shape: CombatBoxShape::Box,
                extents: [1.6, 0.5, 0.5],
                enabled: true,
                ..Default::default()
            }))
            .with_component(Component::Destructible(DestructibleComponent {
                hp: 20.0,
                max_hp: 20.0,
                shard_count: 1,
                loot_database: Some("g2_items".to_string()),
                loot_table: Some("crate_loot".to_string()),
                ..Default::default()
            })),
    );
    // 4. Destructible with scaled Box collider reaching attacker from x=3.4 (size=[2,1,1], scale_x=1.5 -> half_x=1.5).
    let mut col_crate = EntityDoc::new("crate_collider", "ColliderCrate")
        .with_position([3.4, 0.0, 0.0])
        .with_component(Component::Collider(ColliderComponent {
            shape: ColliderShape::Box,
            size: Some([2.0, 1.0, 1.0]),
            radius: None,
            height: None,
            center: [0.0; 3],
            is_trigger: true,
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
        .with_component(Component::Destructible(DestructibleComponent {
            hp: 20.0,
            max_hp: 20.0,
            shard_count: 0,
            ..Default::default()
        }));
    col_crate.transform.scale = [1.5, 1.0, 1.0];
    scene.entities.push(col_crate);

    // 5. Destructible with NO hurtbox/collider, scaled [2, 1, 1] -> fallback [1.2, 0.6, 0.6], at x=3.6 (gap = 1.6 <= 0.5 + 1.2 = 1.7).
    let mut fb_crate = EntityDoc::new("crate_fallback", "FallbackCrate")
        .with_position([3.6, 0.0, 0.0])
        .with_component(Component::Destructible(DestructibleComponent {
            hp: 20.0,
            max_hp: 20.0,
            shard_count: 0,
            ..Default::default()
        }));
    fb_crate.transform.scale = [2.0, 1.0, 1.0];
    scene.entities.push(fb_crate);

    // 6. Out-of-range crate at x=6.0 with small collider (size=[0.5, 0.5, 0.5]).
    scene.entities.push(
        EntityDoc::new("crate_far", "FarCrate")
            .with_position([6.0, 0.0, 0.0])
            .with_component(Component::Collider(ColliderComponent {
                shape: ColliderShape::Box,
                size: Some([0.5, 0.5, 0.5]),
                radius: None,
                height: None,
                center: [0.0; 3],
                is_trigger: true,
                friction: None,
                restitution: None,
                collision_layer: 1,
                collision_mask: u32::MAX,
            }))
            .with_component(Component::Destructible(DestructibleComponent {
                hp: 20.0,
                max_hp: 20.0,
                shard_count: 0,
                ..Default::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 7);
    world.register_item_database("g2_items".to_string(), sample_item_db_with_sockets());
    // Fill hero's single capacity=1 slot partially (2 of maxStack 5).
    assert_eq!(world.inventory_add("hero", "healing_herb", 2), 2);

    // Apply <1 tick continuous DoT on hero: dt=0.1s, duration=0.025s (0.25*dt), value=40/s -> -1.0 HP.
    assert!(world.combat_apply_effect(
        "hero",
        &StatusEffectSpec {
            id: "spark".to_string(),
            stat: "hp".to_string(),
            op: StatusEffectOp::Dot,
            value: 40.0,
            duration_s: 0.025,
            tick_interval_s: None,
        },
    ));

    world.step_tick();

    // Verify pro-rated DoT.
    let hero_hp = world.combat_get_stat("hero", "hp").unwrap();
    assert!(
        (hero_hp - 99.0).abs() < 1e-4,
        "expected pro-rated <1 tick DoT to deal 1.0 HP, got {hero_hp}"
    );

    // Verify authored destructible volumes matched and far crate stayed intact.
    assert!(
        world.entities["crate_hurtbox"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken
    );
    assert!(
        world.entities["crate_collider"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken
    );
    assert!(
        world.entities["crate_fallback"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken
    );
    assert!(
        !world.entities["crate_far"]
            .destructible_state
            .as_ref()
            .unwrap()
            .broken
    );

    // Loot roll from crate_hurtbox (3 rolls * 2 = 6 herbs) must truncate at maxStack=5 in capacity=1.
    assert_eq!(world.inventory_count("hero", "healing_herb"), 5);
}
