use std::collections::BTreeMap;

use zulvox_contract::{
    AssetDecl, AssetKind, Bounds3, ColliderComponent, ColliderShape, Component, EntityDoc,
    InputActionDecl, InputActionKind, InputMapConfig, MeshComponent, ProjectKind, ProjectManifest,
    RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace,
};
use zulvox_net::{NetPacket, SnapshotAssembler, encode_snapshot_chunks};
use zulvox_sim::{SNAPSHOT_VERSION_V2, World};

fn make_main_scene() -> SceneDocument {
    let mut assets = BTreeMap::new();
    assets.insert(
        "shared_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/shared.mat.json".to_string(),
        },
    );
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "MainChunk3D".to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-50.0, -20.0, -50.0],
                max: [50.0, 50.0, 50.0],
            }),
            gravity: Some([0.0, -9.81, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets,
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
        ],
        ui: None,
    }
}

fn make_sub_scene() -> SceneDocument {
    let mut assets = BTreeMap::new();
    assets.insert(
        "shared_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/shared.mat.json".to_string(),
        },
    );
    assets.insert(
        "sub_mat".to_string(),
        AssetDecl {
            kind: AssetKind::Material,
            path: "assets/sub_only.mat.json".to_string(),
        },
    );
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SubChunk3D".to_string(),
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
        assets,
        entities: vec![
            EntityDoc::new("crate", "Crate")
                .with_position([2.0, 3.0, 0.0])
                .with_component(Component::RigidBody(RigidBodyComponent {
                    kind: RigidBodyKind::Dynamic,
                    mass: Some(1.0),
                    friction: Some(0.5),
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
                    center: [0.0; 3],
                    is_trigger: false,
                    friction: Some(0.5),
                    restitution: Some(0.1),
                    collision_layer: 1,
                    collision_mask: u32::MAX,
                }))
                .with_component(Component::Mesh(MeshComponent {
                    asset: "builtin:box".to_string(),
                    material: Some("sub_mat".to_string()),
                    ..MeshComponent::default()
                })),
        ],
        ui: None,
    }
}

fn make_other_2d_scene() -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "Other2D".to_string(),
            space: SceneSpace::TwoD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: None,
            gravity: Some([0.0, -18.0, 0.0]),
            environment: None,
            strings: BTreeMap::new(),
            input: None,
            budgets: None,
            multiplayer: None,
        },
        assets: BTreeMap::new(),
        entities: vec![],
        ui: None,
    }
}

#[test]
fn d1_chunked_v2_envelope_roundtrips_with_subscenes() {
    let mut actions = BTreeMap::new();
    actions.insert(
        "jump".to_string(),
        InputActionDecl {
            kind: InputActionKind::Button,
            keys: vec!["Space".to_string()],
            mouse: None,
            gamepad: None,
        },
    );
    let mut contexts = BTreeMap::new();
    contexts.insert("gameplay".to_string(), actions);
    let mut manifest =
        ProjectManifest::new("ChunkTest", ProjectKind::ThreeD, "scenes/main.scene.json");
    manifest.input = InputMapConfig {
        default_context: "gameplay".to_string(),
        contexts,
        action_triggers: BTreeMap::new(),
    };
    manifest.render.profile = "pbr".to_string();

    let mut world = World::from_scene(make_main_scene(), Some(&manifest), 77);
    world.register_scene("scenes/sub.scene.json", make_sub_scene());
    assert_eq!(
        world
            .load_sub_scene("scenes/sub.scene.json", "sub1")
            .unwrap(),
        1
    );
    world.step_n(20);

    let packets = encode_snapshot_chunks(42, &world).expect("encode snapshot chunks");
    assert!(!packets.is_empty());

    let mut asm = SnapshotAssembler::default();
    let mut assembled = None;
    for pkt in packets.into_iter().rev() {
        let NetPacket::SnapshotChunk {
            transfer_id,
            tick,
            digest_overall,
            chunk_index,
            total_chunks,
            data_b64,
        } = pkt
        else {
            panic!("expected SnapshotChunk");
        };
        if let Some(res) = asm
            .push_chunk(
                transfer_id,
                tick,
                digest_overall,
                chunk_index,
                total_chunks,
                &data_b64,
            )
            .expect("push chunk")
        {
            assembled = Some(res);
        }
    }

    let (rt_tick, rt_digest, rt_snap) = assembled.expect("assembled v2 snapshot");
    assert_eq!(rt_tick, 20);
    assert_eq!(rt_digest, world.digest_v2().overall);
    assert_eq!(rt_snap.snapshot_version, SNAPSHOT_VERSION_V2);
    assert!(rt_snap.content_revision.is_some());
    assert_eq!(
        rt_snap.active_scene.as_ref().map(|s| s.meta.name.as_str()),
        Some("MainChunk3D")
    );
    assert!(rt_snap.subscene_instances.contains_key("sub1"));
    assert_eq!(
        rt_snap
            .session_config
            .as_ref()
            .and_then(|c| c.render_profile.as_deref()),
        Some("pbr")
    );

    // Restore into a World initialized from a different 2D scene!
    let mut restored = World::from_scene(make_other_2d_scene(), None, 1);
    restored.restore(&rt_snap).expect("cross-dim restore v2");
    assert_eq!(restored.scene.meta.space, SceneSpace::ThreeD);
    assert_eq!(restored.scene.meta.name, "MainChunk3D");
    assert_eq!(restored.render_profile.as_deref(), Some("pbr"));
    assert_eq!(restored.digest().overall, world.digest().overall);
    assert!(restored.entities.contains_key("sub1::crate"));
    assert!(restored.subscene_instances().contains_key("sub1"));
    assert!(!restored.scene.assets.contains_key("sub1::sub1::sub_mat"));

    // Subsequent stepping matches identically.
    world.step_n(30);
    restored.step_n(30);
    assert_eq!(restored.digest().overall, world.digest().overall);

    // Unloading sub1 after restore cleanly releases sub1-only assets while keeping shared_mat for __main__.
    assert_eq!(world.unload_sub_scene("sub1"), 1);
    assert_eq!(restored.unload_sub_scene("sub1"), 1);
    assert!(!restored.scene.assets.contains_key("sub1::sub_mat"));
    assert!(restored.scene.assets.contains_key("shared_mat"));
    assert_eq!(
        restored.resource_refcount(AssetKind::Material, "assets/shared.mat.json"),
        1
    );
    assert_eq!(
        restored.resource_refcount(AssetKind::Material, "assets/sub_only.mat.json"),
        0
    );
}
