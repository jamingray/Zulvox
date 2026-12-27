//! M9.2 (`R2.2`) Differential tests for cached topological transform order,
//! dirty subtree propagation, cycle/dangling-parent parity, subscenes, and restore.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use zulvox_contract::{
    Bounds3, ColliderComponent, ColliderShape, Component, EntityDoc, RigidBodyComponent,
    RigidBodyKind, SceneDocument, SceneKind, SceneMeta, SceneSpace, TerrainComponent, TerrainOp,
    TransformDoc,
};
use zulvox_sim::{EntityState, World};

struct TempDir(PathBuf);

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }

    fn next_quat(&mut self) -> [f32; 4] {
        let ax = self.next_f32_range(-1.0, 1.0);
        let ay = self.next_f32_range(-1.0, 1.0);
        let az = self.next_f32_range(-1.0, 1.0);
        let len = (ax * ax + ay * ay + az * az).sqrt().max(1e-4);
        let angle = self.next_f32_range(-std::f32::consts::PI, std::f32::consts::PI);
        let (s, c) = (angle * 0.5).sin_cos();
        // Deliberately vary magnitude slightly to exercise quaternion normalization parity.
        let mag = self.next_f32_range(0.8, 1.3);
        [
            (ax / len) * s * mag,
            (ay / len) * s * mag,
            (az / len) * s * mag,
            c * mag,
        ]
    }
}

fn ref_quat_norm(q: [f32; 4]) -> [f32; 4] {
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn ref_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    ref_quat_norm([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ])
}

fn ref_quat_rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [x, y, z, w] = zulvox_contract::scrub_quat(q).0;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    let m = [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ];
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn reference_world_transform(
    entities: &BTreeMap<String, EntityState>,
    id: &str,
    use_prev: bool,
) -> TransformDoc {
    let mut chain: Vec<&str> = Vec::with_capacity(8);
    let mut cur = id;
    while let Some(ent) = entities.get(cur) {
        if chain.contains(&cur) {
            break;
        }
        chain.push(cur);
        match ent.parent.as_deref() {
            Some(pid) if !pid.is_empty() && entities.contains_key(pid) => cur = pid,
            _ => break,
        }
    }
    let mut pos = [0.0_f32; 3];
    let mut rot = [0.0_f32, 0.0, 0.0, 1.0];
    let mut scale = [1.0_f32; 3];
    for eid in chain.into_iter().rev() {
        let Some(ent) = entities.get(eid) else {
            break;
        };
        let local = if use_prev {
            ent.prev_transform
        } else {
            ent.transform
        };
        let scaled = [
            local.position[0] * scale[0],
            local.position[1] * scale[1],
            local.position[2] * scale[2],
        ];
        let rotated = ref_quat_rotate(rot, scaled);
        pos = [
            pos[0] + rotated[0],
            pos[1] + rotated[1],
            pos[2] + rotated[2],
        ];
        rot = ref_quat_mul(rot, ref_quat_norm(local.rotation));
        scale = [
            scale[0] * local.scale[0],
            scale[1] * local.scale[1],
            scale[2] * local.scale[2],
        ];
    }
    TransformDoc {
        position: pos,
        rotation: rot,
        scale,
    }
}

fn assert_transform_bit_exact(label: &str, got: TransformDoc, expected: TransformDoc) {
    for i in 0..3 {
        assert_eq!(
            got.position[i].to_bits(),
            expected.position[i].to_bits(),
            "{label} position[{i}] mismatch: got={:?} expected={:?}",
            got.position,
            expected.position
        );
        assert_eq!(
            got.scale[i].to_bits(),
            expected.scale[i].to_bits(),
            "{label} scale[{i}] mismatch: got={:?} expected={:?}",
            got.scale,
            expected.scale
        );
    }
    for i in 0..4 {
        assert_eq!(
            got.rotation[i].to_bits(),
            expected.rotation[i].to_bits(),
            "{label} rotation[{i}] mismatch: got={:?} expected={:?}",
            got.rotation,
            expected.rotation
        );
    }
}

fn assert_all_transforms_match_reference(world: &World, check_prev: bool, context: &str) {
    for (id, ent) in &world.entities {
        let exp_wt = reference_world_transform(&world.entities, id, false);
        assert_transform_bit_exact(
            &format!("{context} [{id}] world"),
            ent.world_transform,
            exp_wt,
        );
        if check_prev {
            let exp_pwt = reference_world_transform(&world.entities, id, true);
            assert_transform_bit_exact(
                &format!("{context} [{id}] prev_world"),
                ent.prev_world_transform,
                exp_pwt,
            );
        }
    }
}

fn base_3d_scene(name: &str) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space: SceneSpace::ThreeD,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds: Some(Bounds3 {
                min: [-200.0, -50.0, -200.0],
                max: [200.0, 200.0, 200.0],
            }),
            gravity: Some([0.0, 0.0, 0.0]),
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

#[test]
fn r2_2_differential_randomized_multi_depth_hierarchies() {
    let mut rng = SplitMix64(0x5232_2026_1227_0001);
    let mut scene = base_3d_scene("R2_2_RandHier");

    // Deliberately shuffle ID naming so lexicographical order != parent-before-child order.
    let count = 120usize;
    let mut ids: Vec<String> = (0..count)
        .map(|i| format!("n_{:04}_{:03}", (i * 73) % 1009, i))
        .collect();
    // Shuffle `ids` for insertion order, while building a random acyclic DAG (parent at smaller index in shuffled list).
    for i in (1..count).rev() {
        let j = rng.next_usize(i + 1);
        ids.swap(i, j);
    }

    for i in 0..count {
        let mut doc = EntityDoc::new(&ids[i], &ids[i]);
        doc.transform.position = [
            rng.next_f32_range(-10.0, 10.0),
            rng.next_f32_range(-5.0, 5.0),
            rng.next_f32_range(-10.0, 10.0),
        ];
        doc.transform.rotation = rng.next_quat();
        doc.transform.scale = [
            rng.next_f32_range(0.5, 2.0),
            rng.next_f32_range(0.5, 2.0),
            rng.next_f32_range(0.5, 2.0),
        ];
        if i > 0 && rng.next_usize(100) < 82 {
            // Bias toward multi-depth chains (up to ~8 levels deep).
            let p_idx = if i >= 8 && rng.next_usize(100) < 60 {
                i - 1 - rng.next_usize(6.min(i))
            } else {
                rng.next_usize(i)
            };
            doc.parent = Some(ids[p_idx].clone());
        }
        scene.entities.push(doc);
    }

    let mut world = World::from_scene(scene, None, 7);
    assert_all_transforms_match_reference(&world, true, "initial_build");

    // Mix partial dirty mutations, teleports, and step_tick across 50 rounds.
    for round in 0..50 {
        let num_muts = 1 + rng.next_usize(14);
        for _ in 0..num_muts {
            let target = &ids[rng.next_usize(count)];
            match rng.next_usize(4) {
                0 => {
                    world
                        .set_entity_position(
                            target,
                            [
                                rng.next_f32_range(-15.0, 15.0),
                                rng.next_f32_range(-5.0, 10.0),
                                rng.next_f32_range(-15.0, 15.0),
                            ],
                        )
                        .unwrap();
                }
                1 => {
                    world.set_entity_rotation(target, rng.next_quat()).unwrap();
                }
                2 => {
                    world
                        .set_entity_scale(
                            target,
                            [
                                rng.next_f32_range(0.3, 2.5),
                                rng.next_f32_range(0.3, 2.5),
                                rng.next_f32_range(0.3, 2.5),
                            ],
                        )
                        .unwrap();
                }
                _ => {
                    world
                        .teleport(
                            target,
                            [
                                rng.next_f32_range(-10.0, 10.0),
                                rng.next_f32_range(-5.0, 5.0),
                                rng.next_f32_range(-10.0, 10.0),
                            ],
                            Some(rng.next_quat()),
                        )
                        .unwrap();
                }
            }
            assert_all_transforms_match_reference(&world, false, &format!("round_{round}_mut"));
        }
        world.step_tick();
        assert_all_transforms_match_reference(&world, true, &format!("round_{round}_tick"));
    }
}

#[test]
fn r2_2_differential_spawns_dangling_parents_despawns_and_reparenting() {
    let mut scene = base_3d_scene("R2_2_TopologyOps");
    scene.meta.scene_kind = SceneKind::Cutscene;
    let mut root = EntityDoc::new("root", "Root").with_position([5.0, 1.0, -2.0]);
    root.transform.rotation = [
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    root.transform.scale = [2.0, 1.5, 0.5];
    scene.entities.push(root);

    let mut mid = EntityDoc::new("mid", "Mid").with_position([0.0, 0.0, 4.0]);
    mid.parent = Some("root".to_string());
    scene.entities.push(mid);

    let mut leaf = EntityDoc::new("leaf", "Leaf").with_position([1.0, 2.0, 0.0]);
    leaf.parent = Some("mid".to_string());
    scene.entities.push(leaf);

    scene.entities.push(
        EntityDoc::new("cam", "Camera")
            .with_position([0.0, 4.0, 12.0])
            .with_component(Component::Camera(zulvox_contract::CameraComponent {
                kind: zulvox_contract::CameraKind::Fixed,
                primary: true,
                ..zulvox_contract::CameraComponent::default()
            })),
    );

    let mut world = World::from_scene(scene, None, 11);
    assert_all_transforms_match_reference(&world, true, "init");

    // 1. Spawn child BEFORE its parent exists (dangling parent -> treated as root until parent spawns).
    let mut orphan = EntityDoc::new("future_child", "FutureChild").with_position([1.0, 0.0, 0.0]);
    orphan.parent = Some("late_parent".to_string());
    world.spawn_entity(orphan).unwrap();
    assert_all_transforms_match_reference(&world, true, "dangling_before_parent");

    // 2. Now spawn `late_parent` — `future_child` must automatically resolve onto it!
    let mut late_parent =
        EntityDoc::new("late_parent", "LateParent").with_position([10.0, 2.0, 3.0]);
    late_parent.transform.scale = [3.0, 1.0, 1.0];
    world.spawn_entity(late_parent).unwrap();
    assert_all_transforms_match_reference(&world, true, "parent_spawned_late");

    // 3. Reparent `leaf` from `mid` to `root` via live patch, then to `late_parent`, and move `late_parent`.
    let patch_reparent = serde_json::json!([
        { "op": "replace", "path": "/entities/2/parent", "value": "root" }
    ]);
    world.apply_live_patch(&patch_reparent).unwrap();
    assert_all_transforms_match_reference(&world, false, "after_reparent_patch");
    world.step_tick();
    assert_all_transforms_match_reference(&world, true, "after_reparent_tick");

    world.entities.get_mut("leaf").unwrap().parent = Some("late_parent".to_string());
    world.mark_transform_topology_dirty();
    world.refresh_world_transforms();
    assert_all_transforms_match_reference(&world, false, "after_reparent_late_parent");
    world.step_tick();
    assert_all_transforms_match_reference(&world, true, "after_reparent_late_parent_tick");

    world
        .set_entity_position("late_parent", [-4.0, 8.0, 1.0])
        .unwrap();
    assert_all_transforms_match_reference(&world, true, "after_move_late_parent");

    // 4. Despawn `late_parent` -> cleanup_dead_barrier orphans `future_child` -> next tick updates prev_world too.
    assert!(world.despawn_entity("late_parent"));
    world.step_tick();
    assert_all_transforms_match_reference(&world, false, "after_despawn_parent");
    world.step_tick();
    assert_all_transforms_match_reference(&world, true, "after_despawn_parent_next_tick");
}

#[test]
fn r2_2_differential_subscene_parented_terrain_physics_and_unload() {
    let dir = TempDir::new("zulvox-r2-2-subscene");
    let mut sub_scene = base_3d_scene("SubHier");
    let mut sub_parent = EntityDoc::new("sub_root", "SubRoot").with_position([4.0, 1.0, -3.0]);
    sub_parent.transform.rotation = [0.0, 0.38268343, 0.0, 0.9238795]; // 45 deg Y
    sub_scene.entities.push(sub_parent);

    let mut sub_terr = EntityDoc::new("terr", "Terrain")
        .with_position([1.0, 0.5, 2.0])
        .with_component(Component::Terrain(TerrainComponent {
            width: 17,
            depth: 17,
            size: [16.0, 16.0],
            height_scale: 2.0,
            seed: 42,
            low_color: None,
            mid_color: None,
            high_color: None,
            splat_layers: Vec::new(),
            splat_ops: Vec::new(),
            triplanar_enabled: false,
            triplanar_slope_threshold_deg: 35.0,
            ops: vec![TerrainOp::Fbm {
                octaves: 2,
                frequency: 0.1,
                amplitude: 0.8,
                lacunarity: 2.0,
                gain: 0.5,
            }],
        }));
    sub_terr.parent = Some("sub_root".to_string());
    sub_scene.entities.push(sub_terr);

    let mut sub_box = EntityDoc::new("box", "Box")
        .with_position([0.0, 3.0, 0.0])
        .with_component(Component::RigidBody(RigidBodyComponent {
            kind: RigidBodyKind::Kinematic,
            mass: None,
            friction: None,
            restitution: None,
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
            friction: None,
            restitution: None,
            collision_layer: 1,
            collision_mask: u32::MAX,
        }));
    sub_box.parent = Some("sub_root".to_string());
    sub_scene.entities.push(sub_box);

    let sub_path = dir.path().join("sub.scene.json");
    fs::write(&sub_path, serde_json::to_string_pretty(&sub_scene).unwrap()).unwrap();

    let mut main_scene = base_3d_scene("MainScene");
    main_scene
        .entities
        .push(EntityDoc::new("main_anchor", "Anchor").with_position([0.0, 0.0, 0.0]));
    let mut main_child = EntityDoc::new("main_follower", "Follower").with_position([2.0, 0.0, 0.0]);
    main_child.parent = Some("s1::sub_root".to_string());
    main_scene.entities.push(main_child);

    let mut world = World::from_scene(main_scene, None, 9);
    world.project_root = Some(dir.path().to_path_buf());
    world
        .load_sub_scene("sub.scene.json", "s1")
        .expect("load subscene");
    assert_all_transforms_match_reference(&world, true, "after_subscene_load");

    // Moving subscene root must update child terrain PreparedTerrain + physics heightfield + main_follower.
    world
        .set_entity_position("s1::sub_root", [10.0, 2.0, 5.0])
        .unwrap();
    assert_all_transforms_match_reference(&world, true, "after_subscene_root_move");
    let wt_terr = world.entities["s1::terr"].world_transform;
    let h_sim = world
        .sample_terrain_height(wt_terr.position[0], wt_terr.position[2])
        .expect("terrain height");
    let hit = world
        .raycast(
            [wt_terr.position[0], 40.0, wt_terr.position[2]],
            [0.0, -1.0, 0.0],
            80.0,
            None,
        )
        .expect("terrain raycast hit");
    assert!(
        (h_sim - hit.point[1]).abs() < 1e-3,
        "parented subscene terrain sim={h_sim} vs physics={}",
        hit.point[1]
    );

    // Unloading subscene orphans `main_follower` cleanly back to root transform.
    world.unload_sub_scene("s1");
    assert_all_transforms_match_reference(&world, false, "after_subscene_unload");
}

#[test]
fn r2_2_differential_cycles_and_snapshot_restore() {
    let mut scene = base_3d_scene("R2_2_CyclesRestore");
    let mut a = EntityDoc::new("a", "A").with_position([1.0, 2.0, 3.0]);
    a.parent = Some("b".to_string());
    let mut b = EntityDoc::new("b", "B").with_position([-2.0, 0.5, 1.0]);
    b.transform.rotation = [
        0.0,
        0.0,
        std::f32::consts::FRAC_1_SQRT_2,
        std::f32::consts::FRAC_1_SQRT_2,
    ];
    b.parent = Some("a".to_string());
    let mut c = EntityDoc::new("c", "C").with_position([0.0, 1.0, 0.0]);
    c.parent = Some("a".to_string());
    let mut self_cyc = EntityDoc::new("self_cyc", "Self").with_position([3.0, 4.0, 5.0]);
    self_cyc.parent = Some("self_cyc".to_string());
    let root = EntityDoc::new("root", "Root").with_position([7.0, 0.0, -1.0]);
    let mut child = EntityDoc::new("child", "Child").with_position([1.0, 2.0, 0.0]);
    child.parent = Some("root".to_string());

    scene.entities = vec![a, b, c, self_cyc, root, child];
    let mut world = World::from_scene(scene, None, 33);
    assert_all_transforms_match_reference(&world, true, "cycle_init");

    // Mutate inside cycle + acyclic tree, take snapshot mid-tick, mutate more, restore, check parity.
    world.set_entity_position("a", [4.0, -1.0, 2.0]).unwrap();
    world.set_entity_position("root", [9.0, 1.0, 2.0]).unwrap();
    world.step_tick();
    // Move root without stepping so prev_transform != transform in snapshot.
    world
        .set_entity_position("root", [15.0, 3.0, -4.0])
        .unwrap();
    assert_all_transforms_match_reference(&world, false, "before_snap");

    let snap = world.snapshot().expect("snapshot");
    let digest_at_snap = world.digest_v2();

    // Break all cycles and verify topology recovery without needing unrelated scene entities.
    world.entities.get_mut("a").unwrap().parent = None;
    world.entities.get_mut("self_cyc").unwrap().parent = None;
    world.mark_transform_topology_dirty();
    world.set_entity_position("a", [99.0, 99.0, 99.0]).unwrap();
    world.step_tick();
    assert_all_transforms_match_reference(&world, true, "after_cycle_break");

    // Restore snapshot -> cycle + prev_world_transform + world_transform + digest must match exactly.
    world.restore(&snap).expect("restore");
    assert_eq!(world.digest_v2(), digest_at_snap);
    assert_all_transforms_match_reference(&world, true, "after_restore");
}
