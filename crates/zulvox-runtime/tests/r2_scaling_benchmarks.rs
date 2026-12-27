//! M9.1 (`R2`) local hardware scaling & workload benchmark harness.
//!
//! Run in release mode to print full local hardware baseline & calibrated budget checks:
//! `cargo test --locked --offline --release -p zulvox-runtime --test r2_scaling_benchmarks -- --nocapture --test-threads=1`
//!
//! Strict calibrated hardware budget assertions (Ryzen 7 9800X3D + RTX 5080 reference host)
//! are enabled automatically under `cfg!(not(debug_assertions))` (opt-out via `ZULVOX_SKIP_R2_BUDGETS`),
//! keeping `cargo test` in debug mode fast & green.

use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use zulvox_contract::{
    AnimatorComponent, Bounds3, CameraComponent, CameraKind, CameraProjection, ColliderComponent,
    ColliderShape, CombatBoxShape, Component, ControllerComponent, ControllerKind, EntityDoc,
    HitboxComponent, HurtboxComponent, MultiplayerConfig, NavAgentComponent, NavAgentMode,
    ProjectManifest, RigidBodyComponent, RigidBodyKind, SceneDocument, SceneKind, SceneMeta,
    SceneSpace, ScriptComponent, SpawnComponent, SplitScreenConfig, SplitScreenLayout,
    SpriteComponent, StatsComponent, TerrainComponent, TerrainOp, parse_manifest_json,
    parse_scene_json,
};
use zulvox_net::{NetSimConfig, run_net_simulation};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{SessionBuildConfig, World, build_session_world, terrain_sync};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn budgets_enforced() -> bool {
    cfg!(not(debug_assertions)) && std::env::var_os("ZULVOX_SKIP_R2_BUDGETS").is_none()
}

fn percentile_f64(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted.len().saturating_sub(1)) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) * 0.5
    }
}

fn load_project_scene(rel_dir: &str) -> (PathBuf, ProjectManifest, SceneDocument) {
    let root = workspace_root().join(rel_dir);
    let manifest_raw = fs::read_to_string(root.join("zulvox.project.json"))
        .unwrap_or_else(|e| panic!("read manifest {rel_dir}: {e}"));
    let manifest = parse_manifest_json(&manifest_raw)
        .unwrap_or_else(|e| panic!("parse manifest {rel_dir}: {e}"));
    let scene_rel = &manifest.startup_scene;
    let scene_raw = fs::read_to_string(root.join(scene_rel))
        .unwrap_or_else(|e| panic!("read scene {rel_dir}/{scene_rel}: {e}"));
    let scene = parse_scene_json(&scene_raw)
        .unwrap_or_else(|e| panic!("parse scene {rel_dir}/{scene_rel}: {e}"));
    (root, manifest, scene)
}

fn build_stock_world(rel_dir: &str, seed: u64) -> World {
    let (root, manifest, scene) = load_project_scene(rel_dir);
    let cfg = SessionBuildConfig {
        project_root: Some(root),
        storage_paths: None,
        save_disk_enabled: false,
        script_engine_factory: Some(Arc::new(QuickJsScriptEngineFactory::new(
            ScriptConfig::default(),
        ))),
        active_scene_path: Some(manifest.startup_scene.clone()),
        seed: Some(seed),
    };
    let (world, _report) = build_session_world(scene, Some(&manifest), cfg)
        .unwrap_or_else(|e| panic!("build_session_world {rel_dir}: {e}"));
    world
}

fn empty_3d_scene_from_goal_walk(entity_count: usize) -> SceneDocument {
    let (_, _, base) = load_project_scene("benchmarks/goal-walk-3d");
    let mut template = base
        .entities
        .first()
        .cloned()
        .unwrap_or_else(|| EntityDoc::new("e_0", "Entity"));
    template.parent = None;
    template.tags.clear();
    template.components = Default::default();

    let mut entities = Vec::with_capacity(entity_count);
    for i in 0..entity_count {
        let mut e = template.clone();
        let id = format!("e_{i:05}");
        e.id = id.clone();
        e.name = id;
        e.transform.position = [(i % 100) as f32 * 0.5, 0.0, (i / 100) as f32 * 0.5];
        entities.push(e);
    }

    SceneDocument {
        schema_version: base.schema_version,
        meta: base.meta,
        assets: BTreeMap::new(),
        entities,
        ui: None,
    }
}

fn base_scene(name: &str, space: SceneSpace, bounds: Option<Bounds3>) -> SceneDocument {
    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: name.to_string(),
            space,
            scene_kind: SceneKind::Gameplay,
            tick_rate: Some(60),
            bounds,
            gravity: Some(match space {
                SceneSpace::ThreeD => [0.0, -9.81, 0.0],
                SceneSpace::TwoD => [0.0, 0.0, 0.0],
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

fn static_box_entity(id: &str, pos: [f32; 3], size: [f32; 3]) -> EntityDoc {
    EntityDoc::new(id, id)
        .with_position(pos)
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
            center: [0.0; 3],
            is_trigger: false,
            friction: Some(0.8),
            restitution: Some(0.0),
            collision_layer: 1,
            collision_mask: u32::MAX,
        }))
}

#[test]
fn r2_stock_scenes_baseline_600_ticks() {
    let scenes = [
        ("Patrol Maze 2D", "benchmarks/patrol-maze-2d"),
        ("Highland Quest 3D", "benchmarks/highland-quest-3d"),
        ("Split-Screen Arena 3D", "benchmarks/splitscreen-arena-3d"),
        ("Verdant Spire 2D", "games/verdant-spire-2d"),
        ("Aether Observatory 3D", "games/aether-observatory-3d"),
    ];

    let (runs, ticks) = if cfg!(debug_assertions) {
        (1usize, 60usize)
    } else {
        (3usize, 600usize)
    };

    println!(
        "\n=== R2 Stock Scenes ({ticks} ticks, seed 0, median of {runs} runs, release={}) ===",
        !cfg!(debug_assertions)
    );
    println!("| Scene | Entities | Median, ms | p95, ms | p99, ms | Mean, ms |");
    println!("|---|---:|---:|---:|---:|---:|");

    for (label, rel_dir) in scenes {
        let mut p50s = Vec::with_capacity(runs);
        let mut p95s = Vec::with_capacity(runs);
        let mut p99s = Vec::with_capacity(runs);
        let mut means = Vec::with_capacity(runs);
        let mut avg_entities = 0.0_f64;

        for _ in 0..runs {
            let mut world = build_stock_world(rel_dir, 0);
            world.profiler.clear();
            for _ in 0..ticks {
                world.step_tick();
            }
            let summary = world.profiler.summary();
            assert_eq!(summary.sample_count, ticks);
            avg_entities = summary.avg_entities;
            p50s.push(summary.p50_total_ms);
            p95s.push(summary.p95_total_ms);
            p99s.push(summary.p99_total_ms);
            means.push(summary.mean_total_ms);
        }

        let med = median_f64(&mut p50s);
        let p95 = median_f64(&mut p95s);
        let p99 = median_f64(&mut p99s);
        let mean = median_f64(&mut means);
        println!(
            "| {label} | {:.0} | {med:.3} | {p95:.3} | {p99:.3} | {mean:.3} |",
            avg_entities
        );
        if budgets_enforced() {
            let max_p95_ms = match label {
                "Patrol Maze 2D" => 0.50,
                "Highland Quest 3D" => 1.00,
                "Split-Screen Arena 3D" => 2.00,
                "Verdant Spire 2D" => 1.00,
                "Aether Observatory 3D" => 2.50,
                _ => 16.6667,
            };
            assert!(
                p95 < max_p95_ms,
                "{label} p95 {p95:.3} ms exceeded calibrated budget {max_p95_ms:.3} ms"
            );
        }
    }
}

#[test]
fn r2_empty_world_scaling_probe() {
    let counts: &[usize] = if cfg!(debug_assertions) {
        &[100, 500]
    } else {
        &[100, 1_000, 5_000, 10_000]
    };
    let (runs, n_build, n_tick, n_digest, n_snap) = if cfg!(debug_assertions) {
        (1usize, 2usize, 5usize, 3usize, 3usize)
    } else {
        (3usize, 5usize, 31usize, 15usize, 15usize)
    };

    println!(
        "\n=== R2 Empty-World Scaling (release={}, runs={runs}) ===",
        !cfg!(debug_assertions)
    );
    println!(
        "| Empty entities | Build+drop, ms | Tick, ms | Digest, ms | Snapshot+drop, ms | Combined p50, ms | Combined p95, ms | LocalRollback p95, ms |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");

    for &n in counts {
        let scene = empty_3d_scene_from_goal_walk(n);

        // Warm once outside measured runs.
        {
            let mut w = World::from_scene(scene.clone(), None, 0);
            w.step_tick();
            black_box(w.digest_v2());
            black_box(w.snapshot().expect("warmup snapshot"));
            black_box(w.capture_local_rollback_state());
        }

        let mut run_build = Vec::with_capacity(runs);
        let mut run_tick = Vec::with_capacity(runs);
        let mut run_digest = Vec::with_capacity(runs);
        let mut run_snap = Vec::with_capacity(runs);
        let mut run_comb_p50 = Vec::with_capacity(runs);
        let mut run_comb_p95 = Vec::with_capacity(runs);
        let mut run_local_p95 = Vec::with_capacity(runs);

        for _ in 0..runs {
            let mut builds = Vec::with_capacity(n_build);
            for _ in 0..n_build {
                let s_clone = scene.clone();
                let t0 = Instant::now();
                let w = World::from_scene(s_clone, None, 0);
                black_box(&w);
                drop(w);
                builds.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            let mut w = World::from_scene(scene.clone(), None, 0);
            let mut ticks = Vec::with_capacity(n_tick);
            for _ in 0..n_tick {
                let t0 = Instant::now();
                w.step_tick();
                ticks.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            let mut digests = Vec::with_capacity(n_digest);
            for _ in 0..n_digest {
                let t0 = Instant::now();
                black_box(w.digest_v2());
                digests.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            let mut snaps = Vec::with_capacity(n_snap);
            for _ in 0..n_snap {
                let t0 = Instant::now();
                let s = w.snapshot().expect("snapshot");
                black_box(&s);
                drop(s);
                snaps.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            let mut combined = Vec::with_capacity(n_tick);
            for _ in 0..n_tick {
                let t0 = Instant::now();
                w.step_tick();
                black_box(w.digest_v2());
                let s = w.snapshot().expect("combined snapshot");
                black_box(&s);
                drop(s);
                combined.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            combined.sort_by(f64::total_cmp);

            let mut local_slot = w.capture_local_rollback_state();
            let mut local_combined = Vec::with_capacity(n_tick);
            for _ in 0..n_tick {
                let t0 = Instant::now();
                w.step_tick();
                black_box(w.digest_v2());
                w.capture_local_rollback_state_into(&mut local_slot);
                black_box(&local_slot);
                local_combined.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            local_combined.sort_by(f64::total_cmp);

            run_build.push(median_f64(&mut builds));
            run_tick.push(median_f64(&mut ticks));
            run_digest.push(median_f64(&mut digests));
            run_snap.push(median_f64(&mut snaps));
            run_comb_p50.push(percentile_f64(&combined, 50.0));
            run_comb_p95.push(percentile_f64(&combined, 95.0));
            run_local_p95.push(percentile_f64(&local_combined, 95.0));
        }

        let b_ms = median_f64(&mut run_build);
        let t_ms = median_f64(&mut run_tick);
        let d_ms = median_f64(&mut run_digest);
        let s_ms = median_f64(&mut run_snap);
        let c50_ms = median_f64(&mut run_comb_p50);
        let c95_ms = median_f64(&mut run_comb_p95);
        let l95_ms = median_f64(&mut run_local_p95);

        println!(
            "| {n} | {b_ms:.3} | {t_ms:.3} | {d_ms:.3} | {s_ms:.3} | {c50_ms:.3} | {c95_ms:.3} | {l95_ms:.3} |"
        );

        if budgets_enforced() && n == 10_000 {
            assert!(
                t_ms < 0.25,
                "10k empty-world tick {t_ms:.3} ms exceeded calibrated 0.25 ms active-index budget"
            );
            assert!(
                b_ms < 75.0,
                "10k empty-world build+drop {b_ms:.3} ms exceeded calibrated 75.0 ms budget (quiescent ~21.3 ms)"
            );
            assert!(
                c95_ms < 45.0,
                "10k empty-world combined p95 {c95_ms:.3} ms exceeded desktop-headroom 45.0 ms budget (quiescent ~8.1 ms)"
            );
            assert!(
                l95_ms < 25.0,
                "10k empty-world local rollback combined p95 {l95_ms:.3} ms exceeded desktop-headroom 25.0 ms budget (quiescent ~2.8 ms)"
            );
        }
    }
}

#[test]
fn r2_stress_workloads_suite() {
    let release = !cfg!(debug_assertions);
    println!("\n=== R2 Stress Workloads (release={release}) ===");

    // 1. Dense 2D: 500 colliders + sprites
    {
        let count = if release { 500 } else { 50 };
        let ticks = if release { 120 } else { 20 };
        let mut scene = base_scene("Dense2D", SceneSpace::TwoD, None);
        for i in 0..count {
            let x = (i % 25) as f32 * 1.4;
            let y = (i / 25) as f32 * 1.4;
            let is_dyn = i % 10 == 0;
            scene.entities.push(
                EntityDoc::new(format!("s2d_{i:04}"), format!("Sprite{i}"))
                    .with_position([x, y, 0.0])
                    .with_component(Component::Sprite(SpriteComponent {
                        color: Some("#38bdf8".to_string()),
                        size: [1.0, 1.0],
                        ..SpriteComponent::default()
                    }))
                    .with_component(Component::RigidBody(RigidBodyComponent {
                        kind: if is_dyn {
                            RigidBodyKind::Dynamic
                        } else {
                            RigidBodyKind::Static
                        },
                        mass: is_dyn.then_some(1.0),
                        friction: Some(0.5),
                        restitution: Some(0.1),
                        ccd: false,
                        lock_axes: None,
                        gravity_scale: 0.0,
                    }))
                    .with_component(Component::Collider(ColliderComponent {
                        shape: ColliderShape::Box,
                        size: Some([0.9, 0.9, 1.0]),
                        radius: None,
                        height: None,
                        center: [0.0; 3],
                        is_trigger: false,
                        friction: Some(0.5),
                        restitution: Some(0.1),
                        collision_layer: 1,
                        collision_mask: u32::MAX,
                    })),
            );
        }
        let t_build = Instant::now();
        let mut w = World::from_scene(scene, None, 1);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        w.profiler.clear();
        for _ in 0..ticks {
            w.step_tick();
        }
        let sum = w.profiler.summary();
        assert_eq!(sum.sample_count, ticks);
        println!(
            "dense_2d ({count} colliders+sprites, {ticks} ticks): build={build_ms:.3} ms, p50={:.3} ms, p95={:.3} ms, p99={:.3} ms",
            sum.p50_total_ms, sum.p95_total_ms, sum.p99_total_ms
        );
        if budgets_enforced() {
            assert!(
                build_ms < 25.0,
                "dense_2d build {build_ms:.3} ms >= 25.0 ms"
            );
            assert!(
                sum.p95_total_ms < 1.00,
                "dense_2d p95 {:.3} ms >= 1.00 ms",
                sum.p95_total_ms
            );
        }
    }

    // 2. 3D animated/nav crowd: 200 actors
    {
        let count = if release { 200 } else { 30 };
        let ticks = if release { 60 } else { 15 };
        let mut scene = base_scene(
            "NavCrowd3D",
            SceneSpace::ThreeD,
            Some(Bounds3 {
                min: [-32.0, -5.0, -32.0],
                max: [32.0, 10.0, 32.0],
            }),
        );
        scene.entities.push(static_box_entity(
            "floor",
            [0.0, -0.5, 0.0],
            [64.0, 1.0, 64.0],
        ));
        for i in 0..count {
            let x = ((i % 20) as f32 - 10.0) * 2.2;
            let z = ((i / 20) as f32 - 5.0) * 2.2;
            scene.entities.push(
                EntityDoc::new(format!("actor_{i:04}"), format!("Actor{i}"))
                    .with_position([x, 0.9, z])
                    .with_component(Component::Collider(ColliderComponent {
                        shape: ColliderShape::Capsule,
                        size: None,
                        radius: Some(0.35),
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
                        speed: 3.5,
                        jump: 5.0,
                        gravity: None,
                        max_fall_speed: Some(30.0),
                        accel: None,
                        decel: None,
                        step_height: Some(0.3),
                        slope_limit_deg: Some(45.0),
                        player_index: None,
                        turn_speed_deg: None,
                        face_movement: None,
                        movement_space: None,
                        carry_on_moving_platforms: false,
                        coyote_time_s: 0.0,
                        jump_buffer_s: 0.0,
                    }))
                    .with_component(Component::NavAgent(NavAgentComponent {
                        mode: NavAgentMode::Patrol,
                        speed: 3.2,
                        radius: 0.35,
                        target: None,
                        waypoints: vec![[x, 0.9, z], [x + 4.0, 0.9, z + 4.0]],
                        aggro_range: None,
                        stop_distance: 0.4,
                        loop_patrol: true,
                    }))
                    .with_component(Component::Animator(AnimatorComponent {
                        clip: "walk".to_string(),
                        playing: true,
                        looped: true,
                        speed: 1.0,
                        blend_s: 0.15,
                        auto_locomotion: true,
                        run_speed_threshold: None,
                        graph: None,
                        ik_chains: Vec::new(),
                    })),
            );
        }
        let t_build = Instant::now();
        let mut w = World::from_scene(scene, None, 1);
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        w.profiler.clear();
        for _ in 0..ticks {
            w.step_tick();
        }
        let sum = w.profiler.summary();
        assert_eq!(sum.sample_count, ticks);
        let avg_nav = w
            .profiler
            .samples()
            .iter()
            .map(|s| s.nav_us as f64 / 1000.0)
            .sum::<f64>()
            / ticks as f64;
        let avg_phys = w
            .profiler
            .samples()
            .iter()
            .map(|s| s.physics_us as f64 / 1000.0)
            .sum::<f64>()
            / ticks as f64;
        println!(
            "nav_crowd_3d ({count} actors, {ticks} ticks): build={build_ms:.3} ms, p50={:.3} ms, p95={:.3} ms, p99={:.3} ms (avg_phys={avg_phys:.3} ms, avg_nav={avg_nav:.3} ms)",
            sum.p50_total_ms, sum.p95_total_ms, sum.p99_total_ms
        );
        if budgets_enforced() {
            assert!(
                build_ms < 20.0,
                "nav_crowd_3d build {build_ms:.3} ms >= 20.0 ms"
            );
            assert!(
                sum.p50_total_ms < 8.0,
                "nav_crowd_3d p50 {:.3} ms >= 8.0 ms",
                sum.p50_total_ms
            );
            assert!(
                sum.p95_total_ms < 15.0,
                "nav_crowd_3d p95 {:.3} ms >= 15.0 ms",
                sum.p95_total_ms
            );
        }
    }

    // 3. Dense combat: 200 overlapping hitboxes/hurtboxes
    {
        let total = if release { 200 } else { 30 };
        let half = total / 2;
        let ticks = if release { 60 } else { 15 };
        let mut scene = base_scene("DenseCombat", SceneSpace::ThreeD, None);
        for i in 0..half {
            let pos = [(i % 5) as f32 * 0.2, 1.0, (i / 5) as f32 * 0.2];
            scene.entities.push(
                EntityDoc::new(format!("atk_{i:04}"), format!("Atk{i}"))
                    .with_position(pos)
                    .with_component(Component::Hitbox(HitboxComponent {
                        shape: CombatBoxShape::Sphere,
                        radius: 2.0,
                        damage: 1.0,
                        team: "alpha".to_string(),
                        active: true,
                        ..HitboxComponent::default()
                    })),
            );
            scene.entities.push(
                EntityDoc::new(format!("def_{i:04}"), format!("Def{i}"))
                    .with_position(pos)
                    .with_component(Component::Hurtbox(HurtboxComponent {
                        shape: CombatBoxShape::Sphere,
                        radius: 2.0,
                        team: "beta".to_string(),
                        i_frames_s: 0.05,
                        ..HurtboxComponent::default()
                    }))
                    .with_component(Component::Stats(StatsComponent {
                        hp: 100_000.0,
                        max_hp: 100_000.0,
                        team: "beta".to_string(),
                        ..StatsComponent::default()
                    })),
            );
        }
        let mut w = World::from_scene(scene, None, 1);
        w.profiler.clear();
        for _ in 0..ticks {
            w.step_tick();
        }
        let sum = w.profiler.summary();
        let avg_combat = w
            .profiler
            .samples()
            .iter()
            .map(|s| s.combat_us as f64 / 1000.0)
            .sum::<f64>()
            / ticks as f64;
        println!(
            "dense_combat ({half}x{half} overlapping, {ticks} ticks): p50={:.3} ms, p95={:.3} ms, p99={:.3} ms (avg_combat={avg_combat:.3} ms)",
            sum.p50_total_ms, sum.p95_total_ms, sum.p99_total_ms
        );
        if budgets_enforced() {
            assert!(
                sum.p95_total_ms < 7.0,
                "dense_combat p95 {:.3} ms >= 7.0 ms",
                sum.p95_total_ms
            );
            assert!(
                avg_combat < 2.5,
                "dense_combat avg_combat {avg_combat:.3} ms >= 2.5 ms"
            );
        }
    }

    // 4. Terrain: 129x129 heightfield updates
    {
        let dim = if release { 129 } else { 33 };
        let updates = if release { 20 } else { 5 };
        let tc = TerrainComponent {
            width: dim,
            depth: dim,
            size: [128.0, 128.0],
            height_scale: 1.5,
            seed: 42,
            ops: vec![
                TerrainOp::Fbm {
                    octaves: 4,
                    frequency: 0.08,
                    amplitude: 4.0,
                    lacunarity: 2.0,
                    gain: 0.5,
                },
                TerrainOp::RaiseLower {
                    x: 0.0,
                    z: 0.0,
                    radius: 12.0,
                    delta: 1.0,
                    falloff: 1.5,
                },
            ],
            ..TerrainComponent::default()
        };
        let mut scene = base_scene("TerrainUpdate", SceneSpace::ThreeD, None);
        let td =
            EntityDoc::new("terrain", "Terrain").with_component(Component::Terrain(tc.clone()));
        let tx = td.transform.clone();
        scene.entities.push(td);
        let mut w = World::from_scene(scene, None, 1);

        let mut update_times = Vec::with_capacity(updates);
        for i in 0..updates {
            let mut updated_tc = tc.clone();
            updated_tc.ops.push(TerrainOp::RaiseLower {
                x: (i as f32 - 5.0) * 3.0,
                z: (i as f32 - 5.0) * -2.0,
                radius: 8.0,
                delta: 0.5,
                falloff: 1.2,
            });
            let t0 = Instant::now();
            let prep = terrain_sync::prepare_terrain_entity(&mut w, "terrain", &tx, &updated_tc);
            black_box(prep);
            update_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        update_times.sort_by(f64::total_cmp);
        let h_sample = w.sample_terrain_height(1.5, -2.5);
        assert!(h_sample.is_some());
        let t_p50 = percentile_f64(&update_times, 50.0);
        let t_p95 = percentile_f64(&update_times, 95.0);
        println!(
            "terrain_{dim}x{dim} ({updates} heightfield rebuild+physics+nav updates): p50={t_p50:.3} ms, p95={t_p95:.3} ms",
        );
        if budgets_enforced() {
            assert!(
                t_p95 < 3.5,
                "terrain_{dim}x{dim} p95 {t_p95:.3} ms >= 3.5 ms"
            );
        }
    }

    // 5. 4-view splitscreen: WgpuRenderer FrameSample
    {
        let (root, mut world) = {
            let w = build_stock_world("benchmarks/splitscreen-arena-3d", 0);
            (workspace_root().join("benchmarks/splitscreen-arena-3d"), w)
        };
        world.step_tick();
        let frames = if release { 10 } else { 2 };
        let mut renderer =
            WgpuRenderer::new_offscreen(Some(root)).expect("offscreen renderer for splitscreen");
        let req = RenderFrameRequest {
            width: Some(640),
            height: Some(360),
            split_screen: Some(SplitScreenConfig {
                enabled: true,
                players: 4,
                layout: SplitScreenLayout::Grid,
                ..SplitScreenConfig::default()
            }),
            ..Default::default()
        };

        // Warmup 1 frame
        let warm_ext = world.extract_frame_data_with_alpha(1.0, 1);
        let _ = renderer
            .render_png_extracted(&warm_ext, &req)
            .expect("splitscreen warmup");

        let mut frame_ms = Vec::with_capacity(frames);
        let mut extract_us_all = Vec::new();
        let mut submit_us_all = Vec::new();
        let mut draw_counts = Vec::new();

        for i in 0..frames {
            world.step_tick();
            let t0 = Instant::now();
            let extracted = world.extract_frame_data_with_alpha(1.0, (i + 10) as u64);
            let rendered = renderer
                .render_png_extracted(&extracted, &req)
                .expect("splitscreen render");
            black_box(&rendered.png_bytes);
            frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            let samples = renderer.frame_samples();
            let start = samples.len().saturating_sub(4);
            for fs in &samples[start..] {
                extract_us_all.push(fs.cpu_extract_us as f64);
                submit_us_all.push(fs.cpu_submit_us as f64);
                draw_counts.push(fs.draw_count);
            }
        }
        frame_ms.sort_by(f64::total_cmp);
        extract_us_all.sort_by(f64::total_cmp);
        submit_us_all.sort_by(f64::total_cmp);
        let avg_draws = if draw_counts.is_empty() {
            0.0
        } else {
            draw_counts.iter().map(|&d| d as f64).sum::<f64>() / draw_counts.len() as f64
        };
        assert!(avg_draws > 0.0, "4-view splitscreen must record draws > 0");
        let sp_p50 = percentile_f64(&frame_ms, 50.0);
        let sp_p95 = percentile_f64(&frame_ms, 95.0);
        println!(
            "splitscreen_4view (640x360, {frames} frames): frame p50={sp_p50:.3} ms, p95={sp_p95:.3} ms | view cpu_extract p50={:.0} us, cpu_submit p50={:.0} us, avg_draws/view={avg_draws:.1}",
            percentile_f64(&extract_us_all, 50.0),
            percentile_f64(&submit_us_all, 50.0),
        );
        if budgets_enforced() {
            assert!(
                sp_p50 < 15.0,
                "splitscreen_4view p50 {sp_p50:.3} ms >= 15.0 ms"
            );
            assert!(
                sp_p95 < 20.0,
                "splitscreen_4view p95 {sp_p95:.3} ms >= 20.0 ms"
            );
        }
    }

    // 6. Rollback under burst loss: 240 ticks
    {
        let ticks = if release { 240 } else { 60 };
        let mut scene = base_scene("RollbackStress", SceneSpace::ThreeD, None);
        scene.meta.multiplayer = Some(MultiplayerConfig {
            max_players: 2,
            max_rollback_frames: 16,
            input_delay_frames: 2,
            desync_check_interval: 30,
            input_redundancy: 12,
            split_screen: None,
            lobby: None,
        });
        scene.entities.push(static_box_entity(
            "floor",
            [0.0, -0.5, 0.0],
            [40.0, 1.0, 40.0],
        ));
        scene.entities.push(
            EntityDoc::new("cam", "Cam")
                .with_position([0.0, 5.0, 10.0])
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::Follow,
                    projection: CameraProjection::Perspective,
                    fov: Some(60.0),
                    ortho_size: None,
                    pixels_per_unit: None,
                    pixel_snap: None,
                    primary: true,
                    target: Some("p0".to_string()),
                    distance: Some(8.0),
                    near: Some(0.1),
                    far: Some(200.0),
                    player_index: Some(0),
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
        );
        for p in 0..2u8 {
            scene.entities.push(
                EntityDoc::new(format!("p{p}"), format!("Player{p}"))
                    .with_position([(p as f32 - 0.5) * 3.0, 1.0, 0.0])
                    .with_component(Component::Spawn(SpawnComponent {
                        for_kind: "player".to_string(),
                        player_index: Some(p),
                    }))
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
                        jump: 7.0,
                        gravity: None,
                        max_fall_speed: Some(40.0),
                        accel: None,
                        decel: None,
                        step_height: Some(0.3),
                        slope_limit_deg: Some(45.0),
                        player_index: Some(p),
                        turn_speed_deg: None,
                        face_movement: None,
                        movement_space: None,
                        carry_on_moving_platforms: false,
                        coyote_time_s: 0.0,
                        jump_buffer_s: 0.0,
                    })),
            );
        }

        let cfg = NetSimConfig {
            players: 2,
            ticks,
            seed: 42,
            latency_ticks: 4,
            jitter_ticks: 2,
            packet_loss_pct: 20.0,
            reorder_pct: 25.0,
            input_delay_frames: 2,
            max_rollback_frames: 16,
            desync_check_interval: 30,
            input_redundancy: 12,
            inject_desync_tick: None,
        };
        let t0 = Instant::now();
        let rep = run_net_simulation(&scene, None, &cfg, &|_| Ok(())).expect("rollback sim");
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(rep.ok, "rollback stress failed: {rep:?}");
        assert!(rep.all_peers_match_reference);
        let max_depth = rep
            .peers
            .iter()
            .map(|p| p.max_rollback_depth)
            .max()
            .unwrap_or(0);
        let resim_total: u64 = rep.peers.iter().map(|p| p.resimulated_ticks).sum();
        println!(
            "rollback_burst_loss ({ticks} ticks, 20% loss, 25% reorder): total={total_ms:.3} ms ({:.3} ms/tick), rollbacks={}, max_depth={max_depth}, resim_ticks={resim_total}",
            total_ms / ticks as f64,
            rep.total_rollbacks
        );
        if budgets_enforced() {
            assert!(
                total_ms < 70.0,
                "rollback_burst_loss total {total_ms:.3} ms >= 70.0 ms"
            );
        }
    }

    // 7. Scripted entity update: 200 scripted entities (mutating + steady)
    {
        let count = if release { 200 } else { 30 };
        let ticks = if release { 120 } else { 20 };
        let tmp = TempDir::new("zulvox-r2-scripts");
        fs::create_dir_all(tmp.path().join("scripts")).expect("mkdir scripts");
        fs::create_dir_all(tmp.path().join("scenes")).expect("mkdir scenes");
        fs::write(
            tmp.path().join("scripts/mover.ts"),
            r#"import type { ScriptContext } from "@zulvox/api";

export function update(ctx: ScriptContext, dt: number): void {
  const phase = Number(ctx.state.phase ?? 0) + dt;
  ctx.state.phase = phase;
  const p = ctx.entity.position;
  ctx.entity.position = [p[0], Math.sin(phase) * 0.5, p[2]];
}
"#,
        )
        .expect("write mover.ts");

        let mut scene = base_scene("Scripted200", SceneSpace::ThreeD, None);
        for i in 0..count {
            scene.entities.push(
                EntityDoc::new(format!("scr_{i:04}"), format!("Scripted{i}"))
                    .with_position([(i % 20) as f32 * 1.5, 0.0, (i / 20) as f32 * 1.5])
                    .with_component(Component::Script(ScriptComponent {
                        module: "scripts/mover.ts".to_string(),
                        props: BTreeMap::new(),
                        run_while_paused: false,
                    })),
            );
        }
        let cfg = SessionBuildConfig {
            project_root: Some(tmp.path().to_path_buf()),
            storage_paths: None,
            save_disk_enabled: false,
            script_engine_factory: Some(Arc::new(QuickJsScriptEngineFactory::new(
                ScriptConfig::default(),
            ))),
            active_scene_path: Some("scenes/main.scene.json".to_string()),
            seed: Some(1),
        };
        let (mut w, _) = build_session_world(scene, None, cfg).expect("build scripted world");
        w.profiler.clear();
        for _ in 0..ticks {
            w.step_tick();
        }
        assert!(
            w.script_errors.is_empty(),
            "mover errors: {:?}",
            w.script_errors
        );
        let sum = w.profiler.summary();
        assert_eq!(sum.sample_count, ticks);
        let avg_scripts = w
            .profiler
            .samples()
            .iter()
            .map(|s| s.scripts_us as f64 / 1000.0)
            .sum::<f64>()
            / ticks as f64;
        let st = w.script_stats().expect("script stats");
        println!(
            "scripted_entities ({count} QuickJS entities, {ticks} ticks): p50={:.3} ms, p95={:.3} ms, p99={:.3} ms (avg_scripts={avg_scripts:.3} ms, vm_calls={}, state_bytes={}, heap_kb={})",
            sum.p50_total_ms,
            sum.p95_total_ms,
            sum.p99_total_ms,
            st.last_tick_vm_calls,
            st.last_tick_state_bytes_copied,
            st.js_heap_bytes / 1024
        );
        if budgets_enforced() {
            assert!(
                sum.p95_total_ms < 5.0,
                "scripted_entities p95 {:.3} ms >= 5.0 ms",
                sum.p95_total_ms
            );
            assert!(
                avg_scripts < 3.5,
                "scripted_entities avg_scripts {avg_scripts:.3} ms >= 3.5 ms"
            );
            assert!(
                st.last_tick_vm_calls <= 2,
                "expected batched VM calls <= 2, got {}",
                st.last_tick_vm_calls
            );
        }
    }

    // 8. Steady scripted entities: 200 QuickJS entities with non-mutating ctx.state
    {
        let count = if release { 200 } else { 30 };
        let ticks = if release { 120 } else { 20 };
        let tmp = TempDir::new("zulvox-r2-scripts-steady");
        fs::create_dir_all(tmp.path().join("scripts")).expect("mkdir scripts");
        fs::create_dir_all(tmp.path().join("scenes")).expect("mkdir scenes");
        fs::write(
            tmp.path().join("scripts/steady.ts"),
            r#"import type { ScriptContext } from "@zulvox/api";

export function init(ctx: ScriptContext): void {
  ctx.state.speed = 1.5;
  ctx.state.payload = "s".repeat(512);
}

export function update(ctx: ScriptContext, dt: number): void {
  const spd = Number(ctx.state.speed ?? 1.0);
  ctx.entity.translate([spd * dt, 0, 0]);
}
"#,
        )
        .expect("write steady.ts");

        let mut scene = base_scene("ScriptedSteady200", SceneSpace::ThreeD, None);
        for i in 0..count {
            scene.entities.push(
                EntityDoc::new(format!("st_{i:04}"), format!("Steady{i}"))
                    .with_position([(i % 20) as f32 * 1.5, 0.0, (i / 20) as f32 * 1.5])
                    .with_component(Component::Script(ScriptComponent {
                        module: "scripts/steady.ts".to_string(),
                        props: BTreeMap::new(),
                        run_while_paused: false,
                    })),
            );
        }
        let cfg = SessionBuildConfig {
            project_root: Some(tmp.path().to_path_buf()),
            storage_paths: None,
            save_disk_enabled: false,
            script_engine_factory: Some(Arc::new(QuickJsScriptEngineFactory::new(
                ScriptConfig::default(),
            ))),
            active_scene_path: Some("scenes/main.scene.json".to_string()),
            seed: Some(1),
        };
        let (mut w, _) =
            build_session_world(scene, None, cfg).expect("build steady scripted world");
        w.profiler.clear();
        for _ in 0..ticks {
            w.step_tick();
        }
        assert!(
            w.script_errors.is_empty(),
            "steady errors: {:?}",
            w.script_errors
        );
        let sum = w.profiler.summary();
        let avg_scripts = w
            .profiler
            .samples()
            .iter()
            .map(|s| s.scripts_us as f64 / 1000.0)
            .sum::<f64>()
            / ticks as f64;
        let st = w.script_stats().expect("steady script stats");
        println!(
            "scripted_entities_steady ({count} QuickJS entities, {ticks} ticks): p50={:.3} ms, p95={:.3} ms, p99={:.3} ms (avg_scripts={avg_scripts:.3} ms, vm_calls={}, state_bytes={}, heap_kb={})",
            sum.p50_total_ms,
            sum.p95_total_ms,
            sum.p99_total_ms,
            st.last_tick_vm_calls,
            st.last_tick_state_bytes_copied,
            st.js_heap_bytes / 1024
        );
        assert_eq!(st.last_tick_state_bytes_copied, 0);
        if budgets_enforced() {
            assert!(
                sum.p95_total_ms < 2.5,
                "scripted_entities_steady p95 {:.3} ms >= 2.5 ms",
                sum.p95_total_ms
            );
            assert!(
                st.last_tick_vm_calls <= 2,
                "expected batched VM calls <= 2, got {}",
                st.last_tick_vm_calls
            );
        }
    }
}
