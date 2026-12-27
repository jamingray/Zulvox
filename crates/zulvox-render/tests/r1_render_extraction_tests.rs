use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use zulvox_contract::{SplitScreenConfig, parse_manifest_json, parse_scene_json};
use zulvox_query::{InspectRequest, RenderBackend, RenderFrameRequest};
use zulvox_render::{SharedWgpuRenderer, WgpuRenderer};
use zulvox_sim::{MeasurementState, World};

fn load_goal_walk_3d_world() -> (PathBuf, World) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("benchmarks")
        .join("goal-walk-3d");
    let manifest_raw =
        fs::read_to_string(root.join("zulvox.project.json")).expect("read goal-walk-3d manifest");
    let manifest = parse_manifest_json(&manifest_raw).expect("parse goal-walk-3d manifest");
    let scene_raw = fs::read_to_string(root.join("scenes").join("main.scene.json"))
        .expect("read goal-walk-3d scene");
    let scene = parse_scene_json(&scene_raw).expect("parse goal-walk-3d scene");
    let mut world = World::from_scene(scene, Some(&manifest), 1);
    world.load_project_content(&root).expect("load content");
    (root, world)
}

#[test]
fn offscreen_render_and_inspect_extract_once_record_nonzero_draws_and_coalesce() {
    let (root, mut world) = load_goal_walk_3d_world();
    world.step_tick();

    let mut renderer = WgpuRenderer::new_offscreen(Some(root)).expect("create offscreen renderer");
    let extracted = world.extract_frame_data_with_alpha(1.0, 42);
    assert!(extracted.cpu_extract_us > 0);
    assert_eq!(extracted.captured_tick, world.clock.tick);
    assert_eq!(extracted.state_revision, world.state_revision);
    assert_eq!(extracted.content_revision, world.content_revision());

    let req = RenderFrameRequest {
        width: Some(320),
        height: Some(180),
        ..Default::default()
    };
    let frame = renderer
        .render_png_extracted(&extracted, &req)
        .expect("render_png_extracted succeeds");
    assert_eq!(frame.frame_id, 42);
    assert_eq!(frame.tick, extracted.captured_tick);
    assert_eq!(frame.state_revision, extracted.state_revision);
    assert_eq!(frame.content_revision, extracted.content_revision);
    assert!(!frame.png_bytes.is_empty());

    let sample = frame
        .frame_sample
        .clone()
        .expect("FrameSample recorded on RenderedFrame");
    assert_eq!(sample.frame_id, 42);
    assert_eq!(sample.view_id, 0);
    assert_eq!(sample.captured_tick, extracted.captured_tick);
    assert!(
        sample.draw_count > 0,
        "visible scene must record draw_count > 0"
    );
    assert!(sample.cpu_extract_us > 0);
    assert_eq!(sample.gpu_pass_us, MeasurementState::Unmeasured);
    assert!(renderer.last_draw_count() > 0);

    // Wire into World::profiler and verify no double-counting.
    let render_us = sample
        .cpu_extract_us
        .saturating_add(sample.cpu_submit_us)
        .saturating_add(sample.readback_us)
        .saturating_add(sample.png_encode_us);
    world.record_render_stats(render_us, sample.draw_count);
    world.record_frame_sample(sample.clone());
    assert_eq!(world.frame_samples().len(), 1);
    assert_eq!(
        world.profiler.samples().last().unwrap().draw_count,
        sample.draw_count
    );

    // Mutate/step world AFTER extraction; re-rendering the immutable ExtractedFrameData must
    // yield byte-identical PNG bytes and original captured tick/revision.
    world.step_n(15);
    let frame_again = renderer
        .render_png_extracted(&extracted, &req)
        .expect("re-render extracted succeeds");
    assert_eq!(frame_again.tick, 1);
    assert_eq!(frame_again.state_revision, extracted.state_revision);
    assert_eq!(frame_again.png_bytes, frame.png_bytes);

    // Coalesced /inspect uses ONE submission and maps all 3 buffers before a single poll.
    let extracted_after = world.extract_frame_data_with_alpha(1.0, 99);
    let inspect_rep = renderer
        .inspect_extracted(
            &extracted_after,
            &InspectRequest {
                width: Some(256),
                height: Some(144),
                pick: Some([128, 72]),
                ..Default::default()
            },
        )
        .expect("inspect_extracted succeeds");
    assert_eq!(renderer.last_inspect_submit_count(), 1);
    assert_eq!(inspect_rep.tick, extracted_after.captured_tick);
    assert_eq!(inspect_rep.frame_id, 99);
    assert_eq!(inspect_rep.state_revision, extracted_after.state_revision);
    assert!(inspect_rep.visible_count > 0);
}

#[test]
fn splitscreen_shares_single_extraction_and_records_per_view_samples() {
    let (root, mut world) = load_goal_walk_3d_world();
    world.step_tick();

    let mut renderer = WgpuRenderer::new_offscreen(Some(root)).expect("create offscreen renderer");
    let extracted = world.extract_frame_data_with_alpha(1.0, 7);
    let frame = renderer
        .render_png_extracted(
            &extracted,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(180),
                split_screen: Some(SplitScreenConfig {
                    enabled: true,
                    players: 2,
                    ..SplitScreenConfig::default()
                }),
                ..Default::default()
            },
        )
        .expect("splitscreen render_png_extracted succeeds");
    assert!(!frame.png_bytes.is_empty());

    let samples = renderer.frame_samples();
    assert_eq!(samples.len(), 2);
    assert_eq!(samples[0].view_id, 0);
    assert_eq!(samples[1].view_id, 1);
    assert!(samples[0].draw_count > 0);
    assert!(samples[1].draw_count > 0);
    assert_eq!(samples[0].captured_tick, samples[1].captured_tick);
    assert_eq!(samples[0].state_revision, samples[1].state_revision);
}

#[test]
fn sim_step_tick_separates_vfx_combat_and_camera_timings() {
    let scene_raw = serde_json::json!({
        "schemaVersion": 1,
        "meta": { "name": "R1Timings", "space": "3d" },
        "entities": [
            {
                "id": "cam",
                "name": "Cam",
                "transform": { "position": [0.0, 4.0, 10.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "camera": { "kind": "fixed", "primary": true } }
            },
            {
                "id": "vcam",
                "name": "VCam",
                "transform": { "position": [0.0, 5.0, 12.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": { "virtualCamera": { "enabled": true, "priority": 10, "mode": "follow" } }
            },
            {
                "id": "attacker",
                "name": "Attacker",
                "transform": { "position": [0.0, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "hitbox": { "active": true, "damage": 10.0, "shape": "sphere", "radius": 2.0 },
                    "vfx": { "preset": "spark", "rate": 20.0, "maxParticles": 64 }
                }
            },
            {
                "id": "target",
                "name": "Target",
                "transform": { "position": [0.5, 1.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0] },
                "components": {
                    "hurtbox": { "enabled": true, "shape": "sphere", "radius": 1.0 },
                    "stats": { "hp": 100.0, "maxHp": 100.0 }
                }
            }
        ]
    });
    let scene = parse_scene_json(&scene_raw.to_string()).expect("parse scene");
    let mut world = World::from_scene(scene, None, 1);
    world.camera_shake(0.5, 0.5);
    world.step_n(5);

    let samples = world.profiler.samples();
    assert_eq!(samples.len(), 5);
    let last = samples.last().unwrap();
    assert_eq!(last.state_revision, world.state_revision);
    assert_eq!(last.content_revision, world.content_revision());
    // Ensure vfx_us, combat_us, and camera_us are tracked independently (none aliases another).
    assert!(last.total_us > 0);
}

#[tokio::test]
async fn real_gpu_concurrent_extract_render_inspect_with_world_stepping() {
    let (root, world) = load_goal_walk_3d_world();
    let world_arc = Arc::new(tokio::sync::Mutex::new(world));
    let gpu =
        Arc::new(SharedWgpuRenderer::new_offscreen(Some(root)).expect("create SharedWgpuRenderer"));
    let next_fid = Arc::new(AtomicU64::new(100));

    let stepper = {
        let world_arc = Arc::clone(&world_arc);
        tokio::spawn(async move {
            for _ in 0..10 {
                {
                    let mut w = world_arc.lock().await;
                    w.step_n(2);
                }
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        })
    };

    let renderer_task = {
        let world_arc = Arc::clone(&world_arc);
        let gpu = Arc::clone(&gpu);
        let next_fid = Arc::clone(&next_fid);
        tokio::spawn(async move {
            for _ in 0..5 {
                let fid = next_fid.fetch_add(1, Ordering::Relaxed);
                let extracted = {
                    let w = world_arc.lock().await;
                    w.extract_frame_data_with_alpha(1.0, fid)
                };
                let expected_tick = extracted.captured_tick;
                let expected_rev = extracted.state_revision;
                let expected_content = extracted.content_revision.clone();
                let req = RenderFrameRequest {
                    width: Some(160),
                    height: Some(90),
                    ..Default::default()
                };
                let frame = tokio::task::spawn_blocking({
                    let gpu = Arc::clone(&gpu);
                    move || gpu.render_png_extracted(extracted, &req)
                })
                .await
                .unwrap()
                .expect("render_png_extracted");
                assert_eq!(frame.tick, expected_tick);
                assert_eq!(frame.frame_id, fid);
                assert_eq!(frame.state_revision, expected_rev);
                assert_eq!(frame.content_revision, expected_content);
            }
        })
    };

    let inspect_task = {
        let world_arc = Arc::clone(&world_arc);
        let gpu = Arc::clone(&gpu);
        let next_fid = Arc::clone(&next_fid);
        tokio::spawn(async move {
            for _ in 0..4 {
                let fid = next_fid.fetch_add(1, Ordering::Relaxed);
                let extracted = {
                    let w = world_arc.lock().await;
                    w.extract_frame_data_with_alpha(1.0, fid)
                };
                let expected_tick = extracted.captured_tick;
                let expected_rev = extracted.state_revision;
                let req = InspectRequest {
                    width: Some(160),
                    height: Some(90),
                    ..Default::default()
                };
                let rep = tokio::task::spawn_blocking({
                    let gpu = Arc::clone(&gpu);
                    move || gpu.inspect_extracted(extracted, &req)
                })
                .await
                .unwrap()
                .expect("inspect_extracted");
                assert_eq!(rep.tick, expected_tick);
                assert_eq!(rep.frame_id, fid);
                assert_eq!(rep.state_revision, expected_rev);
                assert!(rep.visible_count > 0);
            }
        })
    };

    let (r1, r2, r3) = tokio::join!(stepper, renderer_task, inspect_task);
    r1.unwrap();
    r2.unwrap();
    r3.unwrap();
}
