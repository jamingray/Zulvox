use zulvox_contract::{
    Component, EntityDoc, FoliageAreaShape, FoliageScatterComponent, SplineComponent, SplineKind,
    parse_scene_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn render_png_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> image::RgbaImage {
    let req = RenderFrameRequest {
        width: Some(w),
        height: Some(h),
        alpha: Some(1.0),
        camera: None,
        save_path: None,
        include_base64: Some(false),
        ui_scale: None,
        render_width: None,
        render_height: None,
        split_screen: None,
    };
    let frame = renderer
        .render_png(world, &req)
        .expect("offscreen render_png succeeds");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode PNG")
        .to_rgba8()
}

fn mean_abs_diff(a: &image::RgbaImage, b: &image::RgbaImage) -> f64 {
    let (w, h) = a.dimensions();
    let mut sum = 0.0f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            sum += (i32::from(pa[c]) - i32::from(pb[c])).abs() as f64;
        }
    }
    sum / ((w * h * 3) as f64)
}

#[test]
fn foliage_1024_instances_batch_into_gpu_instancing_and_stay_digest_invariant() {
    let mut renderer = match WgpuRenderer::new_offscreen(None) {
        Ok(r) => r,
        Err(_) => return,
    };

    let base = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "Foliage3D",
                "space": "3d",
                "environment": {
                    "virtualGeometry": { "enabled": true, "gpuCull": true, "hiZOcclusion": true }
                }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 9.0, 18.0] },
                    "components": { "camera": { "kind": "fixed", "primary": true, "target": "ground" } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [6.0, 12.0, 8.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff8ea", "intensity": 2.4 } }
                },
                {
                    "id": "ground",
                    "name": "Ground",
                    "transform": { "position": [0.0, -0.5, 0.0], "scale": [28.0, 1.0, 28.0] },
                    "components": { "mesh": { "asset": "builtin:box", "color": "#334155" } }
                }
            ]
        }"##,
    )
    .unwrap();

    let mut scene_off = base.clone();
    scene_off.entities.push(
        EntityDoc::new("meadow", "Meadow").with_component(Component::Foliage(
            FoliageScatterComponent {
                asset: "builtin:box".to_string(),
                color: Some("#22c55e".to_string()),
                area_shape: FoliageAreaShape::Disc,
                radius: 12.0,
                count: 1024,
                min_spacing: 0.15,
                scale_range: [0.35, 0.55],
                seed: 77,
                enabled: false,
                ..Default::default()
            },
        )),
    );
    let mut scene_on = base;
    scene_on.entities.push(
        EntityDoc::new("meadow", "Meadow").with_component(Component::Foliage(
            FoliageScatterComponent {
                asset: "builtin:box".to_string(),
                color: Some("#22c55e".to_string()),
                area_shape: FoliageAreaShape::Disc,
                radius: 12.0,
                count: 1024,
                min_spacing: 0.15,
                scale_range: [0.35, 0.55],
                seed: 77,
                enabled: true,
                ..Default::default()
            },
        )),
    );

    let world_off = World::from_scene(scene_off, None, 1);
    let world_on = World::from_scene(scene_on, None, 1);
    assert_eq!(
        world_off.digest(),
        world_on.digest(),
        "foliage must stay strictly outside StateDigest"
    );

    let img_off = render_png_rgba(&mut renderer, &world_off, 240, 160);
    let img_on = render_png_rgba(&mut renderer, &world_on, 240, 160);
    let stats = renderer.last_batch_stats;
    assert!(
        stats.instanced_batches >= 1,
        "expected >= 1 GPU instanced batch for 1024 foliage instances, got {stats:?}"
    );
    assert!(
        stats.draw_calls < 20,
        "expected instanced foliage to collapse draw calls (< 20), got {stats:?}"
    );
    let diff = mean_abs_diff(&img_off, &img_on);
    assert!(
        diff > 3.0,
        "expected visible foliage difference, got mean_abs_diff={diff:.3}"
    );

    // 2D spline-scattered foliage renders cleanly offscreen.
    let mut scene_2d = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "Foliage2D", "space": "2d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 10.0] },
                    "components": { "camera": { "kind": "ortho-2d", "primary": true, "orthoSize": 6.0 } }
                }
            ]
        }"##,
    )
    .unwrap();
    scene_2d.entities.push(
        EntityDoc::new("ledge_spline", "LedgeSpline").with_component(Component::Spline(
            SplineComponent {
                kind: SplineKind::CatmullRom,
                points: vec![[-4.0, -1.0, 0.0], [0.0, 0.0, 0.0], [4.0, -1.0, 0.0]],
                ..Default::default()
            },
        )),
    );
    scene_2d.entities.push(
        EntityDoc::new("moss", "Moss").with_component(Component::Foliage(
            FoliageScatterComponent {
                asset: "builtin:quad".to_string(),
                color: Some("#34d399".to_string()),
                area_shape: FoliageAreaShape::Spline,
                spline_entity: Some("ledge_spline".to_string()),
                spline_width: 0.4,
                count: 32,
                min_spacing: 0.1,
                scale_range: [0.3, 0.5],
                seed: 13,
                enabled: true,
                ..Default::default()
            },
        )),
    );
    let world_2d = World::from_scene(scene_2d, None, 1);
    let img_2d = render_png_rgba(&mut renderer, &world_2d, 160, 120);
    assert!(img_2d.pixels().any(|p| p[1] > p[0] && p[1] > 40));
}
