use std::fs;
use std::path::PathBuf;

use image::RgbaImage;
use zulvox_contract::{Component, EntityDoc, FogVolumeComponent, FogVolumeShape, parse_scene_json};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("zulvox-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn render_png_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> RgbaImage {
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

fn mean_abs_diff(a: &RgbaImage, b: &RgbaImage) -> f64 {
    let (w, h) = a.dimensions();
    assert_eq!((w, h), b.dimensions());
    let mut sum = 0.0f64;
    for (pa, pb) in a.pixels().zip(b.pixels()) {
        for c in 0..3 {
            sum += (i32::from(pa[c]) - i32::from(pb[c])).abs() as f64;
        }
    }
    sum / ((w * h * 3) as f64)
}

fn write_solid_png(path: &PathBuf, rgba: [u8; 4]) {
    let img = RgbaImage::from_fn(8, 8, |_, _| image::Rgba(rgba));
    img.save(path).expect("write solid texture png");
}

#[test]
fn material_template_and_inline_override_change_rendered_pixels() {
    let dir = temp_dir("v26-mat-test");
    let mat_dir = dir.join("assets/materials");
    let tex_dir = dir.join("assets/textures");
    fs::create_dir_all(&mat_dir).unwrap();
    fs::create_dir_all(&tex_dir).unwrap();
    write_solid_png(&tex_dir.join("cyan.png"), [20, 210, 240, 255]);
    fs::write(
        mat_dir.join("brass.mat.json"),
        r##"{
            "schemaVersion": 1,
            "id": "brass",
            "name": "Brass",
            "baseColor": "#e09f24",
            "metallic": 0.9,
            "roughness": 0.25,
            "albedoMap": "cyan_tex"
        }"##,
    )
    .unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = fs::remove_dir_all(&dir);
            return;
        }
    };

    let base_scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "MatBase", "space": "3d" },
            "assets": {
                "brass_mat": { "kind": "material", "path": "assets/materials/brass.mat.json" },
                "cyan_tex": { "kind": "texture", "path": "assets/textures/cyan.png" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 1.0, 3.6] },
                    "components": { "camera": { "kind": "fixed", "primary": true, "target": "box" } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [3.0, 5.0, 4.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff8ea", "intensity": 2.6 } }
                },
                {
                    "id": "box",
                    "name": "Box",
                    "transform": { "position": [0.0, 0.0, 0.0], "scale": [1.8, 1.8, 1.8] },
                    "components": { "mesh": { "asset": "builtin:box" } }
                }
            ]
        }"##,
    )
    .unwrap();
    let img_plain = render_png_rgba(
        &mut renderer,
        &World::from_scene(base_scene.clone(), None, 1),
        160,
        120,
    );

    // Apply material template (with albedoMap cyan_tex).
    let mut with_mat = base_scene.clone();
    if let Some(Component::Mesh(m)) = with_mat.entities[2].components.0.get_mut("mesh") {
        m.material = Some("brass_mat".to_string());
    }
    let img_mat = render_png_rgba(
        &mut renderer,
        &World::from_scene(with_mat.clone(), None, 1),
        160,
        120,
    );
    let diff_mat = mean_abs_diff(&img_plain, &img_mat);
    assert!(
        diff_mat > 2.0,
        "expected material template to alter pixels, got diff={diff_mat:.3}"
    );

    // Inline baseColor override should shift pixels further relative to pure template.
    let mut with_override = with_mat;
    if let Some(Component::Mesh(m)) = with_override.entities[2].components.0.get_mut("mesh") {
        m.color = Some("#ff2020".to_string());
    }
    let img_override = render_png_rgba(
        &mut renderer,
        &World::from_scene(with_override, None, 1),
        160,
        120,
    );
    let diff_ovr = mean_abs_diff(&img_mat, &img_override);
    assert!(
        diff_ovr > 2.0,
        "expected inline override to alter pixels, got diff={diff_ovr:.3}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trails_and_fog_volumes_render_3d_and_2d_with_fog_digest_invariant() {
    let mut renderer = match WgpuRenderer::new_offscreen(None) {
        Ok(r) => r,
        Err(_) => return,
    };

    // 3D: moving entity with trail + sphere fog volume (toggling enabled/density leaves StateDigest invariant).
    let scene_3d_base = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": {
                "name": "TrailFog3D",
                "space": "3d",
                "environment": { "ambientColor": "#1e293b", "ambientIntensity": 0.4 }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 2.0, 6.0] },
                    "components": { "camera": { "kind": "fixed", "primary": true, "target": "mover" } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [2.0, 5.0, 4.0] },
                    "components": { "light": { "kind": "directional", "color": "#ffffff", "intensity": 2.0 } }
                },
                {
                    "id": "mover",
                    "name": "Mover",
                    "transform": { "position": [-1.2, 0.0, 0.0], "scale": [0.5, 0.5, 0.5] },
                    "components": {
                        "mesh": { "asset": "builtin:box", "color": "#38bdf8" },
                        "trail": {
                            "widthStart": 0.4,
                            "widthEnd": 0.05,
                            "lifetimeS": 1.2,
                            "minVertexDistance": 0.05,
                            "maxPoints": 24,
                            "colorStart": "#38bdf8ff",
                            "colorEnd": "#fbbf2400",
                            "emitting": true
                        }
                    }
                }
            ]
        }"##,
    )
    .unwrap();
    let mut scene_3d_off = scene_3d_base.clone();
    scene_3d_off.entities.push(
        EntityDoc::new("fog", "Fog").with_component(Component::FogVolume(FogVolumeComponent {
            shape: FogVolumeShape::Sphere,
            extents: [4.0, 4.0, 4.0],
            radius: 4.0,
            density: 0.0,
            color: "#bae6fd".to_string(),
            emission: Some("#38bdf8".to_string()),
            falloff: 0.3,
            height_fade: 0.0,
            priority: 0,
            enabled: false,
        })),
    );
    let mut world_3d = World::from_scene(scene_3d_off, None, 7);
    for i in 1..=12 {
        world_3d
            .set_entity_position("mover", [-1.2 + i as f32 * 0.2, 0.0, 0.0])
            .unwrap();
        world_3d.step_tick();
    }
    assert!(world_3d.vfx.total_trail_points() >= 2);
    let (tv3, ti3) = world_3d.vfx.build_trail_quads([0.0, 2.0, 6.0], false);
    assert!(!tv3.is_empty() && !ti3.is_empty());
    let digest_no_fog_3d = world_3d.digest().overall;
    let img_3d_no_fog = render_png_rgba(&mut renderer, &world_3d, 160, 120);

    // Enable FogVolume sphere on the same entity: digest MUST match exactly!
    let mut scene_3d_fog = scene_3d_base;
    scene_3d_fog.entities.push(
        EntityDoc::new("fog", "Fog").with_component(Component::FogVolume(FogVolumeComponent {
            shape: FogVolumeShape::Sphere,
            extents: [4.0, 4.0, 4.0],
            radius: 4.0,
            density: 0.32,
            color: "#bae6fd".to_string(),
            emission: Some("#38bdf8".to_string()),
            falloff: 0.3,
            height_fade: 0.0,
            priority: 0,
            enabled: true,
        })),
    );
    let mut world_3d_fog = World::from_scene(scene_3d_fog, None, 7);
    for i in 1..=12 {
        world_3d_fog
            .set_entity_position("mover", [-1.2 + i as f32 * 0.2, 0.0, 0.0])
            .unwrap();
        world_3d_fog.step_tick();
    }
    assert_eq!(world_3d_fog.digest().overall, digest_no_fog_3d);
    let img_3d_fog = render_png_rgba(&mut renderer, &world_3d_fog, 160, 120);
    let diff_3d_fog = mean_abs_diff(&img_3d_no_fog, &img_3d_fog);
    assert!(
        diff_3d_fog > 3.0,
        "expected 3D fog volume to visibly shift pixels, got {diff_3d_fog:.3}"
    );

    // 2D: moving sprite with trail + box fog volume (digest invariant + visible mist).
    let scene_2d_base = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "TrailFog2D", "space": "2d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 0.0, 10.0] },
                    "components": { "camera": { "kind": "ortho-2d", "primary": true, "orthoSize": 5.0 } }
                },
                {
                    "id": "hero",
                    "name": "Hero",
                    "transform": { "position": [-1.5, 0.0, 0.0] },
                    "components": {
                        "sprite": { "color": "#22c55e", "size": [1.0, 1.0] },
                        "trail": {
                            "widthStart": 0.35,
                            "widthEnd": 0.04,
                            "lifetimeS": 1.0,
                            "minVertexDistance": 0.05,
                            "maxPoints": 24,
                            "colorStart": "#34d399ff",
                            "colorEnd": "#fbbf2400",
                            "emitting": true
                        }
                    }
                }
            ]
        }"##,
    )
    .unwrap();
    let mut scene_2d_off = scene_2d_base.clone();
    scene_2d_off
        .entities
        .push(
            EntityDoc::new("mist", "Mist").with_component(Component::FogVolume(
                FogVolumeComponent {
                    shape: FogVolumeShape::Box,
                    extents: [6.0, 3.0, 2.0],
                    radius: 4.0,
                    density: 0.0,
                    color: "#14532d".to_string(),
                    emission: Some("#10b981".to_string()),
                    falloff: 0.4,
                    height_fade: 0.0,
                    priority: 0,
                    enabled: false,
                },
            )),
        );
    let mut world_2d = World::from_scene(scene_2d_off, None, 7);
    for i in 1..=12 {
        world_2d
            .set_entity_position("hero", [-1.5 + i as f32 * 0.25, 0.0, 0.0])
            .unwrap();
        world_2d.step_tick();
    }
    assert!(world_2d.vfx.total_trail_points() >= 2);
    let digest_no_fog_2d = world_2d.digest().overall;
    let img_2d_no_fog = render_png_rgba(&mut renderer, &world_2d, 160, 120);

    let mut scene_2d_fog = scene_2d_base;
    scene_2d_fog
        .entities
        .push(
            EntityDoc::new("mist", "Mist").with_component(Component::FogVolume(
                FogVolumeComponent {
                    shape: FogVolumeShape::Box,
                    extents: [6.0, 3.0, 2.0],
                    radius: 4.0,
                    density: 0.2,
                    color: "#14532d".to_string(),
                    emission: Some("#10b981".to_string()),
                    falloff: 0.4,
                    height_fade: 0.0,
                    priority: 0,
                    enabled: true,
                },
            )),
        );
    let mut world_2d_fog = World::from_scene(scene_2d_fog, None, 7);
    for i in 1..=12 {
        world_2d_fog
            .set_entity_position("hero", [-1.5 + i as f32 * 0.25, 0.0, 0.0])
            .unwrap();
        world_2d_fog.step_tick();
    }
    assert_eq!(world_2d_fog.digest().overall, digest_no_fog_2d);
    let img_2d_fog = render_png_rgba(&mut renderer, &world_2d_fog, 160, 120);
    let diff_2d_fog = mean_abs_diff(&img_2d_no_fog, &img_2d_fog);
    assert!(
        diff_2d_fog > 3.0,
        "expected 2D fog box to visibly shift pixels, got {diff_2d_fog:.3}"
    );
}
