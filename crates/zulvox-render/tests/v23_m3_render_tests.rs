use std::collections::BTreeMap;

use zulvox_contract::{
    CameraKind, Component, DecalComponent, DeferredConfig, EntityDoc, IblConfig, IblPreset,
    LightComponent, LightKind, MeshComponent, ProjectTemplate, ReflectionProbeComponent,
    ReflectionProbeShape, VirtualGeometryConfig, generate_template,
};
use zulvox_query::render_api::{CameraOverride, RenderFrameRequest};
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn mean_rgb_in_rect(png_bytes: &[u8], x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let img = image::load_from_memory(png_bytes)
        .expect("decode png")
        .to_rgba8();
    let mut sum = [0.0_f64; 3];
    let mut n = 0.0_f64;
    for y in y0..y1.min(img.height()) {
        for x in x0..x1.min(img.width()) {
            let p = img.get_pixel(x, y);
            sum[0] += p[0] as f64;
            sum[1] += p[1] as f64;
            sum[2] += p[2] as f64;
            n += 1.0;
        }
    }
    if n == 0.0 {
        [0.0; 3]
    } else {
        [
            (sum[0] / n) as f32,
            (sum[1] / n) as f32,
            (sum[2] / n) as f32,
        ]
    }
}

fn make_box_entity(id: &str, pos: [f32; 3], scale: [f32; 3], color: &str) -> EntityDoc {
    let mut e = EntityDoc::new(id, id)
        .with_position(pos)
        .with_component(Component::Mesh(MeshComponent {
            asset: "builtin:box".to_string(),
            material: None,
            shader: None,
            shader_params: BTreeMap::new(),
            color: Some(color.to_string()),
            opacity: None,
            metallic: Some(0.1),
            roughness: Some(0.6),
            albedo_map: None,
            normal_map: None,
            normal_scale: None,
            metallic_roughness_map: None,
            emissive_map: None,
            ao_map: None,
            emissive: None,
            emissive_strength: None,
            alpha_mode: None,
            alpha_cutoff: None,
            double_sided: None,
            outline: None,
            transmission: None,
            ior: None,
            cast_shadow: true,
            receive_shadow: true,
        }));
    e.transform.scale = scale;
    e
}

fn cam_override(eye: [f32; 3], target: [f32; 3], fov: f32) -> CameraOverride {
    CameraOverride {
        eye,
        target,
        fov_deg: Some(fov),
        ortho_size: None,
    }
}

#[test]
fn v23_gpu_indirect_instancing_collapses_1024_draws() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "GPU Cull 1024").scene;
    scene
        .entities
        .retain(|e| e.components.contains_key("camera") || e.components.contains_key("light"));
    if let Some(cam) = scene
        .entities
        .iter_mut()
        .find(|e| e.components.contains_key("camera"))
        && let Some(Component::Camera(c)) = cam.components.0.get_mut("camera")
    {
        c.kind = CameraKind::Fixed;
        c.target = None;
    }
    for gz in 0..32 {
        for gx in 0..32 {
            let x = (gx as f32 - 15.5) * 1.4;
            let z = (gz as f32 - 15.5) * 1.4;
            scene.entities.push(make_box_entity(
                &format!("b_{gz}_{gx}"),
                [x, 0.0, z],
                [0.9, 0.9, 0.9],
                "#cbd5e1",
            ));
        }
    }

    let mut world = World::from_scene(scene, None, 1);
    world.step_n(1);

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("offscreen gpu");
    let png = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam_override([0.0, 26.0, 42.0], [0.0, 0.0, 0.0], 55.0)),
                ..RenderFrameRequest::default()
            },
        )
        .expect("render 1024 instanced boxes");
    let st = renderer.last_batch_stats;
    assert!(
        st.gpu_cull_active,
        "expected gpu_cull_active = true: {st:?}"
    );
    assert!(
        st.instanced_batches >= 1,
        "expected >= 1 instanced batch: {st:?}"
    );
    assert!(
        st.draw_calls <= 8,
        "expected 1024 identical boxes to collapse to <= 8 draw calls, got {}",
        st.draw_calls
    );
    let avg = mean_rgb_in_rect(&png.png_bytes, 60, 40, 260, 140);
    assert!(
        avg[0] + avg[1] + avg[2] > 60.0,
        "expected visible instanced boxes, got avg={avg:?}"
    );
}

#[test]
fn v23_projected_decal_stamps_forward_and_deferred() {
    let build_scene = |deferred: bool| {
        let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Decal Test").scene;
        scene
            .entities
            .retain(|e| e.components.contains_key("camera") || e.components.contains_key("light"));
        if let Some(env) = scene.meta.environment.as_mut() {
            env.sky_color = Some("#1e293b".to_string());
            env.ambient_intensity = Some(0.9);
            env.deferred = deferred.then_some(DeferredConfig {
                enabled: true,
                max_lights: 16,
            });
            env.virtual_geometry = Some(VirtualGeometryConfig {
                enabled: true,
                cluster_size: 64,
                lod_bias: 0.0,
                error_threshold_px: 1.5,
                frustum_cull: true,
                gpu_cull: false,
                hi_z_occlusion: false,
            });
        }
        if let Some(cam) = scene
            .entities
            .iter_mut()
            .find(|e| e.components.contains_key("camera"))
            && let Some(Component::Camera(c)) = cam.components.0.get_mut("camera")
        {
            c.kind = CameraKind::Fixed;
            c.target = None;
        }
        scene.entities.push(make_box_entity(
            "floor",
            [0.0, -0.5, 0.0],
            [14.0, 1.0, 14.0],
            "#e2e8f0",
        ));
        let mut decal = EntityDoc::new("stamp", "Stamp")
            .with_position([0.0, 0.1, 0.0])
            .with_component(Component::Decal(DecalComponent {
                texture: None,
                color: "#ef4444".to_string(),
                opacity: 1.0,
                metallic: None,
                roughness: None,
                normal_angle_fade_deg: 75.0,
                sort_order: 0,
            }));
        decal.transform.scale = [2.6, 1.0, 2.6];
        scene.entities.push(decal);
        scene
    };

    let mut renderer = WgpuRenderer::new_offscreen(None).expect("offscreen gpu");
    for deferred in [false, true] {
        let w = World::from_scene(build_scene(deferred), None, 2);
        let png = renderer
            .render_png(
                &w,
                &RenderFrameRequest {
                    width: Some(256),
                    height: Some(192),
                    camera: Some(cam_override([0.0, 6.0, 5.0], [0.0, 0.0, 0.0], 50.0)),
                    ..RenderFrameRequest::default()
                },
            )
            .expect("render decal scene");
        assert_eq!(renderer.last_batch_stats.decals_drawn, 1);
        let center = mean_rgb_in_rect(&png.png_bytes, 112, 84, 144, 108);
        let outer = mean_rgb_in_rect(&png.png_bytes, 16, 140, 48, 172);
        assert!(
            center[0] > center[1] + 40.0 && center[0] > center[2] + 40.0,
            "expected red decal at center (deferred={deferred}), got center={center:?}, outer={outer:?}"
        );
        assert!(
            (outer[0] - outer[2]).abs() < 35.0,
            "expected neutral floor outside decal (deferred={deferred}), got outer={outer:?}"
        );
    }
}

#[test]
fn v23_localized_reflection_probe_tints_only_inside_volume() {
    let mut scene = generate_template(ProjectTemplate::ThreeDStarter, "Probe Test").scene;
    scene
        .entities
        .retain(|e| e.components.contains_key("camera"));
    if let Some(env) = scene.meta.environment.as_mut() {
        env.sky_color = Some("#1f2937".to_string());
        env.ambient_color = Some("#1f2937".to_string());
        env.ambient_intensity = Some(0.25);
        env.ibl = Some(IblConfig {
            enabled: true,
            preset: IblPreset::Night,
            skybox: true,
            intensity: 0.6,
            rotation_deg: 0.0,
            environment_map: None,
            resolution: 64,
        });
    }
    if let Some(cam) = scene
        .entities
        .iter_mut()
        .find(|e| e.components.contains_key("camera"))
        && let Some(Component::Camera(c)) = cam.components.0.get_mut("camera")
    {
        c.kind = CameraKind::Fixed;
        c.target = None;
    }
    scene.entities.push(
        EntityDoc::new("sun", "Sun")
            .with_position([4.0, 8.0, 6.0])
            .with_component(Component::Light(LightComponent {
                kind: LightKind::Directional,
                color: "#ffffff".to_string(),
                intensity: 0.8,
                range: None,
                angle_deg: None,
                cast_shadow: false,
            })),
    );
    let make_mirror = |id: &str, x: f32| {
        let mut e = EntityDoc::new(id, id)
            .with_position([x, 1.0, 0.0])
            .with_component(Component::Mesh(MeshComponent {
                asset: "builtin:sphere".to_string(),
                material: None,
                shader: None,
                shader_params: BTreeMap::new(),
                color: Some("#ffffff".to_string()),
                opacity: None,
                metallic: Some(1.0),
                roughness: Some(0.08),
                albedo_map: None,
                normal_map: None,
                normal_scale: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                emissive: None,
                emissive_strength: None,
                alpha_mode: None,
                alpha_cutoff: None,
                double_sided: None,
                outline: None,
                transmission: None,
                ior: None,
                cast_shadow: false,
                receive_shadow: false,
            }));
        e.transform.scale = [1.8, 1.8, 1.8];
        e
    };
    scene.entities.push(make_mirror("left_inside", -2.5));
    scene.entities.push(make_mirror("right_outside", 2.5));
    scene.entities.push(
        EntityDoc::new("warm_probe", "Warm Probe")
            .with_position([-2.5, 1.0, 0.0])
            .with_component(Component::ReflectionProbe(ReflectionProbeComponent {
                shape: ReflectionProbeShape::Box,
                extents: [2.2, 2.2, 2.2],
                radius: 2.2,
                blend_distance: 0.3,
                intensity: 3.0,
                priority: 1,
                preset: IblPreset::Studio,
                tint: Some("#ff8822".to_string()),
                box_projection: true,
                rotation_deg: 0.0,
                resolution: 64,
                enabled: true,
            })),
    );

    let world = World::from_scene(scene, None, 3);
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("offscreen gpu");
    let png = renderer
        .render_png(
            &world,
            &RenderFrameRequest {
                width: Some(320),
                height: Some(180),
                camera: Some(cam_override([0.0, 1.5, 9.0], [0.0, 1.0, 0.0], 45.0)),
                ..RenderFrameRequest::default()
            },
        )
        .expect("render probe scene");
    assert_eq!(renderer.last_batch_stats.probes_active, 1);
    let left_col = mean_rgb_in_rect(&png.png_bytes, 75, 75, 105, 105);
    let right_col = mean_rgb_in_rect(&png.png_bytes, 215, 75, 245, 105);
    assert!(
        left_col[0] - left_col[2] > (right_col[0] - right_col[2]) + 25.0,
        "expected warm probe tint inside left sphere: left={left_col:?}, right={right_col:?}"
    );
}
