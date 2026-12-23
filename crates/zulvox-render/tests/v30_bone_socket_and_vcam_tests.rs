use zulvox_anim::{RiggedCharacterSpec, generate_rigged_character_glb};
use zulvox_contract::{
    AnimatorComponent, AssetDecl, AssetKind, BoneSocketComponent, CameraBlendCurve, Component,
    EntityDoc, MeshComponent, VirtualCameraComponent, VirtualCameraMode, parse_scene_json,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::WgpuRenderer;
use zulvox_sim::World;

fn render_rgba(renderer: &mut WgpuRenderer, world: &World, w: u32, h: u32) -> image::RgbaImage {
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
    let frame = renderer.render_png(world, &req).expect("render_png");
    image::load_from_memory(&frame.png_bytes)
        .expect("decode png")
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
fn v30_bone_socket_tracks_rig_and_vcam_shake_stay_outside_digest() {
    let dir = std::env::temp_dir().join("zulvox_v30_render_test");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let glb = generate_rigged_character_glb(&RiggedCharacterSpec::preset("hero", 42)).unwrap();
    std::fs::write(dir.join("assets/hero.glb"), &glb).unwrap();

    let mut renderer = match WgpuRenderer::new_offscreen(Some(dir.clone())) {
        Ok(r) => r,
        Err(_) => {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
    };

    let mut scene = parse_scene_json(
        r##"{
            "schemaVersion": 1,
            "meta": { "name": "SocketVcam3D", "space": "3d" },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "transform": { "position": [0.0, 2.0, 5.2] },
                    "components": { "camera": { "kind": "fixed", "primary": true } }
                },
                {
                    "id": "sun",
                    "name": "Sun",
                    "transform": { "position": [4.0, 8.0, 6.0] },
                    "components": { "light": { "kind": "directional", "color": "#fff8ea", "intensity": 2.4 } }
                }
            ]
        }"##,
    )
    .unwrap();
    scene.assets.insert(
        "hero_glb".to_string(),
        AssetDecl {
            kind: AssetKind::Mesh,
            path: "assets/hero.glb".to_string(),
        },
    );
    let mut hero = EntityDoc::new("hero", "Hero");
    hero.transform.position = [1.5, 0.0, 0.0];
    scene.entities.push(
        hero.with_component(Component::Mesh(MeshComponent {
                asset: "hero_glb".to_string(),
                material: None,
                color: None,
                cast_shadow: false,
                receive_shadow: false,
                shader: None,
                shader_params: Default::default(),
                albedo_map: None,
                normal_map: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                metallic: None,
                roughness: None,
                normal_scale: None,
                emissive: None,
                emissive_strength: None,
                alpha_mode: None,
                alpha_cutoff: None,
                opacity: None,
                transmission: None,
                ior: None,
                double_sided: None,
            outline: None,
            }))
            .with_component(Component::Animator(AnimatorComponent {
                clip: "walk".to_string(),
                playing: true,
                looped: true,
                speed: 1.5,
                blend_s: 0.1,
                auto_locomotion: false,
                run_speed_threshold: None,
                graph: None,
                ik_chains: Vec::new(),
            })),
    );
    scene.entities.push(
        EntityDoc::new("orb", "Orb")
            .with_component(Component::Mesh(MeshComponent {
                asset: "builtin:sphere".to_string(),
                material: None,
                color: Some("#ff00ff".to_string()),
                cast_shadow: false,
                receive_shadow: false,
                shader: None,
                shader_params: Default::default(),
                albedo_map: None,
                normal_map: None,
                metallic_roughness_map: None,
                emissive_map: None,
                ao_map: None,
                metallic: None,
                roughness: None,
                normal_scale: None,
                emissive: Some("#ff00ff".to_string()),
                emissive_strength: Some(1.2),
                alpha_mode: None,
                alpha_cutoff: None,
                opacity: None,
                transmission: None,
                ior: None,
                double_sided: None,
            outline: None,
            }))
            .with_component(Component::BoneSocket(BoneSocketComponent {
                target_entity: "hero".to_string(),
                bone: "hand_r".to_string(),
                offset: [0.35, -0.25, 0.25],
                rotation_euler_deg: [0.0, 0.0, 0.0],
                scale: [0.6, 0.6, 0.6],
                enabled: true,
            })),
    );
    scene.entities.push(
        EntityDoc::new("close_vcam", "CloseVcam").with_component(Component::VirtualCamera(
            VirtualCameraComponent {
                mode: VirtualCameraMode::Follow,
                priority: 20,
                enabled: false,
                target: Some("hero".to_string()),
                offset: [0.0, 1.5, 2.8],
                target_offset: [0.0, 1.0, 0.0],
                blend_curve: CameraBlendCurve::Cubic,
                blend_duration_s: 0.25,
                ..Default::default()
            },
        )),
    );

    let mut w_base = World::from_scene(scene.clone(), None, 7);
    let mut w_cam = World::from_scene(scene, None, 7);
    w_base.step_n(12);
    w_cam.step_n(12);

    let img_base = render_rgba(&mut renderer, &w_base, 240, 160);
    // Activate vcam + shake on w_cam -> StateDigest MUST stay identical, rendered image MUST differ!
    assert!(w_cam.camera_activate("close_vcam"));
    assert!(w_cam.camera_shake(0.6, 0.4));
    w_cam.step_n(6);
    w_base.step_n(6);
    assert_eq!(w_base.digest(), w_cam.digest());

    let img_cam = render_rgba(&mut renderer, &w_cam, 240, 160);
    let diff = mean_abs_diff(&img_base, &img_cam);
    assert!(diff > 2.0, "expected vcam/shake visual diff, got {diff:.3}");

    // Ensure boneSocket rendered distinct magenta orb pixels strictly on hero's right half (x > w/2).
    let (w, _h) = img_base.dimensions();
    let mag_right = img_base
        .enumerate_pixels()
        .filter(|(x, _y, p)| *x > w / 2 && p[0] > 180 && p[2] > 180 && p[1] < 140)
        .count();
    let mag_left = img_base
        .enumerate_pixels()
        .filter(|(x, _y, p)| *x < w / 2 && p[0] > 180 && p[2] > 180 && p[1] < 140)
        .count();
    assert!(
        mag_right > 15 && mag_left == 0,
        "expected boneSocket magenta orb strictly on hero's half (right={mag_right}, left={mag_left})"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
