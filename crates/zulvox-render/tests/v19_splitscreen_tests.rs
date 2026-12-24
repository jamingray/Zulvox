use std::io::Cursor;

use image::ImageReader;
use zulvox_contract::{
    CameraComponent, CameraKind, CameraProjection, Component, EntityDoc, EnvironmentConfig,
    LightComponent, LightKind, MeshComponent, MultiplayerConfig, SceneDocument, SceneMeta,
    SceneSpace, SplitScreenConfig, SplitScreenLayout,
};
use zulvox_query::RenderFrameRequest;
use zulvox_render::{WgpuRenderer, compute_split_viewports};
use zulvox_sim::World;

fn simple_mesh(asset: &str, color: &str) -> Component {
    Component::Mesh(MeshComponent {
        asset: asset.to_string(),
        material: None,
        color: Some(color.to_string()),
        cast_shadow: false,
        receive_shadow: false,
        shader: None,
        shader_params: Default::default(),
        albedo_map: None,
        normal_map: None,
        metallic_roughness_map: None,
        emissive_map: None,
        ao_map: None,
        metallic: Some(0.1),
        roughness: Some(0.5),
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
    })
}

fn split_test_scene(players: u8, layout: SplitScreenLayout) -> SceneDocument {
    // Place distinct brightly colored cubes in 4 separated quadrants so each player camera
    // unmistakably sees its own dominant hue!
    let colors = ["#38bdf8", "#fb7185", "#34d399", "#fbbf24"];
    let mut entities = vec![
        EntityDoc::new("sun", "Sun")
            .with_position([0.0, 10.0, 0.0])
            .with_component(Component::Light(LightComponent {
                kind: LightKind::Directional,
                color: "#ffffff".to_string(),
                intensity: 2.5,
                range: None,
                angle_deg: None,
                cast_shadow: false,
            })),
    ];

    for (i, hex) in colors.iter().enumerate() {
        let base_x = (i as f32) * 30.0;
        entities.push(
            EntityDoc::new(format!("target_{i}"), format!("Target {i}"))
                .with_position([base_x, 0.0, 0.0])
                .with_component(simple_mesh("builtin:box", hex)),
        );
        entities.push(
            EntityDoc::new(format!("cam_{i}"), format!("Cam {i}"))
                .with_position([base_x, 1.5, 4.0])
                .with_component(Component::Camera(CameraComponent {
                    kind: CameraKind::Follow,
                    projection: CameraProjection::Perspective,
                    fov: Some(55.0),
                    ortho_size: None,
                    pixels_per_unit: None,
                    pixel_snap: None,
                    primary: i == 0,
                    target: Some(format!("target_{i}")),
                    distance: Some(3.5),
                    near: Some(0.1),
                    far: Some(100.0),
                    player_index: Some(i as u8),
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
    }

    SceneDocument {
        schema_version: 1,
        meta: SceneMeta {
            name: "SplitScreenTest".to_string(),
            space: SceneSpace::ThreeD,
            tick_rate: Some(60),
            bounds: None,
            gravity: None,
            environment: Some(EnvironmentConfig {
                sky_color: Some("#0b1220".to_string()),
                ambient_color: Some("#94a3b8".to_string()),
                ambient_intensity: Some(0.65),
                ..EnvironmentConfig::default()
            }),
            strings: Default::default(),
            input: None,
            budgets: None,
            multiplayer: Some(MultiplayerConfig {
                max_players: players.max(2),
                split_screen: Some(SplitScreenConfig {
                    enabled: true,
                    players,
                    layout,
                    divider_width_px: 6,
                    divider_color: "#ff00ff".to_string(),
                    show_player_badges: true,
                }),
                ..MultiplayerConfig::default()
            }),
            scene_kind: Default::default(),
        },
        assets: Default::default(),
        entities,
        ui: None,
    }
}

#[test]
fn compute_split_viewports_covers_all_layouts() {
    let v1 = compute_split_viewports(
        1280,
        720,
        &SplitScreenConfig {
            enabled: false,
            players: 2,
            ..SplitScreenConfig::default()
        },
    );
    assert_eq!(v1.len(), 1);
    assert_eq!((v1[0].width, v1[0].height), (1280, 720));

    let v2h = compute_split_viewports(
        1280,
        720,
        &SplitScreenConfig {
            enabled: true,
            players: 2,
            layout: SplitScreenLayout::Horizontal,
            divider_width_px: 4,
            ..SplitScreenConfig::default()
        },
    );
    assert_eq!(v2h.len(), 2);
    assert_eq!(v2h[0].x, 0);
    assert_eq!(v2h[1].x, v2h[0].width + 4);
    assert_eq!(v2h[0].height, 720);

    let v2v = compute_split_viewports(
        1280,
        720,
        &SplitScreenConfig {
            enabled: true,
            players: 2,
            layout: SplitScreenLayout::Vertical,
            divider_width_px: 4,
            ..SplitScreenConfig::default()
        },
    );
    assert_eq!(v2v.len(), 2);
    assert_eq!(v2v[0].y, 0);
    assert_eq!(v2v[1].y, v2v[0].height + 4);
    assert_eq!(v2v[0].width, 1280);

    let v3 = compute_split_viewports(
        1280,
        720,
        &SplitScreenConfig {
            enabled: true,
            players: 3,
            layout: SplitScreenLayout::Grid,
            divider_width_px: 4,
            ..SplitScreenConfig::default()
        },
    );
    assert_eq!(v3.len(), 3);
    assert_eq!(v3[2].width, 1280);

    let v4 = compute_split_viewports(
        1280,
        720,
        &SplitScreenConfig {
            enabled: true,
            players: 4,
            layout: SplitScreenLayout::Grid,
            divider_width_px: 4,
            ..SplitScreenConfig::default()
        },
    );
    assert_eq!(v4.len(), 4);
    assert_eq!(v4[3].player_index, 3);
    assert_eq!(v4[3].x, v4[2].width + 4);
    assert_eq!(v4[3].y, v4[1].height + 4);
}

#[test]
fn gpu_splitscreen_2p_and_4p_render_distinct_viewports_and_dividers() {
    let mut renderer = WgpuRenderer::new_offscreen(None).expect("offscreen wgpu renderer");

    // 2P Horizontal
    let scene2 = split_test_scene(2, SplitScreenLayout::Horizontal);
    let world2 = World::from_scene(scene2, None, 1);
    let frame2 = renderer
        .render_png(
            &world2,
            &RenderFrameRequest {
                width: Some(640),
                height: Some(360),
                ..RenderFrameRequest::default()
            },
        )
        .expect("render 2p split-screen");
    let img2 = ImageReader::new(Cursor::new(&frame2.png_bytes))
        .with_guessed_format()
        .unwrap()
        .decode()
        .unwrap()
        .to_rgba8();
    let left = img2.get_pixel(160, 180).0;
    let right = img2.get_pixel(480, 180).0;
    let divider = img2.get_pixel(320, 180).0;
    assert!(
        left[2] > left[0] + 40,
        "P1 left viewport should show cyan cube, got {left:?}"
    );
    assert!(
        right[0] > right[2] + 30,
        "P2 right viewport should show coral cube, got {right:?}"
    );
    assert!(
        divider[0] > 180 && divider[2] > 180 && divider[1] < 40,
        "center divider should be magenta #ff00ff, got {divider:?}"
    );

    // 4P Quad Grid via request override
    let frame4 = renderer
        .render_png(
            &world2,
            &RenderFrameRequest {
                width: Some(640),
                height: Some(360),
                split_screen: Some(SplitScreenConfig {
                    enabled: true,
                    players: 4,
                    layout: SplitScreenLayout::Grid,
                    divider_width_px: 4,
                    divider_color: "#0f172a".to_string(),
                    show_player_badges: true,
                }),
                ..RenderFrameRequest::default()
            },
        )
        .expect("render 4p split-screen");
    let img4 = ImageReader::new(Cursor::new(&frame4.png_bytes))
        .with_guessed_format()
        .unwrap()
        .decode()
        .unwrap()
        .to_rgba8();
    let tl = img4.get_pixel(160, 90).0;
    let tr = img4.get_pixel(480, 90).0;
    let bl = img4.get_pixel(160, 270).0;
    let br = img4.get_pixel(480, 270).0;
    assert_ne!(tl, tr, "TL and TR must differ");
    assert_ne!(tl, bl, "TL and BL must differ");
    assert_ne!(bl, br, "BL and BR must differ");
    assert!(bl[1] > bl[0] + 30, "P3 BL should be emerald, got {bl:?}");
    assert!(br[0] > br[2] + 40, "P4 BR should be gold, got {br:?}");
}
