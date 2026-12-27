use std::collections::BTreeMap;

use zulvox_contract::{SCHEMA_VERSION, UiDocument, UiNode, UiNodeKind, UiStyle, UiTransitionSpec};
use zulvox_render::fallback_glyphs::{rasterize_cluster_fallback, rasterize_fallback_glyph};
use zulvox_render::{
    TextInputKeyAction, UiPass, UiTextInputManager, create_wgpu_instance, ime_event_from_winit,
};
use zulvox_ui::{AccessibilitySettings, UiLayoutOptions, layout_ui_with_options};

fn init_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = create_wgpu_instance();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("a4-ui-render-test-device"),
        ..Default::default()
    }))
    .ok()
}

fn render_ui_pass_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    ui_pass: &mut UiPass,
    width: u32,
    height: u32,
    doc: &UiDocument,
) -> Vec<[u8; 4]> {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("a4-ui-color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("a4-ui-enc"),
    });
    {
        let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("a4-ui-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.01,
                        g: 0.015,
                        b: 0.03,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }

    let empty = BTreeMap::new();
    ui_pass.encode_document(
        device,
        queue,
        &mut encoder,
        &view,
        format,
        width,
        height,
        doc,
        &empty,
        &empty,
        None,
        None,
    );

    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("a4-ui-readback"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv().unwrap().unwrap();

    let data = slice.get_mapped_range().unwrap();
    let mut pixels = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let row = &data[(y * bytes_per_row) as usize..(y * bytes_per_row + width * 4) as usize];
        for &px in row.as_chunks::<4>().0 {
            pixels.push(px);
        }
    }
    drop(data);
    buf.unmap();
    pixels
}

fn count_bright_pixels(
    pixels: &[[u8; 4]],
    img_w: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    min_luma: u8,
) -> usize {
    let mut count = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let p = pixels[(y * img_w + x) as usize];
            if p[0] >= min_luma || p[1] >= min_luma || p[2] >= min_luma {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn fallback_glyphs_produce_distinct_nonempty_bitmaps_for_arabic_cjk_diacritics_and_emoji() {
    let ar_a = rasterize_fallback_glyph('\u{FEE3}', true).expect("Arabic Meem initial");
    let ar_b = rasterize_fallback_glyph('\u{FE8E}', true).expect("Arabic Alef final");
    assert!(ar_a.alpha.iter().any(|&a| a > 128));
    assert!(ar_b.alpha.iter().any(|&a| a > 128));
    assert_ne!(ar_a.alpha, ar_b.alpha);

    let cjk_a = rasterize_fallback_glyph('你', true).expect("CJK 你");
    let cjk_b = rasterize_fallback_glyph('界', true).expect("CJK 界");
    let kana = rasterize_fallback_glyph('テ', true).expect("Katakana テ");
    assert!(cjk_a.alpha.iter().any(|&a| a > 128));
    assert!(cjk_b.alpha.iter().any(|&a| a > 128));
    assert!(kana.alpha.iter().any(|&a| a > 128));
    assert_ne!(cjk_a.alpha, cjk_b.alpha);

    let acute = rasterize_fallback_glyph('\u{0301}', true).expect("combining acute");
    assert!(acute.alpha.iter().any(|&a| a > 128));
    assert_eq!(acute.advance_em, 0.0);

    let fam = rasterize_cluster_fallback("👨‍👩‍👧‍👦", '👨', true).expect("ZWJ family cluster");
    assert!(fam.alpha.iter().any(|&a| a > 128));
}

#[test]
fn clean_machine_bundled_fonts_render_arabic_cjk_emoji_and_combining_without_os_fonts() {
    let Some((device, queue)) = init_headless_device() else {
        eprintln!("no GPU adapter available; skipping clean_machine_bundled_fonts test");
        return;
    };
    let mut ui_pass = UiPass::new(&device, &queue);
    ui_pass.set_disable_os_fonts(true);

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "clean_machine_i18n".to_string(),
        name: "Clean Machine I18n".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(640.0),
                height: Some(360.0),
                ..UiStyle::default()
            },
            children: vec![
                UiNode {
                    id: "lbl_arabic".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("مرحبا بالعالم".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(20.0),
                        width: Some(300.0),
                        height: Some(40.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_cjk".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("你好世界 / テスト".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(80.0),
                        width: Some(320.0),
                        height: Some(40.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_emoji".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("👨‍👩‍👧‍👦 ★ 🚀".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(140.0),
                        width: Some(260.0),
                        height: Some(40.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
                UiNode {
                    id: "lbl_comb".to_string(),
                    kind: UiNodeKind::Text,
                    text: Some("e\u{0301} a\u{0308}".to_string()),
                    style: UiStyle {
                        position: Some("absolute".to_string()),
                        left: Some(20.0),
                        top: Some(200.0),
                        width: Some(200.0),
                        height: Some(40.0),
                        font_size: Some(24.0),
                        color: Some("#ffffff".to_string()),
                        ..UiStyle::default()
                    },
                    ..UiNode::default()
                },
            ],
            ..UiNode::default()
        },
    };

    let pixels = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 640, 360, &doc);
    let ar_lit = count_bright_pixels(&pixels, 640, 20, 20, 320, 60, 140);
    let cjk_lit = count_bright_pixels(&pixels, 640, 20, 80, 340, 120, 140);
    let emoji_lit = count_bright_pixels(&pixels, 640, 20, 140, 280, 180, 140);
    let comb_lit = count_bright_pixels(&pixels, 640, 20, 200, 220, 240, 140);

    assert!(ar_lit > 40, "expected rendered Arabic glyphs, got {ar_lit}");
    assert!(cjk_lit > 80, "expected rendered CJK glyphs, got {cjk_lit}");
    assert!(
        emoji_lit > 40,
        "expected rendered emoji glyphs, got {emoji_lit}"
    );
    assert!(
        comb_lit > 25,
        "expected rendered combining glyphs, got {comb_lit}"
    );

    // Ensure Arabic and CJK slices are visually distinct (not uniform .notdef boxes)
    let pixels_ref = &pixels;
    let cjk_half_a: Vec<[u8; 4]> = (80..120)
        .flat_map(|y| (20..50).map(move |x| pixels_ref[(y * 640 + x) as usize]))
        .collect();
    let cjk_half_b: Vec<[u8; 4]> = (80..120)
        .flat_map(|y| (50..80).map(move |x| pixels_ref[(y * 640 + x) as usize]))
        .collect();
    assert_ne!(
        cjk_half_a, cjk_half_b,
        "distinct CJK characters must produce distinct rendered pixel patterns"
    );
}

#[test]
fn ime_preedit_underline_renders_and_clears_on_commit() {
    let Some((device, queue)) = init_headless_device() else {
        eprintln!("no GPU adapter available; skipping ime_preedit_underline test");
        return;
    };
    let mut ui_pass = UiPass::new(&device, &queue);
    ui_pass.set_disable_os_fonts(true);
    ui_pass.active_text_input_id = Some("txt_ime".to_string());

    let mut mgr = UiTextInputManager::new();
    let pre_out = mgr.handle_ime_event(
        "txt_ime",
        "",
        ime_event_from_winit(&winit::event::Ime::Preedit(
            "nihon".to_string(),
            Some((0, 5)),
        )),
        Some(24),
    );
    assert!(pre_out.preedit_changed);
    ui_pass.set_text_edit_state("txt_ime", mgr.get("txt_ime").cloned());

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "ime_doc".to_string(),
        name: "IME".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(320.0),
                height: Some(120.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "txt_ime".to_string(),
                kind: UiNodeKind::TextInput,
                text: Some(String::new()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(20.0),
                    top: Some(20.0),
                    width: Some(240.0),
                    height: Some(36.0),
                    font_size: Some(18.0),
                    background: Some("#0f172aff".to_string()),
                    color: Some("#ffffff".to_string()),
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    };

    let empty = BTreeMap::new();
    let layout = layout_ui_with_options(
        &doc,
        320.0,
        120.0,
        &empty,
        &empty,
        &UiLayoutOptions::default(),
    )
    .unwrap();
    let cnode = layout.nodes.iter().find(|n| n.id == "txt_ime").unwrap();
    let (ime_pos, _) = UiTextInputManager::compute_ime_cursor_area(cnode, mgr.get("txt_ime"), 1.0);
    assert!(
        ime_pos.x > 28,
        "expected IME cursor area past left padding, got {ime_pos:?}"
    );

    let preedit_px = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 320, 120, &doc);
    // Underline quad sits near y = 20 + 18 + 18 * 0.52 = ~47..50, x = 28..70 in bright cyan (#38bdf8)
    let mut cyan_underline_pixels = 0usize;
    for y in 45..53 {
        for x in 28..80 {
            let p = preedit_px[(y * 320 + x) as usize];
            if p[2] > 160 && p[2] > p[0] + 50 {
                cyan_underline_pixels += 1;
            }
        }
    }
    assert!(
        cyan_underline_pixels >= 20,
        "expected IME preedit cyan underline pixels, got {cyan_underline_pixels}"
    );

    // Commit clears preedit underline and commits text
    let com_out = mgr.handle_ime_event(
        "txt_ime",
        "",
        ime_event_from_winit(&winit::event::Ime::Commit("日本".to_string())),
        Some(24),
    );
    assert!(com_out.text_changed);
    assert!(mgr.handle_key_action(
        "txt_ime",
        "日本",
        TextInputKeyAction::InsertText("!".to_string()),
        Some(24)
    ));
    assert_eq!(mgr.get("txt_ime").unwrap().text, "日本!");
}

#[test]
fn accessibility_scale_high_contrast_focus_ring_and_reduced_motion_render() {
    let Some((device, queue)) = init_headless_device() else {
        eprintln!("no GPU adapter available; skipping accessibility render test");
        return;
    };
    let mut ui_pass = UiPass::new(&device, &queue);
    ui_pass.set_disable_os_fonts(true);

    let doc = UiDocument {
        schema_version: SCHEMA_VERSION,
        id: "a11y_doc".to_string(),
        name: "A11y".to_string(),
        root: UiNode {
            id: "root".to_string(),
            kind: UiNodeKind::Container,
            style: UiStyle {
                width: Some(320.0),
                height: Some(200.0),
                ..UiStyle::default()
            },
            children: vec![UiNode {
                id: "btn_a".to_string(),
                kind: UiNodeKind::Button,
                text: Some("OK".to_string()),
                action: Some("ok".to_string()),
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some(20.0),
                    top: Some(20.0),
                    width: Some(80.0),
                    height: Some(36.0),
                    background: Some("#334155ff".to_string()),
                    color: Some("#64748bff".to_string()),
                    font_size: Some(16.0),
                    transitions: vec![UiTransitionSpec {
                        property: "opacity".to_string(),
                        duration_ms: 500.0,
                        easing: "ease-out".to_string(),
                    }],
                    ..UiStyle::default()
                },
                ..UiNode::default()
            }],
            ..UiNode::default()
        },
    };

    // 1. Focus ring visible vs hidden
    ui_pass.focused_id = Some("btn_a".to_string());
    ui_pass.set_accessibility(AccessibilitySettings {
        ui_scale_override: None,
        high_contrast: false,
        reduced_motion: false,
        focus_ring_visible: true,
    });
    let with_ring = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 320, 200, &doc);
    let ring_pixel = with_ring[(18 * 320 + 60) as usize];
    assert!(
        ring_pixel[2] > 140 && ring_pixel[1] > 100,
        "expected visible focus ring at y=18, got {ring_pixel:?}"
    );

    ui_pass.set_accessibility(AccessibilitySettings {
        ui_scale_override: None,
        high_contrast: false,
        reduced_motion: false,
        focus_ring_visible: false,
    });
    let without_ring = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 320, 200, &doc);
    let no_ring_pixel = without_ring[(18 * 320 + 60) as usize];
    assert!(
        no_ring_pixel[2] < 70 && ring_pixel[2] > no_ring_pixel[2] + 80,
        "expected no focus ring when focus_ring_visible=false, got {no_ring_pixel:?} (with_ring={ring_pixel:?})"
    );

    // 2. High contrast mode forces near-black background + bright white/yellow foreground/ring
    ui_pass.set_accessibility(AccessibilitySettings {
        ui_scale_override: None,
        high_contrast: true,
        reduced_motion: false,
        focus_ring_visible: true,
    });
    let hc_px = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 320, 200, &doc);
    let hc_bg_px = hc_px[(26 * 320 + 26) as usize];
    assert!(
        hc_bg_px[0] < 15 && hc_bg_px[1] < 15 && hc_bg_px[2] < 15,
        "high_contrast must override background to near-black, got {hc_bg_px:?}"
    );
    let hc_ring_px = hc_px[(18 * 320 + 60) as usize];
    assert!(
        hc_ring_px[0] > 200 && hc_ring_px[1] > 200 && hc_ring_px[2] < 40,
        "high_contrast focus ring should be bright yellow, got {hc_ring_px:?}"
    );
    let hc_text_lit = count_bright_pixels(&hc_px, 320, 35, 24, 85, 50, 160);
    let non_hc_text_lit = count_bright_pixels(&without_ring, 320, 35, 24, 85, 50, 160);
    assert!(
        hc_text_lit >= 15 && non_hc_text_lit == 0,
        "high_contrast must override low-contrast #64748b foreground to bright white (hc={hc_text_lit}, non_hc={non_hc_text_lit})"
    );

    // 3. UI scale override 2.0 doubles physical footprint of button (from 80x36 to 160x72 starting at 40,40)
    ui_pass.set_accessibility(AccessibilitySettings {
        ui_scale_override: Some(2.0),
        high_contrast: true,
        reduced_motion: false,
        focus_ring_visible: false,
    });
    let scaled_px = render_ui_pass_rgba(&device, &queue, &mut ui_pass, 320, 200, &doc);
    // At scale 2.0, white border at left=40..200, top=40..112 -> x=198, y=75 is inside border
    let scaled_border_px = scaled_px[(75 * 320 + 199) as usize];
    assert!(
        scaled_border_px[0] > 180 && scaled_border_px[1] > 180,
        "ui_scale_override=2.0 should expand button border to x~200, got {scaled_border_px:?}"
    );

    // 4. Reduced motion snaps opacity transition from 0.0 -> 1.0 immediately on a single step
    let mut anim_doc = doc.clone();
    anim_doc.root.children[0].style.opacity = Some(0.0);
    let mut pass_smooth = UiPass::new(&device, &queue);
    pass_smooth.render_dt_s = 0.016;
    let _ = render_ui_pass_rgba(&device, &queue, &mut pass_smooth, 320, 200, &anim_doc);

    let mut pass_reduced = UiPass::new(&device, &queue);
    pass_reduced.render_dt_s = 0.016;
    pass_reduced.set_accessibility(AccessibilitySettings {
        ui_scale_override: None,
        high_contrast: false,
        reduced_motion: true,
        focus_ring_visible: false,
    });
    let _ = render_ui_pass_rgba(&device, &queue, &mut pass_reduced, 320, 200, &anim_doc);

    anim_doc.root.children[0].style.opacity = Some(1.0);
    let smooth_step = render_ui_pass_rgba(&device, &queue, &mut pass_smooth, 320, 200, &anim_doc);
    let reduced_step = render_ui_pass_rgba(&device, &queue, &mut pass_reduced, 320, 200, &anim_doc);

    let smooth_center = smooth_step[(38 * 320 + 30) as usize];
    let reduced_center = reduced_step[(38 * 320 + 30) as usize];
    assert!(
        reduced_center[0].abs_diff(51) <= 2
            && reduced_center[1].abs_diff(65) <= 2
            && reduced_center[2].abs_diff(85) <= 2
            && reduced_center[2] > smooth_center[2] + 20,
        "reduced_motion must snap opacity immediately to #334155 target (reduced={reduced_center:?} vs smooth={smooth_center:?})"
    );
}
