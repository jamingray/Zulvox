//! Multi-viewport local split-screen layout math, textured-quad compositor blit pass,
//! reusable tile render-target cache, and corner player badge UI builder.

use std::collections::HashMap;

use zulvox_contract::{
    SplitScreenConfig, SplitScreenLayout, UiDocument, UiNode, UiNodeKind, UiStyle,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportRect {
    pub player_index: u8,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Computes pixel viewport rectangles for 1–4 players with crisp divider gaps.
pub fn compute_split_viewports(
    total_w: u32,
    total_h: u32,
    cfg: &SplitScreenConfig,
) -> Vec<ViewportRect> {
    let w = total_w.max(1);
    let h = total_h.max(1);
    let players = cfg.players.clamp(1, 4);
    if !cfg.enabled || players <= 1 {
        return vec![ViewportRect {
            player_index: 0,
            x: 0,
            y: 0,
            width: w,
            height: h,
        }];
    }
    let gap = cfg.divider_width_px.min(w.min(h) / 8);

    match players {
        2 => match cfg.layout {
            SplitScreenLayout::Vertical => {
                let top_h = (h.saturating_sub(gap) / 2).max(1);
                let bot_y = (top_h + gap).min(h - 1);
                let bot_h = h.saturating_sub(bot_y).max(1);
                vec![
                    ViewportRect {
                        player_index: 0,
                        x: 0,
                        y: 0,
                        width: w,
                        height: top_h,
                    },
                    ViewportRect {
                        player_index: 1,
                        x: 0,
                        y: bot_y,
                        width: w,
                        height: bot_h,
                    },
                ]
            }
            SplitScreenLayout::Horizontal | SplitScreenLayout::Grid => {
                let left_w = (w.saturating_sub(gap) / 2).max(1);
                let right_x = (left_w + gap).min(w - 1);
                let right_w = w.saturating_sub(right_x).max(1);
                vec![
                    ViewportRect {
                        player_index: 0,
                        x: 0,
                        y: 0,
                        width: left_w,
                        height: h,
                    },
                    ViewportRect {
                        player_index: 1,
                        x: right_x,
                        y: 0,
                        width: right_w,
                        height: h,
                    },
                ]
            }
        },
        3 => {
            let left_w = (w.saturating_sub(gap) / 2).max(1);
            let right_x = (left_w + gap).min(w - 1);
            let right_w = w.saturating_sub(right_x).max(1);
            let top_h = (h.saturating_sub(gap) / 2).max(1);
            let bot_y = (top_h + gap).min(h - 1);
            let bot_h = h.saturating_sub(bot_y).max(1);
            vec![
                ViewportRect {
                    player_index: 0,
                    x: 0,
                    y: 0,
                    width: left_w,
                    height: top_h,
                },
                ViewportRect {
                    player_index: 1,
                    x: right_x,
                    y: 0,
                    width: right_w,
                    height: top_h,
                },
                ViewportRect {
                    player_index: 2,
                    x: 0,
                    y: bot_y,
                    width: w,
                    height: bot_h,
                },
            ]
        }
        _ => {
            let left_w = (w.saturating_sub(gap) / 2).max(1);
            let right_x = (left_w + gap).min(w - 1);
            let right_w = w.saturating_sub(right_x).max(1);
            let top_h = (h.saturating_sub(gap) / 2).max(1);
            let bot_y = (top_h + gap).min(h - 1);
            let bot_h = h.saturating_sub(bot_y).max(1);
            vec![
                ViewportRect {
                    player_index: 0,
                    x: 0,
                    y: 0,
                    width: left_w,
                    height: top_h,
                },
                ViewportRect {
                    player_index: 1,
                    x: right_x,
                    y: 0,
                    width: right_w,
                    height: top_h,
                },
                ViewportRect {
                    player_index: 2,
                    x: 0,
                    y: bot_y,
                    width: left_w,
                    height: bot_h,
                },
                ViewportRect {
                    player_index: 3,
                    x: right_x,
                    y: bot_y,
                    width: right_w,
                    height: bot_h,
                },
            ]
        }
    }
}

/// Builds a lightweight UI overlay displaying crisp corner player badges (`P1`–`P4`).
pub fn build_player_badges_doc(
    viewports: &[ViewportRect],
    total_w: u32,
    total_h: u32,
) -> UiDocument {
    let palette = [
        ("#38bdf8", "#0c2233e0", "P1"),
        ("#fb7185", "#35101ce0", "P2"),
        ("#34d399", "#0c2d24e0", "P3"),
        ("#fbbf24", "#332609e0", "P4"),
    ];

    let children = viewports
        .iter()
        .map(|vp| {
            let (border, bg, label) = palette[vp.player_index.min(3) as usize];
            UiNode {
                id: format!("__split_badge_p{}", vp.player_index + 1),
                kind: UiNodeKind::Panel,
                text: None,
                text_key: None,
                value: None,
                max: None,
                action: None,
                visible: true,
                style: UiStyle {
                    position: Some("absolute".to_string()),
                    left: Some((vp.x + 12) as f32),
                    top: Some((vp.y + 12) as f32),
                    width: Some(46.0),
                    height: Some(26.0),
                    justify_content: Some("center".to_string()),
                    align_items: Some("center".to_string()),
                    background: Some(bg.to_string()),
                    border_color: Some(border.to_string()),
                    border_width: Some(1.5),
                    border_radius: Some(6.0),
                    ..UiStyle::default()
                },
                children: vec![UiNode {
                    id: format!("__split_badge_txt_p{}", vp.player_index + 1),
                    kind: UiNodeKind::Text,
                    text: Some(label.to_string()),
                    text_key: None,
                    value: None,
                    max: None,
                    action: None,
                    visible: true,
                    style: UiStyle {
                        color: Some(border.to_string()),
                        font_size: Some(13.0),
                        ..UiStyle::default()
                    },
                    children: Vec::new(),
                    ..UiNode::default()
                }],
                ..UiNode::default()
            }
        })
        .collect();

    UiDocument {
        schema_version: 1,
        id: "__split_badges".to_string(),
        name: "Split-Screen Player Badges".to_string(),
        root: UiNode {
            id: "__split_badges_root".to_string(),
            kind: UiNodeKind::Container,
            text: None,
            text_key: None,
            value: None,
            max: None,
            action: None,
            visible: true,
            style: UiStyle {
                width: Some(total_w.max(1) as f32),
                height: Some(total_h.max(1) as f32),
                ..UiStyle::default()
            },
            children,
                    ..UiNode::default()
        },
    }
}

const BLIT_WGSL: &str = r#"
@group(0) @binding(0)
var t_src: texture_2d<f32>;
@group(0) @binding(1)
var s_src: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[idx];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(t_src, s_src, in.uv);
}
"#;

pub struct TileTarget {
    pub _color_tex: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub _depth_tex: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub blit_bg: wgpu::BindGroup,
}

/// Textured-quad compositor that blits offscreen split-screen tiles into any target
/// (including `wgpu::Surface` swapchains that only guarantee `RENDER_ATTACHMENT` usage).
pub struct SplitScreenBlitPass {
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    sampler: wgpu::Sampler,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    tiles: HashMap<(u8, u32, u32, wgpu::TextureFormat), TileTarget>,
}

impl SplitScreenBlitPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("zulvox-split-blit-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("zulvox-split-blit-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("zulvox-split-blit-shader"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("zulvox-split-blit-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            bgl,
            layout,
            shader,
            sampler,
            pipelines: HashMap::new(),
            tiles: HashMap::new(),
        }
    }

    pub fn ensure_pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        if self.pipelines.contains_key(&format) {
            return;
        }
        let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("zulvox-split-blit-pipe"),
            layout: Some(&self.layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.insert(format, pipe);
    }

    pub fn get_or_create_tile(
        &mut self,
        device: &wgpu::Device,
        player_index: u8,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> &TileTarget {
        let w = width.max(1);
        let h = height.max(1);
        // Drop stale entries for this player if dimensions/format changed so memory stays bounded.
        self.tiles.retain(|&(p, tw, th, tf), _| {
            p != player_index || (tw == w && th == h && tf == format)
        });
        let key = (player_index, w, h, format);
        self.tiles.entry(key).or_insert_with(|| {
            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-split-tile-color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-split-tile-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("zulvox-split-blit-bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            TileTarget {
                _color_tex: color_tex,
                color_view,
                _depth_tex: depth_tex,
                depth_view,
                blit_bg,
            }
        })
    }

    pub fn clear_target(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        clear_rgb: [f32; 3],
    ) {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-split-clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: clear_rgb[0] as f64,
                        g: clear_rgb[1] as f64,
                        b: clear_rgb[2] as f64,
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

    #[allow(clippy::too_many_arguments)]
    pub fn blit_tile(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        dst_view: &wgpu::TextureView,
        dst_format: wgpu::TextureFormat,
        vp: ViewportRect,
    ) {
        self.ensure_pipeline(device, dst_format);
        let Some(pipe) = self.pipelines.get(&dst_format) else {
            return;
        };
        let key = (
            vp.player_index,
            vp.width.max(1),
            vp.height.max(1),
            dst_format,
        );
        let Some(tile) = self.tiles.get(&key) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("zulvox-split-blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_viewport(
            vp.x as f32,
            vp.y as f32,
            vp.width as f32,
            vp.height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(vp.x, vp.y, vp.width.max(1), vp.height.max(1));
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &tile.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
