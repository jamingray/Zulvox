use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowAttributes, WindowId};
use zulvox_contract::{InputMapConfig, PresentMode};
use zulvox_sim::{InputCommand, World};

use crate::renderer::{RenderError, WgpuRenderer};

#[derive(Debug, Clone)]
pub struct WindowRunOptions {
    pub present_mode: PresentMode,
    pub fps_cap: Option<u32>,
    pub width: u32,
    pub height: u32,
    pub title: String,
    pub max_frames: Option<u64>,
}

fn key_code_name(code: KeyCode) -> Option<&'static str> {
    match code {
        KeyCode::KeyW => Some("KeyW"),
        KeyCode::KeyA => Some("KeyA"),
        KeyCode::KeyS => Some("KeyS"),
        KeyCode::KeyD => Some("KeyD"),
        KeyCode::KeyE => Some("KeyE"),
        KeyCode::ArrowUp => Some("ArrowUp"),
        KeyCode::ArrowDown => Some("ArrowDown"),
        KeyCode::ArrowLeft => Some("ArrowLeft"),
        KeyCode::ArrowRight => Some("ArrowRight"),
        KeyCode::Space => Some("Space"),
        _ => None,
    }
}

fn pick_present_mode(
    requested: PresentMode,
    caps: &wgpu::SurfaceCapabilities,
) -> wgpu::PresentMode {
    let pref: &[wgpu::PresentMode] = match requested {
        PresentMode::Vsync => &[wgpu::PresentMode::Fifo],
        PresentMode::Mailbox => &[
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::AutoNoVsync,
            wgpu::PresentMode::Fifo,
        ],
        PresentMode::Immediate => &[
            wgpu::PresentMode::Immediate,
            wgpu::PresentMode::Mailbox,
            wgpu::PresentMode::Fifo,
        ],
    };
    pref.iter()
        .copied()
        .find(|m| caps.present_modes.contains(m))
        .unwrap_or(wgpu::PresentMode::Fifo)
}

struct WindowGpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    depth_view: wgpu::TextureView,
    renderer: WgpuRenderer,
}

impl WindowGpu {
    fn recreate_depth(&mut self) {
        let tex = self
            .renderer
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("zulvox-window-depth"),
                size: wgpu::Extent3d {
                    width: self.config.width.max(1),
                    height: self.config.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        self.depth_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    }
}

struct PlayApp {
    world: Arc<Mutex<World>>,
    project_root: Option<PathBuf>,
    input_map: InputMapConfig,
    opts: WindowRunOptions,
    gpu: Option<WindowGpu>,
    pressed_keys: BTreeSet<String>,
    accum_s: f64,
    last_frame: Instant,
    fps_timer: Instant,
    fps_frames: u32,
    total_rendered: u64,
    init_error: Option<RenderError>,
}

impl PlayApp {
    fn sync_move_axis(&self) {
        let mut x = 0.0_f32;
        let mut y = 0.0_f32;
        if self.pressed_keys.contains("KeyD") || self.pressed_keys.contains("ArrowRight") {
            x += 1.0;
        }
        if self.pressed_keys.contains("KeyA") || self.pressed_keys.contains("ArrowLeft") {
            x -= 1.0;
        }
        if self.pressed_keys.contains("KeyW") || self.pressed_keys.contains("ArrowUp") {
            y += 1.0;
        }
        if self.pressed_keys.contains("KeyS") || self.pressed_keys.contains("ArrowDown") {
            y -= 1.0;
        }
        let mut w = self.world.blocking_lock();
        w.apply_input(InputCommand {
            action: "move".to_string(),
            pressed: None,
            axis: Some([x, y]),
            frames: None,
        });
    }

    fn map_button_action(&self, key_name: &str) -> Option<String> {
        let ctx = self
            .input_map
            .contexts
            .get(&self.input_map.default_context)?;
        for (action_name, decl) in ctx {
            if action_name != "move" && decl.keys.iter().any(|k| k == key_name) {
                return Some(action_name.clone());
            }
        }
        None
    }

    fn render_tick(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        if let Some(cap) = self.opts.fps_cap
            && cap > 0
        {
            let target = Duration::from_secs_f64(1.0 / cap as f64);
            let elapsed = now.duration_since(self.last_frame);
            if elapsed < target {
                std::thread::sleep(target - elapsed);
            }
        }
        let now = Instant::now();
        let frame_dt = now.duration_since(self.last_frame).as_secs_f64().min(0.1);
        self.last_frame = now;
        self.accum_s += frame_dt;

        let (alpha, tick_rate, tick) = {
            let mut w = self.world.blocking_lock();
            let fixed_dt = w.clock.fixed_dt;
            if !w.clock.paused {
                while self.accum_s >= fixed_dt {
                    w.step_tick();
                    self.accum_s -= fixed_dt;
                }
            }
            (
                (self.accum_s / fixed_dt).clamp(0.0, 1.0) as f32,
                w.clock.tick_rate,
                w.clock.tick,
            )
        };

        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        let mut need_reconfigure = false;
        let frame_tex = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                need_reconfigure = true;
                t
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu.surface.configure(&gpu.renderer.device, &gpu.config);
                gpu.recreate_depth();
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let view = frame_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let w = self.world.blocking_lock();
            gpu.renderer.render_to_surface(
                &w,
                &view,
                &gpu.depth_view,
                gpu.config.format,
                gpu.config.width,
                gpu.config.height,
                alpha,
            );
        }
        gpu.renderer.queue.present(frame_tex);
        if need_reconfigure {
            gpu.surface.configure(&gpu.renderer.device, &gpu.config);
            gpu.recreate_depth();
        }
        self.total_rendered += 1;
        self.fps_frames += 1;

        if now.duration_since(self.fps_timer) >= Duration::from_millis(500) {
            let fps = (self.fps_frames as f64) / now.duration_since(self.fps_timer).as_secs_f64();
            gpu.window.set_title(&format!(
                "{} — {:.0} FPS | sim {} Hz (tick {})",
                self.opts.title, fps, tick_rate, tick
            ));
            self.fps_timer = now;
            self.fps_frames = 0;
        }

        if let Some(max_f) = self.opts.max_frames
            && self.total_rendered >= max_f
        {
            event_loop.exit();
        }
    }
}

impl ApplicationHandler for PlayApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title(self.opts.title.clone())
            .with_inner_size(LogicalSize::new(self.opts.width, self.opts.height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(RenderError::Surface(e.to_string()));
                event_loop.exit();
                return;
            }
        };

        let instance = crate::renderer::create_wgpu_instance();
        let (surface, adapter) = match instance.create_surface(window.clone()) {
            Ok(s) => {
                match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&s),
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })) {
                    Ok(a) => (s, a),
                    Err(_) => {
                        let fb_instance = wgpu::Instance::default();
                        let fb_surface = match fb_instance.create_surface(window.clone()) {
                            Ok(fs) => fs,
                            Err(e) => {
                                self.init_error = Some(RenderError::Surface(e.to_string()));
                                event_loop.exit();
                                return;
                            }
                        };
                        match pollster::block_on(fb_instance.request_adapter(
                            &wgpu::RequestAdapterOptions {
                                power_preference: wgpu::PowerPreference::HighPerformance,
                                compatible_surface: Some(&fb_surface),
                                force_fallback_adapter: false,
                                apply_limit_buckets: false,
                            },
                        )) {
                            Ok(a) => (fb_surface, a),
                            Err(_) => {
                                self.init_error = Some(RenderError::NoAdapter);
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                }
            }
            Err(e) => {
                self.init_error = Some(RenderError::Surface(e.to_string()));
                event_loop.exit();
                return;
            }
        };
        let renderer = match WgpuRenderer::from_adapter(adapter.clone(), self.project_root.clone())
        {
            Ok(r) => r,
            Err(e) => {
                self.init_error = Some(e);
                event_loop.exit();
                return;
            }
        };

        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix())
            .unwrap_or(caps.formats[0]);
        let present_mode = pick_present_mode(self.opts.present_mode, &caps);
        let alpha_mode = caps
            .alpha_modes
            .iter()
            .copied()
            .find(|m| *m == wgpu::CompositeAlphaMode::Opaque)
            .unwrap_or(caps.alpha_modes[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Srgb,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&renderer.device, &config);

        let depth_tex = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("zulvox-window-depth"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.last_frame = Instant::now();
        self.fps_timer = Instant::now();
        self.gpu = Some(WindowGpu {
            window,
            surface,
            config,
            depth_view,
            renderer,
        });
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(ref mut gpu) = self.gpu
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.renderer.device, &gpu.config);
                    gpu.recreate_depth();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if code == KeyCode::Escape && event.state == ElementState::Pressed {
                        event_loop.exit();
                        return;
                    }
                    if let Some(name) = key_code_name(code) {
                        match event.state {
                            ElementState::Pressed => {
                                if self.pressed_keys.insert(name.to_string())
                                    && let Some(action) = self.map_button_action(name)
                                {
                                    let mut w = self.world.blocking_lock();
                                    w.apply_input(InputCommand {
                                        action,
                                        pressed: Some(true),
                                        axis: None,
                                        frames: None,
                                    });
                                }
                            }
                            ElementState::Released => {
                                if self.pressed_keys.remove(name)
                                    && let Some(action) = self.map_button_action(name)
                                {
                                    let mut w = self.world.blocking_lock();
                                    w.apply_input(InputCommand {
                                        action,
                                        pressed: Some(false),
                                        axis: None,
                                        frames: None,
                                    });
                                }
                            }
                        }
                        self.sync_move_axis();
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_tick(event_loop);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref gpu) = self.gpu {
            gpu.window.request_redraw();
        }
    }
}

/// Runs the unlocked-FPS native Play window on the calling (main) thread, interpolating
/// between fixed simulation ticks independently of `meta.tickRate`.
pub fn run_play_window(
    world: Arc<Mutex<World>>,
    project_root: Option<PathBuf>,
    input_map: InputMapConfig,
    opts: WindowRunOptions,
) -> Result<(), RenderError> {
    let event_loop = EventLoop::new().map_err(|e| RenderError::Surface(e.to_string()))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = PlayApp {
        world,
        project_root,
        input_map,
        opts,
        gpu: None,
        pressed_keys: BTreeSet::new(),
        accum_s: 0.0,
        last_frame: Instant::now(),
        fps_timer: Instant::now(),
        fps_frames: 0,
        total_rendered: 0,
        init_error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| RenderError::Surface(e.to_string()))?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}
