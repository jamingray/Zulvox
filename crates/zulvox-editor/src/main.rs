use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use clap::Parser;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};
use zulvox_editor::app::{
    EDITOR_BG_COLOR, EditorApp, EditorConfig, InspectorTab, SupervisorTab, VIEWPORT_TEX_ID,
    apply_studio_theme, capture_editor_screenshot,
};
use zulvox_editor::dialogs::hwnd_from_winit_window;
use zulvox_editor::egui_wgpu::EguiWgpuPainter;
use zulvox_render::{WgpuRenderer, create_wgpu_instance};

#[derive(Parser, Debug)]
#[command(
    name = "zulvox-editor",
    version,
    about = "Native winit + wgpu + egui Studio Editor for Zulvox"
)]
struct Cli {
    /// Optional path to the Zulvox project directory (containing zulvox.project.json).
    /// When omitted, opens the Welcome Screen with New Project, Open Project, and Recent Projects.
    project_dir: Option<PathBuf>,
    /// Window or screenshot width in pixels.
    #[arg(long, default_value_t = 1440)]
    width: u32,
    /// Window or screenshot height in pixels.
    #[arg(long, default_value_t = 900)]
    height: u32,
    /// Capture an offscreen PNG of the full editor UI + viewport and exit.
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Exit cleanly after rendering this many interactive frames (smoke test hook).
    #[arg(long)]
    max_frames: Option<u64>,
    /// Initial selected entity ID.
    #[arg(long)]
    select: Option<String>,
    /// Initial right inspector tab (`entity`, `environment`, `graphics`).
    #[arg(long)]
    inspector_tab: Option<String>,
    /// Initial bottom supervisor tab (`activity`, `presence`, `diagnostics`, `assets`, `code`).
    #[arg(long)]
    bottom_tab: Option<String>,
    /// Initial script or shader file to open in the embedded Code & Shaders tab.
    #[arg(long)]
    open_file: Option<String>,
}

struct EditorGpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: WgpuRenderer,
    renderer_root: Option<PathBuf>,
    painter: EguiWgpuPainter,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    last_title: String,
    cursor_captured: bool,
}

struct EditorRunner {
    app: EditorApp,
    width: u32,
    height: u32,
    max_frames: Option<u64>,
    gpu: Option<EditorGpu>,
    last_frame: Instant,
    fps_timer: Instant,
    fps_frames: u32,
    total_frames: u64,
    init_error: Option<String>,
}

impl EditorRunner {
    fn desired_title(&self) -> String {
        if let Some(ws) = self.app.workspace.as_ref() {
            format!("Zulvox Editor — {}", ws.manifest().name)
        } else {
            "Zulvox Editor — Welcome".to_string()
        }
    }

    fn sync_workspace_renderer(&mut self) {
        let desired_root = self.app.workspace.as_ref().map(|w| w.root().to_path_buf());
        let title = self.desired_title();
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        if gpu.renderer_root != desired_root {
            gpu.renderer.set_project_root(desired_root.clone());
            gpu.renderer_root = desired_root;
            gpu.painter.unregister_external_texture(VIEWPORT_TEX_ID);
            self.app.clear_dirty_project_reload();
            self.app.clear_viewport_target();
            self.app.connect_or_start_service();
        }
        if gpu.last_title != title {
            gpu.window.set_title(&title);
            gpu.last_title = title;
        }
        if gpu.cursor_captured != self.app.play_cursor_captured {
            gpu.cursor_captured = self.app.play_cursor_captured;
            if gpu.cursor_captured {
                if gpu.window.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                    let _ = gpu.window.set_cursor_grab(CursorGrabMode::Confined);
                }
                gpu.window.set_cursor_visible(false);
            } else {
                let _ = gpu.window.set_cursor_grab(CursorGrabMode::None);
                gpu.window.set_cursor_visible(true);
            }
        }
    }
}

impl ApplicationHandler for EditorRunner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let title = self.desired_title();
        let attrs = WindowAttributes::default()
            .with_title(title.clone())
            .with_inner_size(LogicalSize::new(self.width, self.height));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.init_error = Some(format!("failed to create window: {e}"));
                event_loop.exit();
                return;
            }
        };
        self.app.set_owner_hwnd(hwnd_from_winit_window(&window));

        let instance = create_wgpu_instance();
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
                        let fb = wgpu::Instance::default();
                        let fs = match fb.create_surface(window.clone()) {
                            Ok(fs) => fs,
                            Err(e) => {
                                self.init_error = Some(format!("fallback surface error: {e}"));
                                event_loop.exit();
                                return;
                            }
                        };
                        match pollster::block_on(fb.request_adapter(&wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::HighPerformance,
                            compatible_surface: Some(&fs),
                            force_fallback_adapter: false,
                            apply_limit_buckets: false,
                        })) {
                            Ok(a) => (fs, a),
                            Err(_) => {
                                self.init_error =
                                    Some("no compatible GPU adapter found".to_string());
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                }
            }
            Err(e) => {
                self.init_error = Some(format!("surface creation error: {e}"));
                event_loop.exit();
                return;
            }
        };

        let renderer_root = self.app.workspace.as_ref().map(|w| w.root().to_path_buf());
        let renderer = match WgpuRenderer::from_adapter(adapter.clone(), renderer_root.clone()) {
            Ok(r) => r,
            Err(e) => {
                self.init_error = Some(format!("renderer init failed: {e}"));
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
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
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
        surface.configure(renderer.device(), &config);

        let painter = EguiWgpuPainter::new(renderer.device(), renderer.queue(), format);
        let egui_ctx = egui::Context::default();
        apply_studio_theme(&egui_ctx);
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        self.gpu = Some(EditorGpu {
            window,
            surface,
            config,
            renderer,
            renderer_root,
            painter,
            egui_ctx,
            egui_state,
            last_title: title,
            cursor_captured: false,
        });
        self.last_frame = Instant::now();
        self.fps_timer = Instant::now();
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.app.handle_play_device_mouse_motion(dx, dy);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let Some(ref mut gpu) = self.gpu {
            let _ = gpu.egui_state.on_window_event(&gpu.window, &event);
        }
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                self.app.clear_play_inputs();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(ref mut gpu) = self.gpu
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    let _ = gpu.renderer.notify_streamline_resize_pre(
                        Some(&gpu.surface),
                        gpu.config.width,
                        gpu.config.height,
                    );
                    gpu.surface.configure(gpu.renderer.device(), &gpu.config);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt_s = (now - self.last_frame).as_secs_f64();
                self.last_frame = now;
                self.app.poll_dialog_result();
                self.app.tick_playback(dt_s);
                self.app.poll_service_sync();
                self.sync_workspace_renderer();
                if self.app.request_exit {
                    event_loop.exit();
                    return;
                }

                let Some(ref mut gpu) = self.gpu else {
                    return;
                };
                let cur_size = gpu.window.inner_size();
                if cur_size.width > 0
                    && cur_size.height > 0
                    && (cur_size.width != gpu.config.width || cur_size.height != gpu.config.height)
                {
                    gpu.config.width = cur_size.width;
                    gpu.config.height = cur_size.height;
                    let _ = gpu.renderer.notify_streamline_resize_pre(
                        Some(&gpu.surface),
                        gpu.config.width,
                        gpu.config.height,
                    );
                    gpu.surface.configure(gpu.renderer.device(), &gpu.config);
                }
                let mut need_reconfigure = false;
                let frame_tex = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t) => t,
                    wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                        need_reconfigure = true;
                        t
                    }
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        let _ = gpu.renderer.notify_streamline_resize_pre(
                            Some(&gpu.surface),
                            gpu.config.width,
                            gpu.config.height,
                        );
                        gpu.surface.configure(gpu.renderer.device(), &gpu.config);
                        return;
                    }
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded
                    | wgpu::CurrentSurfaceTexture::Validation => return,
                };

                let ppp = egui_winit::pixels_per_point(&gpu.egui_ctx, &gpu.window);
                self.app
                    .render_viewport(&mut gpu.renderer, &mut gpu.painter, ppp);

                let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
                let mut full_output = gpu.egui_ctx.run_ui(raw_input, |ui| {
                    self.app.ui(ui);
                });
                gpu.egui_state
                    .handle_platform_output(&gpu.window, full_output.platform_output);
                gpu.painter.apply_textures_delta(
                    gpu.renderer.device(),
                    gpu.renderer.queue(),
                    &mut full_output.textures_delta,
                );
                let primitives = gpu
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                let view = frame_tex
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let mut encoder =
                    gpu.renderer
                        .device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("zulvox-editor-frame-encoder"),
                        });
                gpu.painter.paint(
                    gpu.renderer.device(),
                    gpu.renderer.queue(),
                    &mut encoder,
                    &view,
                    gpu.config.width,
                    gpu.config.height,
                    full_output.pixels_per_point,
                    &primitives,
                    EDITOR_BG_COLOR,
                );
                gpu.renderer
                    .queue()
                    .submit(std::iter::once(encoder.finish()));
                let _ = gpu
                    .renderer
                    .notify_streamline_present_begin(Some(&gpu.surface));
                gpu.renderer.queue().present(frame_tex);
                let _ = gpu.renderer.notify_streamline_present_end();
                self.app.spawn_pending_dialog();

                if need_reconfigure {
                    let _ = gpu.renderer.notify_streamline_resize_pre(
                        Some(&gpu.surface),
                        gpu.config.width,
                        gpu.config.height,
                    );
                    gpu.surface.configure(gpu.renderer.device(), &gpu.config);
                }

                self.fps_frames += 1;
                self.total_frames += 1;
                let fps_elapsed = (now - self.fps_timer).as_secs_f32();
                if fps_elapsed >= 0.5 {
                    self.app.fps_display = self.fps_frames as f32 / fps_elapsed.max(0.001);
                    self.fps_frames = 0;
                    self.fps_timer = now;
                }
                if let Some(limit) = self.max_frames
                    && self.total_frames >= limit
                {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.app.is_dialog_in_flight() {
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + std::time::Duration::from_millis(16),
            ));
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        if let Some(ref gpu) = self.gpu {
            gpu.window.request_redraw();
        }
    }
}

fn main() -> ExitCode {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        tracing_subscriber::EnvFilter::new("warn,wgpu_hal::vulkan::instance=off")
    });
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    let cli = Cli::parse();
    let initial_inspector_tab = match cli.inspector_tab.as_deref() {
        Some("entity") => Some(InspectorTab::Entity),
        Some("environment") | Some("env") => Some(InspectorTab::Environment),
        Some("graphics") | Some("gfx") => Some(InspectorTab::Graphics),
        Some(other) => {
            eprintln!(
                "error: unknown --inspector-tab '{other}' (expected entity|environment|graphics)"
            );
            return ExitCode::FAILURE;
        }
        None => None,
    };
    let initial_supervisor_tab = match cli.bottom_tab.as_deref() {
        Some("activity") => Some(SupervisorTab::ActivityDiff),
        Some("presence") => Some(SupervisorTab::PresenceNotes),
        Some("diagnostics") => Some(SupervisorTab::Diagnostics),
        Some("assets") | Some("prefabs") => Some(SupervisorTab::AssetsPrefabs),
        Some("code") | Some("shaders") => Some(SupervisorTab::CodeEditor),
        Some(other) => {
            eprintln!(
                "error: unknown --bottom-tab '{other}' (expected activity|presence|diagnostics|assets|code)"
            );
            return ExitCode::FAILURE;
        }
        None => None,
    };
    let cfg = EditorConfig {
        project_dir: cli.project_dir,
        initial_selection: cli.select,
        width: cli.width,
        height: cli.height,
        initial_inspector_tab,
        initial_supervisor_tab,
        initial_code_file: cli.open_file,
    };

    if let Some(out_path) = cli.screenshot {
        match capture_editor_screenshot(cfg, &out_path) {
            Ok(bytes) => {
                println!(
                    "Saved editor screenshot ({}x{}, {} bytes) to {}",
                    cli.width,
                    cli.height,
                    bytes.len(),
                    out_path.display()
                );
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let mut app = match EditorApp::open(cfg) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    app.connect_or_start_service();

    let event_loop = match EventLoop::new() {
        Ok(el) => el,
        Err(e) => {
            eprintln!("error creating event loop: {e}");
            return ExitCode::FAILURE;
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut runner = EditorRunner {
        app,
        width: cli.width,
        height: cli.height,
        max_frames: cli.max_frames,
        gpu: None,
        last_frame: Instant::now(),
        fps_timer: Instant::now(),
        fps_frames: 0,
        total_frames: 0,
        init_error: None,
    };
    if let Err(e) = event_loop.run_app(&mut runner) {
        eprintln!("event loop error: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(err) = runner.init_error {
        eprintln!("editor init error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
