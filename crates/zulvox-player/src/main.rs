use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use zulvox_contract::storage::{StoragePaths, migrate_legacy_user_data_once};
use zulvox_contract::{
    GraphicsQualityPreset, ProjectManifest, RayTracingMode, SceneDocument, WindowMode,
    parse_manifest_json, parse_scene_json,
};
use zulvox_export::{extract_embedded_to_cache, extract_pak_file_to_cache, verify_pak_file};
use zulvox_playtest::selftest::{
    SelfTestScenario, execute_self_test, load_scenario, seed_world_from_scenario,
};
use zulvox_playtest::{PlaytestConfig, run_playtest};
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig};
use zulvox_sim::{ContentLoadReport, World};

#[cfg(feature = "window")]
use zulvox_contract::{
    GraphicsSettings, LowLatencyMode, PresentMode, SettingsDocument, ShadowQuality, UpscalerMode,
    UpscalerQuality,
};
#[cfg(feature = "window")]
use zulvox_query::{RenderBackend, RenderFrameRequest};
#[cfg(feature = "window")]
use zulvox_render::graphics_ui::load_settings_from_storage;
#[cfg(feature = "window")]
use zulvox_render::{
    NetWindowConfig, NetWindowMode, SharedWgpuRenderer, WindowRunOptions,
    graphics_settings_from_scene_with_profile, resolve_initial_overlay_state, run_play_window,
};

#[derive(Parser, Debug)]
#[command(
    name = "zulvox-player",
    version,
    about = "Standalone Zulvox player binary for executing exported ZPAK bundles and projects"
)]
struct Cli {
    /// Explicit .zpak archive file (or executable with an embedded ZPAK trailer).
    #[arg(long)]
    pak: Option<PathBuf>,
    /// Explicit project directory containing zulvox.project.json (useful for dev/tests).
    #[arg(long)]
    project: Option<PathBuf>,
    /// Optional project-relative `.scene.json` override (takes precedence over `startupScene` and `scenario.scene`).
    #[arg(long)]
    scene: Option<String>,
    /// Verify the embedded pak (or --pak path), print PakVerifyReport JSON to stdout, and exit 0/1.
    #[arg(long)]
    verify_pak: bool,
    /// Run a deterministic self-test scenario (`smoke`, name under `selftest/`, or path).
    #[arg(long)]
    self_test: Option<String>,
    /// Optional output JSON file path for --self-test or --playtest.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Run automated deterministic headless playtesting and print PlaytestReport JSON to stdout.
    #[arg(long)]
    playtest: bool,
    /// Maximum fixed simulation ticks for --playtest.
    #[arg(long, default_value_t = 900)]
    max_ticks: u64,
    /// Deterministic world seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Fixed simulation tick count to advance headlessly (or before --offscreen/--screenshot).
    #[arg(long)]
    frames: Option<u64>,
    /// Open the native Play window (requires the `window` feature).
    #[arg(long)]
    window: bool,
    /// Swapchain presentation mode override (`vsync`, `mailbox`, `immediate`).
    #[arg(long)]
    present_mode: Option<String>,
    /// Window presentation mode override (`windowed`, `windowed_fullscreen`, `fullscreen`).
    #[arg(long)]
    window_mode: Option<String>,
    /// Override whether the native Play window is resizable (`true` or `false`).
    #[arg(long)]
    resizable: Option<bool>,
    /// Optional render FPS cap override for --window.
    #[arg(long)]
    fps_cap: Option<u32>,
    /// Override window or offscreen screenshot width in pixels.
    #[arg(long)]
    width: Option<u32>,
    /// Override window or offscreen screenshot height in pixels.
    #[arg(long)]
    height: Option<u32>,
    /// Decoupled internal render width in pixels (`64..=7680`, paired with `--render-height`).
    #[arg(long)]
    render_width: Option<u32>,
    /// Decoupled internal render height in pixels (`64..=4320`, paired with `--render-width`).
    #[arg(long)]
    render_height: Option<u32>,
    /// Exit cleanly after rendering this many frames in --window mode.
    #[arg(long)]
    max_render_frames: Option<u64>,
    /// Initialize an offscreen wgpu renderer (requires the `window` feature).
    #[arg(long)]
    offscreen: bool,
    /// Capture a PNG screenshot via the offscreen wgpu renderer (implies --offscreen).
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Graphics quality preset override (`low`, `medium`, `high`, `ultra`).
    #[arg(long)]
    graphics_preset: Option<String>,
    /// Ray tracing mode override (`off`, `shadows`, `reflections`, `rtx_lighting`, `path_tracing`).
    #[arg(long)]
    ray_tracing: Option<String>,
    /// Optional local split-screen override (`off`, `2h`, `2v`, `3`, `4`, `4g`).
    #[arg(long)]
    split_screen: Option<String>,
    /// User storage profile name under durable per-user storage (defaults to `default`).
    #[arg(long)]
    profile: Option<String>,
    /// Host a live UDP rollback multiplayer session bound to `addr:port` (e.g. `127.0.0.1:7800`).
    #[arg(long)]
    net_host: Option<String>,
    /// Join a live UDP rollback multiplayer host at `addr:port`.
    #[arg(long)]
    net_join: Option<String>,
    /// Local bind address when using `--net-join` (defaults to `0.0.0.0:0`).
    #[arg(long, default_value = "0.0.0.0:0")]
    net_bind: String,
    /// Number of players for `--net-host` / `--net-join` (1..=4).
    #[arg(long, default_value_t = 2)]
    players: u8,
    /// Local player index when using `--net-join` (0..=3).
    #[arg(long, default_value_t = 1)]
    local_player: u8,
    /// Input delay frames for live rollback networking (0..=16).
    #[arg(long, default_value_t = 2)]
    input_delay: u32,
    /// Maximum rollback window depth in frames (1..=60).
    #[arg(long, default_value_t = 12)]
    max_rollback: u32,
    /// Multiplayer room code for `--net-host` / `--net-join`.
    #[arg(long, default_value = "DEFAULT")]
    net_room: String,
    /// Join as a read-only spectator when using `--net-join`.
    #[arg(long)]
    net_spectator: bool,
}

fn main() -> ExitCode {
    // Strictly route logs to stderr so JSON stdout output stays clean.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("warn,wgpu_hal::vulkan::instance=off")
            }),
        )
        .init();

    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode, String> {
    if cli.verify_pak {
        let report = match cli.pak {
            Some(ref p) => verify_pak_file(p),
            None => {
                let exe_path = std::env::current_exe()
                    .map_err(|e| format!("failed to locate current executable: {e}"))?;
                let direct = verify_pak_file(&exe_path);
                if direct.ok {
                    direct
                } else if let Some(bundle_pak) = discover_macos_app_bundle_pak(&exe_path) {
                    verify_pak_file(&bundle_pak)
                } else {
                    direct
                }
            }
        };
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize PakVerifyReport: {e}"))?;
        println!("{json}");
        return Ok(if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    if cli.self_test.is_some() && cli.playtest {
        return Err("--self-test and --playtest cannot be used together".to_string());
    }
    if cli.net_host.is_some() && cli.net_join.is_some() {
        return Err("--net-host and --net-join cannot be used together".to_string());
    }

    let graphics_preset = cli
        .graphics_preset
        .as_deref()
        .map(parse_graphics_preset)
        .transpose()?;
    let ray_tracing = cli
        .ray_tracing
        .as_deref()
        .map(parse_ray_tracing_mode)
        .transpose()?;
    let window_mode_override = cli
        .window_mode
        .as_deref()
        .map(parse_window_mode)
        .transpose()?;
    let render_res = validate_render_resolution_pair(cli.render_width, cli.render_height)?;

    #[cfg(not(feature = "window"))]
    if cli.window || cli.offscreen || cli.screenshot.is_some() {
        return Err(
            "this zulvox-player binary was built without the 'window' feature; rebuild with default features to use --window, --offscreen, or --screenshot"
                .to_string(),
        );
    }

    let content = resolve_content_source(cli.pak.as_deref(), cli.project.as_deref())?;
    let project_root = content.project_root().to_path_buf();
    let pak_cache_dir = content.pak_cache_dir().map(Path::to_path_buf);
    let (manifest, default_scene_path) = load_manifest(&project_root)?;
    let is_selftest = cli.self_test.is_some();
    let storage_paths = resolve_player_storage(
        &manifest,
        &project_root,
        pak_cache_dir.as_deref(),
        cli.profile.as_deref(),
        None,
        !is_selftest,
    )?;

    let loaded_scenario = cli
        .self_test
        .as_deref()
        .map(|arg| load_scenario(arg, Some(&project_root)))
        .transpose()?;
    let eff_scene_override = cli.scene.as_deref().or_else(|| {
        loaded_scenario
            .as_ref()
            .and_then(|(_, s)| s.scene.as_deref())
    });
    let scene_path = if let Some(rel_scene) = eff_scene_override {
        resolve_safe_scene_override(&project_root, rel_scene)?
    } else {
        default_scene_path
    };
    let raw_scene = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw_scene)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let scene_name = scene.meta.name.clone();

    #[cfg(feature = "window")]
    let present_mode_override = cli
        .present_mode
        .as_deref()
        .map(parse_present_mode)
        .transpose()?;
    #[cfg(feature = "window")]
    let render_profile = Some(manifest.render.profile.as_str());
    #[cfg(feature = "window")]
    let (saved_settings, settings_present) = load_player_settings(&storage_paths);
    #[cfg(feature = "window")]
    let saved_graphics = saved_settings.graphics.clone();
    #[cfg(feature = "window")]
    let base_graphics = saved_graphics
        .clone()
        .unwrap_or_else(|| graphics_settings_from_scene_with_profile(&scene, render_profile));
    #[cfg(feature = "window")]
    let mut graphics_override = resolve_graphics_override(
        Some(base_graphics),
        graphics_preset,
        ray_tracing,
        present_mode_override,
    );
    #[cfg(feature = "window")]
    if let Some(ref mut gfx) = graphics_override {
        clamp_graphics_for_render_profile(gfx, render_profile);
    }
    #[cfg(not(feature = "window"))]
    let _ = (
        graphics_preset,
        ray_tracing,
        window_mode_override,
        render_res,
    );

    let scene_rel = scene_path
        .strip_prefix(&project_root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| manifest.startup_scene.replace('\\', "/"));
    let disk_enabled = !is_selftest;
    let (mut world, _content_report) = build_player_world(
        scene,
        &manifest,
        &project_root,
        scene_rel,
        storage_paths.clone(),
        disk_enabled,
        cli.seed,
        loaded_scenario.as_ref().map(|(_, s)| s),
    )?;
    if cli.net_host.is_some() || cli.net_join.is_some() {
        world.set_net_coordinator_attached(true);
        let mut lobby_init = world.net_lobby().clone();
        if !cli.net_room.trim().is_empty() {
            lobby_init.room_code = cli.net_room.clone();
        }
        lobby_init.runtime_tier = Some("native-rapier".to_string());
        lobby_init.max_players = Some(cli.players.clamp(1, 4));
        world.apply_session_lobby_snapshot(lobby_init, None);
        if let Some(ref host_bind) = cli.net_host {
            world.queue_net_session_command(zulvox_sim::world::NetSessionCommand::Host {
                room_code: Some(cli.net_room.clone()),
                bind_addr: Some(host_bind.clone()),
            });
        } else if let Some(ref join_addr) = cli.net_join {
            world.queue_net_session_command(zulvox_sim::world::NetSessionCommand::Join {
                addr: join_addr.clone(),
                spectator: cli.net_spectator,
            });
        }
    }

    #[cfg(feature = "window")]
    let need_offscreen = (cli.offscreen || cli.screenshot.is_some()) && !cli.window;
    #[cfg(feature = "window")]
    let offscreen_renderer = if need_offscreen {
        let shared = SharedWgpuRenderer::new_offscreen(Some(project_root.clone()))
            .map_err(|e| format!("failed to initialize offscreen wgpu renderer: {e}"))?;
        {
            let mut renderer = shared
                .0
                .lock()
                .map_err(|_| "renderer mutex poisoned".to_string())?;
            let scene_graphics = graphics_settings_from_scene_with_profile(
                &world.scene,
                world.render_profile.as_deref(),
            );
            let offscreen_opts = WindowRunOptions {
                present_mode: present_mode_override.unwrap_or(manifest.window.present_mode),
                fps_cap: cli.fps_cap.or(manifest.window.fps_cap),
                width: cli.width.map(|w| w.max(64)),
                height: cli.height.map(|h| h.max(64)),
                window_mode: window_mode_override,
                resizable: cli.resizable,
                render_width: render_res.map(|(rw, _)| rw),
                render_height: render_res.map(|(_, rh)| rh),
                graphics_preset,
                initial_graphics: graphics_override.clone(),
                storage_paths: Some(storage_paths.clone()),
                ..WindowRunOptions::default()
            };
            let (mut overlay_state, _resizable) = resolve_initial_overlay_state(
                &world,
                scene_graphics,
                &saved_settings,
                settings_present,
                manifest.window.resizable,
                &offscreen_opts,
            );
            clamp_graphics_for_render_profile(
                &mut overlay_state.settings,
                world.render_profile.as_deref(),
            );
            let active_settings = overlay_state.settings.clone();
            if graphics_override.is_some()
                || saved_graphics.is_some()
                || render_res.is_some()
                || (active_settings.render_width.is_some()
                    && active_settings.render_height.is_some())
                || world
                    .render_profile
                    .as_deref()
                    .is_some_and(|p| p.eq_ignore_ascii_case("standard"))
            {
                renderer.set_graphics_settings(Some(active_settings.clone()));
            }
            renderer.sync_scene_dxr_hint(&world.scene);
            let caps = renderer.graphics_capabilities();
            world.sync_display_presentation(
                overlay_state.window_mode,
                overlay_state.window_width,
                overlay_state.window_height,
            );
            world.sync_graphics_presentation(active_settings, Some(caps));
        }
        Some(shared)
    } else {
        None
    };

    #[cfg(feature = "window")]
    let screenshot_width = cli
        .width
        .unwrap_or(if settings_present && saved_settings.width >= 64 {
            saved_settings.width
        } else {
            manifest.window.width
        })
        .max(64);
    #[cfg(feature = "window")]
    let screenshot_height = cli
        .height
        .unwrap_or(if settings_present && saved_settings.height >= 64 {
            saved_settings.height
        } else {
            manifest.window.height
        })
        .max(64);

    if let Some((sc_name, scenario)) = loaded_scenario {
        let report = execute_self_test(&mut world, sc_name, &scenario);
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize SelfTestReport: {e}"))?;
        if let Some(ref out_path) = cli.out {
            write_json_file(out_path, &json)?;
        }
        #[cfg(feature = "window")]
        if let Some(ref spath) = cli.screenshot
            && let Some(ref renderer) = offscreen_renderer
        {
            write_screenshot(
                renderer,
                &world,
                screenshot_width,
                screenshot_height,
                render_res.map(|(rw, _)| rw),
                render_res.map(|(_, rh)| rh),
                spath,
            )?;
        }
        println!("{json}");
        return Ok(if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    if cli.playtest {
        let cfg = PlaytestConfig {
            max_ticks: cli.max_ticks,
            ..Default::default()
        };
        let report = run_playtest(&mut world, &cfg);
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize PlaytestReport: {e}"))?;
        if let Some(ref out_path) = cli.out {
            write_json_file(out_path, &json)?;
        }
        #[cfg(feature = "window")]
        if let Some(ref spath) = cli.screenshot
            && let Some(ref renderer) = offscreen_renderer
        {
            write_screenshot(
                renderer,
                &world,
                screenshot_width,
                screenshot_height,
                render_res.map(|(rw, _)| rw),
                render_res.map(|(_, rh)| rh),
                spath,
            )?;
        }
        println!("{json}");
        return Ok(if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    #[cfg(feature = "window")]
    {
        let split_screen = cli
            .split_screen
            .as_deref()
            .map(parse_split_screen_spec)
            .transpose()?;
        let open_window =
            cli.window || (cli.frames.is_none() && !cli.offscreen && cli.screenshot.is_none());
        if open_window {
            if let Some(count) = cli.frames {
                world.step_n(count);
            }
            let present_mode = present_mode_override.unwrap_or(manifest.window.present_mode);
            let fps_cap = cli.fps_cap.or(manifest.window.fps_cap);
            let title = if manifest.window.title.is_empty() {
                format!("Zulvox — {scene_name}")
            } else {
                manifest.window.title.clone()
            };
            let input_map = manifest.input.clone();
            let window_initial_graphics = graphics_override.or_else(|| {
                saved_graphics.clone().map(|mut sg| {
                    clamp_graphics_for_render_profile(&mut sg, render_profile);
                    sg
                })
            });
            let net_window_cfg = if let Some(ref host_addr) = cli.net_host {
                Some(NetWindowConfig {
                    mode: NetWindowMode::Host {
                        bind_addr: host_addr.clone(),
                        players: cli.players.clamp(1, 4),
                    },
                    input_delay_frames: cli.input_delay,
                    max_rollback_frames: cli.max_rollback.max(1),
                    desync_check_interval: 30,
                    input_redundancy: 6,
                })
            } else {
                cli.net_join.as_ref().map(|join_addr| NetWindowConfig {
                    mode: NetWindowMode::Join {
                        bind_addr: cli.net_bind.clone(),
                        peer_addr: join_addr.clone(),
                        local_player: cli.local_player.min(3),
                        players: cli.players.clamp(1, 4),
                    },
                    input_delay_frames: cli.input_delay,
                    max_rollback_frames: cli.max_rollback.max(1),
                    desync_check_interval: 30,
                    input_redundancy: 6,
                })
            };
            let opts = WindowRunOptions {
                present_mode,
                fps_cap,
                width: cli
                    .width
                    .or_else(|| {
                        (settings_present && saved_settings.width >= 64)
                            .then_some(saved_settings.width)
                    })
                    .map(|w| w.max(64)),
                height: cli
                    .height
                    .or_else(|| {
                        (settings_present && saved_settings.height >= 64)
                            .then_some(saved_settings.height)
                    })
                    .map(|h| h.max(64)),
                window_mode: window_mode_override,
                resizable: cli.resizable,
                render_width: render_res.map(|(rw, _)| rw),
                render_height: render_res.map(|(_, rh)| rh),
                title,
                max_frames: cli.max_render_frames,
                graphics_preset,
                initial_graphics: window_initial_graphics,
                open_settings_overlay: false,
                builtin_graphics_overlay: manifest
                    .window
                    .builtin_graphics_overlay
                    .unwrap_or_default(),
                split_screen: split_screen.clone(),
                net: net_window_cfg,
                storage_paths: Some(storage_paths),
            };
            let shared = Arc::new(tokio::sync::Mutex::new(world));
            run_play_window(shared, Some(project_root), input_map, opts)
                .map_err(|e| e.to_string())?;
            return Ok(ExitCode::SUCCESS);
        }

        let count = cli.frames.unwrap_or(0);
        if count > 0 {
            world.step_n(count);
        }
        if let Some(ref spath) = cli.screenshot
            && let Some(ref renderer) = offscreen_renderer
        {
            write_screenshot(
                renderer,
                &world,
                screenshot_width,
                screenshot_height,
                render_res.map(|(rw, _)| rw),
                render_res.map(|(_, rh)| rh),
                spath,
            )?;
        }
    }

    #[cfg(not(feature = "window"))]
    {
        let _ = scene_name;
        let count = cli.frames.unwrap_or(60);
        world.step_n(count);
    }

    let summary = serde_json::json!({
        "summary": world.summary(),
        "digest": world.digest(),
    });
    let json = serde_json::to_string_pretty(&summary)
        .map_err(|e| format!("failed to serialize summary: {e}"))?;
    println!("{json}");
    Ok(ExitCode::SUCCESS)
}

fn discover_macos_app_bundle_pak(exe_path: &Path) -> Option<PathBuf> {
    let macos_dir = exe_path.parent()?;
    if macos_dir.file_name().and_then(|n| n.to_str()) != Some("MacOS") {
        return None;
    }
    let contents_dir = macos_dir.parent()?;
    let resources_dir = contents_dir.join("Resources");
    if !resources_dir.is_dir() {
        return None;
    }
    if let Some(stem) = exe_path.file_stem().and_then(|s| s.to_str()) {
        let preferred = resources_dir.join(format!("{stem}.zpak"));
        if preferred.is_file() {
            return Some(preferred);
        }
    }
    let mut candidates = Vec::new();
    for entry in fs::read_dir(&resources_dir).ok()?.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("zpak") {
            candidates.push(p);
        }
    }
    candidates.sort();
    candidates.into_iter().next()
}

enum ContentSource {
    PakCache(PathBuf),
    ProjectDir(PathBuf),
}

impl ContentSource {
    fn project_root(&self) -> &Path {
        match self {
            Self::PakCache(p) | Self::ProjectDir(p) => p,
        }
    }

    fn pak_cache_dir(&self) -> Option<&Path> {
        match self {
            Self::PakCache(p) => Some(p.as_path()),
            Self::ProjectDir(_) => None,
        }
    }
}

fn log_migration_report(legacy_dir: &Path, report: &zulvox_contract::storage::MigrationReport) {
    if !report.migrated_files.is_empty() {
        eprintln!(
            "info: migrated legacy user data from '{}' ({})",
            legacy_dir.display(),
            report.migrated_files.join(", ")
        );
    }
    if !report.conflicts.is_empty() {
        eprintln!(
            "warning: refused ambiguous legacy user-data merge from '{}' for [{}]; existing durable user files preserved",
            legacy_dir.display(),
            report.conflicts.join(", ")
        );
    }
}

fn resolve_player_storage(
    manifest: &ProjectManifest,
    project_root: &Path,
    pak_cache_dir: Option<&Path>,
    profile: Option<&str>,
    user_data_base: Option<&Path>,
    run_migration: bool,
) -> Result<StoragePaths, String> {
    let storage_paths = match user_data_base {
        Some(base) => StoragePaths::resolve_with_user_data_base(
            &manifest.application.id,
            profile,
            project_root,
            pak_cache_dir,
            base,
        ),
        None => StoragePaths::resolve(
            &manifest.application.id,
            profile,
            project_root,
            pak_cache_dir,
        ),
    }
    .map_err(|e| e.to_string())?;

    if let Some(warning) = storage_paths.app_id_warning.as_deref() {
        eprintln!("warning: {warning}");
    }

    if run_migration {
        let legacy_dot_zulvox = project_root.join(".zulvox");
        if legacy_dot_zulvox.join("settings.json").is_file()
            || legacy_dot_zulvox.join("saves").is_dir()
        {
            match migrate_legacy_user_data_once(
                &legacy_dot_zulvox,
                &storage_paths.user_data_dir,
                "legacy-dot-zulvox",
            ) {
                Ok(report) => log_migration_report(&legacy_dot_zulvox, &report),
                Err(err) => {
                    eprintln!(
                        "warning: legacy user data migration from '{}' failed ({err}); continuing without overwriting",
                        legacy_dot_zulvox.display()
                    );
                }
            }
        }
        if project_root.join("settings.json").is_file() || project_root.join("saves").is_dir() {
            match migrate_legacy_user_data_once(
                project_root,
                &storage_paths.user_data_dir,
                "legacy-root",
            ) {
                Ok(report) => log_migration_report(project_root, &report),
                Err(err) => {
                    eprintln!(
                        "warning: legacy user data migration from '{}' failed ({err}); continuing without overwriting",
                        project_root.display()
                    );
                }
            }
        }
    }

    Ok(storage_paths)
}

#[cfg(feature = "window")]
fn load_player_settings(storage_paths: &StoragePaths) -> (SettingsDocument, bool) {
    match load_settings_from_storage(storage_paths) {
        Ok(res) => res,
        Err(err) => {
            eprintln!(
                "error: failed to load graphics settings from '{}': {err}",
                storage_paths.settings_path().display()
            );
            (SettingsDocument::default(), false)
        }
    }
}

#[cfg(all(feature = "window", test))]
fn save_player_settings(
    storage_paths: &StoragePaths,
    doc: &SettingsDocument,
) -> Result<PathBuf, String> {
    zulvox_render::graphics_ui::save_settings_to_storage(storage_paths, doc)
}

#[allow(clippy::too_many_arguments)]
fn build_player_world(
    scene: SceneDocument,
    manifest: &ProjectManifest,
    project_root: &Path,
    active_scene_rel: String,
    storage_paths: StoragePaths,
    disk_enabled: bool,
    seed: u64,
    scenario: Option<&SelfTestScenario>,
) -> Result<(World, ContentLoadReport), String> {
    let mut world = World::from_scene(scene, Some(manifest), seed);
    world.set_active_scene_path(active_scene_rel);
    world.set_storage_paths(storage_paths, disk_enabled);
    let content_report = world.load_project_content(project_root)?;
    let factory = Arc::new(QuickJsScriptEngineFactory::new(ScriptConfig::default()));
    world.set_script_engine_factory(factory);
    if let Some(sc) = scenario {
        seed_world_from_scenario(&mut world, sc)?;
    }
    if world.needs_scripts() {
        world.ensure_script_engine()?;
    }
    if scenario.is_some() && !world.has_initial_snapshot() {
        world
            .capture_initial_snapshot()
            .map_err(|e| e.to_string())?;
    }
    Ok((world, content_report))
}

fn resolve_content_source(
    pak: Option<&Path>,
    project: Option<&Path>,
) -> Result<ContentSource, String> {
    if let Some(pak_path) = pak {
        let (cache_dir, _manifest) = extract_pak_file_to_cache(pak_path)
            .map_err(|e| format!("failed to extract pak {}: {e}", pak_path.display()))?;
        return Ok(ContentSource::PakCache(cache_dir));
    }

    if let Some(project_dir) = project {
        let manifest_path = project_dir.join("zulvox.project.json");
        if !manifest_path.is_file() {
            return Err(format!(
                "no zulvox.project.json found in {}",
                project_dir.display()
            ));
        }
        return Ok(ContentSource::ProjectDir(project_dir.to_path_buf()));
    }

    let exe_path =
        std::env::current_exe().map_err(|e| format!("failed to locate current executable: {e}"))?;
    match extract_embedded_to_cache(&exe_path).map_err(|e| {
        format!(
            "failed to extract embedded pak from {}: {e}",
            exe_path.display()
        )
    })? {
        Some((cache_dir, _manifest)) => Ok(ContentSource::PakCache(cache_dir)),
        None => {
            if let Some(bundle_pak) = discover_macos_app_bundle_pak(&exe_path) {
                let (cache_dir, _manifest) =
                    extract_pak_file_to_cache(&bundle_pak).map_err(|e| {
                        format!(
                            "failed to extract app bundle pak {}: {e}",
                            bundle_pak.display()
                        )
                    })?;
                return Ok(ContentSource::PakCache(cache_dir));
            }
            Err(
                "no embedded ZPAK bundle found in this executable; pass --pak <file.zpak>, --project <dir>, or run an exported standalone binary"
                    .to_string(),
            )
        }
    }
}

fn resolve_safe_scene_override(base: &Path, rel: &str) -> Result<PathBuf, String> {
    use std::path::Component as PathComp;
    let trimmed = rel.trim();
    if trimmed.is_empty() {
        return Err("scene override path must not be empty".to_string());
    }
    if trimmed.contains('\0') {
        return Err(format!(
            "scene override '{rel}' contains invalid NUL character"
        ));
    }
    if trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || (trimmed.len() >= 2
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':')
    {
        return Err(format!(
            "scene override '{rel}' must be a project-relative path"
        ));
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(format!(
            "scene override '{rel}' must be a project-relative path"
        ));
    }
    let mut has_normal = false;
    for c in p.components() {
        match c {
            PathComp::ParentDir | PathComp::RootDir | PathComp::Prefix(_) => {
                return Err(format!(
                    "scene override '{rel}' must stay inside the project workspace"
                ));
            }
            PathComp::Normal(_) => has_normal = true,
            PathComp::CurDir => {}
        }
    }
    if !has_normal {
        return Err(format!(
            "scene override '{rel}' must point to a scene file inside the project workspace"
        ));
    }
    let joined = base.join(p);
    if let (Ok(canon_base), Ok(canon_target)) = (fs::canonicalize(base), fs::canonicalize(&joined))
        && !canon_target.starts_with(&canon_base)
    {
        return Err(format!(
            "scene override '{rel}' escapes the project workspace"
        ));
    }
    Ok(joined)
}

fn load_manifest(project_root: &Path) -> Result<(ProjectManifest, PathBuf), String> {
    let manifest_path = project_root.join("zulvox.project.json");
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
    let manifest = parse_manifest_json(&raw)
        .map_err(|e| format!("invalid manifest {}: {e}", manifest_path.display()))?;
    let scene_path = project_root.join(&manifest.startup_scene);
    Ok((manifest, scene_path))
}

fn write_json_file(out_path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_path, format!("{json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", out_path.display()))
}

fn parse_graphics_preset(raw: &str) -> Result<GraphicsQualityPreset, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Ok(GraphicsQualityPreset::Low),
        "medium" => Ok(GraphicsQualityPreset::Medium),
        "high" => Ok(GraphicsQualityPreset::High),
        "ultra" => Ok(GraphicsQualityPreset::Ultra),
        other => Err(format!(
            "unknown --graphics-preset '{other}'; expected one of: low, medium, high, ultra"
        )),
    }
}

fn parse_window_mode(raw: &str) -> Result<WindowMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "windowed" => Ok(WindowMode::Windowed),
        "windowed_fullscreen" | "borderless_fullscreen" | "borderless" => {
            Ok(WindowMode::WindowedFullscreen)
        }
        "fullscreen" => Ok(WindowMode::Fullscreen),
        other => Err(format!(
            "unknown --window-mode '{other}'; expected one of: windowed, windowed_fullscreen, fullscreen"
        )),
    }
}

fn validate_render_resolution_pair(
    render_width: Option<u32>,
    render_height: Option<u32>,
) -> Result<Option<(u32, u32)>, String> {
    match (render_width, render_height) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => {
            Err("--render-width and --render-height must be specified together".to_string())
        }
        (Some(w), Some(h)) => {
            if !(64..=7680).contains(&w) {
                return Err(format!(
                    "--render-width must be between 64 and 7680 (got {w})"
                ));
            }
            if !(64..=4320).contains(&h) {
                return Err(format!(
                    "--render-height must be between 64 and 4320 (got {h})"
                ));
            }
            Ok(Some((w, h)))
        }
    }
}

fn parse_ray_tracing_mode(raw: &str) -> Result<RayTracingMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(RayTracingMode::Off),
        "shadows" => Ok(RayTracingMode::Shadows),
        "reflections" => Ok(RayTracingMode::Reflections),
        "rtx_lighting" => Ok(RayTracingMode::RtxLighting),
        "path_tracing" => Ok(RayTracingMode::PathTracing),
        other => Err(format!(
            "unknown --ray-tracing '{other}'; expected one of: off, shadows, reflections, rtx_lighting, path_tracing"
        )),
    }
}

#[cfg(feature = "window")]
fn scene_preserving_graphics_defaults() -> GraphicsSettings {
    GraphicsSettings {
        quality_preset: GraphicsQualityPreset::Custom,
        upscaler: UpscalerMode::Off,
        upscaler_quality: UpscalerQuality::Quality,
        render_scale: 1.0,
        anti_aliasing: zulvox_contract::AntiAliasingMode::Fxaa,
        ray_tracing: RayTracingMode::Off,
        shadow_quality: ShadowQuality::High,
        ssao: true,
        ssr: true,
        bloom: true,
        volumetric_clouds: true,
        ocean: true,
        dof: false,
        motion_blur: false,
        low_latency: LowLatencyMode::Off,
        frame_gen: false,
        present_mode: PresentMode::Mailbox,
        render_width: None,
        render_height: None,
    }
}

#[cfg(feature = "window")]
fn resolve_graphics_override(
    base: Option<GraphicsSettings>,
    preset: Option<GraphicsQualityPreset>,
    ray_tracing: Option<RayTracingMode>,
    present_mode_override: Option<PresentMode>,
) -> Option<GraphicsSettings> {
    if preset.is_none() && ray_tracing.is_none() {
        return None;
    }
    let mut settings = if let Some(p) = preset {
        let mut s = GraphicsSettings::from_preset(p);
        if let Some(pm) = present_mode_override {
            s.present_mode = pm;
        } else if let Some(b) = base {
            s.present_mode = b.present_mode;
        }
        s
    } else {
        let mut s = base.unwrap_or_else(scene_preserving_graphics_defaults);
        if let Some(pm) = present_mode_override {
            s.present_mode = pm;
        }
        s
    };
    if let Some(rt) = ray_tracing {
        settings.ray_tracing = rt;
        settings.quality_preset = GraphicsQualityPreset::Custom;
    }
    Some(settings)
}

#[cfg(feature = "window")]
fn clamp_graphics_for_render_profile(
    settings: &mut GraphicsSettings,
    render_profile: Option<&str>,
) {
    if render_profile.is_some_and(|p| p.eq_ignore_ascii_case("standard")) {
        settings.ray_tracing = RayTracingMode::Off;
        settings.ssao = false;
        settings.ssr = false;
        settings.bloom = false;
        settings.dof = false;
        settings.volumetric_clouds = false;
        settings.ocean = false;
        settings.motion_blur = false;
        settings.sync_quality_preset();
    }
}

#[cfg(feature = "window")]
fn parse_present_mode(raw: &str) -> Result<PresentMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "vsync" | "fifo" => Ok(PresentMode::Vsync),
        "mailbox" => Ok(PresentMode::Mailbox),
        "immediate" | "uncapped" => Ok(PresentMode::Immediate),
        other => Err(format!(
            "unknown --present-mode '{other}'; expected one of: vsync, mailbox, immediate"
        )),
    }
}

#[cfg(feature = "window")]
fn parse_split_screen_spec(raw: &str) -> Result<zulvox_contract::SplitScreenConfig, String> {
    use zulvox_contract::{SplitScreenConfig, SplitScreenLayout};
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" | "1" | "none" => Ok(SplitScreenConfig {
            enabled: false,
            players: 1,
            ..SplitScreenConfig::default()
        }),
        "2h" | "2" | "horizontal" => Ok(SplitScreenConfig {
            enabled: true,
            players: 2,
            layout: SplitScreenLayout::Horizontal,
            ..SplitScreenConfig::default()
        }),
        "2v" | "vertical" => Ok(SplitScreenConfig {
            enabled: true,
            players: 2,
            layout: SplitScreenLayout::Vertical,
            ..SplitScreenConfig::default()
        }),
        "3" | "3g" => Ok(SplitScreenConfig {
            enabled: true,
            players: 3,
            layout: SplitScreenLayout::Grid,
            ..SplitScreenConfig::default()
        }),
        "4" | "4g" | "grid" | "quad" => Ok(SplitScreenConfig {
            enabled: true,
            players: 4,
            layout: SplitScreenLayout::Grid,
            ..SplitScreenConfig::default()
        }),
        other => Err(format!(
            "unknown --split-screen '{other}'; expected one of: off, 2h, 2v, 3, 4, 4g"
        )),
    }
}

#[cfg(feature = "window")]
fn write_screenshot(
    renderer: &SharedWgpuRenderer,
    world: &World,
    width: u32,
    height: u32,
    render_width: Option<u32>,
    render_height: Option<u32>,
    out_path: &Path,
) -> Result<(), String> {
    let req = RenderFrameRequest {
        width: Some(width.max(64)),
        height: Some(height.max(64)),
        render_width,
        render_height,
        ..Default::default()
    };
    let frame = renderer.render_png(world, &req)?;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    fs::write(out_path, &frame.png_bytes)
        .map_err(|e| format!("failed to write screenshot {}: {e}", out_path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_override_flags_parse_cleanly() {
        assert_eq!(
            parse_graphics_preset("medium").unwrap(),
            GraphicsQualityPreset::Medium
        );
        assert!(parse_graphics_preset("custom").is_err());
        assert_eq!(
            parse_ray_tracing_mode("path_tracing").unwrap(),
            RayTracingMode::PathTracing
        );
        assert!(parse_ray_tracing_mode("invalid").is_err());
    }

    #[cfg(feature = "window")]
    #[test]
    fn scene_preserving_defaults_disable_dof() {
        let defaults = scene_preserving_graphics_defaults();
        assert!(!defaults.dof);
    }

    #[cfg(feature = "window")]
    #[test]
    fn scene_first_cli_resolution_and_standard_profile_clamp() {
        let hd_scene = parse_scene_json(
            r#"{
                "schemaVersion": 1,
                "meta": {
                    "name": "hd_scene",
                    "space": "3d",
                    "environment": {
                        "dxr": { "enabled": true, "mode": "rtx_lighting" },
                        "clouds": { "enabled": true },
                        "ocean": { "enabled": true },
                        "postFx": {
                            "bloom": { "enabled": true },
                            "ssao": { "enabled": true },
                            "ssr": { "enabled": true },
                            "dof": { "enabled": false }
                        }
                    }
                },
                "entities": []
            }"#,
        )
        .expect("valid HD scene");

        let hd_base = graphics_settings_from_scene_with_profile(&hd_scene, Some("hd"));
        assert_eq!(hd_base.ray_tracing, RayTracingMode::RtxLighting);
        assert!(!hd_base.dof);
        assert!(hd_base.ssr);
        assert!(hd_base.bloom);
        assert!(hd_base.volumetric_clouds);
        assert!(hd_base.ocean);

        let rt_off =
            resolve_graphics_override(Some(hd_base.clone()), None, Some(RayTracingMode::Off), None)
                .expect("rt off override should be produced");
        assert_eq!(rt_off.ray_tracing, RayTracingMode::Off);
        assert!(!rt_off.dof);
        assert!(rt_off.ssr);
        assert!(rt_off.bloom);
        assert!(rt_off.ocean);

        let med = resolve_graphics_override(
            Some(hd_base),
            Some(GraphicsQualityPreset::Medium),
            None,
            None,
        )
        .expect("medium preset override should be produced");
        assert_eq!(med.quality_preset, GraphicsQualityPreset::Medium);
        assert_eq!(med.ray_tracing, RayTracingMode::Off);
        assert!(!med.ssr);
        assert!(!med.volumetric_clouds);
        assert!(!med.dof);

        let mut clamped = GraphicsSettings::from_preset(GraphicsQualityPreset::Ultra);
        clamp_graphics_for_render_profile(&mut clamped, Some("standard"));
        assert_eq!(clamped.ray_tracing, RayTracingMode::Off);
        assert!(!clamped.ssr);
        assert!(!clamped.ssao);
        assert!(!clamped.bloom);
        assert!(!clamped.dof);
        assert!(!clamped.volumetric_clouds);
        assert!(!clamped.ocean);
        assert!(!clamped.motion_blur);

        let std_scene_gfx = graphics_settings_from_scene_with_profile(&hd_scene, Some("standard"));
        assert_eq!(std_scene_gfx.ray_tracing, RayTracingMode::Off);
        assert!(!std_scene_gfx.ssr);
        assert!(!std_scene_gfx.ssao);
    }

    #[test]
    fn window_mode_and_render_resolution_cli_validation() {
        assert_eq!(parse_window_mode("windowed").unwrap(), WindowMode::Windowed);
        assert_eq!(
            parse_window_mode("borderless_fullscreen").unwrap(),
            WindowMode::WindowedFullscreen
        );
        assert_eq!(
            parse_window_mode("windowed_fullscreen").unwrap(),
            WindowMode::WindowedFullscreen
        );
        assert_eq!(
            parse_window_mode("fullscreen").unwrap(),
            WindowMode::Fullscreen
        );
        assert!(parse_window_mode("bogus").is_err());

        assert_eq!(validate_render_resolution_pair(None, None).unwrap(), None);
        assert_eq!(
            validate_render_resolution_pair(Some(1280), Some(720)).unwrap(),
            Some((1280, 720))
        );
        assert!(validate_render_resolution_pair(Some(1280), None).is_err());
        assert!(validate_render_resolution_pair(None, Some(720)).is_err());
        assert!(validate_render_resolution_pair(Some(32), Some(720)).is_err());
        assert!(validate_render_resolution_pair(Some(7681), Some(720)).is_err());
        assert!(validate_render_resolution_pair(Some(1280), Some(32)).is_err());
        assert!(validate_render_resolution_pair(Some(1280), Some(4321)).is_err());

        let parsed = Cli::try_parse_from(["zulvox-player", "--project", "./demo", "--window"])
            .expect("parse player CLI");
        assert_eq!(parsed.width, None);
        assert_eq!(parsed.height, None);
        assert_eq!(parsed.window_mode, None);
        assert_eq!(parsed.resizable, None);
        assert_eq!(parsed.render_width, None);
        assert_eq!(parsed.render_height, None);
    }

    #[test]
    fn scene_override_rejects_traversal_and_absolute_paths() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-player-scene-sec-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        std::fs::create_dir_all(dir.join("selftest")).unwrap();
        let generated = zulvox_contract::generate_template(
            zulvox_contract::ProjectTemplate::TwoDEmpty,
            "PlayerSec",
        );
        std::fs::write(
            dir.join("zulvox.project.json"),
            serde_json::to_string_pretty(&generated.manifest).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join(&generated.scene_path),
            generated.scene.to_canonical_json().unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("selftest/bad_scene.json"),
            r#"{ "selfTest": 1, "scene": "../outside.scene.json", "steps": [{ "frames": 1 }] }"#,
        )
        .unwrap();

        for bad in [
            "../outside.scene.json",
            "/abs/scene.scene.json",
            "C:\\abs\\scene.scene.json",
            "",
            ".",
        ] {
            assert!(
                resolve_safe_scene_override(&dir, bad).is_err(),
                "expected resolve_safe_scene_override to reject '{bad}'"
            );
        }
        assert!(resolve_safe_scene_override(&dir, "scenes/main.scene.json").is_ok());

        for argv in [
            vec![
                "zulvox-player",
                "--project",
                dir.to_str().unwrap(),
                "--scene",
                "../outside.scene.json",
                "--frames",
                "1",
            ],
            vec![
                "zulvox-player",
                "--project",
                dir.to_str().unwrap(),
                "--scene",
                "/abs/scene.scene.json",
                "--frames",
                "1",
            ],
            vec![
                "zulvox-player",
                "--project",
                dir.to_str().unwrap(),
                "--scene",
                "C:\\abs\\scene.scene.json",
                "--frames",
                "1",
            ],
            vec![
                "zulvox-player",
                "--project",
                dir.to_str().unwrap(),
                "--self-test",
                "bad_scene",
            ],
        ] {
            let cli = Cli::try_parse_from(argv).expect("parse player cli");
            assert!(
                run(cli).is_err(),
                "expected zulvox-player run() to reject unsafe scene override"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn player_storage_isolates_app_ids_and_migrates_legacy_safely() {
        let base = std::env::temp_dir().join(format!(
            "zulvox-player-storage-unit-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pak_cache = base.join("pak-cache").join("deadbeef00112233");
        let user_base = base.join("user-data");
        std::fs::create_dir_all(pak_cache.join(".zulvox").join("saves")).unwrap();

        let mut gen_default = zulvox_contract::generate_template(
            zulvox_contract::ProjectTemplate::TwoDEmpty,
            "Shared Name",
        );
        gen_default.manifest.application.id =
            zulvox_contract::storage::DEFAULT_APPLICATION_ID.to_string();
        gen_default.manifest.application.display_name = "Shared Name".to_string();
        let default_paths = resolve_player_storage(
            &gen_default.manifest,
            &pak_cache,
            Some(&pak_cache),
            None,
            Some(&user_base),
            false,
        )
        .expect("default app id resolves");
        assert!(default_paths.is_default_app_id);
        assert!(default_paths.app_id_warning.is_some());
        assert!(!default_paths.user_data_dir.exists());

        // Seed legacy settings in pak_cache root and legacy save in pak_cache/.zulvox/saves.
        #[cfg(feature = "window")]
        let legacy_settings_json = serde_json::to_string(&SettingsDocument {
            width: 1600,
            height: 900,
            ..SettingsDocument::default()
        })
        .unwrap();
        #[cfg(not(feature = "window"))]
        let legacy_settings_json =
            r#"{"schemaVersion":1,"audioMaster":1.0,"audioMuted":false,"width":1600,"height":900}"#
                .to_string();
        std::fs::write(pak_cache.join("settings.json"), &legacy_settings_json).unwrap();
        std::fs::write(
            pak_cache.join(".zulvox").join("saves").join("slot_1.save.json"),
            r#"{"schemaVersion":1,"slot":"slot_1","scene":"main","tick":42,"seed":1,"timestampUnixS":1,"goalsReached":[],"data":{},"checksum":""}"#,
        )
        .unwrap();

        let mut gen_alpha = gen_default.clone();
        gen_alpha.manifest.application.id = "com.zulvox.unit.alpha".to_string();
        let mut gen_beta = gen_default;
        gen_beta.manifest.application.id = "com.zulvox.unit.beta".to_string();

        let alpha_paths = resolve_player_storage(
            &gen_alpha.manifest,
            &pak_cache,
            Some(&pak_cache),
            Some("p1"),
            Some(&user_base),
            true,
        )
        .expect("alpha storage resolves");
        assert!(!alpha_paths.is_default_app_id);
        assert!(alpha_paths.app_id_warning.is_none());
        assert_ne!(alpha_paths.user_data_dir, pak_cache);
        assert!(alpha_paths.settings_path().is_file());
        assert!(alpha_paths.save_slot_path("slot_1").unwrap().is_file());
        // Originals preserved untouched.
        assert!(pak_cache.join("settings.json").is_file());
        assert!(
            pak_cache
                .join(".zulvox")
                .join("saves")
                .join("slot_1.save.json")
                .is_file()
        );

        let beta_paths = resolve_player_storage(
            &gen_beta.manifest,
            &pak_cache,
            Some(&pak_cache),
            Some("p1"),
            Some(&user_base),
            false,
        )
        .expect("beta storage resolves");
        assert_ne!(alpha_paths.user_data_dir, beta_paths.user_data_dir);

        // User edits settings in durable storage; re-running migration does not clobber it.
        #[cfg(feature = "window")]
        {
            let (migrated_settings, migrated_present) = load_player_settings(&alpha_paths);
            assert!(migrated_present);
            assert_eq!(migrated_settings.width, 1600);
            assert_eq!(migrated_settings.height, 900);
            let mut updated = migrated_settings;
            updated.width = 1920;
            updated.height = 1080;
            save_player_settings(&alpha_paths, &updated).expect("save user settings");
            let _ = resolve_player_storage(
                &gen_alpha.manifest,
                &pak_cache,
                Some(&pak_cache),
                Some("p1"),
                Some(&user_base),
                true,
            )
            .expect("second migration run succeeds");
            let (reloaded, present) = load_player_settings(&alpha_paths);
            assert!(present);
            assert_eq!(reloaded.width, 1920);
            assert_eq!(reloaded.height, 1080);
            // Pak cache settings.json stayed at legacy 1600x900 untouched.
            let pak_raw = std::fs::read_to_string(pak_cache.join("settings.json")).unwrap();
            assert!(pak_raw.contains("1600"));
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn build_player_world_title_to_solve_initializes_scripts_across_transition() {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let temp_user = std::env::temp_dir().join(format!(
            "zulvox-player-title-unit-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        for (game_dir, play_btn) in [
            ("games/aether-observatory-3d", "btn_play"),
            ("games/verdant-spire-2d", "btn_play2"),
        ] {
            let project_root = workspace_root.join(game_dir);
            let (manifest, _) = load_manifest(&project_root).expect("load game manifest");
            let title_path = project_root.join("scenes/title.scene.json");
            let title_scene =
                parse_scene_json(&std::fs::read_to_string(&title_path).unwrap()).unwrap();
            assert!(
                !title_scene
                    .entities
                    .iter()
                    .any(|e| e.components.contains_key("script")),
                "{game_dir} title scene should be scriptless to exercise S1"
            );

            let (_, mut solve_scenario) =
                load_scenario("solve", Some(&project_root)).expect("load solve scenario");
            let mut steps = vec![zulvox_playtest::selftest::SelfTestStep::UiClick(
                zulvox_playtest::selftest::UiClickStep {
                    ui_click: play_btn.to_string(),
                    width: None,
                    height: None,
                    frames: 2,
                },
            )];
            steps.extend(solve_scenario.steps);
            solve_scenario.steps = steps;
            solve_scenario.max_frames += 10;

            let storage_paths = resolve_player_storage(
                &manifest,
                &project_root,
                None,
                None,
                Some(&temp_user),
                false,
            )
            .expect("resolve storage");
            let (mut world, content_report) = build_player_world(
                title_scene,
                &manifest,
                &project_root,
                "scenes/title.scene.json".to_string(),
                storage_paths.clone(),
                false,
                0,
                Some(&solve_scenario),
            )
            .expect("build player world");
            assert!(content_report.scenes_loaded >= 2);
            assert!(!world.needs_scripts());

            let report = execute_self_test(
                &mut world,
                format!("{game_dir}-title-solve"),
                &solve_scenario,
            );
            assert!(
                report.ok,
                "expected {game_dir} title -> {play_btn} -> solve to pass, failures: {:?}",
                report.failures
            );
            assert_eq!(report.unexecuted_steps, 0);
            assert_eq!(report.script_errors, 0);
            assert!(!storage_paths.user_data_dir.exists());
        }

        let _ = std::fs::remove_dir_all(&temp_user);
    }
}
