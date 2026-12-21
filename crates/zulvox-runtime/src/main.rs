mod selftest;

use std::fs;
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use tokio::sync::Mutex;
use zulvox_contract::{
    ProjectManifest, ProjectTemplate, generate_template, parse_manifest_json, parse_scene_json,
    render_for_ai_markdown,
};
use zulvox_critic::validate_scene_json;
use zulvox_query::{QueryServerConfig, SessionKind, start_query_server};
use zulvox_script::{QuickJsScriptEngine, ScriptConfig, typecheck_project};
use zulvox_sim::{ReplayFile, World, verify_replay_world};

#[derive(Parser)]
#[command(
    name = "zulvox",
    version,
    about = "Zulvox AI-first 3D + 2D game engine CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Manage Zulvox projects.
    Project {
        #[command(subcommand)]
        action: ProjectCommands,
    },
    /// Validate a project folder, manifest, or scene file against the canonical contract.
    Validate {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Validate a project, scene, and strict TypeScript scripts against @zulvox/api.
    Build {
        path: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        require_tsc: bool,
    },
    /// Generate docs/for-ai/zulvox-for-ai.md directly from zulvox-contract metadata.
    Docgen {
        #[arg(long, default_value = "docs/for-ai/zulvox-for-ai.md")]
        out: PathBuf,
    },
    /// Run a project or scene headlessly, serve the loopback Query API, or execute a self-test.
    Run {
        /// Project directory, zulvox.project.json, or *.scene.json path.
        path: PathBuf,
        /// Optional explicit project root for resolving scripts when `path` is a revision snapshot scene.
        #[arg(long)]
        project_root: Option<PathBuf>,
        /// Run with no window/GPU (required in M1/M2).
        #[arg(long, default_value_t = true)]
        headless: bool,
        /// Start the loopback HTTP/WS Query API server.
        #[arg(long)]
        serve: bool,
        /// Port for the Query API server (0 = ephemeral OS port).
        #[arg(long, default_value_t = 7700)]
        port: u16,
        /// Deterministic world seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Optional fixed tick count to advance before exiting (when not --serve).
        #[arg(long)]
        frames: Option<u64>,
        /// Optional output path for a deterministic `.zreplay.json` input & digest log.
        #[arg(long)]
        save_replay: Option<PathBuf>,
        /// Managed session ID (used by zulvox-mcp workers).
        #[arg(long)]
        session_id: Option<String>,
        /// Managed session kind (`standalone` or `test`).
        #[arg(long, default_value = "standalone")]
        session_kind: String,
        /// Exit cleanly when stdin reaches EOF (prevents orphan workers on Windows).
        #[arg(long)]
        parent_pipe: bool,
        /// Run a deterministic self-test scenario (`smoke`, name under `selftest/`, or path).
        #[arg(long)]
        self_test: Option<String>,
        /// Optional output JSON file path for `--self-test`.
        #[arg(long)]
        self_test_out: Option<PathBuf>,
    },
    /// Verify a `.zreplay.json` recording against a project or scene.
    Replay {
        #[command(subcommand)]
        action: ReplayCommands,
    },
}

#[derive(Subcommand)]
enum ProjectCommands {
    Init {
        dir: PathBuf,
        #[arg(long, default_value = "3d-starter")]
        template: String,
        #[arg(long)]
        name: Option<String>,
    },
}

#[derive(Subcommand)]
enum ReplayCommands {
    /// Replay recorded inputs and verify every per-second StateDigest checkpoint.
    Verify { target: PathBuf, replay: PathBuf },
}

fn main() -> ExitCode {
    // Strictly send all logs to stderr so stdout remains clean for `zulvox-ready` handshakes.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("error: failed to create async runtime: {e}");
            return ExitCode::from(2);
        }
    };

    match rt.block_on(dispatch(cli)) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

async fn dispatch(cli: Cli) -> Result<ExitCode, String> {
    match cli.command {
        Commands::Project {
            action:
                ProjectCommands::Init {
                    dir,
                    template,
                    name,
                },
        } => cmd_project_init(&dir, &template, name.as_deref()),
        Commands::Validate { path, json } => cmd_validate(&path, json),
        Commands::Build {
            path,
            json,
            require_tsc,
        } => cmd_build(&path, json, require_tsc),
        Commands::Docgen { out } => cmd_docgen(&out),
        Commands::Run {
            path,
            project_root,
            headless: _,
            serve,
            port,
            seed,
            frames,
            save_replay,
            session_id,
            session_kind,
            parent_pipe,
            self_test,
            self_test_out,
        } => {
            cmd_run(
                &path,
                project_root.as_deref(),
                serve,
                port,
                seed,
                frames,
                save_replay.as_deref(),
                session_id,
                &session_kind,
                parent_pipe,
                self_test.as_deref(),
                self_test_out.as_deref(),
            )
            .await
        }
        Commands::Replay {
            action: ReplayCommands::Verify { target, replay },
        } => cmd_replay_verify(&target, &replay),
    }
}

fn cmd_project_init(dir: &Path, template: &str, name: Option<&str>) -> Result<ExitCode, String> {
    let tpl = ProjectTemplate::parse(template).ok_or_else(|| {
        format!(
            "unknown template '{template}'; expected one of: {}",
            ProjectTemplate::all().join(", ")
        )
    })?;

    let display_name = name
        .map(ToOwned::to_owned)
        .or_else(|| {
            dir.file_name()
                .and_then(|s| s.to_str())
                .map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| "Zulvox Game".to_string());

    let generated = generate_template(tpl, &display_name);
    let scene_full = dir.join(&generated.scene_path);
    if let Some(parent) = scene_full.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }

    let manifest_path = dir.join("zulvox.project.json");
    let manifest_json = serde_json::to_string_pretty(&generated.manifest)
        .map_err(|e| format!("failed to serialize manifest: {e}"))?;
    let scene_json = generated
        .scene
        .to_canonical_json()
        .map_err(|e| format!("failed to serialize scene: {e}"))?;

    fs::write(&scene_full, format!("{scene_json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", scene_full.display()))?;
    fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", manifest_path.display()))?;

    println!(
        "Initialized Zulvox project '{}' ({}) at {}",
        display_name,
        tpl.as_str(),
        dir.display()
    );
    Ok(ExitCode::SUCCESS)
}

fn resolve_target(
    path: &Path,
) -> Result<(Option<PathBuf>, Option<ProjectManifest>, PathBuf), String> {
    if path.is_dir() {
        let manifest_path = path.join("zulvox.project.json");
        if manifest_path.is_file() {
            let raw = fs::read_to_string(&manifest_path)
                .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
            let manifest = parse_manifest_json(&raw)
                .map_err(|e| format!("invalid manifest {}: {e}", manifest_path.display()))?;
            let scene_path = path.join(&manifest.startup_scene);
            return Ok((Some(path.to_path_buf()), Some(manifest), scene_path));
        }
        return Err(format!(
            "no zulvox.project.json found in {}",
            path.display()
        ));
    }

    if path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n == "zulvox.project.json")
    {
        let root = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let manifest = parse_manifest_json(&raw)
            .map_err(|e| format!("invalid manifest {}: {e}", path.display()))?;
        let scene_path = root.join(&manifest.startup_scene);
        return Ok((Some(root.to_path_buf()), Some(manifest), scene_path));
    }

    Ok((None, None, path.to_path_buf()))
}

fn cmd_validate(path: &Path, json: bool) -> Result<ExitCode, String> {
    let (project_root, manifest, scene_path) = resolve_target(path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let report = validate_scene_json(&raw, project_root.as_deref(), manifest.as_ref());

    if json {
        let out = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize report: {e}"))?;
        println!("{out}");
    } else if report.ok {
        println!(
            "OK: {} (0 errors, {} warnings)",
            scene_path.display(),
            report.warnings
        );
        for f in &report.findings {
            println!("  [{:?}] {}", f.severity, f.message);
        }
    } else {
        println!(
            "FAIL: {} ({} errors, {} warnings)",
            scene_path.display(),
            report.errors,
            report.warnings
        );
        for f in &report.findings {
            println!(
                "  [{:?}] {} — Fix: {}",
                f.severity, f.message, f.remediation
            );
        }
    }

    if report.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn cmd_build(path: &Path, json: bool, require_tsc: bool) -> Result<ExitCode, String> {
    let (project_root, manifest, scene_path) = resolve_target(path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let validation = validate_scene_json(&raw, project_root.as_deref(), manifest.as_ref());
    let root = project_root
        .or_else(|| scene_path.parent().map(ToOwned::to_owned))
        .unwrap_or_else(|| PathBuf::from("."));
    let typecheck = typecheck_project(&root, require_tsc);
    let ok = validation.ok && typecheck.ok;

    if json {
        let out = serde_json::json!({
            "ok": ok,
            "validation": validation,
            "typecheck": typecheck,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
        );
    } else if ok {
        println!(
            "BUILD OK: {} (scripts checked: {}, engine: {})",
            root.display(),
            typecheck.files_checked.len(),
            typecheck.engine
        );
    } else {
        println!(
            "BUILD FAIL: {} (validation errors: {}, script diagnostics: {}, engine: {})",
            root.display(),
            validation.errors,
            typecheck.diagnostics.len(),
            typecheck.engine
        );
        for f in &validation.findings {
            println!("  [scene/{:?}] {}", f.severity, f.message);
        }
        for d in &typecheck.diagnostics {
            println!(
                "  [script/{}] {}:{}:{} {} {}",
                d.severity, d.file, d.line, d.col, d.code, d.message
            );
        }
    }

    if ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn cmd_docgen(out: &Path) -> Result<ExitCode, String> {
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let md = render_for_ai_markdown();
    fs::write(out, md).map_err(|e| format!("failed to write {}: {e}", out.display()))?;
    println!("Generated {}", out.display());
    Ok(ExitCode::SUCCESS)
}

fn detect_project_root(
    explicit: Option<&Path>,
    resolved: Option<PathBuf>,
    scene_path: &Path,
) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if resolved.is_some() {
        return resolved;
    }
    for anc in scene_path.ancestors().skip(1) {
        if anc.join("zulvox.project.json").is_file() {
            return Some(anc.to_path_buf());
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    path: &Path,
    explicit_project_root: Option<&Path>,
    serve: bool,
    port: u16,
    seed: u64,
    frames: Option<u64>,
    save_replay: Option<&Path>,
    session_id: Option<String>,
    session_kind: &str,
    parent_pipe: bool,
    self_test: Option<&str>,
    self_test_out: Option<&Path>,
) -> Result<ExitCode, String> {
    let (resolved_root, manifest, scene_path) = resolve_target(path)?;
    let project_root = detect_project_root(explicit_project_root, resolved_root, &scene_path);
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let scene_name = scene.meta.name.clone();
    let has_scripts = scene
        .entities
        .iter()
        .any(|e| e.components.contains_key("script"));

    let mut world = World::from_scene(scene, manifest.as_ref(), seed);
    if has_scripts || serve {
        let engine = QuickJsScriptEngine::new(project_root.clone(), ScriptConfig::default())?;
        world.attach_script_engine(Box::new(engine))?;
    }
    if save_replay.is_some() {
        world.enable_recording(true);
    }

    // Mode 1: Deterministic self-test scenario runner
    if let Some(scenario_arg) = self_test {
        let (sc_name, scenario) = selftest::load_scenario(scenario_arg, project_root.as_deref())?;
        let report = selftest::execute_self_test(&mut world, sc_name, &scenario);
        let report_json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize self-test report: {e}"))?;
        if let Some(out_path) = self_test_out {
            if let Some(p) = out_path.parent()
                && !p.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(p);
            }
            fs::write(out_path, format!("{report_json}\n"))
                .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
        }
        if let Some(rpath) = save_replay {
            save_replay_file(&world, &scene_name, rpath)?;
        }
        println!(
            "zulvox-self-test {}",
            serde_json::to_string(&report).expect("self-test report serializes")
        );
        return if report.ok {
            Ok(ExitCode::SUCCESS)
        } else {
            Ok(ExitCode::from(1))
        };
    }

    // Mode 2: Headless serving Query API worker
    if serve {
        let kind = match session_kind {
            "test" => SessionKind::Test,
            "standalone" => SessionKind::Standalone,
            other => {
                return Err(format!(
                    "unknown --session-kind '{other}' (expected 'standalone' or 'test')"
                ));
            }
        };
        let cfg = QueryServerConfig {
            bind_ip: IpAddr::from([127, 0, 0, 1]),
            port,
            session_id: session_id.unwrap_or_else(|| format!("ses_{}", seed)),
            kind,
            nonce: None,
            print_ready_line: true,
        };
        let shared = Arc::new(Mutex::new(world));
        let server = start_query_server(shared.clone(), cfg)
            .await
            .map_err(|e| format!("failed to start Query API: {e}"))?;

        if parent_pipe {
            let tx = server.state.shutdown_tx.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 64];
                let mut stdin = std::io::stdin();
                loop {
                    match stdin.read(&mut buf) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(true);
                            break;
                        }
                        Ok(_) => {}
                    }
                }
            });
        }

        server.wait().await;
        if let Some(rpath) = save_replay {
            let w = shared.lock().await;
            save_replay_file(&w, &scene_name, rpath)?;
        }
        return Ok(ExitCode::SUCCESS);
    }

    // Mode 3: Batch headless ticks
    let count = frames.unwrap_or(60);
    world.step_n(count);
    if let Some(rpath) = save_replay {
        save_replay_file(&world, &scene_name, rpath)?;
    }
    let summary = serde_json::json!({
        "summary": world.summary(),
        "digest": world.digest(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("summary serializes")
    );
    Ok(ExitCode::SUCCESS)
}

fn save_replay_file(world: &World, scene_name: &str, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let replay = world.export_replay(scene_name);
    let json = serde_json::to_string_pretty(&replay)
        .map_err(|e| format!("failed to serialize replay: {e}"))?;
    fs::write(path, format!("{json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn cmd_replay_verify(target: &Path, replay_path: &Path) -> Result<ExitCode, String> {
    let (resolved_root, manifest, scene_path) = resolve_target(target)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let raw_scene = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let mut scene = parse_scene_json(&raw_scene)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let raw_replay = fs::read_to_string(replay_path)
        .map_err(|e| format!("failed to read replay {}: {e}", replay_path.display()))?;
    let replay: ReplayFile = serde_json::from_str(&raw_replay)
        .map_err(|e| format!("invalid replay {}: {e}", replay_path.display()))?;

    scene.meta.tick_rate = Some(replay.tick_rate);
    let has_scripts = scene
        .entities
        .iter()
        .any(|e| e.components.contains_key("script"));
    let mut world = World::from_scene(scene, manifest.as_ref(), replay.seed);
    if has_scripts {
        let engine = QuickJsScriptEngine::new(project_root, ScriptConfig::default())?;
        world.attach_script_engine(Box::new(engine))?;
    }
    let result = verify_replay_world(&mut world, &replay);
    println!(
        "{}",
        serde_json::to_string_pretty(&result).expect("replay result serializes")
    );
    if result.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}
