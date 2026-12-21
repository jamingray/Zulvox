use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use zulvox_contract::{
    ProjectManifest, ProjectTemplate, generate_template, parse_manifest_json,
    render_for_ai_markdown,
};
use zulvox_critic::validate_scene_json;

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
        /// Project directory, zulvox.project.json, or *.scene.json path.
        path: PathBuf,
        /// Output machine-readable JSON report.
        #[arg(long)]
        json: bool,
    },
    /// Generate docs/for-ai/zulvox-for-ai.md directly from zulvox-contract metadata.
    Docgen {
        /// Output Markdown path.
        #[arg(long, default_value = "docs/for-ai/zulvox-for-ai.md")]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum ProjectCommands {
    /// Create a new Zulvox project from a starter template.
    Init {
        /// Destination folder.
        dir: PathBuf,
        /// Template name (3d-starter, 2d-starter, 3d-empty, 2d-empty).
        #[arg(long, default_value = "3d-starter")]
        template: String,
        /// Optional display name (defaults to directory name).
        #[arg(long)]
        name: Option<String>,
    },
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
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
        Commands::Docgen { out } => cmd_docgen(&out),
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

fn resolve_validate_target(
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
    let (project_root, manifest, scene_path) = resolve_validate_target(path)?;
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
