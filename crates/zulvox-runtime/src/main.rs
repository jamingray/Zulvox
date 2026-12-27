use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use tokio::sync::Mutex;
use zulvox_anim::{RiggedCharacterSpec, write_rigged_character_glb};
use zulvox_audio::{
    SynthSpec, inspect_audio_file, list_presets, preset_spec, synthesize_to_wav_file,
};
use zulvox_contract::storage::{DEFAULT_APPLICATION_ID, StoragePaths};
use zulvox_contract::{
    AssetGenKind, AssetGenRequest, ContractFreezeSnapshot, ExtendedContractFreezeSnapshot,
    GraphicsQualityPreset, GraphicsSettings, LowLatencyMode, PresentMode, ProjectManifest,
    ProjectTemplate, RayTracingMode, SaveSlotDocument, SceneSpace, ShadowQuality,
    SplitScreenConfig, SplitScreenLayout, UpscalerMode, UpscalerQuality, WindowMode,
    build_contract_freeze_snapshot, build_extended_contract_freeze_snapshot, default_input_map_2d,
    default_input_map_3d, generate_template, list_shader_templates, parse_manifest_json,
    parse_scene_json, render_for_ai_markdown,
};
use zulvox_critic::{
    Finding, resolve_ui_validation_config, validate_scene_json, validate_scene_ui_with_project,
    validate_wgsl_source,
};
use zulvox_export::{
    ExportConfig, ExportProfile, ExportTarget, SigningConfig, default_benchmark_cases,
    execute_signing_plan, export_project, probe_signing_tools, run_export_matrix,
    validate_project_tree, verify_export_target, verify_release_checksums,
};
use zulvox_net::{
    CoordinatorState, NetSimConfig, PlayerFrameInput, RuntimeTier, SessionCoordinator,
    SessionCoordinatorConfig, run_net_simulation, run_udp_loopback_verification,
};
use zulvox_playtest::selftest::{execute_self_test, load_scenario, seed_world_from_scenario};
use zulvox_playtest::{PlaytestConfig, measure_character_feel, run_playtest};
use zulvox_procgen::{
    MeshGenSpec, RoomGenSpec, TextureGenSpec, generate_room, list_mesh_kinds, list_texture_kinds,
    write_mesh_glb, write_texture_png,
};
use zulvox_profiler::{ProfileSummary, diff_profiles};
use zulvox_query::{
    QueryServerConfig, RenderBackend, RenderFrameRequest, SessionKind, start_query_server,
};
use zulvox_render::{
    NetWindowConfig, NetWindowMode, SharedWgpuRenderer, WgpuRenderer, WindowRunOptions,
    build_settings_overlay_doc, graphics_settings_from_scene_with_profile,
    resolve_initial_overlay_state, run_play_window, window::load_window_settings_with_presence,
};
use zulvox_script::{QuickJsScriptEngineFactory, ScriptConfig, typecheck_project};
use zulvox_sim::{
    ContentLoadReport, ReplayFile, ReplayVerifyResult, ReplayVerifyStatus, SessionBuildConfig,
    World, build_session_world, verify_replay_world,
};
use zulvox_ui::{DEFAULT_VIEWPORTS, audit_ui_layout, compile_tsx_ui, parse_hex_rgba};
use zulvox_workspace::{Workspace, start_workspace_service};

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
    Run(Box<RunArgs>),
    /// Verify a `.zreplay.json` recording against a project or scene.
    Replay {
        #[command(subcommand)]
        action: ReplayCommands,
    },
    /// Audit a scene's declarative UI tree across default viewports (plus an optional custom viewport).
    UiCheck {
        path: PathBuf,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
    },
    /// Run automated deterministic headless playtesting against a project or scene.
    Playtest {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 900)]
        max_ticks: u64,
        #[arg(long)]
        json: bool,
    },
    /// Probe deterministic character-feel metrics (jump height, airtime, accel, stopping, reversal).
    Feel {
        path: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Compute a deterministic A* navigation path on the scene's nav grid.
    NavPath(Box<NavPathArgs>),
    /// Synthesize a deterministic procedural WAV sound effect and print its SynthReport JSON.
    Synth(Box<SynthArgs>),
    /// Generate deterministic procedural meshes (.glb), rigged characters (.glb), textures (.png), or room layouts (.json).
    Procgen {
        #[command(subcommand)]
        action: ProcgenCommands,
    },
    /// Run the shared loopback Workspace Service daemon (`.zulvox/service.json`).
    Workspace {
        #[command(subcommand)]
        action: WorkspaceCommands,
    },
    /// Compile and optionally audit declarative `@zulvox/ui` TSX/CSS HUD documents.
    Ui {
        #[command(subcommand)]
        action: UiCommands,
    },
    /// Launch the native `zulvox-editor` GUI on a project directory.
    Edit(Box<EditArgs>),
    /// Profile deterministic simulation ticks and optionally diagnose spikes or export a Chrome Trace.
    Profile(Box<ProfileArgs>),
    /// Compare two saved `ProfileSummary` JSON files for performance regressions or improvements.
    ProfileDiff(Box<ProfileDiffArgs>),
    /// Validate custom sandboxed WGSL surface shaders and list built-in templates.
    Shader {
        #[command(subcommand)]
        action: ShaderCommands,
    },
    /// List and instantiate reusable project prefabs (`prefabs/**/*.prefab.json`).
    Prefab {
        #[command(subcommand)]
        action: PrefabCommands,
    },
    /// Audit localized string catalogs (`strings/<locale>.strings.json`).
    Strings {
        #[command(subcommand)]
        action: StringsCommands,
    },
    /// Inspect persistent save slot files and verify their SHA-256 tamper checksums.
    Save {
        #[command(subcommand)]
        action: SaveCommands,
    },
    /// Export a Zulvox project into a standalone Windows, Linux, or Web/WASM bundle.
    Export(Box<ExportArgs>),
    /// Verify a standalone exported executable, `.zpak` archive, or Web/macOS/Android/iOS bundle directory.
    ExportVerify(Box<ExportVerifyArgs>),
    /// Probe signing toolchains, generate dry-run signing/notarization plans, or verify release checksums.
    ExportSign(Box<ExportSignArgs>),
    /// Run standalone export and verification across the M1-M7 benchmark matrix.
    ExportMatrix(Box<ExportMatrixArgs>),
    /// Emit or verify the deterministic v1.0.0 canonical contract freeze snapshot.
    ContractFreeze(Box<ContractFreezeArgs>),
    /// Run the unified workspace release qualification gate (X1-X3).
    ReleaseGate(Box<ReleaseGateArgs>),
    /// Inspect configured asset-generation hooks and invoke local or opt-in external generators.
    Assets {
        #[command(subcommand)]
        action: AssetsCommands,
    },
    /// Probe and report GPU adapter, DXR 1.1 inline RT, and Streamline/DLSS capabilities.
    GraphicsInfo {
        /// Emit pretty-printed GraphicsCapabilities JSON to stdout.
        #[arg(long)]
        json: bool,
    },
    /// Deterministic rollback networking verification (`sim` fault injection or live UDP `loopback`).
    Net {
        #[command(subcommand)]
        action: NetCommands,
    },
}

#[derive(Subcommand)]
enum NetCommands {
    /// Run a headless multi-peer rollback simulation under latency, jitter, packet loss, and reorder.
    Sim(Box<NetSimArgs>),
    /// Run a 2-peer real OS loopback UDP handshake and rollback convergence verification.
    Loopback(Box<NetLoopbackArgs>),
    /// Start the WebSocket room relay server (`/health`, `/ws/relay/{room}`) for browser/remote peers.
    Relay(Box<NetRelayArgs>),
    /// Run a live `SessionCoordinator` UDP peer (`host`, `join`, or `spectate`) against a project/scene (`N2`).
    Session(Box<NetSessionArgs>),
}

#[derive(clap::Args)]
struct NetSessionArgs {
    path: PathBuf,
    /// Session role (`host`, `join`, or `spectate`).
    #[arg(long, default_value = "host")]
    role: String,
    /// Local UDP bind address (defaults to `127.0.0.1:0` for join/spectate or `127.0.0.1:7800` for host).
    #[arg(long)]
    bind: Option<String>,
    /// Host UDP address to join when `--role join` or `--role spectate`.
    #[arg(long)]
    host_addr: Option<String>,
    /// Room code for the lobby.
    #[arg(long, default_value = "DEFAULT")]
    room: String,
    /// Local display name in the lobby.
    #[arg(long, default_value = "Player")]
    name: String,
    /// Maximum players (1..=4).
    #[arg(long, default_value_t = 2)]
    players: u8,
    /// Simulation ticks to run once playing/spectating begins.
    #[arg(long, default_value_t = 60)]
    ticks: u64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 2)]
    input_delay: u32,
    #[arg(long, default_value_t = 12)]
    max_rollback: u32,
    #[arg(long, default_value_t = 5000)]
    timeout_ms: u64,
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct NetRelayArgs {
    #[arg(long, default_value = "127.0.0.1")]
    bind: String,
    #[arg(long, default_value_t = 7802)]
    port: u16,
}

#[derive(clap::Args)]
struct NetSimArgs {
    path: PathBuf,
    #[arg(long, default_value_t = 2)]
    players: u8,
    #[arg(long, default_value_t = 180)]
    ticks: u64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 3)]
    latency: u64,
    #[arg(long, default_value_t = 1)]
    jitter: u64,
    #[arg(long, default_value_t = 10.0)]
    loss: f32,
    #[arg(long, default_value_t = 15.0)]
    reorder: f32,
    #[arg(long, default_value_t = 2)]
    input_delay: u32,
    #[arg(long, default_value_t = 12)]
    max_rollback: u32,
    #[arg(long, default_value_t = 30)]
    desync_interval: u64,
    #[arg(long)]
    inject_desync_tick: Option<u64>,
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct NetLoopbackArgs {
    path: PathBuf,
    #[arg(long, default_value_t = 120)]
    ticks: u64,
    #[arg(long, default_value_t = 7)]
    seed: u64,
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ContractFreezeArgs {
    /// Optional output path for writing canonical pretty JSON + trailing newline.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional existing freeze JSON file to compare against the current contract.
    #[arg(long)]
    check: Option<PathBuf>,
    /// Check or emit the extended freeze (14 frozen v3.4.0 schemas + AnimationGraphDocument & SequenceDocument).
    #[arg(long)]
    extended: bool,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ReleaseGateArgs {
    /// Output directory for packaged Windows & Web verification artifacts.
    #[arg(long, default_value = "target/release-gate")]
    out: PathBuf,
    /// Optional explicit path to `zulvox-player.exe`.
    #[arg(long)]
    player_bin: Option<PathBuf>,
    /// Skip headless Chrome/Edge browser-verify.mjs step.
    #[arg(long)]
    skip_browser: bool,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum AssetsCommands {
    /// Show the project's `.zulvox/asset-gen.json` hook configuration (disabled by default).
    Hooks {
        project: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Generate an asset via built-in `procgen-local` or an opted-in external provider.
    Generate(Box<AssetsGenerateArgs>),
    /// Probe native formats and optional external asset converters (`Blender`, `Assimp`, `FBX2glTF`).
    ImportProbe {
        #[arg(long)]
        json: bool,
    },
    /// Import an external mesh (`.glb`/`.gltf`/`.obj`/`.fbx`/`.blend`), audio (`.wav`/`.ogg`/`.mp3`), or texture.
    Import(Box<AssetsImportArgs>),
    /// Inspect a `.wav`, `.ogg`, or `.mp3` audio file and report format and signal metrics.
    AudioInfo {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Pack a PNG/JPEG/image texture into a mipmapped KTX2 container (RGBA8 or BC7 Mode-6).
    PackKtx2 {
        src: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Compress mip levels using BC7 Mode-6 blocks (`TEXTURE_COMPRESSION_BC` with CPU fallback).
        #[arg(long)]
        bc7: bool,
        /// Store as linear `UNORM` instead of `SRGB` (for normal/roughness/ORM maps).
        #[arg(long)]
        linear: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(clap::Args)]
struct AssetsImportArgs {
    /// Project directory containing `zulvox.project.json`.
    project: PathBuf,
    /// Path to external source file (`.obj`, `.fbx`, `.blend`, `.glb`, `.gltf`, `.ogg`, `.mp3`, `.wav`, `.png`, `.jpg`, `.hdr`).
    source: PathBuf,
    /// Optional project-relative output path (defaults to `assets/<stem>.glb` or `assets/<filename>`).
    #[arg(long)]
    out: Option<String>,
    /// Converter backend (`auto`, `native`, `blender`, `assimp`, `fbx2gltf`).
    #[arg(long, default_value = "auto")]
    backend: String,
    /// Uniform import scale factor for mesh conversion.
    #[arg(long, default_value_t = 1.0)]
    scale: f32,
    /// Shift imported mesh so minimum Y rests at `0.0`.
    #[arg(long)]
    ground: bool,
    /// Center imported mesh horizontally on X and Z.
    #[arg(long)]
    center: bool,
    /// Optional scene asset key to register in `scene.assets`.
    #[arg(long)]
    register_key: Option<String>,
    /// Optional target scene file when registering `--register-key`.
    #[arg(long)]
    scene: Option<String>,
    /// Timeout in seconds for external converter commands.
    #[arg(long, default_value_t = 120)]
    timeout: u64,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct AssetsGenerateArgs {
    /// Project directory containing `zulvox.project.json`.
    project: PathBuf,
    /// Asset kind (`mesh`, `texture`, `audio`, or `shader`).
    #[arg(long)]
    kind: String,
    /// Prompt describing the desired asset.
    #[arg(long)]
    prompt: String,
    /// Project-relative output path (cannot escape project or write inside `.zulvox/` or `.git/`).
    #[arg(long)]
    out: String,
    /// Optional provider ID (defaults to built-in `procgen-local`).
    #[arg(long)]
    provider: Option<String>,
    /// Optional style/preset/template hint.
    #[arg(long)]
    style: Option<String>,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ExportArgs {
    /// Project directory containing `zulvox.project.json`.
    project: PathBuf,
    /// Target platform (`windows`, `linux`, or `web`).
    #[arg(long)]
    target: String,
    /// Output directory for packaged standalone artifacts.
    #[arg(long)]
    out: PathBuf,
    /// Build profile for resolving native `zulvox-player` (`release` or `debug`).
    #[arg(long, default_value = "release")]
    profile: String,
    /// Optional explicit path to a prebuilt `zulvox-player` binary.
    #[arg(long)]
    player_bin: Option<PathBuf>,
    /// Require `tsc` during script typecheck preflight.
    #[arg(long)]
    require_tsc: bool,
    /// Skip preflight scene, UI, TypeScript, and strings checks.
    #[arg(long)]
    skip_validation: bool,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ExportVerifyArgs {
    /// Exported executable, `.zpak` archive, or Web bundle directory to verify.
    target_path: PathBuf,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ExportSignArgs {
    /// Exported artifact path or bundle directory (required unless `--probe` is set).
    path: Option<PathBuf>,
    /// Target platform (`windows`, `linux`, `macos`, `android`, `ios`, `web`).
    #[arg(long)]
    target: Option<String>,
    /// Public signing certificate identity / CN (never a private key).
    #[arg(long)]
    identity: Option<String>,
    /// Optional Android keystore path.
    #[arg(long)]
    keystore: Option<PathBuf>,
    /// Optional macOS entitlements.plist path.
    #[arg(long)]
    entitlements: Option<PathBuf>,
    /// Optional RFC 3161 HTTPS timestamp authority URL.
    #[arg(long)]
    timestamp_url: Option<String>,
    /// Optional Apple Team ID for notarization.
    #[arg(long)]
    apple_team_id: Option<String>,
    /// Execute signing commands instead of dry-run planning (default is dry-run).
    #[arg(long)]
    execute: bool,
    /// Probe host signing and mobile/Apple packaging toolchains.
    #[arg(long)]
    probe: bool,
    /// Verify `SHA256SUMS.txt` and optional Web `sri-manifest.json` in `path`.
    #[arg(long)]
    verify_checksums: bool,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ExportMatrixArgs {
    /// Output directory root for per-target exported benchmark artifacts.
    #[arg(long)]
    out: PathBuf,
    /// Comma-separated export targets (`windows`, `linux`, `macos`, `android`, `ios`, `web`).
    #[arg(long, default_value = "windows,linux,web")]
    targets: String,
    /// Build profile for resolving native `zulvox-player` (`release` or `debug`).
    #[arg(long, default_value = "release")]
    profile: String,
    /// Optional explicit path to a Windows `zulvox-player.exe` binary.
    #[arg(long)]
    player_bin: Option<PathBuf>,
    /// Optional explicit path to a Linux ELF `zulvox-player` binary.
    #[arg(long)]
    linux_player_bin: Option<PathBuf>,
    /// Optional comma-separated subset of benchmark names (defaults to all 9).
    #[arg(long)]
    benchmarks: Option<String>,
    /// Require `tsc` during preflight typechecking.
    #[arg(long)]
    require_tsc: bool,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ProfileArgs {
    /// Project directory, `zulvox.project.json`, or `*.scene.json` path.
    path: PathBuf,
    /// Number of fixed deterministic ticks to simulate.
    #[arg(long, default_value_t = 120)]
    frames: u64,
    /// Deterministic world seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Optional target tick budget in milliseconds (defaults to 1000 / tickRate).
    #[arg(long)]
    budget_ms: Option<f64>,
    /// Print root-cause `ProfileWhyReport` instead of `ProfileSummary`.
    #[arg(long)]
    why: bool,
    /// Optional output path for `ProfileSummary` JSON.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Optional output path for Chrome Trace Event JSON (Perfetto UI compatible).
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ProfileDiffArgs {
    /// Baseline `ProfileSummary` JSON file.
    before: PathBuf,
    /// Current `ProfileSummary` JSON file.
    after: PathBuf,
    /// Percentage delta threshold for classifying regressions or improvements.
    #[arg(long, default_value_t = 15.0)]
    threshold_pct: f64,
    /// Emit JSON output to stdout.
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum ShaderCommands {
    /// Validate a sandboxed WGSL surface shader snippet offline via Naga.
    Check {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// List the built-in custom WGSL surface shader templates.
    Templates {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum PrefabCommands {
    /// List all `prefabs/**/*.prefab.json` files inside a project.
    List {
        project: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Instantiate a prefab into a scene as an atomic validated revision.
    Instantiate(Box<PrefabInstantiateArgs>),
}

#[derive(clap::Args)]
struct PrefabInstantiateArgs {
    project: PathBuf,
    prefab: String,
    /// Stable entity ID prefix for the instantiated prefab root and children.
    #[arg(long)]
    id: String,
    /// World spawn position `X,Y,Z`.
    #[arg(long, allow_hyphen_values = true)]
    pos: String,
    /// Optional scene path relative to the project (defaults to active scene).
    #[arg(long)]
    scene: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Subcommand)]
enum StringsCommands {
    /// Audit all locale catalogs against the base locale and scene `meta.strings`.
    Check {
        project: PathBuf,
        #[arg(long)]
        scene: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SaveCommands {
    /// Inspect a `.save.json` file and verify its SHA-256 tamper checksum.
    Inspect {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum WorkspaceCommands {
    /// Serve the loopback HTTP + WebSocket workspace daemon until Ctrl+C or stdin EOF.
    Serve(Box<WorkspaceServeArgs>),
}

#[derive(clap::Args)]
struct WorkspaceServeArgs {
    /// Project directory containing `zulvox.project.json`.
    path: PathBuf,
    /// Loopback port to bind (0 = ephemeral OS port).
    #[arg(long, default_value_t = 0)]
    port: u16,
    /// Exit cleanly when stdin reaches EOF (prevents orphan daemons on Windows).
    #[arg(long)]
    parent_pipe: bool,
}

#[derive(Subcommand)]
enum UiCommands {
    /// Compile a `@zulvox/ui` TSX file (+ optional CSS) into canonical `UiDocument` JSON.
    Compile(Box<UiCompileArgs>),
}

#[derive(clap::Args)]
struct UiCompileArgs {
    /// Path to the `.tsx` UI source file.
    tsx_path: PathBuf,
    /// Optional path to a `.css` stylesheet.
    #[arg(long)]
    css: Option<PathBuf>,
    /// Output `UiDocument.id`.
    #[arg(long, default_value = "hud")]
    id: String,
    /// Output `UiDocument.name`.
    #[arg(long, default_value = "HUD")]
    name: String,
    /// Optional output file path for canonical JSON (prints JSON to stdout when omitted without `--check`).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Audit the compiled UI across `DEFAULT_VIEWPORTS` and exit 1 on errors.
    #[arg(long)]
    check: bool,
    /// Optional JSON file mapping localization keys to strings for `--check`.
    #[arg(long)]
    strings: Option<PathBuf>,
}

#[derive(clap::Args)]
struct EditArgs {
    /// Project directory containing `zulvox.project.json`.
    path: PathBuf,
    /// Initial editor window width in logical pixels.
    #[arg(long, default_value_t = 1280)]
    width: u32,
    /// Initial editor window height in logical pixels.
    #[arg(long, default_value_t = 720)]
    height: u32,
}

#[derive(clap::Args)]
struct NavPathArgs {
    path: PathBuf,
    /// Start position `X,Y,Z`.
    #[arg(long, allow_hyphen_values = true)]
    from: String,
    /// Goal position `X,Y,Z`.
    #[arg(long, allow_hyphen_values = true)]
    to: String,
    /// Agent collision radius used when constructing the nav grid.
    #[arg(long, default_value_t = 0.45)]
    radius: f32,
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct SynthArgs {
    /// Output `.wav` file path.
    out: PathBuf,
    /// Optional built-in preset name (e.g. pickup, unlock, goal, click, jump, hit, laser, footstep, ambient-hum).
    #[arg(long)]
    preset: Option<String>,
    /// Override base oscillator frequency in Hz.
    #[arg(long)]
    freq: Option<f32>,
    /// Override duration in seconds.
    #[arg(long)]
    duration: Option<f32>,
    /// Deterministic RNG seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
}

#[derive(Subcommand)]
enum ProcgenCommands {
    /// Generate a watertight outward-wound grounded glTF 2.0 `.glb` mesh.
    Mesh(Box<ProcgenMeshArgs>),
    /// Generate a deterministic RGBA `.png` texture or pixel-art sprite/tileset.
    Texture(Box<ProcgenTextureArgs>),
    /// Generate a deterministic 3D or 2D room entity layout JSON.
    Room(Box<ProcgenRoomArgs>),
    /// Generate a deterministic rigged humanoid glTF 2.0 `.glb` with idle, walk, and jump clips.
    RiggedCharacter(Box<ProcgenRiggedCharacterArgs>),
}

#[derive(clap::Args)]
struct ProcgenRiggedCharacterArgs {
    out: PathBuf,
    /// Character style preset (`hero` or `guardian`).
    #[arg(long, default_value = "hero")]
    style: String,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(clap::Args)]
struct ProcgenMeshArgs {
    kind: String,
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Scale vector `X,Y,Z` (e.g. `1,2,1`).
    #[arg(long)]
    scale: Option<String>,
    /// Hex color (e.g. `#RRGGBB` or `#RRGGBBAA`).
    #[arg(long)]
    color: Option<String>,
}

#[derive(clap::Args)]
struct ProcgenTextureArgs {
    kind: String,
    out: PathBuf,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 0)]
    width: u32,
    #[arg(long, default_value_t = 0)]
    height: u32,
    #[arg(long)]
    primary: Option<String>,
    #[arg(long)]
    secondary: Option<String>,
    #[arg(long)]
    accent: Option<String>,
}

#[derive(clap::Args)]
struct ProcgenRoomArgs {
    space: String,
    out: PathBuf,
    #[arg(long, default_value_t = 16.0)]
    width: f32,
    #[arg(long, default_value_t = 16.0)]
    depth: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(long, default_value_t = 4)]
    obstacles: usize,
}

#[derive(clap::Args)]
struct RunArgs {
    /// Project directory, zulvox.project.json, or *.scene.json path.
    path: PathBuf,
    /// Optional explicit project root for resolving scripts when `path` is a revision snapshot scene.
    #[arg(long)]
    project_root: Option<PathBuf>,
    /// Optional project-relative `.scene.json` override (takes precedence over `startupScene` and `scenario.scene`).
    #[arg(long)]
    scene: Option<String>,
    /// Run with no window/GPU (default unless --offscreen or --window is passed).
    #[arg(long, default_value_t = true)]
    headless: bool,
    /// Initialize an offscreen wgpu renderer (enables /frame.png, /render, /inspect, and --screenshot).
    #[arg(long)]
    offscreen: bool,
    /// Open an unlocked-FPS native Play window on the OS main thread.
    #[arg(long)]
    window: bool,
    /// Swapchain presentation mode for --window (`vsync`, `mailbox`, `immediate`).
    #[arg(long)]
    present_mode: Option<String>,
    /// Window presentation mode override (`windowed`, `windowed_fullscreen`, `fullscreen`).
    #[arg(long)]
    window_mode: Option<String>,
    /// Override whether the native Play window is resizable (`true` or `false`).
    #[arg(long)]
    resizable: Option<bool>,
    /// Optional render FPS cap for --window (omit for uncapped).
    #[arg(long)]
    fps_cap: Option<u32>,
    /// Viewport or screenshot width in pixels.
    #[arg(long)]
    width: Option<u32>,
    /// Viewport or screenshot height in pixels.
    #[arg(long)]
    height: Option<u32>,
    /// Decoupled internal render width in pixels (`64..=7680`, paired with `--render-height`).
    #[arg(long)]
    render_width: Option<u32>,
    /// Decoupled internal render height in pixels (`64..=4320`, paired with `--render-width`).
    #[arg(long)]
    render_height: Option<u32>,
    /// Optional PNG output path captured via the offscreen wgpu renderer.
    #[arg(long)]
    screenshot: Option<PathBuf>,
    /// Exit cleanly after rendering this many frames in --window mode (useful for smoke tests).
    #[arg(long)]
    max_render_frames: Option<u64>,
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
    /// Graphics quality preset override (`low`, `medium`, `high`, `ultra`).
    #[arg(long)]
    graphics_preset: Option<String>,
    /// Ray tracing mode override (`off`, `shadows`, `reflections`, `rtx_lighting`, `path_tracing`).
    #[arg(long)]
    ray_tracing: Option<String>,
    /// Upscaler mode override (`off`, `tsr`, `dlss`).
    #[arg(long)]
    upscaler: Option<String>,
    /// Upscaler quality preset override (`performance`, `balanced`, `quality`, `ultra_quality`, `native`).
    #[arg(long)]
    upscaler_quality: Option<String>,
    /// Open the in-game Graphics Settings modal overlay in --window or --offscreen/--screenshot mode.
    #[arg(long)]
    settings_overlay: bool,
    /// Number of progressive path-tracing frames to accumulate for offscreen screenshots (1..=64).
    #[arg(long, default_value_t = 1)]
    pt_frames: u32,
    /// Optional local split-screen override (`off`, `2h`, `2v`, `3`, `4`, `4g`).
    #[arg(long)]
    split_screen: Option<String>,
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
    /// Join as a read-only spectator when using `--net-join`.
    #[arg(long)]
    net_spectator: bool,
    /// Multiplayer room code for `--net-host` / `--net-join`.
    #[arg(long, default_value = "DEFAULT")]
    net_room: String,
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
    Verify {
        target: PathBuf,
        replay: PathBuf,
        /// Emit ReplayVerifyResult JSON to stdout (default when --text is not set).
        #[arg(long)]
        json: bool,
        /// Emit human-readable text verification summary to stdout.
        #[arg(long)]
        text: bool,
    },
}

struct WindowLaunch {
    world: Arc<Mutex<World>>,
    project_root: Option<PathBuf>,
    input_map: zulvox_contract::InputMapConfig,
    opts: WindowRunOptions,
    save_replay: Option<PathBuf>,
    scene_name: String,
}

enum DispatchOutcome {
    Exit(ExitCode),
    RunWindow(Box<WindowLaunch>),
}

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

fn parse_upscaler_mode(raw: &str) -> Result<UpscalerMode, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(UpscalerMode::Off),
        "tsr" => Ok(UpscalerMode::Tsr),
        "dlss" => Ok(UpscalerMode::Dlss),
        other => Err(format!(
            "unknown --upscaler '{other}'; expected one of: off, tsr, dlss"
        )),
    }
}

fn parse_upscaler_quality(raw: &str) -> Result<UpscalerQuality, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "performance" => Ok(UpscalerQuality::Performance),
        "balanced" => Ok(UpscalerQuality::Balanced),
        "quality" => Ok(UpscalerQuality::Quality),
        "ultra_quality" => Ok(UpscalerQuality::UltraQuality),
        "native" => Ok(UpscalerQuality::Native),
        other => Err(format!(
            "unknown --upscaler-quality '{other}'; expected one of: performance, balanced, quality, ultra_quality, native"
        )),
    }
}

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

fn resolve_graphics_override(
    base: Option<GraphicsSettings>,
    preset: Option<GraphicsQualityPreset>,
    ray_tracing: Option<RayTracingMode>,
    upscaler: Option<UpscalerMode>,
    upscaler_quality: Option<UpscalerQuality>,
    present_mode_override: Option<PresentMode>,
) -> Option<GraphicsSettings> {
    if preset.is_none() && ray_tracing.is_none() && upscaler.is_none() && upscaler_quality.is_none()
    {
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

    let mut customized = false;
    if let Some(rt) = ray_tracing {
        settings.ray_tracing = rt;
        customized = true;
    }
    if let Some(u) = upscaler {
        settings.upscaler = u;
        customized = true;
    }
    if let Some(uq) = upscaler_quality {
        settings.upscaler_quality = uq;
        customized = true;
    }
    if customized || preset.is_none() {
        settings.quality_preset = GraphicsQualityPreset::Custom;
    }
    Some(settings)
}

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

fn main() -> ExitCode {
    // Strictly send all logs to stderr so stdout remains clean for `zulvox-ready` handshakes.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("warn,wgpu_hal::vulkan::instance=off")
            }),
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

    // Execute winit Play window outside `rt.block_on(...)` so `blocking_lock()` never panics
    // on a Tokio worker thread while keeping `rt` alive for the optional Query API server.
    match rt.block_on(dispatch(cli)) {
        Ok(DispatchOutcome::Exit(code)) => code,
        Ok(DispatchOutcome::RunWindow(launch)) => {
            let WindowLaunch {
                world,
                project_root,
                input_map,
                opts,
                save_replay,
                scene_name,
            } = *launch;
            let res = run_play_window(world.clone(), project_root, input_map, opts);
            if let Some(rpath) = save_replay {
                let w = world.blocking_lock();
                if let Err(e) = save_replay_file(&w, &scene_name, &rpath) {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            match res {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("error: {err}");
                    ExitCode::from(2)
                }
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

async fn dispatch(cli: Cli) -> Result<DispatchOutcome, String> {
    match cli.command {
        Commands::Project {
            action:
                ProjectCommands::Init {
                    dir,
                    template,
                    name,
                },
        } => cmd_project_init(&dir, &template, name.as_deref()).map(DispatchOutcome::Exit),
        Commands::Validate { path, json } => cmd_validate(&path, json).map(DispatchOutcome::Exit),
        Commands::Build {
            path,
            json,
            require_tsc,
        } => cmd_build(&path, json, require_tsc).map(DispatchOutcome::Exit),
        Commands::Docgen { out } => cmd_docgen(&out).map(DispatchOutcome::Exit),
        Commands::Run(args) => {
            let RunArgs {
                path,
                project_root,
                scene,
                headless: _,
                offscreen,
                window,
                present_mode,
                window_mode,
                resizable,
                fps_cap,
                width,
                height,
                render_width,
                render_height,
                screenshot,
                max_render_frames,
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
                graphics_preset,
                ray_tracing,
                upscaler,
                upscaler_quality,
                settings_overlay,
                pt_frames,
                split_screen,
                net_host,
                net_join,
                net_bind,
                players,
                local_player,
                input_delay,
                max_rollback,
                net_spectator,
                net_room,
            } = *args;
            cmd_run(
                &path,
                project_root.as_deref(),
                scene.as_deref(),
                offscreen,
                window,
                present_mode.as_deref(),
                window_mode.as_deref(),
                resizable,
                fps_cap,
                width,
                height,
                render_width,
                render_height,
                screenshot.as_deref(),
                max_render_frames,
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
                graphics_preset.as_deref(),
                ray_tracing.as_deref(),
                upscaler.as_deref(),
                upscaler_quality.as_deref(),
                settings_overlay,
                pt_frames,
                split_screen.as_deref(),
                net_host.as_deref(),
                net_join.as_deref(),
                &net_bind,
                players,
                local_player,
                input_delay,
                max_rollback,
                net_spectator,
                &net_room,
            )
            .await
        }
        Commands::Replay {
            action:
                ReplayCommands::Verify {
                    target,
                    replay,
                    json,
                    text,
                },
        } => cmd_replay_verify(&target, &replay, json, text).map(DispatchOutcome::Exit),
        Commands::UiCheck {
            path,
            json,
            width,
            height,
        } => cmd_ui_check(&path, json, width, height).map(DispatchOutcome::Exit),
        Commands::Playtest {
            path,
            seed,
            max_ticks,
            json,
        } => cmd_playtest(&path, seed, max_ticks, json).map(DispatchOutcome::Exit),
        Commands::Feel { path, seed, json } => {
            cmd_feel(&path, seed, json).map(DispatchOutcome::Exit)
        }
        Commands::NavPath(args) => cmd_nav_path(*args).map(DispatchOutcome::Exit),
        Commands::Synth(args) => cmd_synth(*args).map(DispatchOutcome::Exit),
        Commands::Procgen { action } => match action {
            ProcgenCommands::Mesh(args) => cmd_procgen_mesh(*args).map(DispatchOutcome::Exit),
            ProcgenCommands::Texture(args) => cmd_procgen_texture(*args).map(DispatchOutcome::Exit),
            ProcgenCommands::Room(args) => cmd_procgen_room(*args).map(DispatchOutcome::Exit),
            ProcgenCommands::RiggedCharacter(args) => {
                cmd_procgen_rigged_character(*args).map(DispatchOutcome::Exit)
            }
        },
        Commands::Workspace { action } => match action {
            WorkspaceCommands::Serve(args) => {
                cmd_workspace_serve(*args).await.map(DispatchOutcome::Exit)
            }
        },
        Commands::Ui { action } => match action {
            UiCommands::Compile(args) => cmd_ui_compile(*args).map(DispatchOutcome::Exit),
        },
        Commands::Edit(args) => cmd_edit(*args).map(DispatchOutcome::Exit),
        Commands::Profile(args) => cmd_profile(*args).map(DispatchOutcome::Exit),
        Commands::ProfileDiff(args) => cmd_profile_diff(*args).map(DispatchOutcome::Exit),
        Commands::Shader { action } => match action {
            ShaderCommands::Check { file, json } => {
                cmd_shader_check(&file, json).map(DispatchOutcome::Exit)
            }
            ShaderCommands::Templates { json } => {
                cmd_shader_templates(json).map(DispatchOutcome::Exit)
            }
        },
        Commands::Prefab { action } => match action {
            PrefabCommands::List { project, json } => {
                cmd_prefab_list(&project, json).map(DispatchOutcome::Exit)
            }
            PrefabCommands::Instantiate(args) => {
                cmd_prefab_instantiate(*args).map(DispatchOutcome::Exit)
            }
        },
        Commands::Strings { action } => match action {
            StringsCommands::Check {
                project,
                scene,
                json,
            } => cmd_strings_check(&project, scene.as_deref(), json).map(DispatchOutcome::Exit),
        },
        Commands::Save { action } => match action {
            SaveCommands::Inspect { file, json } => {
                cmd_save_inspect(&file, json).map(DispatchOutcome::Exit)
            }
        },
        Commands::Export(args) => cmd_export(*args).map(DispatchOutcome::Exit),
        Commands::ExportVerify(args) => cmd_export_verify(*args).map(DispatchOutcome::Exit),
        Commands::ExportSign(args) => cmd_export_sign(*args).map(DispatchOutcome::Exit),
        Commands::ExportMatrix(args) => cmd_export_matrix(*args).map(DispatchOutcome::Exit),
        Commands::ContractFreeze(args) => cmd_contract_freeze(*args).map(DispatchOutcome::Exit),
        Commands::ReleaseGate(args) => cmd_release_gate(*args).map(DispatchOutcome::Exit),
        Commands::Assets { action } => match action {
            AssetsCommands::Hooks { project, json } => {
                cmd_assets_hooks(&project, json).map(DispatchOutcome::Exit)
            }
            AssetsCommands::Generate(args) => cmd_assets_generate(*args).map(DispatchOutcome::Exit),
            AssetsCommands::ImportProbe { json } => {
                cmd_assets_import_probe(json).map(DispatchOutcome::Exit)
            }
            AssetsCommands::Import(args) => cmd_assets_import(*args).map(DispatchOutcome::Exit),
            AssetsCommands::AudioInfo { file, json } => {
                cmd_assets_audio_info(&file, json).map(DispatchOutcome::Exit)
            }
            AssetsCommands::PackKtx2 {
                src,
                out,
                bc7,
                linear,
                json,
            } => cmd_assets_pack_ktx2(&src, &out, bc7, !linear, json).map(DispatchOutcome::Exit),
        },
        Commands::GraphicsInfo { json } => cmd_graphics_info(json).map(DispatchOutcome::Exit),
        Commands::Net { action } => match action {
            NetCommands::Sim(args) => cmd_net_sim(*args).map(DispatchOutcome::Exit),
            NetCommands::Loopback(args) => cmd_net_loopback(*args).map(DispatchOutcome::Exit),
            NetCommands::Relay(args) => cmd_net_relay(*args).map(DispatchOutcome::Exit),
            NetCommands::Session(args) => cmd_net_session(*args).map(DispatchOutcome::Exit),
        },
    }
}

fn parse_split_screen_spec(raw: &str) -> Result<SplitScreenConfig, String> {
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

fn cmd_net_relay(args: NetRelayArgs) -> Result<ExitCode, String> {
    let bind_ip: std::net::IpAddr = args
        .bind
        .parse()
        .map_err(|e| format!("invalid --bind IP '{}': {e}", args.bind))?;
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| format!("failed to start tokio runtime: {e}"))?;
    rt.block_on(async move {
        let relay = zulvox_query::relay::start_ws_relay_server(bind_ip, args.port)
            .await
            .map_err(|e| format!("failed to start WS relay: {e}"))?;
        println!(
            "zulvox-relay {}",
            serde_json::json!({
                "ok": true,
                "bindAddr": relay.bind_addr.to_string(),
                "healthUrl": relay.health_url,
                "wsBaseUrl": relay.ws_base_url,
            })
        );
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let _ = tokio::signal::ctrl_c().await;
        relay.trigger_shutdown();
        relay.wait().await;
        Ok(ExitCode::SUCCESS)
    })
}

fn cmd_net_sim(args: NetSimArgs) -> Result<ExitCode, String> {
    let (resolved_root, manifest, scene_path) = resolve_target(&args.path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let cfg = NetSimConfig {
        players: args.players.clamp(1, 4),
        ticks: args.ticks,
        seed: args.seed,
        latency_ticks: args.latency,
        jitter_ticks: args.jitter,
        packet_loss_pct: args.loss,
        reorder_pct: args.reorder,
        input_delay_frames: args.input_delay,
        max_rollback_frames: args.max_rollback.max(1),
        desync_check_interval: args.desync_interval,
        input_redundancy: 8,
        inject_desync_tick: args.inject_desync_tick,
    };
    let root_for_scripts = resolved_root.clone();
    let report = run_net_simulation(&scene, manifest.as_ref(), &cfg, &|w| {
        if let Some(ref root) = root_for_scripts {
            w.load_project_content(root)?;
        }
        w.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
            ScriptConfig::default(),
        )));
        if w.needs_scripts() {
            w.ensure_script_engine()?;
        }
        Ok(())
    })
    .map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("net sim report serializes")
        );
    } else {
        println!(
            "net sim ({}p, {} ticks): ok={}, rollbacks={}, match_ref={}, dropped={}, reordered={}",
            report.players,
            report.ticks,
            report.ok,
            report.total_rollbacks,
            report.all_peers_match_reference,
            report.packets_dropped,
            report.packets_reordered
        );
    }
    Ok(if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn cmd_net_loopback(args: NetLoopbackArgs) -> Result<ExitCode, String> {
    let (resolved_root, manifest, scene_path) = resolve_target(&args.path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let root_for_scripts = resolved_root.clone();
    let report =
        run_udp_loopback_verification(&scene, manifest.as_ref(), args.ticks, args.seed, &|w| {
            if let Some(ref root) = root_for_scripts {
                w.load_project_content(root)?;
            }
            w.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
                ScriptConfig::default(),
            )));
            if w.needs_scripts() {
                w.ensure_script_engine()?;
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("net loopback report serializes")
        );
    } else {
        println!(
            "net loopback (2p, {} ticks): ok={}, rollbacks={}, match_ref={}",
            report.ticks, report.ok, report.total_rollbacks, report.all_peers_match_reference
        );
    }
    Ok(if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

#[allow(clippy::too_many_arguments)]
fn run_coordinator_session_loop(
    world: &mut World,
    role: &str,
    bind_addr: &str,
    host_addr: Option<&str>,
    room_code: &str,
    local_name: &str,
    players: u8,
    ticks: u64,
    input_delay: u32,
    max_rollback: u32,
    timeout_ms: u64,
) -> Result<serde_json::Value, String> {
    let mut cfg = SessionCoordinatorConfig {
        room_code: room_code.to_string(),
        local_name: local_name.to_string(),
        max_players: players.clamp(1, 4),
        runtime_tier: RuntimeTier::NativeRapier,
        input_delay_frames: input_delay,
        max_rollback_frames: max_rollback.max(1),
        peer_timeout_ms: timeout_ms.max(250),
        ..SessionCoordinatorConfig::default()
    };
    if role.eq_ignore_ascii_case("host") {
        cfg.local_name = format!("{local_name}-Host");
    }
    let mut coord = SessionCoordinator::new(cfg);
    world.set_net_coordinator_attached(true);

    let is_host = role.eq_ignore_ascii_case("host");
    let is_spectate =
        role.eq_ignore_ascii_case("spectate") || role.eq_ignore_ascii_case("spectator");
    let is_join = role.eq_ignore_ascii_case("join");
    if !is_host && !is_spectate && !is_join {
        return Err(format!(
            "unknown session role '{role}'; expected 'host', 'join', or 'spectate'"
        ));
    }

    if is_host {
        let bound = coord.host(bind_addr, world).map_err(|e| e.to_string())?;
        let _ = coord.open_lobby();
        coord.sync_to_world(world);
        println!(
            "zulvox-net-ready {}",
            serde_json::json!({
                "role": "host",
                "addr": bound.to_string(),
                "room": room_code,
                "maxPlayers": players.clamp(1, 4),
            })
        );
        let _ = std::io::stdout().flush();
    } else {
        let target: std::net::SocketAddr = host_addr
            .ok_or_else(|| "--host-addr is required for join/spectate".to_string())?
            .parse()
            .map_err(|e| format!("invalid host addr: {e}"))?;
        coord
            .join(bind_addr, target, world, is_spectate)
            .map_err(|e| e.to_string())?;
        coord.sync_to_world(world);
    }

    let start_instant = std::time::Instant::now();
    let mut sent_ready = false;
    let mut match_started = false;
    let mut target_end_tick: Option<u64> = None;

    let deadline_ms = timeout_ms.max(1000) + ticks.saturating_mul(50);
    loop {
        let now_ms = start_instant.elapsed().as_millis() as u64;
        if now_ms > deadline_ms {
            break;
        }
        coord.poll(world, now_ms).map_err(|e| e.to_string())?;
        coord.sync_to_world(world);

        if matches!(coord.state(), CoordinatorState::Disconnected { .. }) {
            break;
        }

        if !is_host && !sent_ready && matches!(coord.state(), CoordinatorState::Lobby { .. }) {
            let _ = coord.set_ready(true);
            sent_ready = true;
        }

        if is_host && !match_started {
            let connected_players = coord.lobby().map_or(0, |l| l.players_connected());
            if connected_players >= players.clamp(1, 4) && coord.can_start() {
                coord.start_match(world).map_err(|e| e.to_string())?;
                coord.sync_to_world(world);
                match_started = true;
                target_end_tick = Some(world.clock.tick + ticks);
            }
        }

        if matches!(
            coord.state(),
            CoordinatorState::Playing | CoordinatorState::Spectating
        ) {
            let end_tick = *target_end_tick.get_or_insert(world.clock.tick + ticks);
            let cur_tick = coord
                .rollback_session()
                .map_or(world.clock.tick, |r| r.current_tick());
            if cur_tick < end_tick {
                let _ = coord
                    .step_tick(world, PlayerFrameInput::idle(), now_ms)
                    .map_err(|e| e.to_string())?;
            } else {
                coord
                    .pump_catchup(world, now_ms)
                    .map_err(|e| e.to_string())?;
                let confirmed = coord
                    .rollback_session()
                    .map_or(world.clock.tick, |r| r.confirmed_tick());
                if confirmed >= end_tick {
                    break;
                }
            }
        }

        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    let confirmed_tick = coord
        .rollback_session()
        .map_or(world.clock.tick, |r| r.confirmed_tick());
    let desyncs = coord
        .rollback_session()
        .map_or(0, |r| r.desync_reports().len());
    let state_label = coord.state().as_label().to_string();
    let disconnect_reason = match coord.state() {
        CoordinatorState::Disconnected { reason } => Some(reason.to_string()),
        _ => None,
    };
    let ok = !matches!(coord.state(), CoordinatorState::Disconnected { .. })
        && desyncs == 0
        && target_end_tick.is_some_and(|end| confirmed_tick >= end);

    Ok(serde_json::json!({
        "ok": ok,
        "role": role,
        "state": state_label,
        "localAddr": coord.local_addr().map(|a| a.to_string()),
        "localPlayer": coord.local_player_index(),
        "tick": world.clock.tick,
        "confirmedTick": confirmed_tick,
        "digest": world.digest_v2().overall,
        "desyncs": desyncs,
        "disconnectReason": disconnect_reason,
        "lobby": world.net_lobby(),
    }))
}

fn cmd_net_session(args: NetSessionArgs) -> Result<ExitCode, String> {
    let (resolved_root, manifest, scene_path) = resolve_target(&args.path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let mut world = World::from_scene(scene, manifest.as_ref(), args.seed);
    if let Some(ref root) = resolved_root {
        world.load_project_content(root)?;
    }
    world.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
        ScriptConfig::default(),
    )));
    if world.needs_scripts() {
        world.ensure_script_engine()?;
    }
    let default_bind = if args.role.eq_ignore_ascii_case("host") {
        "127.0.0.1:7800"
    } else {
        "127.0.0.1:0"
    };
    let bind = args.bind.as_deref().unwrap_or(default_bind);
    let report = run_coordinator_session_loop(
        &mut world,
        &args.role,
        bind,
        args.host_addr.as_deref(),
        &args.room,
        &args.name,
        args.players,
        args.ticks,
        args.input_delay,
        args.max_rollback,
        args.timeout_ms,
    )?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("net session report serializes")
        );
    } else {
        println!(
            "net session ({}): ok={}, state={}, confirmed_tick={}, digest={}",
            args.role, report["ok"], report["state"], report["confirmedTick"], report["digest"]
        );
    }
    Ok(if report["ok"].as_bool().unwrap_or(false) {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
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

fn build_project_validation_report(
    root: &Path,
    require_tsc: bool,
) -> (
    zulvox_critic::ValidationReport,
    zulvox_export::ProjectValidationReport,
    zulvox_script::TypecheckReport,
) {
    let tree = validate_project_tree(root);
    let typecheck = typecheck_project(root, require_tsc);
    let mut findings = tree.findings.clone();
    for d in &typecheck.diagnostics {
        let severity = if d.severity == "error" {
            zulvox_contract::RuleSeverity::Error
        } else {
            zulvox_contract::RuleSeverity::Warning
        };
        findings.push(Finding {
            code: "script-typecheck".to_string(),
            severity,
            message: format!("{}:{}:{}: {} {}", d.file, d.line, d.col, d.code, d.message),
            entity_id: None,
            path: Some(d.file.clone()),
            remediation: "Fix TypeScript/JavaScript diagnostic in the referenced script."
                .to_string(),
        });
    }
    let report = zulvox_critic::ValidationReport::from_findings(findings);
    (report, tree, typecheck)
}

fn cmd_validate(path: &Path, json: bool) -> Result<ExitCode, String> {
    let (project_root, _manifest, scene_path) = resolve_target(path)?;

    if let Some(root) = project_root {
        let (report, tree, typecheck) = build_project_validation_report(&root, false);
        let ok = report.ok && tree.strings_ok && typecheck.ok;
        if json {
            let out = serde_json::json!({
                "ok": ok,
                "errors": report.errors,
                "warnings": report.warnings,
                "infos": report.infos,
                "findings": report.findings,
                "scenesChecked": tree.scenes_checked,
                "prefabsChecked": tree.prefabs_checked,
                "selftestsChecked": tree.selftests_checked,
                "scriptsChecked": typecheck.files_checked,
                "stringsOk": tree.strings_ok,
            });
            let text = serde_json::to_string_pretty(&out)
                .map_err(|e| format!("failed to serialize report: {e}"))?;
            println!("{text}");
        } else if ok {
            println!(
                "OK: {} (scenes: {}, prefabs: {}, selftests: {}, scripts: {}, 0 errors, {} warnings)",
                root.display(),
                tree.scenes_checked.len(),
                tree.prefabs_checked.len(),
                tree.selftests_checked.len(),
                typecheck.files_checked.len(),
                report.warnings
            );
            for f in &report.findings {
                println!("  [{:?}] {}", f.severity, f.message);
            }
        } else {
            println!(
                "FAIL: {} ({} errors, {} warnings)",
                root.display(),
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
        return Ok(if ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let report = validate_scene_json(&raw, None, None);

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
    let (project_root, _manifest, scene_path) = resolve_target(path)?;

    let (validation, typecheck, root, ok, tree_opt) = if let Some(root) = project_root {
        let tree = validate_project_tree(&root);
        let validation = zulvox_critic::ValidationReport::from_findings(tree.findings.clone());
        let typecheck = typecheck_project(&root, require_tsc);
        let ok = validation.ok && tree.strings_ok && typecheck.ok;
        (validation, typecheck, root, ok, Some(tree))
    } else {
        let raw = fs::read_to_string(&scene_path)
            .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
        let validation = validate_scene_json(&raw, None, None);
        let root = scene_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| PathBuf::from("."));
        let typecheck = typecheck_project(&root, require_tsc);
        let ok = validation.ok && typecheck.ok;
        (validation, typecheck, root, ok, None)
    };

    if json {
        let out = if let Some(ref tree) = tree_opt {
            serde_json::json!({
                "ok": ok,
                "validation": validation,
                "typecheck": typecheck,
                "scenesChecked": tree.scenes_checked,
                "prefabsChecked": tree.prefabs_checked,
                "selftestsChecked": tree.selftests_checked,
            })
        } else {
            serde_json::json!({
                "ok": ok,
                "validation": validation,
                "typecheck": typecheck,
            })
        };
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

fn resolve_manifest_for_root(
    manifest: Option<ProjectManifest>,
    project_root: Option<&Path>,
) -> Result<Option<ProjectManifest>, String> {
    if manifest.is_some() {
        return Ok(manifest);
    }
    let Some(root) = project_root else {
        return Ok(None);
    };
    let manifest_path = root.join("zulvox.project.json");
    if !manifest_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("failed to read {}: {e}", manifest_path.display()))?;
    let parsed = parse_manifest_json(&raw)
        .map_err(|e| format!("invalid manifest {}: {e}", manifest_path.display()))?;
    Ok(Some(parsed))
}

fn resolve_dev_storage_paths(
    project_root: Option<&Path>,
    manifest: Option<&ProjectManifest>,
) -> Result<Option<StoragePaths>, String> {
    let Some(root) = project_root else {
        return Ok(None);
    };
    let app_id = manifest
        .map(|m| m.application.id.as_str())
        .unwrap_or(DEFAULT_APPLICATION_ID);
    let paths = StoragePaths::for_dev_project(root, app_id, None).map_err(|e| e.to_string())?;
    Ok(Some(paths))
}

fn compute_active_scene_rel(project_root: Option<&Path>, scene_path: &Path) -> String {
    project_root
        .and_then(|r| scene_path.strip_prefix(r).ok())
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|| scene_path.to_string_lossy().replace('\\', "/"))
}

#[allow(clippy::too_many_arguments)]
fn build_host_world(
    scene: zulvox_contract::SceneDocument,
    manifest: Option<&ProjectManifest>,
    project_root: Option<PathBuf>,
    scene_path: &Path,
    seed: u64,
    save_disk_enabled: bool,
    force_script_engine: bool,
    scenario: Option<&zulvox_playtest::selftest::SelfTestScenario>,
) -> Result<(World, ContentLoadReport, Option<StoragePaths>), String> {
    let storage_paths = if save_disk_enabled {
        let paths = resolve_dev_storage_paths(project_root.as_deref(), manifest)?;
        if let Some(ref p) = paths
            && let Some(warning) = p.app_id_warning.as_deref()
        {
            eprintln!("warning: {warning}");
        }
        paths
    } else {
        None
    };
    let active_rel = compute_active_scene_rel(project_root.as_deref(), scene_path);
    let (mut world, content_report) = build_session_world(
        scene,
        manifest,
        SessionBuildConfig {
            project_root,
            storage_paths: storage_paths.clone(),
            save_disk_enabled,
            script_engine_factory: None,
            active_scene_path: Some(active_rel),
            seed: Some(seed),
        },
    )?;
    if let Some(sc) = scenario {
        seed_world_from_scenario(&mut world, sc)?;
    }
    world.set_script_engine_factory(Arc::new(QuickJsScriptEngineFactory::new(
        ScriptConfig::default(),
    )));
    if world.needs_scripts() || force_script_engine {
        world.ensure_script_engine()?;
    }
    Ok((world, content_report, storage_paths))
}

#[allow(clippy::too_many_arguments)]
fn write_screenshot(
    renderer: &SharedWgpuRenderer,
    world: &World,
    width: u32,
    height: u32,
    render_width: Option<u32>,
    render_height: Option<u32>,
    pt_frames: u32,
    split_screen: Option<&SplitScreenConfig>,
    out_path: &Path,
) -> Result<(), String> {
    let req = RenderFrameRequest {
        width: Some(width.max(64)),
        height: Some(height.max(64)),
        render_width,
        render_height,
        split_screen: split_screen.cloned(),
        ..Default::default()
    };
    let clamped_pt_frames = pt_frames.clamp(1, 64);
    let frame = if clamped_pt_frames > 1 {
        renderer.render_png_accumulated(world, &req, clamped_pt_frames)?
    } else {
        renderer.render_png(world, &req)?
    };
    if let Some(p) = out_path.parent()
        && !p.as_os_str().is_empty()
    {
        fs::create_dir_all(p).map_err(|e| format!("failed to create {}: {e}", p.display()))?;
    }
    fs::write(out_path, &frame.png_bytes)
        .map_err(|e| format!("failed to write screenshot {}: {e}", out_path.display()))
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

#[allow(clippy::too_many_arguments)]
async fn cmd_run(
    path: &Path,
    explicit_project_root: Option<&Path>,
    scene_override: Option<&str>,
    offscreen: bool,
    window: bool,
    present_mode_arg: Option<&str>,
    window_mode_arg: Option<&str>,
    resizable_override: Option<bool>,
    fps_cap_arg: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    render_width: Option<u32>,
    render_height: Option<u32>,
    screenshot: Option<&Path>,
    max_render_frames: Option<u64>,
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
    graphics_preset_arg: Option<&str>,
    ray_tracing_arg: Option<&str>,
    upscaler_arg: Option<&str>,
    upscaler_quality_arg: Option<&str>,
    settings_overlay: bool,
    pt_frames: u32,
    split_screen_arg: Option<&str>,
    net_host_arg: Option<&str>,
    net_join_arg: Option<&str>,
    net_bind_arg: &str,
    players: u8,
    local_player: u8,
    input_delay: u32,
    max_rollback: u32,
    net_spectator: bool,
    net_room: &str,
) -> Result<DispatchOutcome, String> {
    if net_host_arg.is_some() && net_join_arg.is_some() {
        return Err("--net-host and --net-join cannot be used together".to_string());
    }
    let present_mode_override = present_mode_arg.map(parse_present_mode).transpose()?;
    let window_mode_override = window_mode_arg.map(parse_window_mode).transpose()?;
    let render_res = validate_render_resolution_pair(render_width, render_height)?;
    let split_screen_override = split_screen_arg.map(parse_split_screen_spec).transpose()?;
    let net_window_cfg = if let Some(host_addr) = net_host_arg {
        Some(NetWindowConfig {
            mode: NetWindowMode::Host {
                bind_addr: host_addr.to_string(),
                players: players.clamp(1, 4),
            },
            input_delay_frames: input_delay,
            max_rollback_frames: max_rollback.max(1),
            desync_check_interval: 30,
            input_redundancy: 6,
        })
    } else {
        net_join_arg.map(|join_addr| NetWindowConfig {
            mode: NetWindowMode::Join {
                bind_addr: net_bind_arg.to_string(),
                peer_addr: join_addr.to_string(),
                local_player: local_player.min(3),
                players: players.clamp(1, 4),
            },
            input_delay_frames: input_delay,
            max_rollback_frames: max_rollback.max(1),
            desync_check_interval: 30,
            input_redundancy: 6,
        })
    };
    let graphics_preset = graphics_preset_arg.map(parse_graphics_preset).transpose()?;
    let ray_tracing_override = ray_tracing_arg.map(parse_ray_tracing_mode).transpose()?;
    let upscaler_override = upscaler_arg.map(parse_upscaler_mode).transpose()?;
    let upscaler_quality_override = upscaler_quality_arg
        .map(parse_upscaler_quality)
        .transpose()?;

    let (resolved_root, resolved_manifest, default_scene_path) = resolve_target(path)?;
    let project_root =
        detect_project_root(explicit_project_root, resolved_root, &default_scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let loaded_scenario = self_test
        .map(|scenario_arg| load_scenario(scenario_arg, project_root.as_deref()))
        .transpose()?;
    let eff_scene_override = scene_override.or_else(|| {
        loaded_scenario
            .as_ref()
            .and_then(|(_, s)| s.scene.as_deref())
    });
    let scene_path = if let Some(rel_scene) = eff_scene_override {
        let base = project_root
            .as_deref()
            .or_else(|| default_scene_path.parent())
            .unwrap_or_else(|| Path::new("."));
        resolve_safe_scene_override(base, rel_scene)?
    } else {
        default_scene_path
    };

    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;
    let render_profile = manifest.as_ref().map(|m| m.render.profile.as_str());
    let scene_name = scene.meta.name.clone();
    let scene_space = scene.meta.space;

    let save_disk_enabled = self_test.is_none() && save_replay.is_none();
    let (mut world, _content_report, dev_storage_paths) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root.clone(),
        &scene_path,
        seed,
        save_disk_enabled,
        serve,
        loaded_scenario.as_ref().map(|(_, s)| s),
    )?;
    if loaded_scenario.is_some() && !world.has_initial_snapshot() {
        world
            .capture_initial_snapshot()
            .map_err(|e| e.to_string())?;
    }
    if net_host_arg.is_some() || net_join_arg.is_some() {
        world.set_net_coordinator_attached(true);
    }
    if save_replay.is_some() {
        world.enable_recording(true);
    }

    let (saved_settings, settings_present) =
        load_window_settings_with_presence(dev_storage_paths.as_ref(), project_root.as_deref());
    let saved_graphics = saved_settings.graphics.clone();
    let screenshot_width = width
        .unwrap_or(if settings_present && saved_settings.width >= 64 {
            saved_settings.width
        } else {
            manifest.as_ref().map(|m| m.window.width).unwrap_or(1280)
        })
        .max(64);
    let screenshot_height = height
        .unwrap_or(if settings_present && saved_settings.height >= 64 {
            saved_settings.height
        } else {
            manifest.as_ref().map(|m| m.window.height).unwrap_or(720)
        })
        .max(64);
    let base_graphics = saved_graphics
        .clone()
        .unwrap_or_else(|| graphics_settings_from_scene_with_profile(&world.scene, render_profile));
    let mut graphics_override = resolve_graphics_override(
        Some(base_graphics),
        graphics_preset,
        ray_tracing_override,
        upscaler_override,
        upscaler_quality_override,
        present_mode_override,
    );
    if let Some(ref mut gfx) = graphics_override {
        clamp_graphics_for_render_profile(gfx, render_profile);
    }

    let need_offscreen = (offscreen || screenshot.is_some()) && !window;
    let offscreen_renderer: Option<Arc<SharedWgpuRenderer>> = if need_offscreen {
        let shared = SharedWgpuRenderer::new_offscreen(project_root.clone())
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
            let manifest_resizable = manifest
                .as_ref()
                .map(|m| m.window.resizable)
                .unwrap_or(true);
            let offscreen_opts = WindowRunOptions {
                present_mode: present_mode_override.unwrap_or_else(|| {
                    manifest
                        .as_ref()
                        .map(|m| m.window.present_mode)
                        .unwrap_or(PresentMode::Mailbox)
                }),
                fps_cap: fps_cap_arg.or_else(|| manifest.as_ref().and_then(|m| m.window.fps_cap)),
                width: width.map(|w| w.max(64)),
                height: height.map(|h| h.max(64)),
                window_mode: window_mode_override,
                resizable: resizable_override,
                render_width: render_res.map(|(rw, _)| rw),
                render_height: render_res.map(|(_, rh)| rh),
                graphics_preset,
                initial_graphics: graphics_override.clone(),
                open_settings_overlay: settings_overlay,
                storage_paths: dev_storage_paths.clone(),
                ..WindowRunOptions::default()
            };
            let (mut overlay_state, _resizable) = resolve_initial_overlay_state(
                &world,
                scene_graphics,
                &saved_settings,
                settings_present,
                manifest_resizable,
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
            world.sync_graphics_presentation(active_settings, Some(caps.clone()));
            if settings_overlay {
                renderer.overlay_doc = Some(build_settings_overlay_doc(&overlay_state, &caps));
            }
        }
        Some(Arc::new(shared))
    } else {
        None
    };

    // Mode 1: Deterministic self-test scenario runner (optionally capturing final PNG screenshot)
    if let Some((sc_name, scenario)) = loaded_scenario {
        let report = execute_self_test(&mut world, sc_name, &scenario);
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
        if let Some(spath) = screenshot
            && let Some(ref r) = offscreen_renderer
        {
            write_screenshot(
                r,
                &world,
                screenshot_width,
                screenshot_height,
                render_res.map(|(rw, _)| rw),
                render_res.map(|(_, rh)| rh),
                pt_frames,
                split_screen_override.as_ref(),
                spath,
            )?;
        }
        println!(
            "zulvox-self-test {}",
            serde_json::to_string(&report).expect("self-test report serializes")
        );
        return Ok(DispatchOutcome::Exit(if report.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }));
    }

    // Mode 2: Native unlocked-FPS Play window (optionally paired with Query API server)
    if window {
        let present_mode = match present_mode_override {
            Some(pm) => pm,
            None => manifest
                .as_ref()
                .map(|m| m.window.present_mode)
                .unwrap_or(PresentMode::Mailbox),
        };
        let fps_cap = fps_cap_arg.or_else(|| manifest.as_ref().and_then(|m| m.window.fps_cap));
        let input_map = manifest
            .as_ref()
            .map(|m| m.input.clone())
            .unwrap_or_else(|| match scene_space {
                SceneSpace::TwoD => default_input_map_2d(),
                SceneSpace::ThreeD => default_input_map_3d(),
            });
        let title = manifest
            .as_ref()
            .map(|m| m.window.title.clone())
            .unwrap_or_else(|| format!("Zulvox — {scene_name}"));
        let shared = Arc::new(Mutex::new(world));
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
                has_window: true,
                renderer: None,
            };
            let _server = start_query_server(shared.clone(), cfg)
                .await
                .map_err(|e| format!("failed to start Query API: {e}"))?;
        }
        let window_initial_graphics = graphics_override.or_else(|| {
            if render_profile.is_some_and(|p| p.eq_ignore_ascii_case("standard")) {
                saved_graphics.clone().map(|mut sg| {
                    clamp_graphics_for_render_profile(&mut sg, render_profile);
                    sg
                })
            } else {
                None
            }
        });
        return Ok(DispatchOutcome::RunWindow(Box::new(WindowLaunch {
            world: shared,
            project_root,
            input_map,
            opts: WindowRunOptions {
                present_mode,
                fps_cap,
                width: width.map(|w| w.max(64)),
                height: height.map(|h| h.max(64)),
                window_mode: window_mode_override,
                resizable: resizable_override,
                render_width: render_res.map(|(rw, _)| rw),
                render_height: render_res.map(|(_, rh)| rh),
                title,
                max_frames: max_render_frames,
                graphics_preset,
                initial_graphics: window_initial_graphics,
                open_settings_overlay: settings_overlay,
                builtin_graphics_overlay: manifest
                    .as_ref()
                    .and_then(|m| m.window.builtin_graphics_overlay)
                    .unwrap_or_default(),
                split_screen: split_screen_override.clone(),
                net: net_window_cfg,
                storage_paths: dev_storage_paths,
            },
            save_replay: save_replay.map(ToOwned::to_owned),
            scene_name,
        })));
    }

    // Mode 3: Headless / offscreen-GPU serving Query API worker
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
        let renderer_trait: Option<Arc<dyn RenderBackend>> =
            offscreen_renderer.map(|r| r as Arc<dyn RenderBackend>);
        let cfg = QueryServerConfig {
            bind_ip: IpAddr::from([127, 0, 0, 1]),
            port,
            session_id: session_id.unwrap_or_else(|| format!("ses_{}", seed)),
            kind,
            nonce: None,
            print_ready_line: true,
            has_window: false,
            renderer: renderer_trait,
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
        return Ok(DispatchOutcome::Exit(ExitCode::SUCCESS));
    }

    // Mode 4: Batch headless (or offscreen screenshot / live headless net coordinator) ticks
    let count = frames.unwrap_or(60);
    let net_session_report = if let Some(host_bind) = net_host_arg {
        Some(run_coordinator_session_loop(
            &mut world,
            "host",
            host_bind,
            None,
            net_room,
            "Host",
            players,
            count,
            input_delay,
            max_rollback,
            10_000,
        )?)
    } else if let Some(join_addr) = net_join_arg {
        let role = if net_spectator { "spectate" } else { "join" };
        Some(run_coordinator_session_loop(
            &mut world,
            role,
            net_bind_arg,
            Some(join_addr),
            net_room,
            "Client",
            players,
            count,
            input_delay,
            max_rollback,
            10_000,
        )?)
    } else {
        world.step_n(count);
        None
    };
    if let Some(rpath) = save_replay {
        save_replay_file(&world, &scene_name, rpath)?;
    }
    if let Some(spath) = screenshot
        && let Some(ref r) = offscreen_renderer
    {
        write_screenshot(
            r,
            &world,
            screenshot_width,
            screenshot_height,
            render_res.map(|(rw, _)| rw),
            render_res.map(|(_, rh)| rh),
            pt_frames,
            split_screen_override.as_ref(),
            spath,
        )?;
    }
    let summary = if let Some(ref net_rep) = net_session_report {
        serde_json::json!({
            "summary": world.summary(),
            "digest": world.digest(),
            "netSession": net_rep,
        })
    } else {
        serde_json::json!({
            "summary": world.summary(),
            "digest": world.digest(),
        })
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("summary serializes")
    );
    if let Some(net_rep) = net_session_report
        && !net_rep["ok"].as_bool().unwrap_or(false)
    {
        return Ok(DispatchOutcome::Exit(ExitCode::from(1)));
    }
    Ok(DispatchOutcome::Exit(ExitCode::SUCCESS))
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

fn replay_verify_status_str(status: ReplayVerifyStatus) -> &'static str {
    match status {
        ReplayVerifyStatus::Valid => "valid",
        ReplayVerifyStatus::Diverged => "diverged",
        ReplayVerifyStatus::Invalid => "invalid",
        ReplayVerifyStatus::PartiallyVerifiedLegacy => "partiallyVerifiedLegacy",
    }
}

fn format_replay_verify_text(result: &ReplayVerifyResult) -> String {
    let status = replay_verify_status_str(result.status);
    let mut out = format!(
        "REPLAY VERIFY {}: status={}, ticksVerified={}, checkpointsChecked={}",
        if result.ok { "OK" } else { "FAIL" },
        status,
        result.ticks_verified,
        result.checkpoints_checked
    );
    if let Some(tick) = result.diverged_tick {
        out.push_str(&format!(", divergedTick={tick}"));
    }
    if let Some(ref sub) = result.diverged_subsystem {
        out.push_str(&format!(", divergedSubsystem={sub}"));
    }
    if let Some(ref ent) = result.diverged_entity {
        out.push_str(&format!(", divergedEntity={ent}"));
    }
    if let Some(ref field) = result.diverged_field {
        out.push_str(&format!(", divergedField={field}"));
    }
    if let Some(ref diag) = result.diagnostic {
        out.push_str(&format!("\n  diagnostic: {diag}"));
    }
    out
}

fn cmd_replay_verify(
    target: &Path,
    replay_path: &Path,
    json: bool,
    text: bool,
) -> Result<ExitCode, String> {
    let (resolved_root, resolved_manifest, scene_path) = resolve_target(target)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let raw_scene = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let mut scene = parse_scene_json(&raw_scene)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let raw_replay = fs::read_to_string(replay_path)
        .map_err(|e| format!("failed to read replay {}: {e}", replay_path.display()))?;
    let replay: ReplayFile = serde_json::from_str(&raw_replay)
        .map_err(|e| format!("invalid replay {}: {e}", replay_path.display()))?;

    scene.meta.tick_rate = Some(replay.tick_rate);
    let (mut world, _content_report, _storage) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root,
        &scene_path,
        replay.seed,
        false,
        false,
        None,
    )?;
    let result = verify_replay_world(&mut world, &replay);
    if text && !json {
        println!("{}", format_replay_verify_text(&result));
    } else {
        println!(
            "{}",
            serde_json::to_string_pretty(&result).expect("replay result serializes")
        );
    }
    if result.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn parse_vec3_arg(flag: &str, raw: &str) -> Result<[f32; 3], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("invalid {flag} '{raw}'; expected X,Y,Z"));
    }
    let x = parts[0]
        .parse::<f32>()
        .map_err(|_| format!("invalid {flag} X '{}'", parts[0]))?;
    let y = parts[1]
        .parse::<f32>()
        .map_err(|_| format!("invalid {flag} Y '{}'", parts[1]))?;
    let z = parts[2]
        .parse::<f32>()
        .map_err(|_| format!("invalid {flag} Z '{}'", parts[2]))?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(format!("invalid {flag} '{raw}'; values must be finite"));
    }
    Ok([x, y, z])
}

fn parse_scale_vec3(raw: &str) -> Result<[f32; 3], String> {
    parse_vec3_arg("--scale", raw)
}

fn cmd_ui_check(path: &Path, json: bool, width: u32, height: u32) -> Result<ExitCode, String> {
    let (project_root, manifest, scene_path) = resolve_target(path)?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let (mut viewports, _sample_bindings) = resolve_ui_validation_config(manifest.as_ref());
    let custom = (width.max(1) as f32, height.max(1) as f32);
    if !viewports
        .iter()
        .any(|&(vw, vh)| (vw - custom.0).abs() < 0.5 && (vh - custom.1).abs() < 0.5)
    {
        viewports.push(custom);
    }

    let report = validate_scene_ui_with_project(
        &scene,
        manifest.as_ref(),
        project_root.as_deref(),
        &BTreeMap::new(),
        Some(&viewports),
    );
    if json {
        let out = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize UI report: {e}"))?;
        println!("{out}");
    } else if report.ok {
        println!(
            "UI OK: {} (0 errors, {} warnings)",
            scene_path.display(),
            report.warnings
        );
        for f in &report.findings {
            println!("  [{:?}] {}", f.severity, f.message);
        }
    } else {
        println!(
            "UI FAIL: {} ({} errors, {} warnings)",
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

fn cmd_playtest(path: &Path, seed: u64, max_ticks: u64, json: bool) -> Result<ExitCode, String> {
    let (resolved_root, resolved_manifest, scene_path) = resolve_target(path)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let (mut world, _content_report, _storage) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root,
        &scene_path,
        seed,
        false,
        false,
        None,
    )?;

    let cfg = PlaytestConfig {
        max_ticks,
        ..Default::default()
    };
    let report = run_playtest(&mut world, &cfg);
    if json {
        let out = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize playtest report: {e}"))?;
        println!("{out}");
    } else if report.ok {
        println!(
            "PLAYTEST OK: {} (ticks: {}, goals: {}/{}, scriptErrors: {}, digest: {})",
            scene_path.display(),
            report.ticks,
            report.goals_reached.len(),
            report.goals_total,
            report.script_errors,
            report.digest.overall
        );
    } else {
        println!(
            "PLAYTEST FAIL: {} (ticks: {}, goals: {}/{}, scriptErrors: {}, findings: {})",
            scene_path.display(),
            report.ticks,
            report.goals_reached.len(),
            report.goals_total,
            report.script_errors,
            report.findings.len()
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

fn cmd_feel(path: &Path, seed: u64, json: bool) -> Result<ExitCode, String> {
    let (resolved_root, resolved_manifest, scene_path) = resolve_target(path)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let (mut world, _content_report, _storage) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root,
        &scene_path,
        seed,
        false,
        false,
        None,
    )?;

    let report = measure_character_feel(&mut world);
    if json {
        let out = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize feel report: {e}"))?;
        println!("{out}");
    } else if report.ok {
        println!(
            "FEEL OK: {} (space: {}, jump: {:.2}m / {:.2}s, maxSpeed: {:.2} m/s, t90: {:.2}s, stop: {:.2}m, reversal: {:.2}s, grounded: {}, findings: {})",
            scene_path.display(),
            report.space,
            report.jump_height_m,
            report.jump_airtime_s,
            report.max_speed_mps,
            report.time_to_90pct_speed_s,
            report.stopping_distance_m,
            report.turn_reversal_s,
            report.grounded_at_start,
            report.findings.len()
        );
        for f in &report.findings {
            println!("  [{:?}] {}", f.severity, f.message);
        }
    } else {
        println!(
            "FEEL FAIL: {} (findings: {})",
            scene_path.display(),
            report.findings.len()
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

fn cmd_nav_path(args: NavPathArgs) -> Result<ExitCode, String> {
    let from = parse_vec3_arg("--from", &args.from)?;
    let to = parse_vec3_arg("--to", &args.to)?;
    let (resolved_root, resolved_manifest, scene_path) = resolve_target(&args.path)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let (mut world, _content_report, _storage) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root,
        &scene_path,
        0,
        false,
        false,
        None,
    )?;
    let result = world.find_nav_path(from, to, args.radius);
    let _ = args.json;
    println!(
        "{}",
        serde_json::to_string_pretty(&result).expect("nav path result serializes")
    );
    if result.found {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn cmd_synth(args: SynthArgs) -> Result<ExitCode, String> {
    let mut spec = if let Some(ref preset) = args.preset {
        preset_spec(preset, args.seed).ok_or_else(|| {
            format!(
                "unknown preset '{preset}'; expected one of: {}",
                list_presets().join(", ")
            )
        })?
    } else {
        SynthSpec {
            seed: args.seed,
            ..Default::default()
        }
    };
    if let Some(freq) = args.freq {
        spec.freq_hz = freq;
        spec.notes_hz = None;
    }
    if let Some(duration) = args.duration {
        spec.duration_s = duration;
    }
    let report = synthesize_to_wav_file(&spec, &args.out).map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).expect("synth report serializes")
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_procgen_mesh(args: ProcgenMeshArgs) -> Result<ExitCode, String> {
    let mut spec = MeshGenSpec {
        kind: args.kind.clone(),
        seed: args.seed,
        ..Default::default()
    };
    if let Some(ref s) = args.scale {
        spec.scale = parse_scale_vec3(s)?;
    }
    if let Some(ref c) = args.color {
        let rgba = parse_hex_rgba(c).ok_or_else(|| {
            format!("invalid --color '{c}'; expected #RGB, #RGBA, #RRGGBB, or #RRGGBBAA")
        })?;
        spec.color = [
            srgb_to_linear_channel(rgba[0]),
            srgb_to_linear_channel(rgba[1]),
            srgb_to_linear_channel(rgba[2]),
            rgba[3],
        ];
    }
    let generated = write_mesh_glb(&spec, &args.out)
        .map_err(|e| format!("{e} (valid mesh kinds: {})", list_mesh_kinds().join(", ")))?;
    let summary = serde_json::json!({
        "ok": true,
        "path": args.out.to_string_lossy(),
        "kind": generated.kind,
        "vertexCount": generated.vertex_count,
        "triangleCount": generated.triangle_count,
        "boundsMin": generated.bounds_min,
        "boundsMax": generated.bounds_max,
        "bytes": generated.glb_bytes.len(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("mesh summary serializes")
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_procgen_texture(args: ProcgenTextureArgs) -> Result<ExitCode, String> {
    let spec = TextureGenSpec {
        kind: args.kind.clone(),
        seed: args.seed,
        width: args.width,
        height: args.height,
        primary_color: args.primary,
        secondary_color: args.secondary,
        accent_color: args.accent,
    };
    let generated = write_texture_png(&spec, &args.out).map_err(|e| {
        format!(
            "{e} (valid texture kinds: {})",
            list_texture_kinds().join(", ")
        )
    })?;
    let summary = serde_json::json!({
        "ok": true,
        "path": args.out.to_string_lossy(),
        "kind": generated.kind,
        "width": generated.width,
        "height": generated.height,
        "bytes": generated.png_bytes.len(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("texture summary serializes")
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_procgen_room(args: ProcgenRoomArgs) -> Result<ExitCode, String> {
    let space = match args.space.to_ascii_lowercase().as_str() {
        "3d" => SceneSpace::ThreeD,
        "2d" => SceneSpace::TwoD,
        other => {
            return Err(format!(
                "invalid room space '{other}'; expected '3d' or '2d'"
            ));
        }
    };
    let spec = RoomGenSpec {
        space,
        width: args.width,
        depth: args.depth,
        seed: args.seed,
        obstacle_count: args.obstacles,
        include_goal: true,
    };
    let room = generate_room(&spec);
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(&room)
        .map_err(|e| format!("failed to serialize room: {e}"))?;
    fs::write(&args.out, format!("{json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", args.out.display()))?;
    let summary = serde_json::json!({
        "ok": true,
        "path": args.out.to_string_lossy(),
        "space": space.as_str(),
        "entityCount": room.entities.len(),
        "bounds": room.bounds,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("room summary serializes")
    );
    Ok(ExitCode::SUCCESS)
}

fn cmd_procgen_rigged_character(args: ProcgenRiggedCharacterArgs) -> Result<ExitCode, String> {
    let style = args.style.to_ascii_lowercase();
    if style != "hero" && style != "guardian" {
        return Err(format!(
            "unknown rigged character style '{}'; expected 'hero' or 'guardian'",
            args.style
        ));
    }
    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let spec = RiggedCharacterSpec::preset(&style, args.seed);
    let bytes = write_rigged_character_glb(&spec, &args.out).map_err(|e| e.to_string())?;
    let summary = serde_json::json!({
        "ok": true,
        "path": args.out.to_string_lossy(),
        "style": spec.style,
        "seed": spec.seed,
        "height": spec.height,
        "bytes": bytes.len(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("rigged character summary serializes")
    );
    Ok(ExitCode::SUCCESS)
}

async fn cmd_workspace_serve(args: WorkspaceServeArgs) -> Result<ExitCode, String> {
    let handle = start_workspace_service(args.path, IpAddr::from([127, 0, 0, 1]), args.port)
        .await
        .map_err(|e| format!("failed to start workspace service: {e}"))?;

    let disc_json = serde_json::to_string(&handle.discovery)
        .map_err(|e| format!("failed to serialize discovery JSON: {e}"))?;
    let mut stdout = std::io::stdout();
    writeln!(stdout, "zulvox-workspace-ready {disc_json}")
        .map_err(|e| format!("failed to write ready handshake: {e}"))?;
    stdout
        .flush()
        .map_err(|e| format!("failed to flush stdout: {e}"))?;

    if args.parent_pipe {
        let (eof_tx, eof_rx) = tokio::sync::oneshot::channel::<()>();
        std::thread::spawn(move || {
            let mut buf = [0u8; 64];
            let mut stdin = std::io::stdin();
            loop {
                match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => {
                        let _ = eof_tx.send(());
                        break;
                    }
                    Ok(_) => {}
                }
            }
        });
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = eof_rx => {}
        }
    } else {
        let _ = tokio::signal::ctrl_c().await;
    }

    handle.shutdown();
    handle.wait().await;
    Ok(ExitCode::SUCCESS)
}

fn cmd_ui_compile(args: UiCompileArgs) -> Result<ExitCode, String> {
    let tsx_src = fs::read_to_string(&args.tsx_path)
        .map_err(|e| format!("failed to read TSX {}: {e}", args.tsx_path.display()))?;
    let css_src = match args.css.as_deref() {
        Some(path) => Some(
            fs::read_to_string(path)
                .map_err(|e| format!("failed to read CSS {}: {e}", path.display()))?,
        ),
        None => None,
    };

    let doc = compile_tsx_ui(&tsx_src, css_src.as_deref(), &args.id, &args.name)
        .map_err(|e| format!("TSX UI compile failed: {e}"))?;
    let json = serde_json::to_string_pretty(&doc)
        .map_err(|e| format!("failed to serialize UiDocument: {e}"))?;

    if let Some(ref out_path) = args.out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        fs::write(out_path, format!("{json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    }

    if args.check {
        #[derive(serde::Deserialize)]
        #[serde(untagged)]
        enum StringsFileInput {
            Catalog(zulvox_contract::StringsCatalog),
            Flat(BTreeMap<String, String>),
        }
        let strings: BTreeMap<String, String> = match args.strings.as_deref() {
            Some(path) => {
                let raw = fs::read_to_string(path)
                    .map_err(|e| format!("failed to read strings {}: {e}", path.display()))?;
                let parsed: StringsFileInput = serde_json::from_str(&raw)
                    .map_err(|e| format!("invalid strings JSON {}: {e}", path.display()))?;
                match parsed {
                    StringsFileInput::Catalog(cat) => cat.entries,
                    StringsFileInput::Flat(map) => map,
                }
            }
            None => BTreeMap::new(),
        };
        let bindings = BTreeMap::new();
        let findings = audit_ui_layout(&doc, &strings, &bindings, DEFAULT_VIEWPORTS);
        let errors = findings
            .iter()
            .filter(|f| f.severity == zulvox_contract::RuleSeverity::Error)
            .count();
        let warnings = findings
            .iter()
            .filter(|f| f.severity == zulvox_contract::RuleSeverity::Warning)
            .count();
        if errors == 0 {
            println!(
                "UI OK: {} ({errors} errors, {warnings} warnings)",
                args.tsx_path.display()
            );
            for f in &findings {
                println!("  [{:?}] ({}) {}", f.severity, f.viewport, f.message);
            }
            Ok(ExitCode::SUCCESS)
        } else {
            println!(
                "UI FAIL: {} ({errors} errors, {warnings} warnings)",
                args.tsx_path.display()
            );
            for f in &findings {
                println!(
                    "  [{:?}] ({}) {} — Fix: {}",
                    f.severity, f.viewport, f.message, f.remediation
                );
            }
            Ok(ExitCode::from(1))
        }
    } else {
        if args.out.is_none() {
            println!("{json}");
        }
        Ok(ExitCode::SUCCESS)
    }
}

fn cmd_edit(args: EditArgs) -> Result<ExitCode, String> {
    let exe_name = if cfg!(windows) {
        "zulvox-editor.exe"
    } else {
        "zulvox-editor"
    };
    let current = std::env::current_exe()
        .map_err(|e| format!("failed to resolve current executable: {e}"))?;
    let editor_bin = current
        .parent()
        .ok_or_else(|| "current executable has no parent directory".to_string())?
        .join(exe_name);
    if !editor_bin.is_file() {
        return Err(format!(
            "sibling editor binary not found at {}",
            editor_bin.display()
        ));
    }
    let status = std::process::Command::new(&editor_bin)
        .arg(&args.path)
        .arg("--width")
        .arg(args.width.to_string())
        .arg("--height")
        .arg(args.height.to_string())
        .status()
        .map_err(|e| format!("failed to launch {}: {e}", editor_bin.display()))?;
    match status.code() {
        Some(code) => Ok(ExitCode::from(code.clamp(0, 255) as u8)),
        None => Ok(ExitCode::FAILURE),
    }
}

fn write_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    Ok(())
}

fn prepare_profile_world(
    path: &Path,
    seed: u64,
    budget_ms: Option<f64>,
) -> Result<(World, ContentLoadReport, PathBuf), String> {
    let (resolved_root, resolved_manifest, scene_path) = resolve_target(path)?;
    let project_root = detect_project_root(None, resolved_root, &scene_path);
    let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())?;
    let raw = fs::read_to_string(&scene_path)
        .map_err(|e| format!("failed to read scene {}: {e}", scene_path.display()))?;
    let scene = parse_scene_json(&raw)
        .map_err(|e| format!("invalid scene {}: {e}", scene_path.display()))?;

    let (mut world, content_report, _storage) = build_host_world(
        scene,
        manifest.as_ref(),
        project_root,
        &scene_path,
        seed,
        false,
        false,
        None,
    )?;
    if let Some(budget) = budget_ms {
        world.profiler.set_budget_ms(budget);
    }
    Ok((world, content_report, scene_path))
}

fn cmd_profile(args: ProfileArgs) -> Result<ExitCode, String> {
    if let Some(budget_ms) = args.budget_ms
        && (!budget_ms.is_finite() || budget_ms <= 0.0)
    {
        return Err(format!(
            "invalid --budget-ms '{budget_ms}'; expected a finite value > 0"
        ));
    }

    let (mut world, _content_report, scene_path) =
        prepare_profile_world(&args.path, args.seed, args.budget_ms)?;

    world.step_n(args.frames);

    let summary = world.profile_summary();
    if let Some(ref out_path) = args.out {
        write_parent_dir(out_path)?;
        let text = serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("failed to serialize profile summary: {e}"))?;
        fs::write(out_path, format!("{text}\n"))
            .map_err(|e| format!("failed to write {}: {e}", out_path.display()))?;
    }
    if let Some(ref trace_path) = args.trace {
        write_parent_dir(trace_path)?;
        let trace = world.profile_trace();
        let text = serde_json::to_string_pretty(&trace)
            .map_err(|e| format!("failed to serialize profile trace: {e}"))?;
        fs::write(trace_path, format!("{text}\n"))
            .map_err(|e| format!("failed to write {}: {e}", trace_path.display()))?;
    }

    if args.why {
        let report = world.profile_why(args.budget_ms);
        if args.json {
            let text = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize profile why report: {e}"))?;
            println!("{text}");
        } else {
            let status = if report.ok { "OK" } else { "OVER BUDGET" };
            println!(
                "PROFILE WHY {status}: {} ({})",
                scene_path.display(),
                report.summary
            );
            for cause in &report.causes {
                println!(
                    "  [{}] {} avg={:.3}ms max={:.3}ms share={:.1}% — {}",
                    cause.severity,
                    cause.subsystem,
                    cause.avg_ms,
                    cause.max_ms,
                    cause.share_pct,
                    cause.recommendation
                );
            }
        }
    } else if args.json {
        let text = serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("failed to serialize profile summary: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "PROFILE: {} (samples: {}, budget: {:.2}ms, mean: {:.3}ms, p95: {:.3}ms, p99: {:.3}ms, max: {:.3}ms, overBudget: {})",
            scene_path.display(),
            summary.sample_count,
            summary.target_budget_ms,
            summary.mean_total_ms,
            summary.p95_total_ms,
            summary.p99_total_ms,
            summary.max_total_ms,
            summary.over_budget_ticks
        );
        for sub in &summary.subsystems {
            println!(
                "  {:<8} avg={:.3}ms p95={:.3}ms max={:.3}ms share={:.1}%",
                sub.name, sub.avg_ms, sub.p95_ms, sub.max_ms, sub.share_pct
            );
        }
    }

    Ok(ExitCode::SUCCESS)
}

fn cmd_profile_diff(args: ProfileDiffArgs) -> Result<ExitCode, String> {
    if !args.threshold_pct.is_finite() || args.threshold_pct < 0.0 {
        return Err(format!(
            "invalid --threshold-pct '{}'; expected a finite value >= 0",
            args.threshold_pct
        ));
    }
    let before_raw = fs::read_to_string(&args.before)
        .map_err(|e| format!("failed to read {}: {e}", args.before.display()))?;
    let after_raw = fs::read_to_string(&args.after)
        .map_err(|e| format!("failed to read {}: {e}", args.after.display()))?;
    let before: ProfileSummary = serde_json::from_str(&before_raw)
        .map_err(|e| format!("invalid ProfileSummary {}: {e}", args.before.display()))?;
    let after: ProfileSummary = serde_json::from_str(&after_raw)
        .map_err(|e| format!("invalid ProfileSummary {}: {e}", args.after.display()))?;

    let report = diff_profiles(&before, &after, args.threshold_pct);
    if args.json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize profile diff: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "PROFILE DIFF [{}] (threshold: {:.1}%)",
            report.verdict.to_uppercase(),
            report.regression_threshold_pct
        );
        println!(
            "  mean: {:.3}ms -> {:.3}ms ({:+.3}ms, {:+.1}%, {})",
            report.mean_total.before_ms,
            report.mean_total.after_ms,
            report.mean_total.delta_ms,
            report.mean_total.pct_change,
            report.mean_total.status
        );
        println!(
            "  p95:  {:.3}ms -> {:.3}ms ({:+.3}ms, {:+.1}%, {})",
            report.p95_total.before_ms,
            report.p95_total.after_ms,
            report.p95_total.delta_ms,
            report.p95_total.pct_change,
            report.p95_total.status
        );
        println!(
            "  p99:  {:.3}ms -> {:.3}ms ({:+.3}ms, {:+.1}%, {})",
            report.p99_total.before_ms,
            report.p99_total.after_ms,
            report.p99_total.delta_ms,
            report.p99_total.pct_change,
            report.p99_total.status
        );
        for sub in &report.subsystems {
            println!(
                "  {:<8} {:.3}ms -> {:.3}ms ({:+.3}ms, {:+.1}%, {})",
                sub.name,
                sub.before_avg_ms,
                sub.after_avg_ms,
                sub.delta_ms,
                sub.pct_change,
                sub.status
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_shader_check(file: &Path, json: bool) -> Result<ExitCode, String> {
    let source = fs::read_to_string(file)
        .map_err(|e| format!("failed to read shader {}: {e}", file.display()))?;
    let label = file.to_string_lossy();
    let report = validate_wgsl_source(&source, Some(&label));
    if json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize shader report: {e}"))?;
        println!("{text}");
    } else if report.ok {
        println!(
            "SHADER OK: {} (expressions: {}, shade_surface: {}, 0 errors, {} warnings)",
            file.display(),
            report.expression_count,
            report.has_shade_surface,
            report.warnings
        );
        for f in &report.findings {
            println!("  [{:?}] {}", f.severity, f.message);
        }
    } else {
        println!(
            "SHADER FAIL: {} ({} errors, {} warnings)",
            file.display(),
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

fn cmd_shader_templates(json: bool) -> Result<ExitCode, String> {
    let templates = list_shader_templates();
    if json {
        let text = serde_json::to_string_pretty(&templates)
            .map_err(|e| format!("failed to serialize shader templates: {e}"))?;
        println!("{text}");
    } else {
        for tpl in &templates {
            println!("{} — {} [{}]", tpl.name, tpl.summary, tpl.params.join(", "));
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_prefab_list(project: &Path, json: bool) -> Result<ExitCode, String> {
    let ws = Workspace::open(project)
        .map_err(|e| format!("failed to open project {}: {e}", project.display()))?;
    let prefabs = ws
        .list_prefabs()
        .map_err(|e| format!("failed to list prefabs: {e}"))?;
    if json {
        let text = serde_json::to_string_pretty(&serde_json::json!({ "prefabs": prefabs }))
            .map_err(|e| format!("failed to serialize prefab list: {e}"))?;
        println!("{text}");
    } else if prefabs.is_empty() {
        println!("No prefabs found in {}", project.display());
    } else {
        for p in &prefabs {
            println!("{p}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_prefab_instantiate(args: PrefabInstantiateArgs) -> Result<ExitCode, String> {
    let pos = parse_vec3_arg("--pos", &args.pos)?;
    let mut ws = Workspace::open(&args.project)
        .map_err(|e| format!("failed to open project {}: {e}", args.project.display()))?;
    let summary = format!("Instantiated prefab '{}' as '{}'", args.prefab, args.id);
    let outcome = ws
        .instantiate_prefab_into_scene(
            &args.prefab,
            &args.id,
            pos,
            None,
            None,
            None,
            args.scene.as_deref(),
            "cli",
            &summary,
        )
        .map_err(|e| format!("failed to instantiate prefab: {e}"))?;
    if args.json {
        let text = serde_json::to_string_pretty(&outcome)
            .map_err(|e| format!("failed to serialize prefab outcome: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "PREFAB INSTANTIATED: {} -> {} ({} entities, revision: {})",
            outcome.prefab_path,
            outcome.scene_path,
            outcome.entity_ids.len(),
            outcome.revision_id
        );
        for eid in &outcome.entity_ids {
            println!("  + {eid}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_strings_check(project: &Path, scene: Option<&str>, json: bool) -> Result<ExitCode, String> {
    let ws = Workspace::open(project)
        .map_err(|e| format!("failed to open project {}: {e}", project.display()))?;
    let report = ws
        .audit_strings(scene, None)
        .map_err(|e| format!("failed to audit strings: {e}"))?;
    if json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize strings report: {e}"))?;
        println!("{text}");
    } else if report.ok {
        println!(
            "STRINGS OK: {} (base: {}, locales: [{}], keys: {})",
            project.display(),
            report.base_locale,
            report.locales.join(", "),
            report.total_keys
        );
    } else {
        println!(
            "STRINGS FAIL: {} (base: {}, locales: [{}], keys: {})",
            project.display(),
            report.base_locale,
            report.locales.join(", "),
            report.total_keys
        );
        for (loc, keys) in &report.missing_by_locale {
            println!("  [missing/{loc}] {}", keys.join(", "));
        }
    }
    if !json {
        for (loc, keys) in &report.extra_by_locale {
            println!("  [extra/{loc}] {}", keys.join(", "));
        }
    }
    if report.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn cmd_save_inspect(file: &Path, json: bool) -> Result<ExitCode, String> {
    let raw = fs::read_to_string(file)
        .map_err(|e| format!("failed to read save file {}: {e}", file.display()))?;
    let doc: SaveSlotDocument = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid save file {}: {e}", file.display()))?;
    let valid = doc.verify_checksum();
    if json {
        let val = serde_json::json!({
            "slot": doc.slot,
            "scene": doc.scene,
            "tick": doc.tick,
            "seed": doc.seed,
            "timestampUnixS": doc.timestamp_unix_s,
            "goalsReached": doc.goals_reached,
            "playerPosition": doc.player_position,
            "stateDigest": doc.state_digest,
            "checksum": doc.checksum,
            "checksumValid": valid,
        });
        let text = serde_json::to_string_pretty(&val)
            .map_err(|e| format!("failed to serialize save inspect output: {e}"))?;
        println!("{text}");
    } else {
        let status = if valid { "OK" } else { "CHECKSUM INVALID" };
        println!(
            "SAVE {status}: slot={} scene={} tick={} seed={} goals=[{}] checksumValid={valid}",
            doc.slot,
            doc.scene,
            doc.tick,
            doc.seed,
            doc.goals_reached.join(", ")
        );
    }
    if valid {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn parse_export_target(raw: &str) -> Result<ExportTarget, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "windows" | "win" => Ok(ExportTarget::Windows),
        "linux" => Ok(ExportTarget::Linux),
        "macos" | "mac" | "darwin" => Ok(ExportTarget::Macos),
        "android" | "apk" | "aab" => Ok(ExportTarget::Android),
        "ios" | "ipa" | "iphoneos" => Ok(ExportTarget::Ios),
        "web" | "wasm" => Ok(ExportTarget::Web),
        other => Err(format!(
            "unknown export target '{other}'; expected one of: windows, linux, macos, android, ios, web"
        )),
    }
}

fn parse_export_profile(raw: &str) -> Result<ExportProfile, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "release" => Ok(ExportProfile::Release),
        "debug" => Ok(ExportProfile::Debug),
        other => Err(format!(
            "unknown export profile '{other}'; expected one of: release, debug"
        )),
    }
}

fn detect_workspace_root() -> Result<PathBuf, String> {
    let cwd =
        std::env::current_dir().map_err(|e| format!("failed to read current directory: {e}"))?;
    for anc in cwd.ancestors() {
        if anc.join("Cargo.toml").is_file() && anc.join("benchmarks").is_dir() {
            return Ok(anc.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors() {
            if anc.join("Cargo.toml").is_file() && anc.join("benchmarks").is_dir() {
                return Ok(anc.to_path_buf());
            }
        }
    }
    Err(format!(
        "could not locate Zulvox workspace root (Cargo.toml + benchmarks/) from {}",
        cwd.display()
    ))
}

fn cmd_export(args: ExportArgs) -> Result<ExitCode, String> {
    let target = parse_export_target(&args.target)?;
    let profile = parse_export_profile(&args.profile)?;
    let project_root = if args
        .project
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n == "zulvox.project.json")
    {
        args.project
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        args.project
    };

    let cfg = ExportConfig {
        project_root,
        target,
        out_dir: args.out,
        profile,
        player_bin: args.player_bin,
        require_tsc: args.require_tsc,
        skip_validation: args.skip_validation,
    };

    match export_project(&cfg) {
        Ok(report) => {
            if args.json {
                let text = serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("failed to serialize export report: {e}"))?;
                println!("{text}");
            } else {
                let status = if report.ok { "OK" } else { "FAIL" };
                println!(
                    "EXPORT {status}: {} -> {} (target={}, profile={}, embedded={}, entries={}, bytes={}, sha256={})",
                    report.project_name,
                    report.primary_artifact,
                    report.target.as_str(),
                    report.profile.as_str(),
                    report.native_binary_embedded,
                    report.entry_count,
                    report.total_bytes,
                    report.archive_sha256
                );
                for art in &report.artifacts {
                    println!("  + {art}");
                }
            }
            if report.ok {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
        Err(err) => {
            if args.json {
                let val = serde_json::json!({
                    "ok": false,
                    "target": target.as_str(),
                    "profile": profile.as_str(),
                    "error": err.to_string(),
                });
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| format!("failed to serialize export error: {e}"))?;
                println!("{text}");
            } else {
                println!("EXPORT FAIL ({}): {err}", target.as_str());
            }
            Ok(ExitCode::from(1))
        }
    }
}

fn cmd_export_verify(args: ExportVerifyArgs) -> Result<ExitCode, String> {
    match verify_export_target(&args.target_path) {
        Ok(val) => {
            let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            if args.json {
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| format!("failed to serialize export verify report: {e}"))?;
                println!("{text}");
            } else {
                let status = if ok { "OK" } else { "FAIL" };
                if val.get("wasmValid").is_some() {
                    let wasm_valid = val
                        .get("wasmValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let pak_valid = val
                        .get("pakValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let bundle_valid = val
                        .get("bundleValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let sri_valid = val
                        .get("sriValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let release_ok = val
                        .get("releaseOk")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    println!(
                        "EXPORT VERIFY {status}: {} (type=web, wasmValid={wasm_valid}, pakValid={pak_valid}, bundleValid={bundle_valid}, sriValid={sri_valid}, releaseOk={release_ok})",
                        args.target_path.display()
                    );
                } else if let Some(btype) = val.get("type").and_then(|v| v.as_str()) {
                    let pak_valid = val
                        .get("pakValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let cs_valid = val
                        .get("checksumsValid")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let scaffold = val
                        .get("scaffoldOnly")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let rt_status = val
                        .get("runtimeStatus")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown");
                    let release_ok = val
                        .get("releaseOk")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    println!(
                        "EXPORT VERIFY {status}: {} (type={btype}, pakValid={pak_valid}, checksumsValid={cs_valid}, scaffoldOnly={scaffold}, runtimeStatus={rt_status}, releaseOk={release_ok})",
                        args.target_path.display()
                    );
                } else {
                    let embedded = val
                        .get("embedded")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let entries = val.get("entryCount").and_then(|v| v.as_u64()).unwrap_or(0);
                    let bytes = val.get("pakByteLen").and_then(|v| v.as_u64()).unwrap_or(0);
                    let sha = val
                        .get("archiveSha256")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    println!(
                        "EXPORT VERIFY {status}: {} (embedded={embedded}, entries={entries}, bytes={bytes}, sha256={sha})",
                        args.target_path.display()
                    );
                }
                if let Some(errs) = val.get("errors").and_then(|v| v.as_array()) {
                    for e in errs {
                        if let Some(s) = e.as_str() {
                            println!("  [error] {s}");
                        } else {
                            println!("  [error] {e}");
                        }
                    }
                }
            }
            if ok {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
        Err(err) => {
            if args.json {
                let val = serde_json::json!({
                    "ok": false,
                    "path": args.target_path.to_string_lossy(),
                    "error": err.to_string(),
                });
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| format!("failed to serialize export verify error: {e}"))?;
                println!("{text}");
            } else {
                println!("EXPORT VERIFY FAIL: {} — {err}", args.target_path.display());
            }
            Ok(ExitCode::from(1))
        }
    }
}

fn cmd_export_sign(args: ExportSignArgs) -> Result<ExitCode, String> {
    if args.probe {
        let probe = probe_signing_tools();
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&probe)
                    .map_err(|e| format!("failed to serialize probe: {e}"))?
            );
        } else {
            println!("SIGNING TOOLS (host={}):", probe.host_os);
            for (tool, avail) in &probe.tools {
                let state = if avail.available {
                    "available"
                } else {
                    "missing"
                };
                let p = avail.path.as_deref().unwrap_or("-");
                println!("  - {tool}: {state} ({p})");
            }
        }
        return Ok(ExitCode::SUCCESS);
    }

    let Some(path) = args.path else {
        return Err("missing artifact <PATH>; pass <PATH> or --probe".to_string());
    };

    if args.verify_checksums {
        let rep = verify_release_checksums(&path);
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&rep)
                    .map_err(|e| format!("failed to serialize checksum report: {e}"))?
            );
        } else {
            let st = if rep.ok { "OK" } else { "FAIL" };
            println!(
                "CHECKSUMS {st}: {} (files={}, sri={})",
                rep.dir, rep.checked_files, rep.sri_checked
            );
            for err in &rep.errors {
                println!("  [error] {err}");
            }
        }
        return Ok(if rep.ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        });
    }

    let Some(target_raw) = args.target.as_deref() else {
        return Err("missing --target <windows|linux|macos|android|ios|web>".to_string());
    };
    let target = parse_export_target(target_raw)?;
    let cfg = SigningConfig {
        target,
        artifact_path: path,
        identity: args.identity,
        keystore: args.keystore,
        entitlements: args.entitlements,
        timestamp_url: args.timestamp_url,
        apple_team_id: args.apple_team_id,
        dry_run: !args.execute,
    };
    let rep = execute_signing_plan(&cfg).map_err(|e| format!("export-sign failed: {e}"))?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep)
                .map_err(|e| format!("failed to serialize signing report: {e}"))?
        );
    } else {
        let st = if rep.ok { "OK" } else { "FAIL" };
        println!(
            "EXPORT SIGN {st}: target={} dryRun={} executed={} steps={}",
            rep.target.as_str(),
            rep.dry_run,
            rep.executed,
            rep.steps.len()
        );
        for s in &rep.steps {
            println!(
                "  - {} ({}, available={})",
                s.label, s.program, s.tool_available
            );
        }
    }
    Ok(if rep.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn cmd_export_matrix(args: ExportMatrixArgs) -> Result<ExitCode, String> {
    let profile = parse_export_profile(&args.profile)?;
    let mut targets = Vec::new();
    for raw in args.targets.split(',') {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let target = parse_export_target(trimmed)?;
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    if targets.is_empty() {
        return Err("no valid export targets supplied to --targets".to_string());
    }

    let workspace_root = detect_workspace_root()?;
    let all_cases = default_benchmark_cases(&workspace_root);
    let cases = if let Some(ref csv) = args.benchmarks {
        let requested: Vec<&str> = csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if requested.is_empty() {
            return Err("no valid benchmark names supplied to --benchmarks".to_string());
        }
        let valid_names: Vec<&str> = all_cases.iter().map(|c| c.name.as_str()).collect();
        for name in &requested {
            if !valid_names.contains(name) {
                return Err(format!(
                    "unknown benchmark '{name}'; valid benchmarks: {}",
                    valid_names.join(", ")
                ));
            }
        }
        all_cases
            .into_iter()
            .filter(|c| requested.contains(&c.name.as_str()))
            .collect()
    } else {
        all_cases
    };

    let report = run_export_matrix(
        &cases,
        &targets,
        profile,
        &args.out,
        args.require_tsc,
        args.player_bin.as_deref(),
        args.linux_player_bin.as_deref(),
    );

    if args.json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize export matrix report: {e}"))?;
        println!("{text}");
    } else {
        let status = if report.ok { "OK" } else { "FAIL" };
        let target_names: Vec<&str> = report.targets.iter().map(|t| t.as_str()).collect();
        println!(
            "EXPORT MATRIX {status}: profile={} targets=[{}] passed={}/{} failed={}",
            report.profile.as_str(),
            target_names.join(","),
            report.passed_cases,
            report.total_cases,
            report.failed_cases
        );
        for res in &report.results {
            let row_status = if res.ok { "PASS" } else { "FAIL" };
            let digest_state = match res.digest_match {
                Some(true) => "match",
                Some(false) => "mismatch",
                None => "-",
            };
            println!(
                "  {row_status}  {:<7}  {:<20}  pkg={:<5}  embedded={:<5}  pak={:<5}  test={:<5}  release={:<5}  runtime={:<11}  scaffold={:<5}  digest={:<8}  bytes={:<10}  ms={:<6}  {}",
                res.target.as_str(),
                res.name,
                res.package_ok,
                res.native_binary_embedded,
                res.pak_valid,
                res.test_ok,
                res.release_ok,
                format!("{:?}", res.runtime_status),
                res.scaffold_only,
                digest_state,
                res.total_bytes,
                res.duration_ms,
                res.details
            );
        }
    }

    if report.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn resolve_project_dir(path: &Path) -> PathBuf {
    if path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| n == "zulvox.project.json")
    {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        path.to_path_buf()
    }
}

fn parse_asset_gen_kind(raw: &str) -> Result<AssetGenKind, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mesh" => Ok(AssetGenKind::Mesh),
        "texture" => Ok(AssetGenKind::Texture),
        "audio" => Ok(AssetGenKind::Audio),
        "shader" => Ok(AssetGenKind::Shader),
        other => Err(format!(
            "unknown asset kind '{other}'; expected one of: mesh, texture, audio, shader"
        )),
    }
}

fn contract_freeze_diffs(
    expected: &ContractFreezeSnapshot,
    actual: &ContractFreezeSnapshot,
) -> Vec<String> {
    let mut diffs = Vec::new();
    if expected.contract_version != actual.contract_version {
        diffs.push(format!(
            "contractVersion: expected '{}', found '{}'",
            expected.contract_version, actual.contract_version
        ));
    }
    if expected.schema_version != actual.schema_version {
        diffs.push(format!(
            "schemaVersion: expected {}, found {}",
            expected.schema_version, actual.schema_version
        ));
    }
    if expected.query_api_version != actual.query_api_version {
        diffs.push(format!(
            "queryApiVersion: expected '{}', found '{}'",
            expected.query_api_version, actual.query_api_version
        ));
    }
    if expected.mcp_protocol_version != actual.mcp_protocol_version {
        diffs.push(format!(
            "mcpProtocolVersion: expected '{}', found '{}'",
            expected.mcp_protocol_version, actual.mcp_protocol_version
        ));
    }
    if expected.builtin_assets != actual.builtin_assets {
        diffs.push(format!(
            "builtinAssets: expected {} entries, found {} entries",
            expected.builtin_assets.len(),
            actual.builtin_assets.len()
        ));
    }
    if expected.component_kinds != actual.component_kinds {
        diffs.push(format!(
            "componentKinds: expected {} entries, found {} entries",
            expected.component_kinds.len(),
            actual.component_kinds.len()
        ));
    }
    if expected.rule_codes != actual.rule_codes {
        diffs.push(format!(
            "ruleCodes: expected {} entries, found {} entries",
            expected.rule_codes.len(),
            actual.rule_codes.len()
        ));
    }
    if expected.schemas != actual.schemas {
        let mut changed = Vec::new();
        for (name, exp_val) in &expected.schemas {
            match actual.schemas.get(name) {
                Some(act_val) if act_val == exp_val => {}
                Some(_) => changed.push(format!("{name} (modified)")),
                None => changed.push(format!("{name} (missing)")),
            }
        }
        for name in actual.schemas.keys() {
            if !expected.schemas.contains_key(name) {
                changed.push(format!("{name} (extra)"));
            }
        }
        diffs.push(format!("schemas: {}", changed.join(", ")));
    }
    if expected.contract_sha256 != actual.contract_sha256 {
        diffs.push(format!(
            "contractSha256: expected '{}', found '{}'",
            expected.contract_sha256, actual.contract_sha256
        ));
    }
    diffs
}

fn cmd_contract_freeze(args: ContractFreezeArgs) -> Result<ExitCode, String> {
    if args.extended {
        let snapshot = build_extended_contract_freeze_snapshot();
        let canonical_json = serde_json::to_string_pretty(&snapshot)
            .map_err(|e| format!("failed to serialize extended contract freeze snapshot: {e}"))?;
        let expected_text = format!("{canonical_json}\n");

        if let Some(ref out_path) = args.out {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed to create output directory {}: {e}",
                        parent.display()
                    )
                })?;
            }
            fs::write(out_path, expected_text.as_bytes()).map_err(|e| {
                format!(
                    "failed to write extended contract freeze snapshot {}: {e}",
                    out_path.display()
                )
            })?;
        }

        if let Some(ref check_path) = args.check {
            let raw = fs::read_to_string(check_path).map_err(|e| {
                format!(
                    "failed to read extended contract freeze file {}: {e}",
                    check_path.display()
                )
            })?;
            let existing: ExtendedContractFreezeSnapshot =
                serde_json::from_str(&raw).map_err(|e| {
                    format!(
                        "invalid extended contract freeze JSON at {}: {e}",
                        check_path.display()
                    )
                })?;
            let normalized_raw = raw.replace("\r\n", "\n");
            let matches = normalized_raw == expected_text
                && existing.contract_sha256 == snapshot.contract_sha256
                && existing.base_contract_sha256 == snapshot.base_contract_sha256;

            if args.json {
                let out = serde_json::json!({
                    "ok": matches,
                    "extended": true,
                    "path": check_path.to_string_lossy(),
                    "schemaCount": snapshot.schemas.len(),
                    "baseContractSha256": snapshot.base_contract_sha256,
                    "contractSha256": snapshot.contract_sha256,
                    "fileSha256": existing.contract_sha256,
                });
                let text = serde_json::to_string_pretty(&out)
                    .map_err(|e| format!("failed to serialize extended freeze check: {e}"))?;
                println!("{text}");
            } else if matches {
                println!(
                    "EXTENDED CONTRACT FREEZE OK: {} (version={}, schemas={}, sha256={})",
                    check_path.display(),
                    snapshot.contract_version,
                    snapshot.schemas.len(),
                    snapshot.contract_sha256
                );
            } else {
                println!(
                    "EXTENDED CONTRACT FREEZE MISMATCH: {} (expected sha256={}, found sha256={})",
                    check_path.display(),
                    snapshot.contract_sha256,
                    existing.contract_sha256
                );
            }
            return Ok(if matches {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            });
        }

        if args.json {
            println!("{canonical_json}");
        } else {
            println!(
                "EXTENDED CONTRACT FREEZE: version={} schemas={} baseSha256={} sha256={}",
                snapshot.contract_version,
                snapshot.schemas.len(),
                snapshot.base_contract_sha256,
                snapshot.contract_sha256
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    let snapshot = build_contract_freeze_snapshot();
    let canonical_json = serde_json::to_string_pretty(&snapshot)
        .map_err(|e| format!("failed to serialize contract freeze snapshot: {e}"))?;
    let expected_text = format!("{canonical_json}\n");

    if let Some(ref out_path) = args.out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create output directory {}: {e}",
                    parent.display()
                )
            })?;
        }
        fs::write(out_path, expected_text.as_bytes()).map_err(|e| {
            format!(
                "failed to write contract freeze snapshot {}: {e}",
                out_path.display()
            )
        })?;
    }

    if let Some(ref check_path) = args.check {
        let raw = fs::read_to_string(check_path).map_err(|e| {
            format!(
                "failed to read contract freeze file {}: {e}",
                check_path.display()
            )
        })?;
        let existing: ContractFreezeSnapshot = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "invalid contract freeze JSON at {}: {e}",
                check_path.display()
            )
        })?;
        // Round-trip `expected_text` once so `contract_freeze_diffs` does not report a spurious
        // 1-ULP float diff when `serde_json` parses `f32 as f64` schema defaults without
        // `float_roundtrip`. Exact canonical equality is checked against `expected_text`.
        let expected_roundtrip: ContractFreezeSnapshot = serde_json::from_str(&expected_text)
            .map_err(|e| format!("failed to round-trip expected contract freeze JSON: {e}"))?;
        let normalized_raw = raw.replace("\r\n", "\n");
        let matches =
            normalized_raw == expected_text && existing.contract_sha256 == snapshot.contract_sha256;
        let diffs = if matches {
            Vec::new()
        } else {
            let mut d = contract_freeze_diffs(&expected_roundtrip, &existing);
            if d.is_empty() {
                d.push("canonical JSON content differs from current contract".to_string());
            }
            d
        };

        if args.json {
            let out = serde_json::json!({
                "ok": matches,
                "path": check_path.to_string_lossy(),
                "contractSha256": snapshot.contract_sha256,
                "fileSha256": existing.contract_sha256,
                "diffs": diffs,
            });
            let text = serde_json::to_string_pretty(&out)
                .map_err(|e| format!("failed to serialize contract freeze check: {e}"))?;
            println!("{text}");
        } else if matches {
            println!(
                "CONTRACT FREEZE OK: {} (version={}, schema={}, sha256={})",
                check_path.display(),
                snapshot.contract_version,
                snapshot.schema_version,
                snapshot.contract_sha256
            );
        } else {
            println!(
                "CONTRACT FREEZE MISMATCH: {} (expected sha256={}, found sha256={})",
                check_path.display(),
                snapshot.contract_sha256,
                existing.contract_sha256
            );
            for diff in &diffs {
                println!("  - {diff}");
            }
        }
        return if matches {
            Ok(ExitCode::SUCCESS)
        } else {
            Ok(ExitCode::from(1))
        };
    }

    if args.json {
        println!("{canonical_json}");
    } else if let Some(ref out_path) = args.out {
        println!(
            "CONTRACT FREEZE WROTE: {} (version={}, schema={}, assets={}, components={}, rules={}, schemas={}, sha256={})",
            out_path.display(),
            snapshot.contract_version,
            snapshot.schema_version,
            snapshot.builtin_assets.len(),
            snapshot.component_kinds.len(),
            snapshot.rule_codes.len(),
            snapshot.schemas.len(),
            snapshot.contract_sha256
        );
    } else {
        println!(
            "CONTRACT FREEZE: version={} schema={} query={} mcp={} assets={} components={} rules={} schemas={} sha256={}",
            snapshot.contract_version,
            snapshot.schema_version,
            snapshot.query_api_version,
            snapshot.mcp_protocol_version,
            snapshot.builtin_assets.len(),
            snapshot.component_kinds.len(),
            snapshot.rule_codes.len(),
            snapshot.schemas.len(),
            snapshot.contract_sha256
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn discover_workspace_projects(workspace_root: &Path) -> Vec<PathBuf> {
    let mut projects = Vec::new();
    for group in ["games", "benchmarks"] {
        let dir = workspace_root.join(group);
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        subdirs.sort();
        for sub in subdirs {
            if sub.is_dir() && sub.join("zulvox.project.json").is_file() {
                projects.push(sub);
            }
        }
    }
    projects
}

fn cmd_release_gate(args: ReleaseGateArgs) -> Result<ExitCode, String> {
    let workspace_root = detect_workspace_root()?;
    let mut failures: Vec<String> = Vec::new();

    // 1. Base v3.4.0 contract freeze & extended contract freeze.
    let freeze_ok = {
        let snap = build_contract_freeze_snapshot();
        let path = workspace_root.join("docs/contract/v3.4.0-freeze.json");
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let expected = format!(
                    "{}\n",
                    serde_json::to_string_pretty(&snap).unwrap_or_default()
                );
                let ok = raw.replace("\r\n", "\n") == expected;
                if !ok {
                    failures.push("v3.4.0-freeze.json mismatch".to_string());
                }
                ok
            }
            Err(e) => {
                failures.push(format!("missing docs/contract/v3.4.0-freeze.json: {e}"));
                false
            }
        }
    };

    let ext_freeze_ok = {
        let snap = build_extended_contract_freeze_snapshot();
        let path = workspace_root.join("docs/contract/v3.4.0-extended-freeze.json");
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let expected = format!(
                    "{}\n",
                    serde_json::to_string_pretty(&snap).unwrap_or_default()
                );
                let ok = raw.replace("\r\n", "\n") == expected;
                if !ok {
                    failures.push("v3.4.0-extended-freeze.json mismatch".to_string());
                }
                ok
            }
            Err(e) => {
                failures.push(format!(
                    "missing docs/contract/v3.4.0-extended-freeze.json: {e}"
                ));
                false
            }
        }
    };

    // 2. Docgen parity.
    let docgen_ok = {
        let expected = render_for_ai_markdown().replace("\r\n", "\n");
        let path = workspace_root.join("docs/for-ai/zulvox-for-ai.md");
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let ok = raw.replace("\r\n", "\n") == expected;
                if !ok {
                    failures
                        .push("docs/for-ai/zulvox-for-ai.md out of sync with docgen".to_string());
                }
                ok
            }
            Err(e) => {
                failures.push(format!("missing docs/for-ai/zulvox-for-ai.md: {e}"));
                false
            }
        }
    };

    // 3. Validate all projects/scenes + typecheck --require-tsc + run all selftest scenarios.
    let projects = discover_workspace_projects(&workspace_root);
    let mut scenes_checked = 0usize;
    let mut builds_passed = 0usize;
    let mut scenarios_passed = 0usize;
    let mut scenarios_total = 0usize;

    for proj in &projects {
        let tree = validate_project_tree(proj);
        scenes_checked += tree.scenes_checked.len();
        if !tree.ok {
            failures.push(format!(
                "validate_project_tree failed for {}: {} error(s)",
                proj.display(),
                tree.errors
            ));
        }
        let tc = typecheck_project(proj, true);
        if tc.ok {
            builds_passed += 1;
        } else {
            failures.push(format!("tsc failed for {}", proj.display()));
        }

        for sc_rel in &tree.selftests_checked {
            scenarios_total += 1;
            let (sc_name, scenario) = match load_scenario(sc_rel, Some(proj)) {
                Ok(v) => v,
                Err(e) => {
                    failures.push(format!(
                        "load_scenario failed ({} / {sc_rel}): {e}",
                        proj.display()
                    ));
                    continue;
                }
            };
            let manifest_raw = fs::read_to_string(proj.join("zulvox.project.json")).ok();
            let manifest = manifest_raw
                .as_deref()
                .and_then(|s| parse_manifest_json(s).ok());
            let scene_rel = scenario
                .scene
                .as_deref()
                .or_else(|| manifest.as_ref().map(|m| m.startup_scene.as_str()))
                .unwrap_or("scenes/main.scene.json");
            let scene_path = proj.join(scene_rel);
            let scene_raw = match fs::read_to_string(&scene_path) {
                Ok(r) => r,
                Err(e) => {
                    failures.push(format!("failed to read {}: {e}", scene_path.display()));
                    continue;
                }
            };
            let scene = match parse_scene_json(&scene_raw) {
                Ok(s) => s,
                Err(e) => {
                    failures.push(format!("invalid scene {}: {e}", scene_path.display()));
                    continue;
                }
            };
            let (mut world, _content_report, _storage_paths) = match build_host_world(
                scene,
                manifest.as_ref(),
                Some(proj.clone()),
                &scene_path,
                0,
                false,
                false,
                Some(&scenario),
            ) {
                Ok(v) => v,
                Err(e) => {
                    failures.push(format!("build_host_world failed for {sc_rel}: {e}"));
                    continue;
                }
            };
            if !world.has_initial_snapshot()
                && let Err(e) = world.capture_initial_snapshot()
            {
                failures.push(format!("capture_initial_snapshot failed for {sc_rel}: {e}"));
                continue;
            }
            let rep = execute_self_test(&mut world, sc_name, &scenario);
            if rep.ok && rep.assertions_checked > 0 {
                scenarios_passed += 1;
            } else {
                failures.push(format!(
                    "scenario {} ({sc_rel}) failed: assertions={}/{}, {:?}",
                    proj.display(),
                    rep.assertions_passed,
                    rep.assertions_checked,
                    rep.failures
                ));
            }
        }
    }

    // 4. Probe GPU adapter/backend/driver & player binary path.
    let caps = WgpuRenderer::new_offscreen(None)
        .map(|r| r.graphics_capabilities())
        .ok();
    let player_bin = args
        .player_bin
        .or_else(|| {
            zulvox_export::resolve_player_binary(
                ExportTarget::Windows,
                ExportProfile::Release,
                None,
            )
        })
        .or_else(|| {
            zulvox_export::resolve_player_binary(ExportTarget::Windows, ExportProfile::Debug, None)
        });

    // 5. Export & verify packaged Windows games (title -> solve + offscreen screenshot).
    fs::create_dir_all(&args.out).map_err(|e| format!("create release-gate out dir: {e}"))?;
    let mut packaged_games = Vec::new();
    if cfg!(windows) {
        if let Some(ref pbin) = player_bin {
            for game_name in ["aether-observatory-3d", "verdant-spire-2d"] {
                let proj_dir = workspace_root.join("games").join(game_name);
                let out_dir = args.out.join("windows-games").join(game_name);
                match export_project(&ExportConfig {
                    project_root: proj_dir.clone(),
                    target: ExportTarget::Windows,
                    out_dir: out_dir.clone(),
                    profile: ExportProfile::Release,
                    player_bin: Some(pbin.clone()),
                    require_tsc: true,
                    skip_validation: false,
                }) {
                    Ok(exp) => {
                        let exe = PathBuf::from(&exp.primary_artifact);
                        let title_ok = std::process::Command::new(&exe)
                            .args(["--scene", "scenes/title.scene.json", "--frames", "5"])
                            .output()
                            .is_ok_and(|o| o.status.success());
                        let solve_ok = std::process::Command::new(&exe)
                            .args(["--self-test", "solve"])
                            .output()
                            .is_ok_and(|o| o.status.success());
                        let shot_path = out_dir.join("rendered_frame.png");
                        let render_ok = std::process::Command::new(&exe)
                            .args([
                                "--offscreen",
                                "--frames",
                                "2",
                                "--screenshot",
                                &shot_path.to_string_lossy(),
                            ])
                            .output()
                            .is_ok_and(|o| o.status.success() && shot_path.is_file());
                        if !title_ok || !solve_ok || !render_ok {
                            failures.push(format!(
                                "packaged Windows game '{game_name}' failed (title={title_ok}, solve={solve_ok}, render={render_ok})"
                            ));
                        }
                        packaged_games.push(serde_json::json!({
                            "game": game_name,
                            "exe": exp.primary_artifact,
                            "titleOk": title_ok,
                            "solveOk": solve_ok,
                            "renderedFrameOk": render_ok,
                        }));
                    }
                    Err(e) => failures.push(format!("Windows export '{game_name}' failed: {e}")),
                }
            }
        } else {
            failures.push("Windows zulvox-player.exe not found for release-gate".to_string());
        }
    }

    // 6. Export matrix (Windows + Web).
    let bench_cases = default_benchmark_cases(&workspace_root);
    let matrix_targets = if cfg!(windows) {
        vec![ExportTarget::Windows, ExportTarget::Web]
    } else {
        vec![ExportTarget::Web]
    };
    let matrix_report = run_export_matrix(
        &bench_cases,
        &matrix_targets,
        ExportProfile::Release,
        &args.out.join("matrix"),
        true,
        player_bin.as_deref(),
        None,
    );
    if !matrix_report.ok {
        failures.push(format!(
            "export-matrix failed ({}/{} passed)",
            matrix_report.passed_cases, matrix_report.total_cases
        ));
    }

    // 7. Browser verification on exported Web bundles.
    let mut browser_reports = Vec::new();
    if !args.skip_browser {
        let bv_script = workspace_root.join("tools/browser-verify.mjs");
        for (kind, rel) in [
            ("games", "aether-observatory-3d"),
            ("games", "verdant-spire-2d"),
            ("benchmarks", "key-door-3d"),
        ] {
            let proj_dir = workspace_root.join(kind).join(rel);
            let web_out = args.out.join("web-browser").join(rel);
            match export_project(&ExportConfig {
                project_root: proj_dir,
                target: ExportTarget::Web,
                out_dir: web_out.clone(),
                profile: ExportProfile::Release,
                player_bin: None,
                require_tsc: true,
                skip_validation: false,
            }) {
                Ok(_) => {
                    let out = std::process::Command::new("node")
                        .arg(&bv_script)
                        .arg(&web_out)
                        .output();
                    match out {
                        Ok(o) => {
                            let val: serde_json::Value = serde_json::from_slice(&o.stdout)
                                .unwrap_or_else(|_| {
                                    serde_json::json!({
                                        "ok": false,
                                        "raw": String::from_utf8_lossy(&o.stdout).to_string()
                                    })
                                });
                            if !o.status.success()
                                || val.get("ok").and_then(|v| v.as_bool()) != Some(true)
                            {
                                failures.push(format!("browser-verify failed for {rel}: {}", val));
                            }
                            browser_reports.push(serde_json::json!({
                                "project": rel,
                                "report": val,
                            }));
                        }
                        Err(e) => {
                            failures.push(format!("failed to spawn node browser-verify: {e}"))
                        }
                    }
                }
                Err(e) => failures.push(format!("Web export '{rel}' failed: {e}")),
            }
        }
    }

    let ok = failures.is_empty();
    let summary = serde_json::json!({
        "ok": ok,
        "freezeOk": freeze_ok,
        "extendedFreezeOk": ext_freeze_ok,
        "docgenOk": docgen_ok,
        "projectsCount": projects.len(),
        "buildsPassed": builds_passed,
        "scenesChecked": scenes_checked,
        "scenariosPassed": scenarios_passed,
        "scenariosTotal": scenarios_total,
        "playerExecutablePath": player_bin.as_ref().map(|p| p.display().to_string()),
        "graphics": caps.as_ref().map(|c| serde_json::json!({
            "adapter": c.adapter,
            "backend": c.backend,
            "vendor": c.vendor_name,
            "driver": c.notes,
        })),
        "packagedGames": packaged_games,
        "matrixPassed": matrix_report.passed_cases,
        "matrixTotal": matrix_report.total_cases,
        "browserReports": browser_reports,
        "failures": failures,
    });

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).unwrap_or_default()
        );
    } else {
        let st = if ok { "PASS" } else { "FAIL" };
        println!(
            "RELEASE GATE {st}: projects={}/{} scenes={} scenarios={}/{} matrix={}/{} freeze={} extFreeze={} docgen={}",
            builds_passed,
            projects.len(),
            scenes_checked,
            scenarios_passed,
            scenarios_total,
            matrix_report.passed_cases,
            matrix_report.total_cases,
            freeze_ok,
            ext_freeze_ok,
            docgen_ok
        );
        for f in summary["failures"].as_array().into_iter().flatten() {
            if let Some(s) = f.as_str() {
                println!("  [failure] {s}");
            }
        }
    }

    Ok(if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn cmd_assets_hooks(project: &Path, json: bool) -> Result<ExitCode, String> {
    let project_dir = resolve_project_dir(project);
    let ws = Workspace::open(&project_dir)
        .map_err(|e| format!("failed to open project {}: {e}", project_dir.display()))?;
    let cfg = ws
        .read_asset_gen_config()
        .map_err(|e| format!("failed to read asset-gen config: {e}"))?;
    if json {
        let text = serde_json::to_string_pretty(&cfg)
            .map_err(|e| format!("failed to serialize asset-gen config: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "ASSET HOOKS: project={} schema={} enabled={} allowExternalCommands={} providers={}",
            project_dir.display(),
            cfg.schema_version,
            cfg.enabled,
            cfg.allow_external_commands,
            cfg.providers.len()
        );
        for p in &cfg.providers {
            let kinds: Vec<&str> = p
                .kinds
                .iter()
                .map(|k| match k {
                    AssetGenKind::Mesh => "mesh",
                    AssetGenKind::Texture => "texture",
                    AssetGenKind::Audio => "audio",
                    AssetGenKind::Shader => "shader",
                })
                .collect();
            println!(
                "  - {} (enabled={}, kinds=[{}], timeoutS={}, cmd={})",
                p.id,
                p.enabled,
                kinds.join(","),
                p.timeout_s,
                p.command
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_assets_generate(args: AssetsGenerateArgs) -> Result<ExitCode, String> {
    let project_dir = resolve_project_dir(&args.project);
    let kind = parse_asset_gen_kind(&args.kind)?;
    let mut ws = Workspace::open(&project_dir)
        .map_err(|e| format!("failed to open project {}: {e}", project_dir.display()))?;
    let req = AssetGenRequest {
        kind,
        prompt: args.prompt,
        out_path: args.out,
        seed: args.seed,
        style: args.style,
        params: BTreeMap::new(),
    };
    match ws.run_asset_gen_hook(&req, args.provider.as_deref(), "cli") {
        Ok(res) => {
            if args.json {
                let text = serde_json::to_string_pretty(&res)
                    .map_err(|e| format!("failed to serialize asset-gen result: {e}"))?;
                println!("{text}");
            } else {
                println!(
                    "ASSET GEN OK: provider={} kind={} out={} bytes={} sha256={} — {}",
                    res.provider,
                    args.kind.to_ascii_lowercase(),
                    res.out_path,
                    res.bytes,
                    res.sha256.as_deref().unwrap_or(""),
                    res.notes
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(err) => {
            if args.json {
                let val = serde_json::json!({
                    "ok": false,
                    "provider": args.provider.as_deref().unwrap_or(zulvox_contract::DEFAULT_PROCGEN_PROVIDER_ID),
                    "kind": args.kind.to_ascii_lowercase(),
                    "outPath": req.out_path,
                    "error": err.to_string(),
                });
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| format!("failed to serialize asset-gen error: {e}"))?;
                println!("{text}");
            } else {
                eprintln!("ASSET GEN FAIL: {err}");
            }
            Ok(ExitCode::from(1))
        }
    }
}

fn cmd_assets_import_probe(json: bool) -> Result<ExitCode, String> {
    let status = zulvox_workspace::probe_import_tools();
    if json {
        let text = serde_json::to_string_pretty(&status)
            .map_err(|e| format!("failed to serialize import probe: {e}"))?;
        println!("{text}");
    } else {
        println!("NATIVE MESH:    {}", status.native_mesh_formats.join(", "));
        println!("NATIVE AUDIO:   {}", status.native_audio_formats.join(", "));
        println!(
            "NATIVE TEXTURE: {}",
            status.native_texture_formats.join(", ")
        );
        println!("BRIDGE MESH:    {}", status.bridge_mesh_formats.join(", "));
        for (name, info) in [
            ("Blender", &status.blender),
            ("Assimp", &status.assimp),
            ("FBX2glTF", &status.fbx2gltf),
        ] {
            if info.available {
                println!(
                    "  {name}: available ({}) {}",
                    info.path.as_deref().unwrap_or(""),
                    info.version.as_deref().unwrap_or("")
                );
            } else {
                println!("  {name}: not found");
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_assets_import(args: AssetsImportArgs) -> Result<ExitCode, String> {
    let project_dir = resolve_project_dir(&args.project);
    let backend = zulvox_workspace::ImportBackend::parse(&args.backend).ok_or_else(|| {
        format!(
            "unknown backend '{}'; expected auto, native, blender, assimp, or fbx2gltf",
            args.backend
        )
    })?;
    let mut ws = Workspace::open(&project_dir)
        .map_err(|e| format!("failed to open project {}: {e}", project_dir.display()))?;
    let opts = zulvox_workspace::ImportAssetOptions {
        source_path: args.source.clone(),
        out_path: args.out.clone(),
        backend,
        scale: args.scale,
        ground_y: args.ground,
        center_xz: args.center,
        register_asset_key: args.register_key.clone(),
        scene_rel: args.scene.clone(),
        timeout_s: args.timeout,
    };
    match ws.import_asset(&opts, "cli") {
        Ok(res) => {
            if args.json {
                let text = serde_json::to_string_pretty(&res)
                    .map_err(|e| format!("failed to serialize import result: {e}"))?;
                println!("{text}");
            } else {
                println!(
                    "IMPORT OK: {} -> {} (backend={} bytes={} rev={})",
                    args.source.display(),
                    res.out_path,
                    res.backend_used,
                    res.bytes,
                    res.revision
                );
                if let Some(ref key) = res.registered_key {
                    println!("  registered scene asset key: {key}");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Err(err) => {
            if args.json {
                let val = serde_json::json!({
                    "ok": false,
                    "source": args.source.display().to_string(),
                    "error": err.to_string(),
                });
                let text = serde_json::to_string_pretty(&val)
                    .map_err(|e| format!("failed to serialize import error: {e}"))?;
                println!("{text}");
            } else {
                eprintln!("IMPORT FAIL: {err}");
            }
            Ok(ExitCode::from(1))
        }
    }
}

fn cmd_assets_pack_ktx2(
    src: &Path,
    out: &Path,
    bc7: bool,
    srgb: bool,
    json: bool,
) -> Result<ExitCode, String> {
    let report = zulvox_render::pack_ktx2_file(src, out, bc7, srgb)?;
    if json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("failed to serialize pack-ktx2 report: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "KTX2 PACK OK: {}x{} {} mips={} bytes={} -> {}",
            report.width, report.height, report.format, report.mip_levels, report.bytes, report.out
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_assets_audio_info(file: &Path, json: bool) -> Result<ExitCode, String> {
    let info = inspect_audio_file(file)
        .map_err(|e| format!("failed to inspect audio {}: {e}", file.display()))?;
    if json {
        let text = serde_json::to_string_pretty(&info)
            .map_err(|e| format!("failed to serialize audio info: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "AUDIO INFO: format={} sr={} ch={} frames={} durationS={:.3} peak={:.4} rms={:.4} sha256={}",
            info.format.as_str(),
            info.sample_rate,
            info.channels,
            info.frames,
            info.duration_s,
            info.peak,
            info.rms,
            info.sha256
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_graphics_info(json: bool) -> Result<ExitCode, String> {
    let renderer = WgpuRenderer::new_offscreen(None)
        .map_err(|e| format!("failed to initialize offscreen wgpu renderer: {e}"))?;
    let caps = renderer.graphics_capabilities();
    if json {
        let text = serde_json::to_string_pretty(&caps)
            .map_err(|e| format!("failed to serialize GraphicsCapabilities: {e}"))?;
        println!("{text}");
    } else {
        println!("Adapter:       {}", caps.adapter);
        println!("Backend:       {}", caps.backend);
        println!(
            "Vendor:        {} (0x{:04x}, nvidia={})",
            caps.vendor_name, caps.vendor_id, caps.is_nvidia
        );
        println!(
            "DXR 1.1 RT:    {}",
            if caps.dxr_inline_rt {
                "supported"
            } else {
                "unavailable"
            }
        );
        println!(
            "Streamline:    interposer={} dlss_sr={} dlss_rr={} dlss_fg={} reflex={}",
            caps.streamline_interposer,
            caps.dlss_sr_available,
            caps.dlss_rr_available,
            caps.dlss_fg_available,
            caps.reflex_sdk_available
        );
        println!(
            "Active Modes:  upscaler={} rt={} low_latency={} frame_gen={}",
            caps.active_upscaler,
            caps.active_ray_tracing,
            caps.active_low_latency,
            caps.active_frame_gen
        );
        if !caps.notes.is_empty() {
            println!("Notes:");
            for note in &caps.notes {
                println!("  - {note}");
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_flag_parsers_accept_canonical_and_reject_unknown() {
        assert_eq!(
            parse_graphics_preset("low").unwrap(),
            GraphicsQualityPreset::Low
        );
        assert_eq!(
            parse_graphics_preset("ULTRA").unwrap(),
            GraphicsQualityPreset::Ultra
        );
        assert!(parse_graphics_preset("custom").is_err());
        assert!(parse_graphics_preset("potato").is_err());

        assert_eq!(
            parse_ray_tracing_mode("path_tracing").unwrap(),
            RayTracingMode::PathTracing
        );
        assert_eq!(
            parse_ray_tracing_mode("rtx_lighting").unwrap(),
            RayTracingMode::RtxLighting
        );
        assert!(parse_ray_tracing_mode("raytraced").is_err());

        assert_eq!(parse_upscaler_mode("off").unwrap(), UpscalerMode::Off);
        assert_eq!(parse_upscaler_mode("tsr").unwrap(), UpscalerMode::Tsr);
        assert_eq!(parse_upscaler_mode("DLSS").unwrap(), UpscalerMode::Dlss);
        assert!(parse_upscaler_mode("fsr").is_err());

        assert_eq!(
            parse_upscaler_quality("ultra_quality").unwrap(),
            UpscalerQuality::UltraQuality
        );
        assert_eq!(
            parse_upscaler_quality("performance").unwrap(),
            UpscalerQuality::Performance
        );
        assert!(parse_upscaler_quality("max").is_err());
    }

    #[test]
    fn resolve_graphics_override_preserves_scene_flags_without_preset() {
        assert!(resolve_graphics_override(None, None, None, None, None, None).is_none());

        let rt_only = resolve_graphics_override(
            None,
            None,
            Some(RayTracingMode::PathTracing),
            None,
            None,
            None,
        )
        .expect("override should be produced");
        assert_eq!(rt_only.ray_tracing, RayTracingMode::PathTracing);
        assert_eq!(rt_only.quality_preset, GraphicsQualityPreset::Custom);
        assert_eq!(rt_only.upscaler, UpscalerMode::Off);
        assert_eq!(rt_only.shadow_quality, ShadowQuality::High);
        assert!(rt_only.ssao);
        assert!(rt_only.ssr);
        assert!(rt_only.bloom);
        assert!(rt_only.volumetric_clouds);
        assert!(rt_only.ocean);
        assert!(!rt_only.dof);
        assert!(!rt_only.motion_blur);
        assert_eq!(rt_only.low_latency, LowLatencyMode::Off);
        assert!(!rt_only.frame_gen);
        assert_eq!(rt_only.present_mode, PresentMode::Mailbox);

        let preset_and_upscaler = resolve_graphics_override(
            None,
            Some(GraphicsQualityPreset::Low),
            None,
            Some(UpscalerMode::Tsr),
            Some(UpscalerQuality::Balanced),
            Some(PresentMode::Vsync),
        )
        .expect("override should be produced");
        assert_eq!(
            preset_and_upscaler.quality_preset,
            GraphicsQualityPreset::Custom
        );
        assert_eq!(preset_and_upscaler.upscaler, UpscalerMode::Tsr);
        assert_eq!(
            preset_and_upscaler.upscaler_quality,
            UpscalerQuality::Balanced
        );
        assert_eq!(preset_and_upscaler.present_mode, PresentMode::Vsync);
        assert!(!preset_and_upscaler.bloom);
    }

    #[test]
    fn scene_preserving_defaults_disable_dof() {
        let defaults = scene_preserving_graphics_defaults();
        assert!(!defaults.dof);
    }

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

        let rt_off = resolve_graphics_override(
            Some(hd_base.clone()),
            None,
            Some(RayTracingMode::Off),
            None,
            None,
            None,
        )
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
    fn self_test_and_replay_verify_ignore_disk_saves_for_determinism() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-replay-save-determinism-{}",
            uuid::Uuid::new_v4().simple()
        ));
        let scenes_dir = dir.join("scenes");
        let scripts_dir = dir.join("scripts");
        let saves_dir = dir.join(".zulvox").join("saves");
        std::fs::create_dir_all(&scenes_dir).unwrap();
        std::fs::create_dir_all(&scripts_dir).unwrap();
        std::fs::create_dir_all(&saves_dir).unwrap();

        let generated = generate_template(ProjectTemplate::ThreeDEmpty, "Replay Save Determinism");
        let mut scene = generated.scene;
        let script_ent: zulvox_contract::EntityDoc = serde_json::from_value(serde_json::json!({
            "id": "save_probe",
            "name": "Save Probe",
            "components": {
                "script": { "module": "scripts/save_probe.ts" }
            }
        }))
        .expect("valid EntityDoc");
        scene.entities.push(script_ent);

        std::fs::write(
            dir.join("zulvox.project.json"),
            serde_json::to_string_pretty(&generated.manifest).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join(&generated.scene_path),
            scene.to_canonical_json().unwrap(),
        )
        .unwrap();
        std::fs::write(
            scripts_dir.join("save_probe.ts"),
            r#"
export function init(ctx: any) {
  const existing = ctx.save.read("auto_checkpoint");
  if (existing && existing.document && existing.document.data) {
    ctx.state.status = "Loaded tick " + String(existing.document.tick);
    ctx.log(ctx.state.status);
  } else {
    ctx.state.status = "Ready (E/F5)";
    ctx.log(ctx.state.status);
    ctx.save.write("auto_checkpoint", { checkpoint: 1 });
  }
}

export function update(ctx: any) {
  if (ctx.time.tick === 10) {
    const cur = ctx.save.read("auto_checkpoint");
    ctx.state.inMemCount = cur ? 1 : 0;
  }
}
"#,
        )
        .unwrap();

        let mut disk_save = SaveSlotDocument {
            schema_version: zulvox_contract::SCHEMA_VERSION,
            slot: "auto_checkpoint".to_string(),
            scene: scene.meta.name.clone(),
            tick: 215,
            seed: 0,
            timestamp_unix_s: 1700000000,
            goals_reached: Vec::new(),
            player_position: None,
            data: BTreeMap::from([("checkpoint".to_string(), serde_json::json!(215))]),
            state_digest: None,
            checksum: String::new(),
        };
        disk_save.checksum = disk_save.compute_checksum();
        let disk_save_path = saves_dir.join("auto_checkpoint.save.json");
        std::fs::write(
            &disk_save_path,
            serde_json::to_string_pretty(&disk_save).unwrap(),
        )
        .unwrap();

        let replay_path = dir.join("smoke.zreplay.json");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let run_outcome = rt
            .block_on(cmd_run(
                &dir,
                None,
                None,
                false,
                false,
                None,
                None,
                None,
                None,
                Some(640),
                Some(360),
                None,
                None,
                None,
                None,
                false,
                0,
                0,
                None,
                Some(&replay_path),
                None,
                "standalone",
                false,
                Some("smoke"),
                None,
                None,
                None,
                None,
                None,
                false,
                1,
                None,
                None,
                None,
                "127.0.0.1:0",
                1,
                0,
                0,
                4,
                false,
                "DEFAULT",
            ))
            .expect("cmd_run self_test with save_replay should succeed");
        match run_outcome {
            DispatchOutcome::Exit(code) => assert_eq!(code, ExitCode::SUCCESS),
            DispatchOutcome::RunWindow(_) => panic!("unexpected window launch"),
        }

        let verify_code = cmd_replay_verify(&dir, &replay_path, false, false)
            .expect("cmd_replay_verify should run cleanly");
        assert_eq!(verify_code, ExitCode::SUCCESS);

        // Verify disk save file was neither loaded nor overwritten during deterministic run/verify.
        let disk_after: SaveSlotDocument =
            serde_json::from_str(&std::fs::read_to_string(&disk_save_path).unwrap()).unwrap();
        assert_eq!(disk_after.tick, 215);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ui_compile_strings_accepts_catalog_and_flat_map() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-ui-strings-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tsx = dir.join("hud.tsx");
        std::fs::write(
            &tsx,
            "export default () => <div id=\"root\" style={{ width: 320, height: 80 }}><span id=\"lbl\" style={{ width: 200, height: 40 }}>@hud.title</span></div>;",
        )
        .unwrap();
        let cat = dir.join("en.strings.json");
        std::fs::write(
            &cat,
            r#"{ "schemaVersion": 1, "locale": "en", "entries": { "hud.title": "Hello" } }"#,
        )
        .unwrap();
        let flat = dir.join("flat.json");
        std::fs::write(&flat, r#"{ "hud.title": "Hello" }"#).unwrap();

        for strings_path in [cat, flat] {
            let code = cmd_ui_compile(UiCompileArgs {
                tsx_path: tsx.clone(),
                css: None,
                id: "hud".to_string(),
                name: "HUD".to_string(),
                out: None,
                check: true,
                strings: Some(strings_path),
            })
            .expect("cmd_ui_compile should accept strings file");
            assert_eq!(code, ExitCode::SUCCESS);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn window_mode_and_render_resolution_validation() {
        assert_eq!(parse_window_mode("windowed").unwrap(), WindowMode::Windowed);
        assert_eq!(
            parse_window_mode("windowed_fullscreen").unwrap(),
            WindowMode::WindowedFullscreen
        );
        assert_eq!(
            parse_window_mode("borderless_fullscreen").unwrap(),
            WindowMode::WindowedFullscreen
        );
        assert_eq!(
            parse_window_mode("FULLSCREEN").unwrap(),
            WindowMode::Fullscreen
        );
        assert!(parse_window_mode("exclusive").is_err());

        assert_eq!(validate_render_resolution_pair(None, None).unwrap(), None);
        assert_eq!(
            validate_render_resolution_pair(Some(1920), Some(1080)).unwrap(),
            Some((1920, 1080))
        );
        assert!(validate_render_resolution_pair(Some(1920), None).is_err());
        assert!(validate_render_resolution_pair(None, Some(1080)).is_err());
        assert!(validate_render_resolution_pair(Some(32), Some(720)).is_err());
        assert!(validate_render_resolution_pair(Some(8000), Some(720)).is_err());
        assert!(validate_render_resolution_pair(Some(1280), Some(32)).is_err());
        assert!(validate_render_resolution_pair(Some(1280), Some(5000)).is_err());
    }

    #[test]
    fn run_args_preserve_option_precedence_and_offscreen_render_resolution() {
        let parsed =
            Cli::try_parse_from(["zulvox", "run", "./demo", "--window"]).expect("parse zulvox run");
        match parsed.command {
            Commands::Run(args) => {
                assert_eq!(args.width, None);
                assert_eq!(args.height, None);
                assert_eq!(args.window_mode, None);
                assert_eq!(args.resizable, None);
                assert_eq!(args.render_width, None);
                assert_eq!(args.render_height, None);
            }
            _ => panic!("expected Commands::Run"),
        }

        let parsed_flags = Cli::try_parse_from([
            "zulvox",
            "run",
            "./demo",
            "--window",
            "--window-mode",
            "borderless_fullscreen",
            "--resizable",
            "false",
            "--render-width",
            "1920",
            "--render-height",
            "1080",
        ])
        .expect("parse zulvox run with display overrides");
        match parsed_flags.command {
            Commands::Run(args) => {
                assert_eq!(args.window_mode.as_deref(), Some("borderless_fullscreen"));
                assert_eq!(args.resizable, Some(false));
                assert_eq!(args.render_width, Some(1920));
                assert_eq!(args.render_height, Some(1080));
            }
            _ => panic!("expected Commands::Run"),
        }

        let dir = std::env::temp_dir().join(format!(
            "zulvox-run-precedence-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        let generated = generate_template(ProjectTemplate::ThreeDEmpty, "Precedence Test");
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

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        // Without --width/--height/--window-mode/--resizable CLI flags, WindowRunOptions leaves them None
        // so PlayApp respects CLI > settings.json > manifest.window precedence.
        let win_outcome = rt
            .block_on(cmd_run(
                &dir,
                None,
                None,
                false,
                true,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(1),
                false,
                0,
                0,
                None,
                None,
                None,
                "standalone",
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                1,
                None,
                None,
                None,
                "127.0.0.1:0",
                1,
                0,
                0,
                4,
                false,
                "DEFAULT",
            ))
            .expect("cmd_run --window");
        match win_outcome {
            DispatchOutcome::RunWindow(launch) => {
                assert_eq!(launch.opts.width, None);
                assert_eq!(launch.opts.height, None);
                assert_eq!(launch.opts.window_mode, None);
                assert_eq!(launch.opts.resizable, None);
                assert_eq!(launch.opts.render_width, None);
                assert_eq!(launch.opts.render_height, None);
            }
            DispatchOutcome::Exit(_) => panic!("expected RunWindow"),
        }

        // Offscreen --screenshot with decoupled --render-width/--render-height renders cleanly at display width/height.
        let png_path = dir.join("decoupled.png");
        let offscreen_outcome = rt
            .block_on(cmd_run(
                &dir,
                None,
                None,
                true,
                false,
                None,
                None,
                None,
                None,
                Some(320),
                Some(180),
                Some(640),
                Some(360),
                Some(&png_path),
                None,
                false,
                0,
                0,
                Some(1),
                None,
                None,
                "standalone",
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                1,
                None,
                None,
                None,
                "127.0.0.1:0",
                1,
                0,
                0,
                4,
                false,
                "DEFAULT",
            ))
            .expect("cmd_run --offscreen --screenshot with decoupled render res");
        match offscreen_outcome {
            DispatchOutcome::Exit(code) => assert_eq!(code, ExitCode::SUCCESS),
            DispatchOutcome::RunWindow(_) => panic!("expected Exit"),
        }
        let png_bytes = std::fs::read(&png_path).expect("screenshot exists");
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Verify resolve_initial_overlay_state seeds manifest_render_width/height & window mode for offscreen overlay.
        let mut manifest_with_render_res = generated.manifest.clone();
        manifest_with_render_res.window.window_mode = WindowMode::WindowedFullscreen;
        manifest_with_render_res.window.width = 1600;
        manifest_with_render_res.window.height = 900;
        manifest_with_render_res.window.render_width = Some(1280);
        manifest_with_render_res.window.render_height = Some(720);
        let world_with_res =
            World::from_scene(generated.scene.clone(), Some(&manifest_with_render_res), 0);
        let scene_gfx = graphics_settings_from_scene_with_profile(
            &world_with_res.scene,
            world_with_res.render_profile.as_deref(),
        );
        let (overlay_state, _) = resolve_initial_overlay_state(
            &world_with_res,
            scene_gfx,
            &zulvox_contract::SettingsDocument::default(),
            false,
            manifest_with_render_res.window.resizable,
            &WindowRunOptions {
                open_settings_overlay: true,
                ..WindowRunOptions::default()
            },
        );
        assert_eq!(overlay_state.window_mode, WindowMode::WindowedFullscreen);
        assert_eq!(overlay_state.window_width, 1600);
        assert_eq!(overlay_state.window_height, 900);
        assert_eq!(overlay_state.settings.render_width, Some(1280));
        assert_eq!(overlay_state.settings.render_height, Some(720));
        let caps = zulvox_contract::GraphicsCapabilities {
            adapter: "TestGPU".to_string(),
            backend: "dx12".to_string(),
            vendor_id: 0x10de,
            vendor_name: "NVIDIA".to_string(),
            is_nvidia: true,
            dxr_inline_rt: false,
            streamline_interposer: false,
            streamline_bridge_compiled: false,
            dlss_sr_available: false,
            dlss_rr_available: false,
            dlss_fg_available: false,
            reflex_sdk_available: false,
            active_upscaler: "off".to_string(),
            active_ray_tracing: "off".to_string(),
            active_low_latency: "off".to_string(),
            active_frame_gen: "off".to_string(),
            notes: Vec::new(),
        };
        let overlay_doc = build_settings_overlay_doc(&overlay_state, &caps);
        let overlay_json = serde_json::to_string(&overlay_doc).unwrap();
        assert!(
            overlay_json.contains("1280x720") && overlay_json.contains("N/A (Fixed Render Res)"),
            "expected seeded fixed render resolution in offscreen overlay doc: {overlay_json}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scene_override_rejects_traversal_and_absolute_paths() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-runtime-scene-sec-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        std::fs::create_dir_all(dir.join("selftest")).unwrap();
        let generated = generate_template(ProjectTemplate::TwoDEmpty, "SceneSec");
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

        // End-to-end through cmd_run with both CLI --scene and scenario.scene traversal.
        std::fs::write(
            dir.join("selftest/bad_scene.json"),
            r#"{ "selfTest": 1, "scene": "../outside.scene.json", "steps": [{ "frames": 1 }] }"#,
        )
        .unwrap();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for (cli_scene, selftest_name) in [
            (Some("../outside.scene.json"), None),
            (Some("/abs/scene.scene.json"), None),
            (Some("C:\\abs\\scene.scene.json"), None),
            (None, Some("bad_scene")),
        ] {
            let res = rt.block_on(cmd_run(
                &dir,
                None,
                cli_scene,
                false,
                false,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                0,
                0,
                Some(1),
                None,
                None,
                "standalone",
                false,
                selftest_name,
                None,
                None,
                None,
                None,
                None,
                false,
                1,
                None,
                None,
                None,
                "127.0.0.1:0",
                1,
                0,
                0,
                4,
                false,
                "DEFAULT",
            ));
            assert!(
                res.is_err(),
                "expected cmd_run to reject unsafe scene override ({cli_scene:?}, {selftest_name:?})"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cmd_validate_and_build_check_project_wide_and_preserve_single_scene() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-runtime-validate-wide-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        std::fs::create_dir_all(dir.join("scripts")).unwrap();

        let generated = generate_template(ProjectTemplate::ThreeDStarter, "Validate Wide");
        std::fs::write(
            dir.join("zulvox.project.json"),
            serde_json::to_string_pretty(&generated.manifest).unwrap(),
        )
        .unwrap();
        let main_scene_path = dir.join(&generated.manifest.startup_scene);
        std::fs::write(
            &main_scene_path,
            generated.scene.to_canonical_json().unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("scripts/main.ts"),
            "export function update(_dt: number): void {}\n",
        )
        .unwrap();

        // Initially project-wide validate & build pass.
        assert_eq!(cmd_validate(&dir, false).unwrap(), ExitCode::SUCCESS);
        assert_eq!(cmd_build(&dir, false, false).unwrap(), ExitCode::SUCCESS);

        // Seed an invalid secondary scene -> project-wide validate & build fail,
        // while validating the single startup scene directly still succeeds.
        std::fs::write(
            dir.join("scenes/secondary.scene.json"),
            r#"{ "schemaVersion": 99, "meta": { "name": "BadSec", "space": "3d" }, "entities": [] }"#,
        )
        .unwrap();
        assert_ne!(cmd_validate(&dir, false).unwrap(), ExitCode::SUCCESS);
        assert_ne!(cmd_build(&dir, false, false).unwrap(), ExitCode::SUCCESS);
        assert_eq!(
            cmd_validate(&main_scene_path, false).unwrap(),
            ExitCode::SUCCESS
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cmd_profile_and_cmd_run_verdant_content_and_digests_match() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let verdant_dir = workspace_root.join("games").join("verdant-spire-2d");
        let (resolved_root, resolved_manifest, scene_path) =
            resolve_target(&verdant_dir).expect("resolve verdant-spire-2d");
        let project_root = detect_project_root(None, resolved_root, &scene_path);
        let manifest = resolve_manifest_for_root(resolved_manifest, project_root.as_deref())
            .expect("resolve manifest");
        let raw_scene = std::fs::read_to_string(&scene_path).expect("read spire scene");
        let scene = parse_scene_json(&raw_scene).expect("parse spire scene");

        let (mut run_world, run_content, _storage) = build_host_world(
            scene,
            manifest.as_ref(),
            project_root,
            &scene_path,
            0,
            true,
            false,
            None,
        )
        .expect("build cmd_run world");

        let (mut prof_world, prof_content, _prof_scene) =
            prepare_profile_world(&verdant_dir, 0, None).expect("build cmd_profile world");

        assert_eq!(run_content, prof_content);
        assert!(prof_content.sequences_loaded >= 1);
        assert!(prof_content.behavior_trees_loaded >= 1);
        assert!(prof_content.dialogues_loaded >= 1);
        assert!(prof_content.spritesheets_loaded >= 2);
        assert!(prof_content.scenes_loaded >= 3);

        let upper_canopy = verdant_dir.join("scenes").join("upper_canopy.scene.json");
        let (_uc_world, uc_content, _) =
            prepare_profile_world(&upper_canopy, 0, None).expect("build upper_canopy profile");
        assert!(uc_content.item_databases_loaded >= 1);

        assert_eq!(run_world.anim_graphs.len(), prof_world.anim_graphs.len());
        assert_eq!(run_world.sequences.len(), prof_world.sequences.len());
        assert_eq!(
            run_world.behavior_trees.len(),
            prof_world.behavior_trees.len()
        );
        assert_eq!(run_world.dialogues.len(), prof_world.dialogues.len());
        assert_eq!(run_world.spritesheets.len(), prof_world.spritesheets.len());
        assert_eq!(
            run_world.item_databases.len(),
            prof_world.item_databases.len()
        );
        assert_eq!(
            run_world.scene_catalog.len(),
            prof_world.scene_catalog.len()
        );

        assert_eq!(run_world.digest(), prof_world.digest());
        for target_tick in [1u64, 60, 600] {
            let delta = target_tick - run_world.clock.tick;
            run_world.step_n(delta);
            prof_world.step_n(delta);
            assert_eq!(
                run_world.digest(),
                prof_world.digest(),
                "Verdant Spire 2D digest mismatch between cmd_run and cmd_profile at tick {target_tick}"
            );
        }
    }

    #[test]
    fn replay_verify_formatting_surfaces_status_diagnostic_entity_and_field() {
        let valid = ReplayVerifyResult {
            ok: true,
            status: ReplayVerifyStatus::Valid,
            ticks_verified: 60,
            checkpoints_checked: 2,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: None,
            expected_digest: None,
            actual_digest: None,
        };
        let valid_text = format_replay_verify_text(&valid);
        assert!(valid_text.contains("status=valid"), "{valid_text}");
        let valid_json = serde_json::to_value(&valid).unwrap();
        assert_eq!(valid_json["status"], "valid");

        let diverged = ReplayVerifyResult {
            ok: false,
            status: ReplayVerifyStatus::Diverged,
            ticks_verified: 12,
            checkpoints_checked: 1,
            diverged_tick: Some(12),
            diverged_subsystem: Some("transforms".to_string()),
            diverged_entity: Some("hero".to_string()),
            diverged_field: Some("transform".to_string()),
            diagnostic: Some("digest mismatch at tick 12".to_string()),
            expected_digest: None,
            actual_digest: None,
        };
        let div_text = format_replay_verify_text(&diverged);
        assert!(div_text.contains("status=diverged"), "{div_text}");
        assert!(div_text.contains("divergedEntity=hero"), "{div_text}");
        assert!(div_text.contains("divergedField=transform"), "{div_text}");
        assert!(
            div_text.contains("digest mismatch at tick 12"),
            "{div_text}"
        );
        let div_json = serde_json::to_value(&diverged).unwrap();
        assert_eq!(div_json["status"], "diverged");
        assert_eq!(div_json["divergedEntity"], "hero");
        assert_eq!(div_json["divergedField"], "transform");
        assert_eq!(div_json["diagnostic"], "digest mismatch at tick 12");

        let invalid = ReplayVerifyResult {
            ok: false,
            status: ReplayVerifyStatus::Invalid,
            ticks_verified: 0,
            checkpoints_checked: 0,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: Some("missing closing checkpoint".to_string()),
            expected_digest: None,
            actual_digest: None,
        };
        assert!(format_replay_verify_text(&invalid).contains("status=invalid"));
        assert_eq!(serde_json::to_value(&invalid).unwrap()["status"], "invalid");

        let legacy = ReplayVerifyResult {
            ok: false,
            status: ReplayVerifyStatus::PartiallyVerifiedLegacy,
            ticks_verified: 60,
            checkpoints_checked: 1,
            diverged_tick: None,
            diverged_subsystem: None,
            diverged_entity: None,
            diverged_field: None,
            diagnostic: Some("legacy v1 replay lacks closing coverage".to_string()),
            expected_digest: None,
            actual_digest: None,
        };
        let leg_text = format_replay_verify_text(&legacy);
        assert!(
            leg_text.contains("status=partiallyVerifiedLegacy"),
            "{leg_text}"
        );
        assert_eq!(
            serde_json::to_value(&legacy).unwrap()["status"],
            "partiallyVerifiedLegacy"
        );
    }

    #[test]
    fn storage_policy_warns_on_default_app_id_and_isolates_in_memory_modes() {
        let dir = std::env::temp_dir().join(format!(
            "zulvox-runtime-storage-policy-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        let mut manifest = ProjectManifest::new(
            "Default App ID",
            zulvox_contract::ProjectKind::ThreeD,
            "scenes/main.scene.json",
        );
        manifest.application.id = DEFAULT_APPLICATION_ID.to_string();
        assert_eq!(manifest.application.id, DEFAULT_APPLICATION_ID);
        let paths = resolve_dev_storage_paths(Some(&dir), Some(&manifest))
            .expect("resolve dev storage")
            .expect("paths present");
        assert!(paths.is_default_app_id);
        assert!(
            paths
                .app_id_warning
                .as_deref()
                .is_some_and(|w| w.contains(DEFAULT_APPLICATION_ID))
        );
        assert_eq!(paths.user_data_dir, dir.join(".zulvox"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
