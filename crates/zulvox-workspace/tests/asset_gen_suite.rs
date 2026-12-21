use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use sha2::{Digest, Sha256};
use zulvox_contract::{
    AssetGenHooksConfig, AssetGenKind, AssetGenProviderConfig, AssetGenRequest,
    DEFAULT_PROCGEN_PROVIDER_ID, SCHEMA_VERSION,
};
use zulvox_critic::validate_wgsl_source;
use zulvox_workspace::{Workspace, WorkspaceError};

struct TempProject {
    dir: PathBuf,
    ws: Workspace,
}

impl TempProject {
    fn create(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "zulvox_ws_m9_asset_gen_{tag}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let ws = Workspace::create(&dir, "3d-starter", Some("M9AssetGen")).expect("create project");
        Self { dir, ws }
    }
}

impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[test]
fn default_config_is_disabled_and_config_validates_provider_ids() {
    let proj = TempProject::create("default_cfg");
    let cfg = proj.ws.read_asset_gen_config().expect("read default cfg");
    assert_eq!(cfg.schema_version, SCHEMA_VERSION);
    assert!(!cfg.enabled);
    assert!(!cfg.allow_external_commands);
    assert!(cfg.providers.is_empty());

    // Schema version is normalized on write.
    let mut normalized = AssetGenHooksConfig {
        schema_version: 99,
        enabled: false,
        allow_external_commands: false,
        providers: vec![AssetGenProviderConfig {
            id: "custom-tex".to_string(),
            kinds: vec![AssetGenKind::Texture],
            command: "node".to_string(),
            args: vec!["-e".to_string(), "process.exit(0)".to_string()],
            timeout_s: 15,
            enabled: false,
            description: Some("test provider".to_string()),
        }],
    };
    let written_path = proj
        .ws
        .write_asset_gen_config(&normalized)
        .expect("write valid cfg");
    assert!(
        written_path.ends_with(".zulvox/asset-gen.json")
            || written_path.ends_with(".zulvox\\asset-gen.json")
    );
    let reloaded = proj.ws.read_asset_gen_config().expect("reload cfg");
    assert_eq!(reloaded.schema_version, SCHEMA_VERSION);
    assert_eq!(reloaded.providers.len(), 1);

    // Reject empty ID.
    normalized.providers[0].id = "   ".to_string();
    assert!(matches!(
        proj.ws.write_asset_gen_config(&normalized),
        Err(WorkspaceError::AssetGenFailed(_))
    ));

    // Reject duplicate IDs.
    normalized.providers = vec![
        AssetGenProviderConfig {
            id: "dup-id".to_string(),
            kinds: vec![AssetGenKind::Mesh],
            command: "node".to_string(),
            args: vec![],
            timeout_s: 10,
            enabled: false,
            description: None,
        },
        AssetGenProviderConfig {
            id: "dup-id".to_string(),
            kinds: vec![AssetGenKind::Audio],
            command: "node".to_string(),
            args: vec![],
            timeout_s: 10,
            enabled: false,
            description: None,
        },
    ];
    assert!(matches!(
        proj.ws.write_asset_gen_config(&normalized),
        Err(WorkspaceError::AssetGenFailed(_))
    ));
}

#[test]
fn external_provider_refused_when_disabled_or_missing() {
    let mut proj = TempProject::create("refuse_ext");
    let req = AssetGenRequest {
        kind: AssetGenKind::Texture,
        prompt: "stone wall".to_string(),
        out_path: "assets/textures/wall.png".to_string(),
        seed: 7,
        style: None,
        params: BTreeMap::new(),
    };

    // Absent config => disabled by default.
    assert!(matches!(
        proj.ws.run_asset_gen_hook(&req, Some("ext-node"), "test"),
        Err(WorkspaceError::AssetGenDisabled(_))
    ));

    // enabled=true, allow_external_commands=false => still disabled.
    let mut cfg = AssetGenHooksConfig {
        schema_version: SCHEMA_VERSION,
        enabled: true,
        allow_external_commands: false,
        providers: vec![AssetGenProviderConfig {
            id: "ext-node".to_string(),
            kinds: vec![AssetGenKind::Texture],
            command: "node".to_string(),
            args: vec![],
            timeout_s: 10,
            enabled: true,
            description: None,
        }],
    };
    proj.ws.write_asset_gen_config(&cfg).expect("write cfg");
    assert!(matches!(
        proj.ws.run_asset_gen_hook(&req, Some("ext-node"), "test"),
        Err(WorkspaceError::AssetGenDisabled(_))
    ));

    // Both flags enabled, unknown provider => AssetGenProviderMissing.
    cfg.allow_external_commands = true;
    proj.ws.write_asset_gen_config(&cfg).expect("write cfg");
    assert!(matches!(
        proj.ws
            .run_asset_gen_hook(&req, Some("missing-provider"), "test"),
        Err(WorkspaceError::AssetGenProviderMissing(_))
    ));

    // Known provider but provider.enabled=false => AssetGenDisabled.
    cfg.providers[0].enabled = false;
    proj.ws.write_asset_gen_config(&cfg).expect("write cfg");
    assert!(matches!(
        proj.ws.run_asset_gen_hook(&req, Some("ext-node"), "test"),
        Err(WorkspaceError::AssetGenDisabled(_))
    ));

    // Known provider enabled, unsupported kind => AssetGenFailed.
    cfg.providers[0].enabled = true;
    cfg.providers[0].kinds = vec![AssetGenKind::Audio];
    proj.ws.write_asset_gen_config(&cfg).expect("write cfg");
    assert!(matches!(
        proj.ws.run_asset_gen_hook(&req, Some("ext-node"), "test"),
        Err(WorkspaceError::AssetGenFailed(_))
    ));
}

#[test]
fn procgen_local_generates_all_four_kinds_deterministically() {
    let mut proj_a = TempProject::create("procgen_a");
    let mut proj_b = TempProject::create("procgen_b");

    let requests = [
        AssetGenRequest {
            kind: AssetGenKind::Mesh,
            prompt: "ancient crystal shard".to_string(),
            out_path: "assets/meshes/crystal.glb".to_string(),
            seed: 42,
            style: None,
            params: BTreeMap::new(),
        },
        AssetGenRequest {
            kind: AssetGenKind::Texture,
            prompt: "weathered brick wall tileset".to_string(),
            out_path: "assets/textures/brick.png".to_string(),
            seed: 42,
            style: Some("brick".to_string()),
            params: BTreeMap::new(),
        },
        AssetGenRequest {
            kind: AssetGenKind::Audio,
            prompt: "bright victory chime goal fanfare".to_string(),
            out_path: "assets/audio/goal.wav".to_string(),
            seed: 42,
            style: None,
            params: BTreeMap::new(),
        },
        AssetGenRequest {
            kind: AssetGenKind::Shader,
            prompt: "sci-fi hologram scanline barrier".to_string(),
            out_path: "assets/shaders/holo.shader.wgsl".to_string(),
            seed: 42,
            style: None,
            params: BTreeMap::new(),
        },
    ];

    let head_before = proj_a.ws.head_revision().map(str::to_string);
    for (idx, req) in requests.iter().enumerate() {
        let provider_opt = if idx % 2 == 0 {
            None
        } else {
            Some(DEFAULT_PROCGEN_PROVIDER_ID)
        };
        let res_a = proj_a
            .ws
            .run_asset_gen_hook(req, provider_opt, "test-a")
            .expect("generate a");
        let res_b = proj_b
            .ws
            .run_asset_gen_hook(req, provider_opt, "test-b")
            .expect("generate b");

        assert!(res_a.ok);
        assert_eq!(res_a.provider, DEFAULT_PROCGEN_PROVIDER_ID);
        assert_eq!(res_a.kind, req.kind);
        assert_eq!(res_a.out_path, req.out_path);
        assert!(res_a.bytes > 0);
        assert_eq!(res_a.sha256, res_b.sha256);
        assert_eq!(res_a.bytes, res_b.bytes);

        let full_a = proj_a.dir.join(&req.out_path);
        let raw_a = fs::read(&full_a).expect("read generated file");
        assert_eq!(res_a.sha256.as_deref(), Some(sha256_hex(&raw_a).as_str()));
        assert_eq!(res_a.bytes, raw_a.len() as u64);

        match req.kind {
            AssetGenKind::Mesh => {
                assert!(raw_a.starts_with(b"glTF"));
            }
            AssetGenKind::Texture => {
                assert!(raw_a.starts_with(&[0x89, b'P', b'N', b'G']));
            }
            AssetGenKind::Audio => {
                assert!(raw_a.starts_with(b"RIFF"));
            }
            AssetGenKind::Shader => {
                let src = String::from_utf8(raw_a).expect("utf8 wgsl");
                let report = validate_wgsl_source(&src, Some(&req.out_path));
                assert!(report.ok, "invalid WGSL: {:?}", report.findings);
            }
        }
    }

    let head_after = proj_a.ws.head_revision().map(str::to_string);
    assert_ne!(head_before, head_after);
    let activity = proj_a.ws.activity(10, None).expect("activity");
    assert_eq!(
        activity
            .iter()
            .filter(|e| e.action == "asset.generate")
            .count(),
        4
    );
    // Ensure parent revision chain remains intact.
    let mut cur = head_after;
    let mut steps = 0;
    while let Some(rev_id) = cur {
        let rec = proj_a.ws.read_revision(&rev_id).expect("read revision");
        cur = rec.parent_revision;
        steps += 1;
    }
    assert_eq!(steps, 5); // project.create + 4 asset.generate
}

#[test]
fn rejects_path_traversal_and_reserved_directories() {
    let mut proj = TempProject::create("paths");
    for bad in [
        "../escape.png",
        "assets/../../escape.png",
        ".zulvox/evil.png",
        ".zulvox/asset-gen.json",
        ".git/config",
        "/abs/path.png",
    ] {
        let req = AssetGenRequest {
            kind: AssetGenKind::Texture,
            prompt: "checker".to_string(),
            out_path: bad.to_string(),
            seed: 1,
            style: None,
            params: BTreeMap::new(),
        };
        assert!(
            matches!(
                proj.ws.run_asset_gen_hook(&req, None, "test"),
                Err(WorkspaceError::InvalidPath(_))
            ),
            "expected InvalidPath for '{bad}'"
        );
    }
}

#[test]
fn opt_in_external_node_hook_reads_stdin_and_writes_verified_file() {
    let mut proj = TempProject::create("ext_node_ok");
    let script = r#"
const fs = require('fs');
const path = require('path');
let data = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { data += chunk; });
process.stdin.on('end', () => {
  const req = JSON.parse(data);
  const full = path.resolve(process.cwd(), req.outPath);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  const payload = `hook:${req.kind}:${req.seed}:${req.prompt}`;
  fs.writeFileSync(full, payload, 'utf8');
  console.log(`wrote ${req.outPath}`);
});
"#;
    let cfg = AssetGenHooksConfig {
        schema_version: SCHEMA_VERSION,
        enabled: true,
        allow_external_commands: true,
        providers: vec![AssetGenProviderConfig {
            id: "node-writer".to_string(),
            kinds: vec![AssetGenKind::Texture, AssetGenKind::Shader],
            command: "node".to_string(),
            args: vec!["-e".to_string(), script.to_string()],
            timeout_s: 30,
            enabled: true,
            description: Some("opt-in node stdin writer".to_string()),
        }],
    };
    proj.ws.write_asset_gen_config(&cfg).expect("write cfg");

    let req = AssetGenRequest {
        kind: AssetGenKind::Texture,
        prompt: "mossy slate".to_string(),
        out_path: "assets/generated/hook.txt".to_string(),
        seed: 1234,
        style: Some("pixel".to_string()),
        params: BTreeMap::new(),
    };
    let result = proj
        .ws
        .run_asset_gen_hook(&req, Some("node-writer"), "agent")
        .expect("run node hook");
    assert!(result.ok);
    assert_eq!(result.provider, "node-writer");
    assert_eq!(result.out_path, "assets/generated/hook.txt");
    assert_eq!(result.notes, "wrote assets/generated/hook.txt");

    let expected = b"hook:texture:1234:mossy slate";
    let actual = fs::read(proj.dir.join(&req.out_path)).expect("read hook output");
    assert_eq!(actual.as_slice(), expected);
    assert_eq!(result.bytes, expected.len() as u64);
    assert_eq!(
        result.sha256.as_deref(),
        Some(sha256_hex(expected).as_str())
    );

    // Invalid shader emitted by an external hook must be rejected by validate_wgsl_source.
    let bad_shader_script = r#"
const fs = require('fs');
const path = require('path');
let data = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { data += chunk; });
process.stdin.on('end', () => {
  const req = JSON.parse(data);
  const full = path.resolve(process.cwd(), req.outPath);
  fs.mkdirSync(path.dirname(full), { recursive: true });
  fs.writeFileSync(full, 'fn not_shade_surface() {}', 'utf8');
});
"#;
    let bad_cfg = AssetGenHooksConfig {
        schema_version: SCHEMA_VERSION,
        enabled: true,
        allow_external_commands: true,
        providers: vec![AssetGenProviderConfig {
            id: "bad-shader".to_string(),
            kinds: vec![AssetGenKind::Shader],
            command: "node".to_string(),
            args: vec!["-e".to_string(), bad_shader_script.to_string()],
            timeout_s: 30,
            enabled: true,
            description: None,
        }],
    };
    proj.ws
        .write_asset_gen_config(&bad_cfg)
        .expect("write bad cfg");
    let bad_req = AssetGenRequest {
        kind: AssetGenKind::Shader,
        prompt: "broken shader".to_string(),
        out_path: "assets/shaders/broken.shader.wgsl".to_string(),
        seed: 1,
        style: None,
        params: BTreeMap::new(),
    };
    assert!(matches!(
        proj.ws
            .run_asset_gen_hook(&bad_req, Some("bad-shader"), "agent"),
        Err(WorkspaceError::AssetGenFailed(_))
    ));
}
