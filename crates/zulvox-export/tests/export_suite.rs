use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};
use uuid::Uuid;
use zulvox_contract::{ProjectKind, ProjectManifest, ProjectTemplate, generate_template};
use zulvox_export::{
    ExportConfig, ExportError, ExportProfile, ExportTarget, PakEntry, PakManifest, ZPAK_FOOTER_LEN,
    ZPAK_FOOTER_MAGIC, ZPAK_FORMAT_VERSION, ZPAK_MAGIC, build_zulvox_core_wasm,
    collect_project_files, default_benchmark_cases, embed_pak_into_executable, export_project,
    extract_embedded_to_cache, extract_pak_bytes_to_dir, extract_pak_file_to_cache,
    pack_project_to_bytes, pack_project_to_file, read_pak_from_file, run_preflight,
    verify_export_target, verify_pak_file,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn create_valid_project(root: &Path, name: &str) {
    let generated = generate_template(ProjectTemplate::ThreeDStarter, name);
    fs::create_dir_all(root.join("scenes")).unwrap();
    fs::create_dir_all(root.join("scripts")).unwrap();
    fs::create_dir_all(root.join("assets/shaders")).unwrap();
    fs::create_dir_all(root.join("prefabs")).unwrap();
    fs::create_dir_all(root.join("strings")).unwrap();
    fs::create_dir_all(root.join("selftest")).unwrap();
    fs::create_dir_all(root.join("ui")).unwrap();

    fs::write(
        root.join("zulvox.project.json"),
        serde_json::to_string_pretty(&generated.manifest).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join(&generated.manifest.startup_scene),
        serde_json::to_string_pretty(&generated.scene).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("scripts/main.ts"),
        "export function update(_dt: number): void {}\n",
    )
    .unwrap();
    fs::write(root.join("assets/data.bin"), b"ZULVOX_ASSET_123").unwrap();
    fs::write(
        root.join("assets/shaders/test.shader.wgsl"),
        "// placeholder shader\n",
    )
    .unwrap();
    fs::write(
        root.join("prefabs/crate.prefab.json"),
        serde_json::to_string_pretty(&json!({"schemaVersion": 1, "name": "crate"})).unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("strings/en.strings.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "locale": "en",
            "entries": { "hud.title": "Demo", "hud.hint": "Move" }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("strings/es.strings.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "locale": "es",
            "entries": { "hud.title": "Demo ES", "hud.hint": "Mover" }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        root.join("selftest/smoke.json"),
        serde_json::to_string_pretty(&json!({
            "selfTest": 1,
            "maxFrames": 120,
            "steps": [{ "frames": 10 }],
            "expect": { "maxNonfinite": 0 }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(root.join("ui/hud.css"), ".panel { color: #fff; }\n").unwrap();

    // Excluded directories that must never be packed.
    for excluded in [
        ".zulvox",
        ".git",
        "target",
        "node_modules",
        "dist",
        "export",
    ] {
        let dir = root.join(excluded);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("ignored.txt"), b"should-not-appear").unwrap();
    }
}

#[test]
fn deterministic_zpak_packing_and_exclusions() {
    let tmp = TempDir::new("zulvox-zpak-det");
    create_valid_project(tmp.path(), "Pak Determinism Test");

    let collected = collect_project_files(tmp.path()).unwrap();
    let rels: Vec<&str> = collected.iter().map(|(r, _)| r.as_str()).collect();
    assert!(rels.contains(&"zulvox.project.json"));
    assert!(rels.contains(&"scenes/main.scene.json"));
    assert!(rels.contains(&"scripts/main.ts"));
    assert!(rels.contains(&"assets/data.bin"));
    assert!(rels.contains(&"prefabs/crate.prefab.json"));
    assert!(rels.contains(&"strings/en.strings.json"));
    assert!(rels.contains(&"selftest/smoke.json"));
    assert!(rels.contains(&"ui/hud.css"));
    for excluded in [
        ".zulvox",
        ".git",
        "target",
        "node_modules",
        "dist",
        "export",
    ] {
        assert!(
            !rels.iter().any(|r| r.starts_with(excluded)),
            "excluded path leaked into archive: {excluded}"
        );
    }

    let (bytes1, manifest1) = pack_project_to_bytes(tmp.path()).unwrap();
    let (bytes2, manifest2) = pack_project_to_bytes(tmp.path()).unwrap();
    assert_eq!(
        bytes1, bytes2,
        "two deterministic packs must be byte-identical"
    );
    assert_eq!(manifest1, manifest2);
    assert_eq!(manifest1.archive_sha256, manifest2.archive_sha256);
    assert_eq!(manifest1.format_version, ZPAK_FORMAT_VERSION);
    assert_eq!(&bytes1[..8], ZPAK_MAGIC);
    assert_eq!(&bytes1[bytes1.len() - 8..], ZPAK_FOOTER_MAGIC);

    let out_pak = tmp.path().join("export").join("game.zpak");
    let file_manifest = pack_project_to_file(tmp.path(), &out_pak).unwrap();
    assert_eq!(file_manifest, manifest1);
    let report = verify_pak_file(&out_pak);
    assert!(report.ok, "errors: {:?}", report.errors);
    assert!(!report.embedded);
    assert_eq!(report.pak_start_offset, 0);
    assert_eq!(report.pak_byte_len, bytes1.len() as u64);
    assert_eq!(report.archive_sha256, manifest1.archive_sha256);

    // Ensure cache extraction works and writes .ready stamp.
    let (cache_dir, cached_manifest) = extract_pak_file_to_cache(&out_pak).unwrap();
    assert_eq!(cached_manifest.archive_sha256, manifest1.archive_sha256);
    assert!(cache_dir.join("zulvox.project.json").is_file());
    assert_eq!(
        fs::read_to_string(cache_dir.join(".ready")).unwrap().trim(),
        manifest1.archive_sha256
    );
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn embed_verify_tamper_cache_and_traversal_rejection() {
    let tmp = TempDir::new("zulvox-zpak-embed");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Embed Game");

    let (pak_bytes, manifest) = pack_project_to_bytes(&proj).unwrap();
    let stub_exe = tmp.path().join("zulvox-player.exe");
    let stub_body = b"MZ_FAKE_PLAYER_STUB_BYTES_0123456789";
    fs::write(&stub_exe, stub_body).unwrap();

    // Raw player executable without trailer must return Ok(None).
    assert!(extract_embedded_to_cache(&stub_exe).unwrap().is_none());

    let embedded_exe = tmp.path().join("embed-game.exe");
    let em = embed_pak_into_executable(&stub_exe, &pak_bytes, &embedded_exe).unwrap();
    assert_eq!(em.archive_sha256, manifest.archive_sha256);

    let (read_manifest, read_slice, embedded, start, len) =
        read_pak_from_file(&embedded_exe).unwrap();
    assert!(embedded);
    assert_eq!(start, stub_body.len() as u64);
    assert_eq!(len, pak_bytes.len() as u64);
    assert_eq!(read_slice.len(), pak_bytes.len());
    assert_eq!(read_manifest.archive_sha256, manifest.archive_sha256);

    let vr = verify_pak_file(&embedded_exe);
    assert!(vr.ok, "verify errors: {:?}", vr.errors);
    assert!(vr.embedded);
    assert_eq!(vr.pak_start_offset, stub_body.len() as u64);

    // Extract embedded pak to cache and clean up.
    let (cache_dir, cm) = extract_embedded_to_cache(&embedded_exe)
        .unwrap()
        .expect("embedded pak should extract");
    assert_eq!(cm.archive_sha256, manifest.archive_sha256);
    assert!(cache_dir.join("assets/data.bin").is_file());
    let _ = fs::remove_dir_all(&cache_dir);

    // Tamper a single byte in the payload and verify failure.
    let mut tampered = fs::read(&embedded_exe).unwrap();
    let payload_byte_idx = stub_body.len() + pak_bytes.len() - ZPAK_FOOTER_LEN - 1;
    tampered[payload_byte_idx] ^= 0x01;
    let tampered_exe = tmp.path().join("tampered.exe");
    fs::write(&tampered_exe, &tampered).unwrap();
    let tv = verify_pak_file(&tampered_exe);
    assert!(!tv.ok, "tampered executable must fail verification");
    assert!(!tv.errors.is_empty());
    assert!(matches!(
        extract_embedded_to_cache(&tampered_exe),
        Err(ExportError::PakCorrupted(_))
    ));

    // Reject path traversal entries (.., absolute POSIX path, Windows drive letter).
    let extract_out = tmp.path().join("safe-out");
    for bad_path in [
        "../escape.txt",
        "/etc/passwd",
        "C:/windows/evil.dll",
        "a/../../b",
    ] {
        let bad_manifest = PakManifest {
            format_version: ZPAK_FORMAT_VERSION,
            project_name: "Bad".to_string(),
            engine_version: "0.8.0".to_string(),
            startup_scene: "scenes/main.scene.json".to_string(),
            entry_count: 1,
            total_payload_bytes: 4,
            archive_sha256: "0000000000000000000000000000000000000000000000000000000000000000"
                .to_string(),
            entries: vec![PakEntry {
                path: bad_path.to_string(),
                offset: 0,
                size: 4,
                sha256: "0000".to_string(),
            }],
        };
        let err = extract_pak_bytes_to_dir(&bad_manifest, &pak_bytes, &extract_out)
            .expect_err("unsafe path must be rejected");
        assert!(
            matches!(err, ExportError::PakCorrupted(_)),
            "bad_path={bad_path}"
        );
        assert!(
            !extract_out.exists(),
            "out_dir must not be created on rejected path"
        );
    }
}

#[test]
fn wasm_core_validates_and_executes_in_node() {
    let wasm = build_zulvox_core_wasm();
    assert_eq!(
        &wasm[..8],
        &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]
    );

    let tmp = TempDir::new("zulvox-wasm-test");
    let wasm_path = tmp.path().join("zulvox_core.wasm");
    fs::write(&wasm_path, &wasm).unwrap();

    let script = r#"
import fs from "node:fs";
const bytes = fs.readFileSync(process.argv[2]);
if (!WebAssembly.validate(bytes)) {
  throw new Error("WebAssembly.validate failed");
}
const { instance } = await WebAssembly.instantiate(bytes, {});
const ex = instance.exports;
const results = {
  version: ex.version(),
  s1: ex.step_accumulator(0, 32, 16),
  s2: ex.step_accumulator(0, 500, 16),
  s3: ex.step_accumulator(0, 16, 0),
  s4: ex.step_accumulator(0, 16, -5),
  s5: ex.step_accumulator(0, 16, Number.NaN),
  s6: ex.step_accumulator(-10, 0, 16),
  fnv: ex.fnv1a_step(0x811c9dc5 | 0, 0x41),
  fnvExpected: Math.imul((0x811c9dc5 | 0) ^ 0x41, 16777619) | 0,
  cLow: ex.clamp_unit(-1.5),
  cMid: ex.clamp_unit(0.375),
  cHigh: ex.clamp_unit(3.25),
};
console.log(JSON.stringify(results));
"#;
    let script_path = tmp.path().join("check.mjs");
    fs::write(&script_path, script).unwrap();

    let out = Command::new("node")
        .arg(&script_path)
        .arg(&wasm_path)
        .output()
        .expect("node must be installed");
    assert!(
        out.status.success(),
        "node stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["version"], 800);
    assert_eq!(val["s1"], 2);
    assert_eq!(val["s2"], 8);
    assert_eq!(val["s3"], 0);
    assert_eq!(val["s4"], 0);
    assert_eq!(val["s5"], 0);
    assert_eq!(val["s6"], 0);
    assert_eq!(val["fnv"], val["fnvExpected"]);
    assert_eq!(val["cLow"], 0.0);
    assert_eq!(val["cMid"], 0.375);
    assert_eq!(val["cHigh"], 1.0);
}

#[test]
fn export_web_bundle_passes_selftest_web_mjs() {
    let tmp = TempDir::new("zulvox-web-export");
    let proj = tmp.path().join("proj");
    let out_dir = tmp.path().join("web-out");
    create_valid_project(&proj, "Web Showcase");

    let cfg = ExportConfig {
        project_root: proj,
        target: ExportTarget::Web,
        out_dir: out_dir.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    let report = export_project(&cfg).unwrap();
    assert!(report.ok);
    assert_eq!(report.target, ExportTarget::Web);
    assert_eq!(report.slug, "web-showcase");
    assert!(!report.native_binary_embedded);
    assert!(out_dir.join("game.zpak").is_file());
    assert!(out_dir.join("game.bundle.json").is_file());
    assert!(out_dir.join("zulvox_core.wasm").is_file());
    assert!(out_dir.join("index.html").is_file());
    assert!(out_dir.join("styles.css").is_file());
    assert!(out_dir.join("zulvox-web.js").is_file());
    assert!(out_dir.join("selftest-web.mjs").is_file());
    assert!(out_dir.join("assets/data.bin").is_file());
    assert!(out_dir.join("export-manifest.json").is_file());

    let verify = verify_export_target(&out_dir).unwrap();
    assert_eq!(verify["ok"], true, "verify={verify}");
    assert_eq!(verify["wasmValid"], true);
    assert_eq!(verify["pakValid"], true);
    assert_eq!(verify["bundleValid"], true);
    assert_eq!(verify["archiveSha256"], report.archive_sha256);

    // Tampering game.zpak causes selftest-web.mjs to report pakValid: false.
    let mut pak_bytes = fs::read(out_dir.join("game.zpak")).unwrap();
    let idx = pak_bytes.len() - ZPAK_FOOTER_LEN - 1;
    pak_bytes[idx] ^= 0xFF;
    fs::write(out_dir.join("game.zpak"), pak_bytes).unwrap();
    let tampered_verify = verify_export_target(&out_dir).unwrap();
    assert_eq!(tampered_verify["ok"], false);
    assert_eq!(tampered_verify["pakValid"], false);
}

#[test]
fn export_linux_portable_fallback_and_elf_embed() {
    let tmp = TempDir::new("zulvox-linux-export");
    let proj = tmp.path().join("proj");
    let out_portable = tmp.path().join("linux-portable");
    create_valid_project(&proj, "Linux Demo");

    // Pass a non-ELF file explicitly so portable fallback is deterministic regardless of host binaries.
    let non_elf = tmp.path().join("not-elf.bin");
    fs::write(&non_elf, b"MZ_NOT_AN_ELF_BINARY").unwrap();

    let cfg = ExportConfig {
        project_root: proj.clone(),
        target: ExportTarget::Linux,
        out_dir: out_portable.clone(),
        profile: ExportProfile::Release,
        player_bin: Some(non_elf),
        require_tsc: false,
        skip_validation: false,
    };
    let report = export_project(&cfg).unwrap();
    assert!(report.ok);
    assert!(!report.native_binary_embedded);
    assert!(out_portable.join("linux-demo.zpak").is_file());
    assert!(out_portable.join("build-linux.sh").is_file());
    assert!(out_portable.join("run-linux.sh").is_file());
    assert!(out_portable.join("Dockerfile.linux").is_file());
    assert!(out_portable.join("export-manifest.json").is_file());
    let vr = verify_pak_file(&out_portable.join("linux-demo.zpak"));
    assert!(vr.ok, "errors: {:?}", vr.errors);

    // Now provide a synthetic ELF binary header and verify embedding path.
    let elf_stub = tmp.path().join("zulvox-player-elf");
    fs::write(&elf_stub, b"\x7fELF\x02\x01\x01\x00FAKE_LINUX_ELF").unwrap();
    let out_elf = tmp.path().join("linux-elf");
    let cfg_elf = ExportConfig {
        project_root: proj,
        target: ExportTarget::Linux,
        out_dir: out_elf.clone(),
        profile: ExportProfile::Release,
        player_bin: Some(elf_stub),
        require_tsc: false,
        skip_validation: false,
    };
    let elf_report = export_project(&cfg_elf).unwrap();
    assert!(elf_report.ok);
    assert!(elf_report.native_binary_embedded);
    let vr_elf = verify_pak_file(&out_elf.join("linux-demo"));
    assert!(vr_elf.ok, "errors: {:?}", vr_elf.errors);
    assert!(vr_elf.embedded);
}

#[test]
fn preflight_rejects_invalid_scene_and_missing_locale_keys() {
    let tmp = TempDir::new("zulvox-preflight");
    let proj = tmp.path().join("bad-proj");
    fs::create_dir_all(proj.join("scenes")).unwrap();
    let manifest =
        ProjectManifest::new("Bad Project", ProjectKind::ThreeD, "scenes/main.scene.json");
    fs::write(
        proj.join("zulvox.project.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    // Syntactically valid JSON scene that fails static contract validation (wrong schemaVersion + dangling asset).
    fs::write(
        proj.join("scenes/main.scene.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 99,
            "meta": { "name": "Bad", "space": "3d" },
            "assets": {},
            "entities": []
        }))
        .unwrap(),
    )
    .unwrap();

    let pf = run_preflight(&proj, false);
    assert!(!pf.ok);
    assert!(pf.validation_errors > 0);

    let cfg = ExportConfig {
        project_root: proj.clone(),
        target: ExportTarget::Web,
        out_dir: tmp.path().join("out-fail"),
        profile: ExportProfile::Debug,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    assert!(matches!(
        export_project(&cfg),
        Err(ExportError::PreflightFailed(_))
    ));

    // With skip_validation: true, export proceeds.
    let cfg_skip = ExportConfig {
        skip_validation: true,
        out_dir: tmp.path().join("out-skip"),
        ..cfg
    };
    let report = export_project(&cfg_skip).unwrap();
    assert!(report.ok);

    // Check missing locale key detection on an otherwise valid project.
    let proj2 = tmp.path().join("strings-proj");
    create_valid_project(&proj2, "Strings Check");
    fs::write(
        proj2.join("strings/es.strings.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "locale": "es",
            "entries": { "hud.title": "Solo Titulo" }
        }))
        .unwrap(),
    )
    .unwrap();
    let pf2 = run_preflight(&proj2, false);
    assert!(!pf2.ok);
    assert!(!pf2.strings_ok);
    assert!(pf2.messages.iter().any(|m| m.contains("hud.hint")));
}

#[test]
fn default_benchmark_cases_has_all_nine_with_confirmed_digests() {
    let cases = default_benchmark_cases(Path::new("."));
    assert_eq!(cases.len(), 9);
    let names: Vec<&str> = cases.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "physics-drop-3d",
            "physics-drop-2d",
            "goal-walk-3d",
            "goal-walk-2d",
            "key-door-3d",
            "key-door-2d",
            "tilemap-2d",
            "platformer-hud-2d",
            "shader-sanctum-3d",
        ]
    );
    for c in &cases {
        if let Some(d) = &c.expected_digest {
            assert_eq!(d.len(), 64, "digest for {} must be 64 hex chars", c.name);
        }
    }
}
