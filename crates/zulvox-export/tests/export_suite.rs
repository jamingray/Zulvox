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
        serde_json::to_string_pretty(&json!({"schemaVersion": 1, "id": "crate", "name": "crate"}))
            .unwrap(),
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
  apiVersion: ex.api_version(),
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
    assert_eq!(val["apiVersion"], 3400);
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
    assert_eq!(verify["wasmExports"]["apiVersion"], 3400);
    assert_eq!(verify["wsRelayClientPresent"], true);
    assert_eq!(verify["gameplayValid"], true, "verify={verify}");
    assert_eq!(verify["uiValid"], true, "verify={verify}");
    assert_eq!(verify["pakValid"], true);
    assert_eq!(verify["bundleValid"], true);
    assert_eq!(verify["archiveSha256"], report.archive_sha256);

    let bundle_json: Value =
        serde_json::from_str(&fs::read_to_string(out_dir.join("game.bundle.json")).unwrap())
            .unwrap();
    assert_eq!(bundle_json["webParityVersion"], "3.4.0");
    let index_html = fs::read_to_string(out_dir.join("index.html")).unwrap();
    assert!(index_html.contains("<span>Zulvox v3.4.0 WebGPU / WebGL2</span>"));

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

#[test]
fn webgpu_wgsl_shaders_validate_with_naga() {
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    for (name, src) in zulvox_export::webgpu_wgsl_shaders() {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}: {}", e.emit_to_string(src)));
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e}"));
    }
}

#[test]
fn web_export_verifies_glb_emissive_strength_and_sri_tamper() {
    let tmp = TempDir::new("zulvox-web-glb-sri");
    let out_dir = tmp.path().join("web-ext");
    let showcase =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/external-assets-showcase-3d");

    let cfg = ExportConfig {
        project_root: showcase,
        target: ExportTarget::Web,
        out_dir: out_dir.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    let report = export_project(&cfg).expect("export external-assets-showcase-3d to web");
    assert!(report.ok);
    assert!(out_dir.join("sri-manifest.json").is_file());
    assert!(out_dir.join("SHA256SUMS.txt").is_file());
    assert!(out_dir.join("package.json").is_file());
    assert!(out_dir.join("zulvox-shaders.js").is_file());

    let verify = verify_export_target(&out_dir).expect("verify web export");
    assert_eq!(verify["ok"], true, "verify={verify}");
    assert_eq!(verify["wasmValid"], true);
    assert_eq!(verify["sriValid"], true);
    assert_eq!(verify["shadersValid"], true);
    assert_eq!(verify["checksumsValid"], true);
    assert!(
        verify["glbAssetsVerified"].as_u64().unwrap_or(0) >= 3,
        "expected >= 3 GLB assets verified: {verify}"
    );
    assert!(
        verify["glbEmissiveStrengthCount"].as_u64().unwrap_or(0) >= 2,
        "expected KHR_materials_emissive_strength detected: {verify}"
    );

    // Tamper zulvox-gpu.js by 1 byte -> sriValid and checksumsValid must fail.
    let gpu_js = out_dir.join("zulvox-gpu.js");
    let mut bytes = fs::read(&gpu_js).unwrap();
    bytes.push(b' ');
    fs::write(&gpu_js, bytes).unwrap();
    let bad = verify_export_target(&out_dir).expect("verify tampered web export");
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["sriValid"], false);
    assert_eq!(bad["checksumsValid"], false);
}

#[test]
fn export_macos_app_bundle_portable_and_macho_embed() {
    let tmp = TempDir::new("zulvox-macos-export");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Metal Demo");

    let out_portable = tmp.path().join("mac-portable");
    let cfg = ExportConfig {
        project_root: proj.clone(),
        target: ExportTarget::Macos,
        out_dir: out_portable.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    let report = export_project(&cfg).unwrap();
    assert!(report.ok);
    assert!(!report.native_binary_embedded);
    let verify = verify_export_target(&out_portable).unwrap();
    assert_eq!(verify["ok"], true, "verify={verify}");
    assert_eq!(verify["type"], "macos");
    assert_eq!(verify["plistValid"], true);
    assert_eq!(verify["pakValid"], true);

    // Embed synthetic 64-bit Mach-O header and confirm nativeBinaryEmbedded=true.
    let macho = tmp.path().join("zulvox-player-macho");
    fs::write(&macho, b"\xCF\xFA\xED\xFEFAKE_MACHO_64").unwrap();
    let out_macho = tmp.path().join("mac-macho");
    let cfg_m = ExportConfig {
        project_root: proj,
        target: ExportTarget::Macos,
        out_dir: out_macho.clone(),
        profile: ExportProfile::Release,
        player_bin: Some(macho),
        require_tsc: false,
        skip_validation: false,
    };
    let rep_m = export_project(&cfg_m).unwrap();
    assert!(rep_m.ok);
    assert!(rep_m.native_binary_embedded);
    let ver_m = verify_export_target(&out_macho).unwrap();
    assert_eq!(ver_m["ok"], true, "ver_m={ver_m}");
    assert_eq!(ver_m["nativeBinaryEmbedded"], true);

    // Tamper .zpak inside .app/Contents/Resources -> fails verification.
    let pak_path = out_macho.join("Metal Demo.app/Contents/Resources/metal-demo.zpak");
    let mut pak_bytes = fs::read(&pak_path).unwrap();
    let idx = pak_bytes.len() - ZPAK_FOOTER_LEN - 1;
    pak_bytes[idx] ^= 0x55;
    fs::write(&pak_path, pak_bytes).unwrap();
    let bad = verify_export_target(&out_macho).unwrap();
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["pakValid"], false);
}

#[test]
fn export_android_gradle_bundle_and_verify() {
    let tmp = TempDir::new("zulvox-android-export");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Pocket Arena");
    let out_dir = tmp.path().join("android-out");
    let cfg = ExportConfig {
        project_root: proj,
        target: ExportTarget::Android,
        out_dir: out_dir.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    let rep = export_project(&cfg).unwrap();
    assert!(rep.ok);
    let ver = verify_export_target(&out_dir).unwrap();
    assert_eq!(ver["ok"], true, "ver={ver}");
    assert_eq!(ver["type"], "android");
    assert_eq!(ver["gradleValid"], true);
    assert_eq!(ver["manifestValid"], true);
    assert_eq!(ver["pakValid"], true);
    assert_eq!(ver["checksumsValid"], true);

    // Tamper AndroidManifest.xml -> checksums fail.
    let mpath = out_dir.join("app/src/main/AndroidManifest.xml");
    let orig = fs::read_to_string(&mpath).unwrap();
    fs::write(&mpath, format!("{orig}\n<!-- tamper -->\n")).unwrap();
    let bad = verify_export_target(&out_dir).unwrap();
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["checksumsValid"], false);
}

#[test]
fn export_ios_xcode_bundle_and_verify() {
    let tmp = TempDir::new("zulvox-ios-export");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Sky Runner");
    let out_dir = tmp.path().join("ios-out");
    let cfg = ExportConfig {
        project_root: proj,
        target: ExportTarget::Ios,
        out_dir: out_dir.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    };
    let rep = export_project(&cfg).unwrap();
    assert!(rep.ok);
    let ver = verify_export_target(&out_dir).unwrap();
    assert_eq!(ver["ok"], true, "ver={ver}");
    assert_eq!(ver["type"], "ios");
    assert_eq!(ver["plistValid"], true);
    assert_eq!(ver["projectYmlValid"], true);
    assert_eq!(ver["pakValid"], true);
    assert_eq!(ver["checksumsValid"], true);

    // Tamper Info.plist -> fails verification.
    fs::write(out_dir.join("Info.plist"), "<plist/>").unwrap();
    let bad = verify_export_target(&out_dir).unwrap();
    assert_eq!(bad["ok"], false);
}

#[test]
fn signing_probe_plan_checksums_and_tamper_detection() {
    use zulvox_export::{
        SigningConfig, execute_signing_plan, probe_signing_tools, verify_release_checksums,
    };

    let probe = probe_signing_tools();
    assert!(!probe.host_os.is_empty());
    assert!(probe.tools.contains_key("codesign"));
    assert!(probe.tools.contains_key("signtool"));
    assert!(probe.tools.contains_key("apksigner"));
    assert!(probe.tools.contains_key("gpg"));

    let tmp = TempDir::new("zulvox-sign-plan");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Signed Demo");

    for target in [
        ExportTarget::Windows,
        ExportTarget::Linux,
        ExportTarget::Macos,
        ExportTarget::Android,
        ExportTarget::Ios,
        ExportTarget::Web,
    ] {
        let out_dir = tmp.path().join(target.as_str());
        let rep = export_project(&ExportConfig {
            project_root: proj.clone(),
            target,
            out_dir: out_dir.clone(),
            profile: ExportProfile::Release,
            player_bin: None,
            require_tsc: false,
            skip_validation: false,
        });
        // Windows may lack prebuilt zulvox-player.exe in isolated test cwd; test signing dir directly if skipped.
        let artifact = match rep {
            Ok(r) => PathBuf::from(r.primary_artifact),
            Err(ExportError::UnsupportedTarget(_)) => {
                fs::create_dir_all(&out_dir).unwrap();
                let stub = out_dir.join("stub.exe");
                fs::write(&stub, b"stub").unwrap();
                stub
            }
            Err(e) => panic!("unexpected export error for {target:?}: {e}"),
        };
        let plan = execute_signing_plan(&SigningConfig {
            target,
            artifact_path: artifact,
            identity: Some("Developer ID Application: Zulvox".to_string()),
            keystore: None,
            entitlements: None,
            timestamp_url: Some("https://timestamp.digicert.com".to_string()),
            apple_team_id: Some("ABCDE12345".to_string()),
            dry_run: true,
        })
        .expect("dry-run signing plan succeeds");
        assert!(plan.ok);
        assert!(plan.dry_run);
        assert!(!plan.executed);
        assert!(out_dir.join("signing-manifest.json").is_file());
        let cs = verify_release_checksums(&out_dir);
        assert!(cs.ok, "checksums failed for {target:?}: {:?}", cs.errors);
    }
}

#[test]
fn export_manifest_includes_feature_parity_for_web_and_native() {
    let tmp = TempDir::new("zulvox-feature-parity");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Parity Check");

    let web_out = tmp.path().join("web-out");
    let web_rep = export_project(&ExportConfig {
        project_root: proj.clone(),
        target: ExportTarget::Web,
        out_dir: web_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("web export succeeds");
    assert!(web_rep.ok);
    assert!(web_rep.feature_parity.quickjs_scripts);
    assert!(web_rep.feature_parity.scene_ui_overlay);

    let web_manifest: Value =
        serde_json::from_str(&fs::read_to_string(web_out.join("export-manifest.json")).unwrap())
            .unwrap();
    assert_eq!(web_manifest["featureParity"]["quickjsScripts"], true);
    assert_eq!(web_manifest["featureParity"]["sceneUiOverlay"], true);

    let linux_out = tmp.path().join("linux-out");
    let linux_rep = export_project(&ExportConfig {
        project_root: proj,
        target: ExportTarget::Linux,
        out_dir: linux_out.clone(),
        profile: ExportProfile::Release,
        player_bin: None,
        require_tsc: false,
        skip_validation: false,
    })
    .expect("linux export succeeds");
    assert!(linux_rep.ok);
    assert!(linux_rep.feature_parity.quickjs_scripts);
    assert!(linux_rep.feature_parity.scene_ui_overlay);

    let linux_manifest: Value =
        serde_json::from_str(&fs::read_to_string(linux_out.join("export-manifest.json")).unwrap())
            .unwrap();
    assert_eq!(linux_manifest["featureParity"]["quickjsScripts"], true);
    assert_eq!(linux_manifest["featureParity"]["sceneUiOverlay"], true);
}

#[test]
fn preflight_rejects_invalid_secondary_scene_missing_material_and_bad_selftest() {
    let tmp = TempDir::new("zulvox-preflight-secondary");

    // 1. Invalid secondary scene
    let proj_sec = tmp.path().join("sec-bad");
    create_valid_project(&proj_sec, "Secondary Bad");
    fs::write(
        proj_sec.join("scenes/level2.scene.json"),
        r#"{ "schemaVersion": 99, "meta": { "name": "Bad2", "space": "3d" }, "entities": [] }"#,
    )
    .unwrap();
    let pf_sec = run_preflight(&proj_sec, false);
    assert!(!pf_sec.ok);
    assert!(
        pf_sec
            .messages
            .iter()
            .any(|m| m.contains("scenes/level2.scene.json")),
        "expected secondary scene path in messages: {:?}",
        pf_sec.messages
    );

    // 2. Missing material referenced in secondary scene
    let proj_mat = tmp.path().join("mat-missing");
    create_valid_project(&proj_mat, "Missing Mat");
    fs::write(
        proj_mat.join("scenes/level2.scene.json"),
        serde_json::to_string_pretty(&json!({
            "schemaVersion": 1,
            "meta": { "name": "Level2", "space": "3d", "sceneKind": "cutscene" },
            "assets": {
                "missing_mat": { "kind": "material", "path": "assets/missing.mat.json" }
            },
            "entities": [
                {
                    "id": "cam",
                    "name": "Cam",
                    "components": {
                        "camera": { "kind": "fixed", "projection": "perspective", "fov": 60.0, "primary": true }
                    }
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let pf_mat = run_preflight(&proj_mat, false);
    assert!(!pf_mat.ok);
    assert!(
        pf_mat.messages.iter().any(
            |m| m.contains("assets/missing.mat.json") && m.contains("scenes/level2.scene.json")
        ),
        "expected missing material & scene path in messages: {:?}",
        pf_mat.messages
    );

    // 3. Invalid prefab & missing selftest scene reference
    let proj_pf = tmp.path().join("prefab-selftest-bad");
    create_valid_project(&proj_pf, "Prefab Selftest Bad");
    fs::write(
        proj_pf.join("prefabs/broken.prefab.json"),
        r#"{ "schemaVersion": 1, "name": "missing id" }"#,
    )
    .unwrap();
    fs::write(
        proj_pf.join("selftest/missing_scene.json"),
        serde_json::to_string_pretty(&json!({
            "selfTest": 1,
            "scene": "scenes/nonexistent.scene.json",
            "maxFrames": 60,
            "steps": [{ "frames": 5 }]
        }))
        .unwrap(),
    )
    .unwrap();
    let pf_pf = run_preflight(&proj_pf, false);
    assert!(!pf_pf.ok);
    assert!(
        pf_pf
            .messages
            .iter()
            .any(|m| m.contains("prefabs/broken.prefab.json")),
        "expected broken prefab path in messages: {:?}",
        pf_pf.messages
    );
    assert!(
        pf_pf
            .messages
            .iter()
            .any(|m| m.contains("scenes/nonexistent.scene.json")
                || m.contains("selftest/missing_scene.json")),
        "expected selftest missing scene path in messages: {:?}",
        pf_pf.messages
    );

    // 4. Malformed selftest step key, frames: 0, wait timeoutFrames: 0, and unknown expect field
    for (filename, body) in [
        (
            "selftest/typo_step.json",
            json!({
                "selfTest": 1,
                "steps": [{ "typoFrames": 10 }]
            }),
        ),
        (
            "selftest/zero_frames.json",
            json!({
                "selfTest": 1,
                "steps": [{ "frames": 0 }]
            }),
        ),
        (
            "selftest/zero_wait.json",
            json!({
                "selfTest": 1,
                "steps": [{ "wait": "goal", "timeoutFrames": 0 }]
            }),
        ),
        (
            "selftest/bad_expect.json",
            json!({
                "selfTest": 1,
                "steps": [{ "frames": 5 }],
                "expect": { "badExpect": true }
            }),
        ),
    ] {
        let proj_st = tmp.path().join(filename.replace(['/', '.'], "_"));
        create_valid_project(&proj_st, "Selftest Strict Check");
        fs::write(
            proj_st.join(filename),
            serde_json::to_string_pretty(&body).unwrap(),
        )
        .unwrap();
        let pf_st = run_preflight(&proj_st, false);
        assert!(!pf_st.ok, "expected preflight failure for {filename}");
        assert!(
            pf_st.messages.iter().any(|m| m.contains(filename)),
            "expected scenario path '{filename}' in messages: {:?}",
            pf_st.messages
        );
        let tree_st = zulvox_export::validate_project_tree(&proj_st);
        assert!(
            !tree_st.ok,
            "expected validate_project_tree failure for {filename}"
        );
        assert!(
            tree_st
                .findings
                .iter()
                .any(|f| f.message.contains(filename) || f.path.as_deref() == Some(filename)),
            "expected scenario path '{filename}' in findings: {:?}",
            tree_st.findings
        );
    }
}

#[test]
fn export_verify_and_matrix_split_package_ok_from_runtime_status_for_linux_android_ios() {
    use zulvox_export::{MatrixCase, MatrixTestMode, TargetExecutionStatus, run_export_matrix};

    let tmp = TempDir::new("zulvox-status-split");
    let proj = tmp.path().join("proj");
    create_valid_project(&proj, "Status Split");

    // 1. Portable Linux (no ELF), Android, iOS via verify_export_target
    for target in [
        ExportTarget::Linux,
        ExportTarget::Android,
        ExportTarget::Ios,
    ] {
        let out_dir = tmp.path().join(format!("verify-{}", target.as_str()));
        let non_elf = tmp.path().join("not-elf.bin");
        fs::write(&non_elf, b"NOT_ELF").unwrap();
        let rep = export_project(&ExportConfig {
            project_root: proj.clone(),
            target,
            out_dir: out_dir.clone(),
            profile: ExportProfile::Release,
            player_bin: if target == ExportTarget::Linux {
                Some(non_elf)
            } else {
                None
            },
            require_tsc: false,
            skip_validation: false,
        })
        .unwrap();
        assert!(rep.ok);
        let ver = verify_export_target(&out_dir).unwrap();
        assert_eq!(ver["ok"], true, "target={target:?} ver={ver}");
        assert_eq!(ver["packageOk"], true, "target={target:?} ver={ver}");
        assert_eq!(ver["runtimeExecuted"], false, "target={target:?} ver={ver}");
        assert_eq!(
            ver["runtimeStatus"], "unsupported",
            "target={target:?} ver={ver}"
        );
        assert_eq!(ver["scaffoldOnly"], true, "target={target:?} ver={ver}");
    }

    // 2. run_export_matrix marks scaffold / unexecuted Linux, Android, iOS as ok=false
    let cases = vec![MatrixCase {
        name: "status-split".to_string(),
        project_dir: proj,
        mode: MatrixTestMode::SelfTest("smoke".to_string()),
        expected_digest: None,
    }];
    let non_elf = tmp.path().join("matrix-not-elf.bin");
    fs::write(&non_elf, b"NOT_ELF").unwrap();
    let matrix = run_export_matrix(
        &cases,
        &[
            ExportTarget::Linux,
            ExportTarget::Android,
            ExportTarget::Ios,
        ],
        ExportProfile::Release,
        &tmp.path().join("matrix-out"),
        false,
        None,
        Some(&non_elf),
    );
    assert!(!matrix.ok);
    assert_eq!(matrix.passed_cases, 0);
    assert_eq!(matrix.failed_cases, 3);
    for res in &matrix.results {
        assert!(
            res.package_ok,
            "package_ok should be true for {:?}",
            res.target
        );
        assert!(
            res.pak_valid,
            "pak_valid should be true for {:?}",
            res.target
        );
        assert!(
            res.scaffold_only,
            "scaffold_only should be true for {:?}",
            res.target
        );
        assert!(!res.test_ok, "test_ok must be false for {:?}", res.target);
        assert!(
            !res.ok,
            "ok must be false when runtime did not execute for {:?}",
            res.target
        );
        assert_eq!(res.runtime_status, TargetExecutionStatus::Unsupported);
    }
}
