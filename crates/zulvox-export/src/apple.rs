//! macOS (Metal `.app`) and iOS (XcodeGen Metal) export bundles and verification (`v2.0.0`).

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use zulvox_contract::{MobileOrientation, ProjectManifest};

use crate::pak::{PakManifest, verify_pak_file};
use crate::signing::verify_release_checksums;
use crate::write_exec_script;
use crate::{ExportError, ExportVerificationStages, StageStatus};

/// Returns `true` when `path` begins with a 64-bit Mach-O or Universal/Fat Mach-O header magic.
pub fn has_macho_magic(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    matches!(
        magic,
        [0xFE, 0xED, 0xFA, 0xCF] // MH_MAGIC_64 (BE)
            | [0xCF, 0xFA, 0xED, 0xFE] // MH_CIGAM_64 (LE)
            | [0xCA, 0xFE, 0xBA, 0xBE] // FAT_MAGIC (BE)
            | [0xBE, 0xBA, 0xFE, 0xCA] // FAT_CIGAM (LE)
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn safe_app_name(name: &str, slug: &str) -> String {
    let cleaned: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ' || *c == '-' || *c == '_')
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        slug.to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_bundle_id(manifest: Option<&ProjectManifest>, slug: &str) -> String {
    manifest
        .and_then(|m| m.distribution.as_ref()?.bundle_id.clone())
        .or_else(|| manifest.map(|m| m.application.id.clone()))
        .unwrap_or_else(|| format!("dev.zulvox.{slug}"))
}

fn resolve_version(manifest: Option<&ProjectManifest>) -> String {
    manifest
        .and_then(|m| m.distribution.as_ref().map(|d| d.version.clone()))
        .unwrap_or_else(|| "1.0.0".to_string())
}

fn render_macos_info_plist(
    app_name: &str,
    exec_name: &str,
    bundle_id: &str,
    version: &str,
    min_os: &str,
) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>{name}</string>
  <key>CFBundleDisplayName</key>
  <string>{name}</string>
  <key>CFBundleIdentifier</key>
  <string>{id}</string>
  <key>CFBundleExecutable</key>
  <string>{exec}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>{ver}</string>
  <key>CFBundleVersion</key>
  <string>{ver}</string>
  <key>LSMinimumSystemVersion</key>
  <string>{min_os}</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>MetalCaptureEnabled</key>
  <true/>
</dict>
</plist>
"#,
        name = xml_escape(app_name),
        id = xml_escape(bundle_id),
        exec = xml_escape(exec_name),
        ver = xml_escape(version),
        min_os = xml_escape(min_os),
    )
}

fn render_entitlements_plist() -> &'static str {
    r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.security.cs.allow-jit</key>
  <true/>
  <key>com.apple.security.cs.allow-unsigned-executable-memory</key>
  <true/>
  <key>com.apple.security.network.client</key>
  <true/>
</dict>
</plist>
"#
}

fn render_build_macos_sh(app_dir_name: &str, slug: &str) -> String {
    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${{ZULVOX_REPO:-$(pwd)}}"
APP="$SCRIPT_DIR/{app_dir_name}"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --release --target aarch64-apple-darwin -p zulvox-player --manifest-path "$REPO_ROOT/Cargo.toml"
cargo build --release --target x86_64-apple-darwin -p zulvox-player --manifest-path "$REPO_ROOT/Cargo.toml"
lipo -create -output "$APP/Contents/MacOS/{slug}" \
  "$REPO_ROOT/target/aarch64-apple-darwin/release/zulvox-player" \
  "$REPO_ROOT/target/x86_64-apple-darwin/release/zulvox-player"
chmod +x "$APP/Contents/MacOS/{slug}"
echo "Built universal macOS Metal bundle: $APP"
"#
    )
}

fn render_sign_and_notarize_macos_sh(app_dir_name: &str, slug: &str, team_id: &str) -> String {
    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$SCRIPT_DIR/{app_dir_name}"
IDENTITY="${{APPLE_SIGNING_IDENTITY:-Developer ID Application}}"
TEAM_ID="${{APPLE_TEAM_ID:-{team_id}}}"
KEYCHAIN_PROFILE="${{NOTARY_KEYCHAIN_PROFILE:-ZULVOX_NOTARY}}"
ZIP="$SCRIPT_DIR/{slug}-macos.zip"

codesign --force --deep --options runtime --timestamp \
  --entitlements "$SCRIPT_DIR/entitlements.plist" \
  --sign "$IDENTITY" "$APP"
codesign --verify --deep --strict --verbose=2 "$APP"
ditto -c -k --keepParent "$APP" "$ZIP"
xcrun notarytool submit "$ZIP" --keychain-profile "$KEYCHAIN_PROFILE" --team-id "$TEAM_ID" --wait
xcrun stapler staple "$APP"
spctl --assess --type exec --verbose=4 "$APP"
echo "Signed, notarized, and stapled: $APP"
"#
    )
}

fn render_run_macos_sh(app_dir_name: &str, slug: &str) -> String {
    format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP="$SCRIPT_DIR/{app_dir_name}"
if [ -x "$APP/Contents/MacOS/{slug}" ]; then
  exec "$APP/Contents/MacOS/{slug}" "$@"
fi
exec zulvox-player --pak "$APP/Contents/Resources/{slug}.zpak" "$@"
"#
    )
}

/// Exports a macOS Metal `.app` bundle (with optional universal/arm64/x64 Mach-O player embedding).
pub fn export_macos_bundle(
    manifest: Option<&ProjectManifest>,
    out_dir: &Path,
    slug: &str,
    pak_bytes: &[u8],
    pak_manifest: &PakManifest,
    macho_player: Option<&Path>,
) -> Result<(String, bool, Vec<String>), ExportError> {
    let app_display = safe_app_name(&pak_manifest.project_name, slug);
    let app_dir_name = format!("{app_display}.app");
    let app_dir = out_dir.join(&app_dir_name);
    let contents = app_dir.join("Contents");
    let macos_dir = contents.join("MacOS");
    let resources_dir = contents.join("Resources");
    fs::create_dir_all(&macos_dir)?;
    fs::create_dir_all(&resources_dir)?;

    let mut artifacts = Vec::new();
    let bundle_id = resolve_bundle_id(manifest, slug);
    let version = resolve_version(manifest);
    let min_os = manifest
        .and_then(|m| m.distribution.as_ref()?.macos_min_version.as_deref())
        .unwrap_or("13.0");
    let team_id = manifest
        .and_then(|m| m.distribution.as_ref()?.apple_team_id.as_deref())
        .unwrap_or("XXXXXXXXXX");

    let plist_rel = format!("{app_dir_name}/Contents/Info.plist");
    fs::write(
        out_dir.join(&plist_rel),
        render_macos_info_plist(&app_display, slug, &bundle_id, &version, min_os),
    )?;
    artifacts.push(plist_rel);

    let pak_rel = format!("{app_dir_name}/Contents/Resources/{slug}.zpak");
    let pak_path = out_dir.join(&pak_rel);
    fs::write(&pak_path, pak_bytes)?;
    let vr = verify_pak_file(&pak_path);
    if !vr.ok {
        return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
    }
    artifacts.push(pak_rel);

    let native_embedded = if let Some(bin) = macho_player {
        let bin_rel = format!("{app_dir_name}/Contents/MacOS/{slug}");
        let dst = out_dir.join(&bin_rel);
        fs::copy(bin, &dst)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dst, fs::Permissions::from_mode(0o755))?;
        }
        artifacts.push(bin_rel);
        true
    } else {
        false
    };

    fs::write(
        out_dir.join("entitlements.plist"),
        render_entitlements_plist(),
    )?;
    artifacts.push("entitlements.plist".to_string());
    write_exec_script(
        &out_dir.join("build-macos.sh"),
        &render_build_macos_sh(&app_dir_name, slug),
    )?;
    artifacts.push("build-macos.sh".to_string());
    write_exec_script(
        &out_dir.join("sign-and-notarize-macos.sh"),
        &render_sign_and_notarize_macos_sh(&app_dir_name, slug, team_id),
    )?;
    artifacts.push("sign-and-notarize-macos.sh".to_string());
    write_exec_script(
        &out_dir.join("run-macos.sh"),
        &render_run_macos_sh(&app_dir_name, slug),
    )?;
    artifacts.push("run-macos.sh".to_string());

    Ok((
        app_dir.to_string_lossy().into_owned(),
        native_embedded,
        artifacts,
    ))
}

fn ios_orientations(orientation: MobileOrientation) -> &'static str {
    match orientation {
        MobileOrientation::Landscape => {
            "    <string>UIInterfaceOrientationLandscapeLeft</string>\n    <string>UIInterfaceOrientationLandscapeRight</string>"
        }
        MobileOrientation::Portrait => "    <string>UIInterfaceOrientationPortrait</string>",
        MobileOrientation::Auto => {
            "    <string>UIInterfaceOrientationPortrait</string>\n    <string>UIInterfaceOrientationLandscapeLeft</string>\n    <string>UIInterfaceOrientationLandscapeRight</string>"
        }
    }
}

/// Exports an iOS Metal XcodeGen bundle (`project.yml`, `Info.plist`, `ExportOptions.plist`, Swift host, `.zpak`).
pub fn export_ios_bundle(
    manifest: Option<&ProjectManifest>,
    out_dir: &Path,
    slug: &str,
    pak_bytes: &[u8],
    pak_manifest: &PakManifest,
) -> Result<(String, Vec<String>), ExportError> {
    fs::create_dir_all(out_dir.join("Resources"))?;
    fs::create_dir_all(out_dir.join("Sources"))?;
    let mut artifacts = Vec::new();

    let app_display = safe_app_name(&pak_manifest.project_name, slug);
    let bundle_id = resolve_bundle_id(manifest, slug);
    let version = resolve_version(manifest);
    let min_ios = manifest
        .and_then(|m| m.distribution.as_ref()?.ios_min_version.as_deref())
        .unwrap_or("16.0");
    let team_id = manifest
        .and_then(|m| m.distribution.as_ref()?.apple_team_id.as_deref())
        .unwrap_or("XXXXXXXXXX");
    let orientation = manifest
        .and_then(|m| m.distribution.as_ref()?.orientation)
        .unwrap_or(MobileOrientation::Landscape);

    let pak_rel = format!("Resources/{slug}.zpak");
    let pak_path = out_dir.join(&pak_rel);
    fs::write(&pak_path, pak_bytes)?;
    let vr = verify_pak_file(&pak_path);
    if !vr.ok {
        return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
    }
    artifacts.push(pak_rel);

    let info_plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDisplayName</key>
  <string>{name}</string>
  <key>CFBundleIdentifier</key>
  <string>{id}</string>
  <key>CFBundleShortVersionString</key>
  <string>{ver}</string>
  <key>CFBundleVersion</key>
  <string>{ver}</string>
  <key>UIRequiredDeviceCapabilities</key>
  <array>
    <string>arm64</string>
    <string>metal</string>
  </array>
  <key>CADisableMinimumFrameDurationOnPhone</key>
  <true/>
  <key>UISupportedInterfaceOrientations</key>
  <array>
{orient}
  </array>
</dict>
</plist>
"#,
        name = xml_escape(&app_display),
        id = xml_escape(&bundle_id),
        ver = xml_escape(&version),
        orient = ios_orientations(orientation),
    );
    fs::write(out_dir.join("Info.plist"), info_plist)?;
    artifacts.push("Info.plist".to_string());

    let project_yml = format!(
        r#"name: {name}
options:
  bundleIdPrefix: {bundle_id}
  deploymentTarget:
    iOS: "{min_ios}"
targets:
  {slug}:
    type: application
    platform: iOS
    sources: [Sources]
    resources:
      - Resources/{slug}.zpak
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: {bundle_id}
        MARKETING_VERSION: "{version}"
        DEVELOPMENT_TEAM: "{team_id}"
        INFOPLIST_FILE: Info.plist
    dependencies:
      - sdk: Metal.framework
      - sdk: MetalKit.framework
      - sdk: GameController.framework
      - sdk: AVFoundation.framework
"#,
        name = app_display.replace(' ', ""),
    );
    fs::write(out_dir.join("project.yml"), project_yml)?;
    artifacts.push("project.yml".to_string());

    let swift_src = format!(
        r#"import UIKit

@main
class ZulvoxAppDelegate: UIResponder, UIApplicationDelegate {{
    var window: UIWindow?

    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
    ) -> Bool {{
        guard let pakUrl = Bundle.main.url(forResource: "{slug}", withExtension: "zpak") else {{
            fatalError("Missing embedded {slug}.zpak resource")
        }}
        // Link libzulvox_player.a (built for aarch64-apple-ios) and pass pakUrl.path.
        print("Zulvox iOS host initialized with ZPAK at \(pakUrl.path)")
        return true
    }}
}}
"#
    );
    fs::write(out_dir.join("Sources/ZulvoxAppDelegate.swift"), swift_src)?;
    artifacts.push("Sources/ZulvoxAppDelegate.swift".to_string());

    let export_opts = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>method</key>
  <string>app-store</string>
  <key>teamID</key>
  <string>{team_id}</string>
  <key>signingStyle</key>
  <string>automatic</string>
</dict>
</plist>
"#,
        team_id = xml_escape(team_id),
    );
    fs::write(out_dir.join("ExportOptions.plist"), export_opts)?;
    artifacts.push("ExportOptions.plist".to_string());

    let build_sh = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${{ZULVOX_REPO:-$(pwd)}}"
rustup target add aarch64-apple-ios
cargo build --release --target aarch64-apple-ios -p zulvox-player --manifest-path "$REPO_ROOT/Cargo.toml"
xcodegen generate --spec "$SCRIPT_DIR/project.yml"
xcodebuild -project "$SCRIPT_DIR/$(basename "$SCRIPT_DIR").xcodeproj" -scheme {slug} -configuration Release archive -archivePath "$SCRIPT_DIR/{slug}.xcarchive"
"#
    );
    write_exec_script(&out_dir.join("build-ios.sh"), &build_sh)?;
    artifacts.push("build-ios.sh".to_string());

    let sign_sh = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
xcodebuild -exportArchive \
  -archivePath "$SCRIPT_DIR/{slug}.xcarchive" \
  -exportOptionsPlist "$SCRIPT_DIR/ExportOptions.plist" \
  -exportPath "$SCRIPT_DIR/ipa"
"#
    );
    write_exec_script(&out_dir.join("sign-ios.sh"), &sign_sh)?;
    artifacts.push("sign-ios.sh".to_string());

    Ok((
        out_dir.join("project.yml").to_string_lossy().into_owned(),
        artifacts,
    ))
}

fn find_app_dir(path: &Path) -> Option<PathBuf> {
    if path.extension().and_then(|e| e.to_str()) == Some("app") && path.is_dir() {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        for entry in fs::read_dir(path).ok()?.flatten() {
            let p = entry.path();
            if p.is_dir() && p.extension().and_then(|e| e.to_str()) == Some("app") {
                return Some(p);
            }
        }
    }
    None
}

/// Verifies a macOS `.app` bundle directory (or its parent export directory).
pub fn verify_macos_bundle(path: &Path) -> Value {
    let mut errors = Vec::new();
    let Some(app_dir) = find_app_dir(path) else {
        let stages = ExportVerificationStages {
            package: StageStatus::Failed,
            content_validation: StageStatus::Skipped,
            native_build: StageStatus::Unsupported,
            launch: StageStatus::Unsupported,
            rendered_frame: StageStatus::Unsupported,
            scenario: StageStatus::Unsupported,
            digest_comparison: StageStatus::Unsupported,
            signing: StageStatus::Skipped,
        };
        return json!({
            "ok": false,
            "packageOk": false,
            "runtimeExecuted": false,
            "runtimeStatus": "unsupported",
            "scaffoldOnly": true,
            "releaseOk": false,
            "stages": stages,
            "type": "macos",
            "path": path.to_string_lossy(),
            "errors": ["missing .app bundle"]
        });
    };
    let info_plist = app_dir.join("Contents/Info.plist");
    let plist_ok = fs::read_to_string(&info_plist)
        .map(|s| s.contains("CFBundleIdentifier") && s.contains("MetalCaptureEnabled"))
        .unwrap_or(false);
    if !plist_ok {
        errors.push("missing or invalid Contents/Info.plist".to_string());
    }
    let res_dir = app_dir.join("Contents/Resources");
    let mut pak_ok = false;
    let mut archive_sha = String::new();
    if let Ok(entries) = fs::read_dir(&res_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("zpak") {
                let vr = verify_pak_file(&p);
                pak_ok = vr.ok;
                archive_sha = vr.archive_sha256;
                if !vr.ok {
                    errors.extend(vr.errors);
                }
                break;
            }
        }
    }
    if !pak_ok {
        errors.push("missing or corrupted Contents/Resources/*.zpak".to_string());
    }

    let mut native_macho = false;
    if let Ok(entries) = fs::read_dir(app_dir.join("Contents/MacOS")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if has_macho_magic(&p) {
                    native_macho = true;
                } else {
                    errors.push(format!(
                        "Contents/MacOS/{} is not a valid Mach-O binary",
                        p.file_name().unwrap_or_default().to_string_lossy()
                    ));
                }
            }
        }
    }

    let checksum_dir = if path.join("SHA256SUMS.txt").is_file() {
        Some(path)
    } else {
        None
    };
    let checksums_ok = if let Some(dir) = checksum_dir {
        let rep = verify_release_checksums(dir);
        if !rep.ok {
            errors.extend(rep.errors);
        }
        rep.ok
    } else {
        true
    };

    let ok = errors.is_empty() && pak_ok && plist_ok && checksums_ok;
    let runtime_status = if cfg!(target_os = "macos") && native_macho {
        "skipped"
    } else {
        "unsupported"
    };
    let exec_stage = if cfg!(target_os = "macos") && native_macho {
        StageStatus::Skipped
    } else {
        StageStatus::Unsupported
    };
    let scaffold_only = !native_macho;
    let stages = ExportVerificationStages {
        package: if ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
        content_validation: StageStatus::Skipped,
        native_build: if native_macho {
            StageStatus::Passed
        } else {
            StageStatus::Unsupported
        },
        launch: exec_stage,
        rendered_frame: exec_stage,
        scenario: exec_stage,
        digest_comparison: exec_stage,
        signing: if checksums_ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
    };
    json!({
        "ok": ok,
        "packageOk": ok,
        "runtimeExecuted": false,
        "runtimeStatus": runtime_status,
        "scaffoldOnly": scaffold_only,
        "releaseOk": false,
        "stages": stages,
        "type": "macos",
        "path": app_dir.to_string_lossy(),
        "plistValid": plist_ok,
        "pakValid": pak_ok,
        "nativeBinaryEmbedded": native_macho,
        "checksumsValid": checksums_ok,
        "archiveSha256": archive_sha,
        "errors": errors,
    })
}

/// Verifies an iOS Metal XcodeGen export directory.
pub fn verify_ios_bundle(path: &Path) -> Value {
    let mut errors = Vec::new();
    let plist_ok = fs::read_to_string(path.join("Info.plist"))
        .map(|s| s.contains("metal") && s.contains("arm64"))
        .unwrap_or(false);
    if !plist_ok {
        errors.push("Info.plist missing required metal/arm64 capabilities".to_string());
    }
    let yml_ok = path.join("project.yml").is_file();
    if !yml_ok {
        errors.push("missing project.yml".to_string());
    }
    let export_opts_ok = path.join("ExportOptions.plist").is_file();
    if !export_opts_ok {
        errors.push("missing ExportOptions.plist".to_string());
    }
    let mut pak_ok = false;
    let mut archive_sha = String::new();
    if let Ok(entries) = fs::read_dir(path.join("Resources")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("zpak") {
                let vr = verify_pak_file(&p);
                pak_ok = vr.ok;
                archive_sha = vr.archive_sha256;
                if !vr.ok {
                    errors.extend(vr.errors);
                }
                break;
            }
        }
    }
    if !pak_ok {
        errors.push("missing or corrupted Resources/*.zpak".to_string());
    }
    let checksums_ok = if path.join("SHA256SUMS.txt").is_file() {
        let rep = verify_release_checksums(path);
        if !rep.ok {
            errors.extend(rep.errors);
        }
        rep.ok
    } else {
        true
    };
    let ok = errors.is_empty() && plist_ok && yml_ok && export_opts_ok && pak_ok && checksums_ok;
    let stages = ExportVerificationStages {
        package: if ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
        content_validation: StageStatus::Skipped,
        native_build: StageStatus::Unsupported,
        launch: StageStatus::Unsupported,
        rendered_frame: StageStatus::Unsupported,
        scenario: StageStatus::Unsupported,
        digest_comparison: StageStatus::Unsupported,
        signing: if checksums_ok {
            StageStatus::Passed
        } else {
            StageStatus::Failed
        },
    };
    json!({
        "ok": ok,
        "packageOk": ok,
        "runtimeExecuted": false,
        "runtimeStatus": "unsupported",
        "scaffoldOnly": true,
        "releaseOk": false,
        "stages": stages,
        "type": "ios",
        "path": path.to_string_lossy(),
        "plistValid": plist_ok,
        "projectYmlValid": yml_ok,
        "pakValid": pak_ok,
        "checksumsValid": checksums_ok,
        "archiveSha256": archive_sha,
        "errors": errors,
    })
}
