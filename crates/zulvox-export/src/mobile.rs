//! Android Gradle Kotlin DSL export pipeline and bundle verification (`v2.0.0`).

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use zulvox_contract::{MobileOrientation, ProjectManifest};

use crate::pak::{PakManifest, verify_pak_file};
use crate::signing::verify_release_checksums;
use crate::write_exec_script;
use crate::{ExportError, ExportVerificationStages, StageStatus};

/// Sanitizes any reverse-DNS string into a valid Java/Kotlin Android package identifier.
pub fn sanitize_android_package(raw: &str) -> String {
    let segs: Vec<String> = raw
        .split('.')
        .map(|s| {
            let mut out: String = s
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                out.insert(0, 'a');
            }
            out
        })
        .collect();
    if segs.len() >= 2 {
        segs.join(".")
    } else {
        format!(
            "dev.zulvox.{}",
            segs.first().map(String::as_str).unwrap_or("game")
        )
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn android_orientation(o: MobileOrientation) -> &'static str {
    match o {
        MobileOrientation::Landscape => "sensorLandscape",
        MobileOrientation::Portrait => "portrait",
        MobileOrientation::Auto => "unspecified",
    }
}

/// Exports a ready-to-build Android Gradle Kotlin DSL project containing `<slug>.zpak`.
pub fn export_android_bundle(
    manifest: Option<&ProjectManifest>,
    out_dir: &Path,
    slug: &str,
    pak_bytes: &[u8],
    pak_manifest: &PakManifest,
) -> Result<(String, Vec<String>), ExportError> {
    let raw_pkg = manifest
        .and_then(|m| m.distribution.as_ref()?.android_package.as_deref())
        .or_else(|| manifest.map(|m| m.application.id.as_str()))
        .unwrap_or("dev.zulvox.game");
    let pkg = sanitize_android_package(raw_pkg);
    let pkg_dir = pkg.replace('.', "/");
    let version = manifest
        .and_then(|m| m.distribution.as_ref().map(|d| d.version.as_str()))
        .unwrap_or("1.0.0");
    let min_sdk = manifest
        .and_then(|m| m.distribution.as_ref()?.android_min_sdk)
        .unwrap_or(26);
    let orientation = manifest
        .and_then(|m| m.distribution.as_ref()?.orientation)
        .unwrap_or(MobileOrientation::Landscape);
    let needs_internet = manifest.and_then(|m| m.multiplayer.as_ref()).is_some();

    let assets_dir = out_dir.join("app/src/main/assets");
    let java_dir = out_dir.join("app/src/main/java").join(&pkg_dir);
    let res_dir = out_dir.join("app/src/main/res/values");
    fs::create_dir_all(&assets_dir)?;
    fs::create_dir_all(&java_dir)?;
    fs::create_dir_all(&res_dir)?;

    let mut artifacts = Vec::new();

    let pak_rel = format!("app/src/main/assets/{slug}.zpak");
    let pak_path = out_dir.join(&pak_rel);
    fs::write(&pak_path, pak_bytes)?;
    let vr = verify_pak_file(&pak_path);
    if !vr.ok {
        return Err(ExportError::PakCorrupted(vr.errors.join("; ")));
    }
    artifacts.push(pak_rel);

    fs::write(
        out_dir.join("settings.gradle.kts"),
        format!("rootProject.name = \"{slug}\"\ninclude(\":app\")\n"),
    )?;
    artifacts.push("settings.gradle.kts".to_string());

    fs::write(
        out_dir.join("build.gradle.kts"),
        "plugins {\n    id(\"com.android.application\") version \"8.7.2\" apply false\n    id(\"org.jetbrains.kotlin.android\") version \"2.0.21\" apply false\n}\n",
    )?;
    artifacts.push("build.gradle.kts".to_string());

    let app_gradle = format!(
        r#"plugins {{
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}}

android {{
    namespace = "{pkg}"
    compileSdk = 35

    defaultConfig {{
        applicationId = "{pkg}"
        minSdk = {min_sdk}
        targetSdk = 35
        versionCode = 1
        versionName = "{version}"
        ndk {{
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }}
    }}

    signingConfigs {{
        create("release") {{
            val ks = System.getenv("ANDROID_KEYSTORE_PATH")
            if (ks != null) {{
                storeFile = file(ks)
                storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD") ?: ""
                keyAlias = System.getenv("ANDROID_KEY_ALIAS") ?: ""
                keyPassword = System.getenv("ANDROID_KEY_PASSWORD") ?: ""
            }}
        }}
    }}

    buildTypes {{
        release {{
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("release")
        }}
    }}
}}
"#
    );
    fs::write(out_dir.join("app/build.gradle.kts"), app_gradle)?;
    artifacts.push("app/build.gradle.kts".to_string());

    let net_perm = if needs_internet {
        "    <uses-permission android:name=\"android.permission.INTERNET\" />\n"
    } else {
        ""
    };
    let manifest_xml = format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
{net_perm}    <uses-feature android:name="android.hardware.vulkan.level" android:version="0" android:required="false" />
    <uses-feature android:glEsVersion="0x00030000" android:required="true" />
    <application
        android:label="@string/app_name"
        android:hasCode="true">
        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:screenOrientation="{orient}"
            android:configChanges="orientation|keyboardHidden|screenSize|screenLayout">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>
</manifest>
"#,
        orient = android_orientation(orientation),
    );
    fs::write(
        out_dir.join("app/src/main/AndroidManifest.xml"),
        manifest_xml,
    )?;
    artifacts.push("app/src/main/AndroidManifest.xml".to_string());

    let kt_rel = format!("app/src/main/java/{pkg_dir}/MainActivity.kt");
    let kt_src = format!(
        r#"package {pkg}

import android.app.Activity
import android.os.Bundle

class MainActivity : Activity() {{
    override fun onCreate(savedInstanceState: Bundle?) {{
        super.onCreate(savedInstanceState)
        // Extracts assets/{slug}.zpak and boots libzulvox_player.so (built via cargo-ndk).
    }}
}}
"#
    );
    fs::write(out_dir.join(&kt_rel), kt_src)?;
    artifacts.push(kt_rel);

    fs::write(
        res_dir.join("strings.xml"),
        format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<resources>\n    <string name=\"app_name\">{}</string>\n</resources>\n",
            xml_escape(&pak_manifest.project_name)
        ),
    )?;
    artifacts.push("app/src/main/res/values/strings.xml".to_string());

    let build_sh = r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="${ZULVOX_REPO:-$(pwd)}"
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86_64 -o "$SCRIPT_DIR/app/src/main/jniLibs" \
  build --release -p zulvox-player --manifest-path "$REPO_ROOT/Cargo.toml"
gradle -p "$SCRIPT_DIR" assembleRelease
echo "Built Android release APK under $SCRIPT_DIR/app/build/outputs/apk/release/"
"#;
    write_exec_script(&out_dir.join("build-android.sh"), build_sh)?;
    artifacts.push("build-android.sh".to_string());

    let build_ps1 = r#"$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = if ($env:ZULVOX_REPO) { $env:ZULVOX_REPO } else { (Get-Location).Path }
cargo ndk -t arm64-v8a -t armeabi-v7a -t x86_64 -o "$ScriptDir\app\src\main\jniLibs" build --release -p zulvox-player --manifest-path "$RepoRoot\Cargo.toml"
gradle -p $ScriptDir assembleRelease
"#;
    fs::write(out_dir.join("build-android.ps1"), build_ps1)?;
    artifacts.push("build-android.ps1".to_string());

    let sign_sh = r#"#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APK_IN="${1:-$SCRIPT_DIR/app/build/outputs/apk/release/app-release-unsigned.apk}"
APK_ALIGNED="${APK_IN%.apk}-aligned.apk"
APK_OUT="${APK_IN%.apk}-signed.apk"
KEYSTORE="${ANDROID_KEYSTORE_PATH:?Set ANDROID_KEYSTORE_PATH}"
zipalign -f -p 4 "$APK_IN" "$APK_ALIGNED"
apksigner sign --ks "$KEYSTORE" --out "$APK_OUT" "$APK_ALIGNED"
apksigner verify --verbose "$APK_OUT"
echo "Signed & verified APK: $APK_OUT"
"#;
    write_exec_script(&out_dir.join("sign-android.sh"), sign_sh)?;
    artifacts.push("sign-android.sh".to_string());

    Ok((
        out_dir
            .join("app/build.gradle.kts")
            .to_string_lossy()
            .into_owned(),
        artifacts,
    ))
}

/// Verifies an exported Android Gradle Kotlin DSL bundle directory.
pub fn verify_android_bundle(path: &Path) -> Value {
    let mut errors = Vec::new();
    let gradle_ok = fs::read_to_string(path.join("app/build.gradle.kts"))
        .map(|s| s.contains("applicationId") && s.contains("arm64-v8a"))
        .unwrap_or(false);
    if !gradle_ok {
        errors.push("missing or invalid app/build.gradle.kts".to_string());
    }
    let manifest_ok = fs::read_to_string(path.join("app/src/main/AndroidManifest.xml"))
        .map(|s| s.contains("glEsVersion") && s.contains("MainActivity"))
        .unwrap_or(false);
    if !manifest_ok {
        errors.push("missing or invalid app/src/main/AndroidManifest.xml".to_string());
    }
    let sign_ok = path.join("sign-android.sh").is_file();
    if !sign_ok {
        errors.push("missing sign-android.sh".to_string());
    }
    let mut pak_ok = false;
    let mut archive_sha = String::new();
    if let Ok(entries) = fs::read_dir(path.join("app/src/main/assets")) {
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
        errors.push("missing or corrupted app/src/main/assets/*.zpak".to_string());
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
    let ok = errors.is_empty() && gradle_ok && manifest_ok && sign_ok && pak_ok && checksums_ok;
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
        "type": "android",
        "path": path.to_string_lossy(),
        "gradleValid": gradle_ok,
        "manifestValid": manifest_ok,
        "pakValid": pak_ok,
        "checksumsValid": checksums_ok,
        "archiveSha256": archive_sha,
        "errors": errors,
    })
}
