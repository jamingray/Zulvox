# NVIDIA Streamline 2.x Integration Guide

Zulvox includes an opt-in, zero-cost-when-disabled dynamic C-ABI bridge for the **NVIDIA Streamline 2.x SDK** (`--features nvidia-streamline`). Because NVIDIA redistributables are governed by NVIDIA's SDK license agreements, **Zulvox never bundles, embeds, or auto-downloads any Streamline or NGX DLLs**.

When compiled without the feature or when the redistributable DLLs are absent, Zulvox honestly reports inactive capabilities and runs its built-in engine fallbacks with zero panics and zero faked features.

---

## 1. Obtaining the Official SDK

Download the official NVIDIA Streamline 2.x SDK directly from NVIDIA:

- Developer portal: <https://developer.nvidia.com/rtx/streamline>
- Official repository / releases: <https://github.com/NVIDIA-RTX/Streamline>

Ensure your target GPU is an NVIDIA RTX adapter with an up-to-date GeForce / Studio driver supporting D3D12 inline ray tracing (DXR 1.1) and the Streamline feature plugins you intend to enable.

---

## 2. Redistributable DLL Placement

Both Zulvox's capability probe (`crates/zulvox-render/src/nvidia.rs`) and the live Streamline bridge (`crates/zulvox-render/src/streamline.rs`) search directories in the following order:

1. `ZULVOX_STREAMLINE_DIR` environment variable (if set and non-empty)
2. `<exe_dir>` (the directory containing `zulvox.exe`, `zulvox-player.exe`, or `zulvox-editor.exe`)
3. `<exe_dir>/streamline`
4. `C:\Windows\System32`

Place the redistributable DLLs from the Streamline SDK `bin/x64/` folder into one of those locations:

| Feature | Required / Probed DLLs |
| --- | --- |
| Core Interposer | `sl.interposer.dll` |
| DLSS Super Resolution (SR) | `sl.dlss.dll` or `nvngx_dlss.dll` |
| DLSS Ray Reconstruction (RR) | `sl.dlss_d.dll` or `nvngx_dlssd.dll` |
| DLSS Frame Generation (DLSS-G) | `sl.dlss_g.dll` or `nvngx_dlssg.dll` |
| NVIDIA Reflex | `sl.reflex.dll` |

> **Note:** Zulvox uses `LoadLibraryW` / `FreeLibrary` directly during probing so no DLL locks are held when the bridge is inactive. The live bridge loads `sl.interposer.dll` only on Windows x64 when built with `--features nvidia-streamline` and running on an NVIDIA adapter (`PCI vendorId == 0x10DE`).

Example PowerShell session pointing to a local SDK checkout without copying DLLs:

```powershell
$env:ZULVOX_STREAMLINE_DIR = "C:\SDKs\Streamline\bin\x64"
.\target\release\zulvox.exe graphics-info --json
```

---

## 3. Building with `--features nvidia-streamline`

Enable the `nvidia-streamline` Cargo feature when building the CLI runtime, standalone player, or editor:

```powershell
cargo build --release --features nvidia-streamline -p zulvox-runtime -p zulvox-player -p zulvox-editor
```

Feature propagation across crates:

- `zulvox-render`: defines `nvidia-streamline = []` (enables the live Windows DX12 COM extraction + dynamic `sl.interposer.dll` loader in `src/streamline.rs`).
- `zulvox-runtime`: forwards `nvidia-streamline = ["zulvox-render/nvidia-streamline"]`.
- `zulvox-player`: forwards `nvidia-streamline = ["window", "zulvox-render/nvidia-streamline"]`.
- `zulvox-editor`: forwards `nvidia-streamline = ["zulvox-render/nvidia-streamline"]`.

Without `--features nvidia-streamline`, `StreamlineBridge` compiles to a zero-cost stub reporting `"streamlineBridgeCompiled": false`.

---

## 4. Feature Matrix: Streamline SDK vs Built-in Fallbacks

| Capability | Streamline SDK Present (Bridge Initialized) | Built-in Zulvox Fallback |
| --- | --- | --- |
| **Upscaling (DLSS SR)** | `DLSS SR (Streamline 2.x)` via `sl.interposer.dll` + `sl.dlss.dll` / `nvngx_dlss.dll` | `TSR` — built-in Temporal Super Resolution + RCAS sharpening |
| **Ray Reconstruction / Denoising** | `sl.dlss_d.dll` / `nvngx_dlssd.dll` (`configure_dlss_rr`) | Built-in À-Trous **SVGF** spatiotemporal variance-guided denoiser (`dxr.svgfEnabled`, `dxr.svgfPasses`) |
| **Low Latency** | `NVIDIA Reflex (On / Boost; Streamline 2.x)` via `sl.reflex.dll` (`slReflexSetOptions`, `slReflexSleep`, `slReflexSetMarker`) | Engine `Queue-Depth-1` pacer (`On`) / `Wait-Idle` pacer (`Boost`) |
| **Frame Generation (DLSS-G)** | `DLSS-G (Streamline 2.x)` via `sl.dlss_g.dll` / `nvngx_dlssg.dll` | `Off` (frame generation is never faked) |

If Streamline DLLs are present on disk **without** an initialized live bridge (for example, built without `--features nvidia-streamline` or running on a non-DX12 backend), Zulvox explicitly notes that the DLLs were detected while keeping active execution on the built-in fallback path.

---

## 5. Verifying Status with `zulvox graphics-info --json`

Run:

```powershell
.\target\release\zulvox.exe graphics-info --json
```

Inspect the JSON report fields:

| Field | Meaning |
| --- | --- |
| `streamlineBridgeCompiled` | `true` when compiled with `--features nvidia-streamline` on Windows; `false` for default stub builds. |
| `streamlineInterposer` | `true` when `sl.interposer.dll` was successfully probed or loaded. |
| `dlssSrAvailable` | `true` when `sl.dlss.dll` / `nvngx_dlss.dll` is loadable or reported supported by the live bridge. |
| `dlssRrAvailable` | `true` when `sl.dlss_d.dll` / `nvngx_dlssd.dll` is loadable or reported supported by the live bridge. |
| `dlssFgAvailable` | `true` when `sl.dlss_g.dll` / `nvngx_dlssg.dll` is loadable or reported supported by the live bridge. |
| `reflexSdkAvailable` | `true` when `sl.reflex.dll` is loadable or reported supported by the live bridge. |
| `activeUpscaler` / `activeRayTracing` / `activeLowLatency` / `activeFrameGen` | Honest summary of the path currently in effect (including fallback labels and diagnostic `notes`). |

Example output on an NVIDIA RTX 5080 **without** `--features nvidia-streamline` and **without** Streamline DLLs installed:

```json
{
  "adapter": "NVIDIA GeForce RTX 5080",
  "backend": "Dx12",
  "vendorId": 4318,
  "vendorName": "NVIDIA",
  "isNvidia": true,
  "dxrInlineRt": true,
  "streamlineInterposer": false,
  "streamlineBridgeCompiled": false,
  "dlssSrAvailable": false,
  "dlssRrAvailable": false,
  "dlssFgAvailable": false,
  "reflexSdkAvailable": false,
  "activeUpscaler": "Off",
  "activeRayTracing": "Off",
  "activeLowLatency": "Off",
  "activeFrameGen": "Off",
  "notes": [
    "Streamline interposer (sl.interposer.dll) not found; DLSS/Reflex/DLSS-G use built-in engine fallbacks."
  ]
}
```

---

## 6. Licensing Boundaries & Current Implementation Status

- **Redistribution & Licensing:** Zulvox contains only clean-room `#[repr(C)]` ABI definitions and dynamic `LoadLibraryW` bindings matching Streamline 2.x (`SL_SDK_VERSION_2_4`). Users and studios packaging standalone games must review and comply with NVIDIA's Streamline / NGX license terms before shipping any NVIDIA DLLs alongside an exported build.
- **Current Status:** The raw Direct3D 12 COM interposer bridge in `crates/zulvox-render/src/streamline.rs` (extracting device, queue, texture, and swapchain pointers from `wgpu::hal::api::Dx12` and binding `slInit`, `slSetD3DDevice`, `slIsFeatureSupported`, and `slGetFeatureFunction`) compiles cleanly under `--features nvidia-streamline`. **Live DLSS SR, Ray Reconstruction, Reflex, and DLSS-G runtime validation requires placing official NVIDIA Streamline DLLs on an RTX GPU** and executing the bridge against the real `sl.interposer.dll` runtime.
