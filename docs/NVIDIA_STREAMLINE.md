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
| Common Runtime | `sl.common.dll` |
| DLSS Super Resolution (SR) | `sl.dlss.dll` + `nvngx_dlss.dll` |
| DLSS Ray Reconstruction (RR) | `sl.dlss_d.dll` + `nvngx_dlssd.dll` |
| DLSS Frame Generation (DLSS-G) | `sl.dlss_g.dll` + `nvngx_dlssg.dll` |
| NVIDIA Reflex | `sl.reflex.dll` |
| PC Latency (PCL markers) | `sl.pcl.dll` |

> **Local SDK staging (gitignored):** Store downloaded SDK archives under `vendor/nvidia-streamline/` (`/vendor/` is gitignored so NVIDIA binaries are never committed). Copy production x64 DLLs from `vendor/nvidia-streamline/bin/x64/*.dll` into `target/release/streamline/` so release builds (`zulvox.exe`, `zulvox-player.exe`, `zulvox-editor.exe`) auto-load Streamline without needing `ZULVOX_STREAMLINE_DIR`.

> **Note:** Zulvox uses `LoadLibraryW` / `FreeLibrary` directly during probing so no DLL locks are held when the bridge is inactive. The live bridge loads `sl.interposer.dll` only on Windows x64 when built with `--features nvidia-streamline` and running on an NVIDIA adapter (`PCI vendorId == 0x10DE`), passing `pathsToPlugins` to the interposer directory, `PreferenceFlags::eDisableCLStateTracking | eUseManualHooking | eUseFrameBasedResourceTagging`, `RenderAPI::eD3D12 (1)`, and `AdapterInfo` with the adapter's real DXGI `LUID`. Streamline lifecycle calls are serialized through a process-global mutex + refcount so concurrent renderer instances never race `slInit`/`slShutdown`.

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
| **Upscaling (DLSS SR)** | Initialized & configured via `slDLSSSetOptions` / `slDLSSGetOptimalSettings` (`SL 2.14.16 / NGX 310.9.16`); active pass currently runs `TSR` pending native D3D12 motion-vector `slEvaluateFeature` dispatch | `TSR` — built-in Temporal Super Resolution + RCAS sharpening |
| **Ray Reconstruction / Denoising** | Initialized & configured via `slDLSSDSetOptions` (`SL 2.14.16 / NGX 310.9.16`) | Built-in À-Trous **SVGF** spatiotemporal variance-guided denoiser (`dxr.svgfEnabled`, `dxr.svgfPasses`) |
| **Low Latency** | `NVIDIA Reflex (On / Boost; Streamline 2.x)` via `slReflexSetOptions`, `slReflexSleep(frameToken)` + `slPCLSetMarker(marker, frameToken)` (`kFeaturePCL`) | Engine `Queue-Depth-1` pacer (`On`) / `Wait-Idle` pacer (`Boost`) |
| **Frame Generation (DLSS-G)** | `DLSS-G` SDK supported & verified (`SL 2.14.16 / NGX 310.9.16`); remains `Off` because `wgpu` owns the DXGI swapchain proxy | `Off` (frame generation is never faked) |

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

## 6. Verified Live Results (RTX 5080 + Streamline `v2.14.16`)

Verified on **NVIDIA GeForce RTX 5080** (`Dx12`, `vendorId: 4318`) with official **Streamline SDK `v2.14.16`** production x64 DLLs staged in `target/release/streamline/` (16 DLLs from `streamline-sdk-v2.14.16.zip`):

- `zulvox.exe graphics-info --json` (no env var needed; auto-discovers `target/release/streamline/`):
  - `dxrInlineRt: true`, `streamlineBridgeCompiled: true`, `streamlineInterposer: true`
  - `dlssSrAvailable: true`, `dlssRrAvailable: true`, `dlssFgAvailable: true`, `reflexSdkAvailable: true`
  - Versions reported by `slGetFeatureVersion`: `DLSS SR: SL 2.14.16 / NGX 310.9.16`, `DLSS RR: SL 2.14.16 / NGX 310.9.16`, `DLSS-G: SL 2.14.16 / NGX 310.9.16`, `Reflex: SL 2.14.16`
- `v16_svgf_streamline_tests` (`--features nvidia-streamline`):
  - `initialized: true`, `d3d12_device_bound: true`, `pcl_supported: true`, `feature_diagnostics: []`, `last_error: None`
  - `slDLSSGetOptimalSettings(Quality, 1280, 720)` → `Some((853, 480))`
  - `slDLSSSetOptions` → `true`, `slDLSSDSetOptions` → `true`
  - `slReflexSetOptions` (`On` / `Boost` / `Off`) → `true`, `slReflexSleep(frameToken)` → `true`
  - `slPCLSetMarker` (all 6 markers: `SIMULATION_START/END`, `RENDERSUBMIT_START/END`, `PRESENT_START/END`) → all `true`
- Full `zulvox-render` suite (`--features nvidia-streamline`): **53/53 passed** cleanly across parallel test binaries.
- Note: `sl.interposer.dll`'s own built-in signature verifier prints `"File '...' is signed by NVIDIA and the signature was verified."` (`3,447 B`) directly to stdout during `slInit`.

## 7. Licensing Boundaries & Current Implementation Status

- **Redistribution & Licensing:** Zulvox contains only clean-room `#[repr(C)]` ABI definitions and dynamic `LoadLibraryW` bindings matching **Streamline SDK `v2.14.16`** (`kSDKVersionMagic = 0xfedc`, exact `sl::BaseStructure` headers, `std::mem::size_of` and `offset_of!` compile-time verified). Users and studios packaging standalone games must review and comply with NVIDIA's Streamline / NGX license terms before shipping any NVIDIA DLLs alongside an exported build.
- **Current Status:** Live Streamline initialization, D3D12 device binding, DXGI adapter LUID capability queries, `slDLSSGetOptimalSettings`, `slDLSSSetOptions`, `slDLSSDSetOptions`, `slReflexSetOptions`, `slReflexSleep`, and `slPCLSetMarker` are all **verified live** on RTX 5080. Native D3D12 `slEvaluateFeature` render-pass dispatch for DLSS SR/RR and DXGI swapchain proxy hooking for DLSS-G remain future renderer work; until then, active upscaling and denoising honestly run through Zulvox's built-in `TSR` and À-Trous `SVGF` passes, and Frame Generation stays `Off`.
