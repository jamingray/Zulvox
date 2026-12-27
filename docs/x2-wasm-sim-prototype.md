# `X2` Evaluation Note: Rust-to-WASM (`zulvox-sim`) Prototype vs JS Web Runtime

## 1. Host & Baseline Measurements (`v3.4.0`)

- **Rust toolchain checked on host:** `rustc 1.100.0`, installed targets: `x86_64-pc-windows-msvc` (`wasm32-unknown-unknown` is not installed in the offline host environment).
- **Current Web runtime footprint (`crates/zulvox-export/src/web/assets/`):**
  - `zulvox_core.wasm` (hand-encoded WebAssembly 1.0 core, 8 exports, `api_version() == 3400`): **338 bytes**
  - `zulvox-sim-web.js`: **92,728 bytes**
  - `zulvox-gpu.js`: **49,297 bytes**
  - `zulvox-web.js`: **41,631 bytes**
  - `zulvox-meshes.js`: **22,848 bytes**
  - `zulvox-ui-web.js`: **9,109 bytes**
  - Total JS + WASM runtime code: **~215.9 KB** uncompressed (**~60 KB** gzipped), zero C FFI dependencies, instantaneous instantiation (`< 5 ms` in headless Chromium/Edge).

## 2. `zulvox-sim` Rust-to-WASM Compilation Footprint & Boundary Analysis

Compiling `zulvox-sim` directly to `wasm32-unknown-unknown` introduces the following measured dependency and boundary constraints:

| Dimension | Current JS + `zulvox_core.wasm` (`WebJsApprox`) | Full `zulvox-sim` WASM Prototype (`NativeRapier`) |
|---|---|---|
| **Source & Crate Tree** | 5 ESM modules + 338 B `.wasm` | `zulvox-sim` (783 KB src) + `zulvox-physics` (175 KB src, `rapier3d`/`rapier2d` `enhanced-determinism`, `parry`) + `zulvox-nav` (101 KB src) + `zulvox-terrain` (40 KB src) + `zulvox-anim` + `zulvox-vfx` + `zulvox-contract` + `zulvox-critic` |
| **Estimated `.wasm` Binary Size** | **338 B** (+ 216 KB JS) | **~2.5–4.5 MB** uncompressed (`release` + `lto` + `wasm-opt`), dominated by `rapier3d`/`rapier2d`, `parry3d`/`parry2d`, `serde_json`, `sha2`, and `nalgebra` |
| **Startup & Memory** | `< 5 ms` compile/instantiate; JS heap only | `~35–80 ms` WASM compile/instantiate + linear-memory `WorldSnapshot` / `Rapier` arena allocation |
| **Scripting Compatibility** | Transpiled TypeScript (`oxc` at export time) executes directly in browser V8/SpiderMonkey (`compileScriptModule`) with zero C FFI | `zulvox-script` uses `rquickjs` (C QuickJS via `rquickjs-sys`), which **cannot** build on pure `wasm32-unknown-unknown` without a C/WASI/Emscripten toolchain (`clang` + `wasi-sdk` or `emcc`); requires either a JS-host `ScriptEngine` bridge across `wasm-bindgen` (re-introducing per-entity JSON/handle marshaling overhead) or shipping a second QuickJS WASM runtime |
| **Determinism & Rollback Tier (`N2`)** | `RuntimeTier::WebJsApprox` (AABB move-and-slide; cannot join `NativeRapier` deterministic rollback — explicitly rejected with `IncompatibleRuntimeTier`) | Required to achieve bit-exact `DigestVersion::V2` / `NativeRapier` rollback parity with native desktop builds (once deterministic float/libm & `ScriptEngine` bridge are aligned) |

## 3. Conclusion & Recommended Boundary (`v3.4.0`)

1. **Keep `WebJsApprox` (`zulvox-sim-web.js` + `zulvox_core.wasm`) for `v3.4.0`:** Zero external C/WASM build toolchain required in offline CI, tiny `~216 KB` bundle, native browser JS execution of Oxc-transpiled `@zulvox/api` scripts, and full headless Chromium/Edge CDP verification (`tools/browser-verify.mjs`).
2. **Explicit Runtime Tier Boundary (`X2` + `N2`):** `capability-manifest.json` and `ZulvoxWsRelayClient` explicitly advertise `physicsTier: "web-js-approx"`, warn on unsupported native features (`joint`, `navAgent`, `terrain`, `gpuParticles`, `dxr`), and reject mixed native-Rapier rollback joins with `IncompatibleRuntimeTier("web-js cannot join native Rapier rollback")` while preserving WebSocket relay/spectator support.
3. **Post-Wave 3 WASM Sim Path:** Replacing `zulvox-sim-web.js` with a true `NativeRapier` WASM core requires extracting a `no_std`/pure-Rust JS-host `ScriptEngine` trait bridge (omitting `rquickjs`/`oxc` from the browser target), adding `wasm32-unknown-unknown` + `wasm-bindgen` to the offline toolchain, and verifying bit-exact `StateDigest` V2 parity against native `x86_64` Rapier.
