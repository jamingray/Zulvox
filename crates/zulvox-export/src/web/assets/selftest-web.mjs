import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import { buildBuiltinMesh, parseGlb } from "./zulvox-meshes.js";
import { computeSplitViewports, decodeKtx2ToRgba, GLSL_PBR_FRAG, GLSL_PBR_VERT, GLSL_SHADOW_VERT, GLSL_SKY_FRAG } from "./zulvox-gpu.js";
import { PBR_WGSL, SHADOW_WGSL, SKY_WGSL } from "./zulvox-shaders.js";
import { ZulvoxWebSim } from "./zulvox-sim-web.js";
import { validateUiDocument } from "./zulvox-ui-web.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const ZPAK_MAGIC = Buffer.from([0x5a, 0x50, 0x41, 0x4b, 0x00, 0x01, 0x00, 0x00]);
const ZPAK_FOOTER_MAGIC = Buffer.from("ZULVOXPK", "ascii");
const ZPAK_FOOTER_LEN = 24;

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}
function sha384Sri(buf) {
  return `sha384-${crypto.createHash("sha384").update(buf).digest("base64")}`;
}

const errors = [];
let wasmValid = false;
let pakValid = false;
let bundleValid = false;
let sriValid = false;
let shadersValid = false;
let gameplayValid = false;
let uiValid = false;
let selftestResults = {};
let scenarios = [];
let totalAssertionsChecked = 0;
let totalAssertionsPassed = 0;
let hasSelftests = false;
let glbAssetsVerified = 0;
let glbEmissiveStrengthCount = 0;
let ktx2VerifiedCount = 0;
let scenesBundledCount = 0;
let spritesheetsVerifiedCount = 0;
let itemDatabasesVerifiedCount = 0;
let lutsVerifiedCount = 0;
let f10DrawerPresent = false;
let wsRelayClientPresent = false;
let entryCount = 0;
let archiveSha256 = "";
let wasmRawExports = null;
const wasmExports = {};

try {
  const wasmPath = path.join(here, "zulvox_core.wasm");
  const wasmBytes = fs.readFileSync(wasmPath);
  if (!WebAssembly.validate(wasmBytes)) {
    errors.push("WebAssembly.validate returned false for zulvox_core.wasm");
  } else {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = instance.exports;
    wasmRawExports = ex;
    wasmExports.version = ex.version();
    wasmExports.apiVersion = ex.api_version();
    wasmExports.stepAccumulator = ex.step_accumulator(0, 32, 16);
    wasmExports.stepAccumulatorCap = ex.step_accumulator(0, 500, 16);
    wasmExports.stepAccumulatorZeroFixed = ex.step_accumulator(0, 16, 0);
    wasmExports.fnv1aStep = ex.fnv1a_step(0x811c9dc5 | 0, 0x41);
    wasmExports.clampLow = ex.clamp_unit(-0.5);
    wasmExports.clampMid = ex.clamp_unit(0.25);
    wasmExports.clampHigh = ex.clamp_unit(2.0);
    wasmExports.fresnel0 = ex.pbr_schlick_fresnel(1.0, 0.04);
    wasmExports.fresnel90 = ex.pbr_schlick_fresnel(0.0, 0.04);
    wasmExports.aces0 = ex.aces_tonemap_channel(0.0);
    wasmExports.aces1 = ex.aces_tonemap_channel(1.0);
    wasmExports.physY = ex.physics_integrate_y(10.0, 0.0, -9.81, 0.5);

    const expectedFnv = Math.imul((0x811c9dc5 | 0) ^ 0x41, 16777619) | 0;
    if (wasmExports.version !== 800) errors.push(`version() expected 800, got ${wasmExports.version}`);
    if (wasmExports.apiVersion !== 3400) errors.push(`api_version() expected 3400, got ${wasmExports.apiVersion}`);
    if (wasmExports.stepAccumulator !== 2) errors.push(`step_accumulator(0,32,16) expected 2, got ${wasmExports.stepAccumulator}`);
    if (wasmExports.stepAccumulatorCap !== 8) errors.push(`step_accumulator(0,500,16) expected 8, got ${wasmExports.stepAccumulatorCap}`);
    if (wasmExports.stepAccumulatorZeroFixed !== 0) errors.push(`step_accumulator(0,16,0) expected 0, got ${wasmExports.stepAccumulatorZeroFixed}`);
    if ((wasmExports.fnv1aStep | 0) !== expectedFnv) errors.push(`fnv1a_step mismatch`);
    if (wasmExports.clampLow !== 0 || wasmExports.clampMid !== 0.25 || wasmExports.clampHigh !== 1) errors.push("clamp_unit mismatch");
    if (Math.abs(wasmExports.fresnel0 - 0.04) > 1e-4) errors.push(`pbr_schlick_fresnel(1,0.04) mismatch: ${wasmExports.fresnel0}`);
    if (Math.abs(wasmExports.fresnel90 - 1.0) > 1e-4) errors.push(`pbr_schlick_fresnel(0,0.04) mismatch: ${wasmExports.fresnel90}`);
    if (wasmExports.aces0 < 0 || wasmExports.aces1 <= 0.7 || wasmExports.aces1 >= 1.0) errors.push(`aces_tonemap_channel mismatch: ${wasmExports.aces1}`);
    if (Math.abs(wasmExports.physY - (10.0 + (-9.81 * 0.5) * 0.5)) > 1e-3) errors.push(`physics_integrate_y mismatch: ${wasmExports.physY}`);

    wasmValid = errors.length === 0;
  }
} catch (err) {
  errors.push(`wasm error: ${err.message}`);
}

try {
  const pakPath = path.join(here, "game.zpak");
  const buf = fs.readFileSync(pakPath);
  const pakErrorsStart = errors.length;
  if (buf.length < 16 + ZPAK_FOOTER_LEN) {
    errors.push("game.zpak too small");
  } else {
    const footerOffset = buf.length - ZPAK_FOOTER_LEN;
    if (!buf.subarray(footerOffset + 16, footerOffset + 24).equals(ZPAK_FOOTER_MAGIC)) errors.push("invalid ZULVOXPK footer magic");
    const startOffset = Number(buf.readBigUInt64LE(footerOffset));
    const pakLen = Number(buf.readBigUInt64LE(footerOffset + 8));
    if (startOffset !== 0) errors.push(`expected standalone start offset 0, got ${startOffset}`);
    if (pakLen !== buf.length) errors.push(`expected pakByteLen ${buf.length}, got ${pakLen}`);
    if (!buf.subarray(0, 8).equals(ZPAK_MAGIC)) errors.push("invalid ZPAK header magic");

    const manifestLen = Number(buf.readBigUInt64LE(8));
    const payloadStart = 16 + manifestLen;
    const payloadEnd = footerOffset;
    if (payloadStart > payloadEnd) {
      errors.push("manifest exceeds game.zpak bounds");
    } else {
      const manifest = JSON.parse(buf.subarray(16, payloadStart).toString("utf8"));
      const payload = buf.subarray(payloadStart, payloadEnd);
      entryCount = manifest.entryCount ?? 0;
      archiveSha256 = manifest.archiveSha256 ?? "";
      if (manifest.formatVersion !== 1) errors.push(`unexpected formatVersion ${manifest.formatVersion}`);
      if (manifest.entryCount !== manifest.entries.length) errors.push("entryCount mismatch");
      if (manifest.totalPayloadBytes !== payload.length) errors.push("totalPayloadBytes mismatch");
      let cursor = 0;
      for (const entry of manifest.entries) {
        if (entry.offset !== cursor) errors.push(`entry ${entry.path} offset mismatch`);
        const end = entry.offset + entry.size;
        if (end > payload.length) { errors.push(`entry ${entry.path} out of bounds`); continue; }
        if (sha256Hex(payload.subarray(entry.offset, end)) !== entry.sha256) errors.push(`entry ${entry.path} sha256 mismatch`);
        cursor = end;
      }
      if (cursor !== payload.length) errors.push("unindexed trailing payload bytes");
      if (sha256Hex(payload) !== manifest.archiveSha256) errors.push("archiveSha256 mismatch");
    }
  }
  pakValid = errors.length === pakErrorsStart;
} catch (err) {
  errors.push(`pak error: ${err.message}`);
}

try {
  const sriStart = errors.length;
  const sriPath = path.join(here, "sri-manifest.json");
  const sri = JSON.parse(fs.readFileSync(sriPath, "utf8"));
  for (const [rel, expected] of Object.entries(sri.files || {})) {
    const filePath = path.join(here, rel);
    if (!fs.existsSync(filePath)) { errors.push(`SRI file missing: ${rel}`); continue; }
    const actual = sha384Sri(fs.readFileSync(filePath));
    if (actual !== expected) errors.push(`SRI mismatch for ${rel}: expected ${expected}, got ${actual}`);
  }
  sriValid = Object.keys(sri.files || {}).length > 0 && errors.length === sriStart;
} catch (err) {
  errors.push(`sri error: ${err.message}`);
}

try {
  const shStart = errors.length;
  if (!PBR_WGSL.includes("textureSampleCompare") || !PBR_WGSL.includes("fn fs_main")) errors.push("PBR_WGSL incomplete");
  if (!SHADOW_WGSL.includes("fn vs_shadow")) errors.push("SHADOW_WGSL incomplete");
  if (!SKY_WGSL.includes("fn fs_sky")) errors.push("SKY_WGSL incomplete");
  if (!GLSL_PBR_VERT.includes("#version 300 es") || !GLSL_PBR_FRAG.includes("sampler2DShadow")) errors.push("GLSL PBR incomplete");
  if (!GLSL_SHADOW_VERT.includes("u_light_vp") || !GLSL_SKY_FRAG.includes("u_inv_vp")) errors.push("GLSL shadow/sky incomplete");
  const vps4 = computeSplitViewports(1280, 720, { enabled: true, players: 4, layout: "grid", dividerWidthPx: 4 });
  if (vps4.length !== 4) errors.push(`expected 4 viewports, got ${vps4.length}`);
  const box = buildBuiltinMesh("builtin:box");
  if (box.indices.length !== 36) errors.push(`expected 36 box indices, got ${box.indices.length}`);
  shadersValid = errors.length === shStart;
} catch (err) {
  errors.push(`shader/mesh error: ${err.message}`);
}

try {
  const bundlePath = path.join(here, "game.bundle.json");
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));
  const bundleErrorsStart = errors.length;
  if (!bundle.manifest || !bundle.startupScene || !bundle.startupSceneJson) {
    errors.push("game.bundle.json missing manifest, startupScene, or startupSceneJson");
  }
  if (!Array.isArray(bundle.startupSceneJson?.entities)) errors.push("startupSceneJson missing entities array");
  const indexPath = path.join(here, "index.html");
  if (!fs.existsSync(indexPath)) {
    errors.push("index.html missing from web bundle");
  } else {
    const html = fs.readFileSync(indexPath, "utf8");
    if (html.includes('id="f10-drawer"')) {
      f10DrawerPresent = true;
    } else {
      errors.push('index.html missing id="f10-drawer"');
    }
  }
  const webJsPath = path.join(here, "zulvox-web.js");
  if (!fs.existsSync(webJsPath)) {
    errors.push("zulvox-web.js missing from web bundle");
  } else {
    const webJs = fs.readFileSync(webJsPath, "utf8");
    if (webJs.includes("export class ZulvoxWsRelayClient") && webJs.includes("/ws/relay")) {
      wsRelayClientPresent = true;
    } else {
      errors.push("zulvox-web.js missing ZulvoxWsRelayClient relay transport");
    }
  }
  for (const rel of bundle.assets ?? []) {
    const assetPath = path.join(here, rel);
    if (!fs.existsSync(assetPath)) { errors.push(`missing bundled asset on disk: ${rel}`); continue; }
    if (rel.toLowerCase().endsWith(".glb")) {
      const parsed = parseGlb(fs.readFileSync(assetPath));
      if (parsed.primitiveCount < 1) errors.push(`GLB ${rel} has zero primitives`);
      glbAssetsVerified += 1;
      if (parsed.hasEmissiveStrength) glbEmissiveStrengthCount += 1;
    } else if (rel.toLowerCase().endsWith(".ktx2")) {
      try {
        const decoded = decodeKtx2ToRgba(fs.readFileSync(assetPath));
        if (!decoded || !(decoded.width > 0) || !(decoded.height > 0) || decoded.rgba.length !== decoded.width * decoded.height * 4) {
          errors.push(`KTX2 ${rel} decoded with invalid dimensions or buffer length`);
        } else {
          ktx2VerifiedCount += 1;
        }
      } catch (err) {
        errors.push(`KTX2 ${rel} decode failed: ${err.message}`);
      }
    }
  }
  bundleValid = errors.length === bundleErrorsStart;
  scenesBundledCount = Object.keys(bundle.scenes || {}).length;
  const seenSheets = new Set();
  for (const [k, sheet] of Object.entries(bundle.spritesheets || {})) {
    if (!sheet || typeof sheet !== "object" || seenSheets.has(sheet.id || k)) continue;
    seenSheets.add(sheet.id || k);
    const hasGrid = sheet.columns > 0 && sheet.rows > 0;
    const hasRects = Array.isArray(sheet.frameRects) && sheet.frameRects.length > 0;
    if (!hasGrid && !hasRects) {
      errors.push(`spritesheet ${k} missing grid or frameRects`);
      continue;
    }
    const texRef = sheet.texture;
    let texPath = texRef;
    const sceneAssets = bundle.startupSceneJson?.assets || {};
    if (sceneAssets[texRef]?.path) texPath = sceneAssets[texRef].path;
    else {
      for (const sc of Object.values(bundle.scenes || {})) {
        if (sc?.assets?.[texRef]?.path) { texPath = sc.assets[texRef].path; break; }
      }
    }
    if (!texPath || !fs.existsSync(path.join(here, texPath))) {
      errors.push(`spritesheet ${k} texture missing on disk: ${texPath}`);
      continue;
    }
    spritesheetsVerifiedCount += 1;
  }
  const seenItemDbs = new Set();
  for (const [k, db] of Object.entries(bundle.items || {})) {
    if (!db || typeof db !== "object" || seenItemDbs.has(db.id || k)) continue;
    seenItemDbs.add(db.id || k);
    if (!Array.isArray(db.items)) {
      errors.push(`items database ${k} missing items array`);
      continue;
    }
    itemDatabasesVerifiedCount += 1;
  }

  const seenLuts = new Set();
  for (const [k, raw] of Object.entries(bundle.luts || {})) {
    if (typeof raw !== "string" || seenLuts.has(raw)) continue;
    seenLuts.add(raw);
    if (!/LUT_3D_SIZE\s+\d+/.test(raw)) {
      errors.push(`lut ${k} missing LUT_3D_SIZE header`);
      continue;
    }
    lutsVerifiedCount += 1;
  }

  const uiCheck = validateUiDocument(bundle.startupSceneJson, {}, bundle.startupSceneJson?.meta?.strings || {});
  uiValid = uiCheck.ok;
  if (!uiValid) {
    for (const e of uiCheck.errors) errors.push(`ui: ${e}`);
  }

  const sim = new ZulvoxWebSim(bundle, wasmRawExports, 1);
  const stMap = bundle.selftests || {};
  const stEntries = Object.entries(stMap).sort(([a], [b]) => a.localeCompare(b));
  let gpOk = true;
  if (stEntries.length > 0) {
    hasSelftests = true;
    for (const [key, scenarioDoc] of stEntries) {
      const res = sim.runSelfTest(scenarioDoc, key);
      selftestResults[key] = res;
      scenarios.push(res);
      totalAssertionsChecked += res.assertionsChecked || 0;
      totalAssertionsPassed += res.assertionsPassed || 0;
      if (!res.ok) {
        gpOk = false;
        errors.push(`web selftest '${key}' failed: ${(res.failures || []).join("; ")}`);
      }
    }
  } else {
    // Minimal bundle without selftest files: verify fixed ticks execute cleanly without claiming scenario coverage.
    sim.reset();
    for (let i = 0; i < 4; i++) sim.stepTick();
    if (sim.scriptErrors.length > 0) {
      gpOk = false;
      errors.push(`web runtime script errors: ${sim.scriptErrors.join("; ")}`);
    }
    if (process.env.ZULVOX_REQUIRE_SELFTESTS === "1") {
      gpOk = false;
      errors.push("bundle contains 0 selftest scenarios while ZULVOX_REQUIRE_SELFTESTS=1");
    }
  }
  gameplayValid = gpOk;
} catch (err) {
  errors.push(`bundle error: ${err.message}`);
}

const ok = wasmValid && pakValid && bundleValid && sriValid && shadersValid && gameplayValid && uiValid && errors.length === 0;
console.log(JSON.stringify({
  ok,
  wasmValid,
  pakValid,
  bundleValid,
  sriValid,
  shadersValid,
  gameplayValid,
  uiValid,
  physicsTier: "web-js-approx",
  hasSelftests,
  scenariosRun: scenarios.length,
  totalAssertionsChecked,
  totalAssertionsPassed,
  scenarios,
  selftestResults,
  glbAssetsVerified,
  glbEmissiveStrengthCount,
  ktx2VerifiedCount,
  scenesBundledCount,
  spritesheetsVerifiedCount,
  itemDatabasesVerifiedCount,
  lutsVerifiedCount,
  f10DrawerPresent,
  wsRelayClientPresent,
  entryCount,
  archiveSha256,
  wasmExports,
  errors,
}, null, 2));
process.exit(ok ? 0 : 1);
