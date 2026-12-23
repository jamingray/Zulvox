// Zulvox Web Player v2.1.0 — WebGPU/WebGL2/Canvas2D PBR runtime, glTF 2.0 (.glb) loader,
// multi-player split-screen, Web Audio decoding, Gamepad + Touch controls, and ZPAK/WASM/SRI verification.

import {
  buildBuiltinMesh,
  colliderVisualScale,
  mat4NormalMat4,
  mat4TRS,
  parseGlb,
  parseHexColorLinear,
  quatRotateVec3,
} from "./zulvox-meshes.js";
import { computeSplitViewports, createBestRenderer } from "./zulvox-gpu.js";
import { PBR_WGSL, SHADOW_WGSL, SKY_WGSL } from "./zulvox-shaders.js";
import { ZulvoxWebSim } from "./zulvox-sim-web.js";
import { ZulvoxWebUi } from "./zulvox-ui-web.js";

const ZPAK_MAGIC = new Uint8Array([0x5a, 0x50, 0x41, 0x4b, 0x00, 0x01, 0x00, 0x00]);
const ZPAK_FOOTER_MAGIC = new TextEncoder().encode("ZULVOXPK");
const ZPAK_FOOTER_LEN = 24;
const BADGE_COLORS = ["#38bdf8", "#fb7185", "#34d399", "#fbbf24"];

function bytesEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function toHex(buf) {
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Hex(bytes) {
  return toHex(await crypto.subtle.digest("SHA-256", bytes));
}

async function verifyZpak(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length < 16 + ZPAK_FOOTER_LEN) throw new Error("ZPAK too short");
  const view = new DataView(arrayBuffer);
  const footerOffset = bytes.length - ZPAK_FOOTER_LEN;
  if (!bytesEqual(bytes.subarray(footerOffset + 16, footerOffset + 24), ZPAK_FOOTER_MAGIC)) {
    throw new Error("Invalid ZULVOXPK footer magic");
  }
  const start = Number(view.getBigUint64(footerOffset, true));
  const len = Number(view.getBigUint64(footerOffset + 8, true));
  if (start !== 0 || len !== bytes.length) throw new Error(`Invalid ZPAK bounds start=${start} len=${len}`);
  if (!bytesEqual(bytes.subarray(0, 8), ZPAK_MAGIC)) throw new Error("Invalid ZPAK header magic");
  const manifestLen = Number(view.getBigUint64(8, true));
  const payloadStart = 16 + manifestLen;
  const payloadEnd = footerOffset;
  if (payloadStart > payloadEnd) throw new Error("ZPAK manifest exceeds bounds");
  const manifest = JSON.parse(new TextDecoder().decode(bytes.subarray(16, payloadStart)));
  const payload = bytes.subarray(payloadStart, payloadEnd);
  if (manifest.totalPayloadBytes !== payload.length) throw new Error("ZPAK payload length mismatch");
  if ((await sha256Hex(payload)) !== manifest.archiveSha256) throw new Error("ZPAK archiveSha256 mismatch");
  for (const entry of manifest.entries) {
    const slice = payload.subarray(entry.offset, entry.offset + entry.size);
    if ((await sha256Hex(slice)) !== entry.sha256) throw new Error(`ZPAK entry checksum mismatch: ${entry.path}`);
  }
  return manifest;
}

function playTone(audioCtx, freq = 523.25, duration = 0.08) {
  if (!audioCtx || audioCtx.state !== "running") return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "triangle";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.06, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, audioCtx.currentTime + duration);
  osc.connect(gain).connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + duration);
}

function createState(bundle) {
  const scene = bundle.startupSceneJson || { meta: { space: "3d", strings: {} }, assets: {}, entities: [] };
  const entities = (scene.entities || []).map((e) => ({
    ...e,
    pos: [...(e.transform?.position || [0, 0, 0])],
    rot: [...(e.transform?.rotation || [0, 0, 0, 1])],
    scale: [...(e.transform?.scale || [1, 1, 1])],
    spawnY: (e.transform?.position?.[1]) ?? 0.5,
    velY: 0,
  }));
  const controllers = entities.filter((e) => e.components?.controller);
  const mp = scene.meta?.multiplayer || bundle.project?.multiplayer || null;
  return {
    scene,
    is3d: (scene.meta?.space || "3d") === "3d",
    entities,
    controllers,
    mp,
    tick: 0,
    accumMs: 0,
    fixedMs: 1000 / (scene.meta?.tickRate || bundle.project?.physics?.tickRate || 60),
    gravity: (bundle.project?.physics?.gravity?.[1]) ?? -9.81,
    timeS: 0,
  };
}

function resolveCameraEntity(state, ent, cam) {
  const pos = ent.pos;
  const tgtEnt = cam.target ? state.entities.find((e) => e.id === cam.target) : null;
  const ortho = cam.kind === "ortho-2d" || cam.projection === "orthographic";
  let eye = [0, 5, 10];
  let target = [0, 1, 0];
  if (cam.kind === "ortho-2d") {
    const c = tgtEnt ? tgtEnt.pos : [pos[0], pos[1], 0];
    eye = [c[0], c[1], Math.max(pos[2], 5)];
    target = [c[0], c[1], 0];
  } else if (cam.kind === "follow" || cam.kind === "third-person" || cam.kind === "orbit") {
    if (tgtEnt) {
      const dist = Math.max(1.0, cam.distance ?? 10.0);
      eye = [tgtEnt.pos[0], tgtEnt.pos[1] + dist * 0.55, tgtEnt.pos[2] + dist * 0.95];
      target = [...tgtEnt.pos];
    } else {
      const fwd = quatRotateVec3(ent.rot, [0, 0, -1]);
      eye = [...pos];
      target = [pos[0] + fwd[0], pos[1] + fwd[1], pos[2] + fwd[2]];
    }
  } else if (cam.kind === "fixed" && tgtEnt) {
    eye = [...pos];
    target = [...tgtEnt.pos];
  } else {
    const fwd = quatRotateVec3(ent.rot, [0, 0, -1]);
    eye = [...pos];
    target = [pos[0] + fwd[0], pos[1] + fwd[1], pos[2] + fwd[2]];
  }
  return {
    eye,
    target,
    up: [0, 1, 0],
    ortho,
    fovDeg: cam.fov ?? 60,
    orthoSize: cam.orthoSize ?? 12,
    near: cam.near ?? 0.1,
    far: cam.far ?? 500,
  };
}

function resolveCameraForPlayer(state, playerIndex) {
  const exact = state.entities.find((e) => e.components?.camera && e.components.camera.playerIndex === playerIndex);
  if (exact) return resolveCameraEntity(state, exact, exact.components.camera);
  if (playerIndex === 0) {
    const prim = state.entities.find((e) => e.components?.camera?.primary) || state.entities.find((e) => e.components?.camera);
    if (prim) return resolveCameraEntity(state, prim, prim.components.camera);
    return { eye: [0, 5, 11], target: [0, 1, 0], up: [0, 1, 0], ortho: !state.is3d, fovDeg: 60, orthoSize: 12, near: 0.1, far: 500 };
  }
  const base = resolveCameraForPlayer(state, 0);
  const pEnt = state.controllers.find((e) => (e.components.controller.playerIndex ?? 0) === playerIndex);
  if (pEnt) {
    const dist = 9.0;
    return {
      ...base,
      eye: base.ortho ? [pEnt.pos[0], pEnt.pos[1], Math.max(base.eye[2], 5)] : [pEnt.pos[0], pEnt.pos[1] + dist * 0.55, pEnt.pos[2] + dist * 0.95],
      target: base.ortho ? [pEnt.pos[0], pEnt.pos[1], 0] : [...pEnt.pos],
    };
  }
  return base;
}

function renderStrings(bundle, scene, locale) {
  const list = document.getElementById("hud-strings");
  list.innerHTML = "";
  const catalog = Object.entries(bundle.strings || {}).find(([k, v]) => v?.locale === locale || k.endsWith(`/${locale}.strings.json`))?.[1];
  const merged = { ...(scene.meta?.strings || {}), ...(catalog?.entries || {}) };
  const entries = Object.entries(merged);
  if (entries.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No localized entries.";
    list.appendChild(li);
    return;
  }
  for (const [key, val] of entries.slice(0, 8)) {
    const li = document.createElement("li");
    const strong = document.createElement("strong");
    strong.textContent = `${key}: `;
    li.appendChild(strong);
    li.appendChild(document.createTextNode(String(val)));
    list.appendChild(li);
  }
}

function updateSplitBadges(viewports, canvas, enabled) {
  const layer = document.getElementById("badge-layer");
  layer.innerHTML = "";
  if (!enabled || viewports.length <= 1) return;
  const cw = canvas.width;
  const ch = canvas.height;
  for (const vp of viewports) {
    const badge = document.createElement("div");
    badge.className = "split-badge";
    badge.textContent = `P${vp.playerIndex + 1}`;
    badge.style.left = `${(vp.x / cw) * 100 + 0.9}%`;
    badge.style.top = `${(vp.y / ch) * 100 + 1.4}%`;
    badge.style.background = BADGE_COLORS[vp.playerIndex % BADGE_COLORS.length];
    layer.appendChild(badge);
  }
}

function samplePlayerInput(playerIndex, keys, touchState) {
  let mx = 0, my = 0, jump = false;
  if (playerIndex === 0) {
    mx = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0) + touchState.x;
    my = (keys.has("KeyS") ? 1 : 0) - (keys.has("KeyW") ? 1 : 0) + touchState.y;
    jump = keys.has("Space") || touchState.jump;
  } else if (playerIndex === 1) {
    mx = (keys.has("ArrowRight") ? 1 : 0) - (keys.has("ArrowLeft") ? 1 : 0);
    my = (keys.has("ArrowDown") ? 1 : 0) - (keys.has("ArrowUp") ? 1 : 0);
    jump = keys.has("Enter") || keys.has("ShiftRight");
  } else if (playerIndex === 2) {
    mx = (keys.has("KeyL") ? 1 : 0) - (keys.has("KeyJ") ? 1 : 0);
    my = (keys.has("KeyK") ? 1 : 0) - (keys.has("KeyI") ? 1 : 0);
    jump = keys.has("KeyU");
  } else if (playerIndex === 3) {
    mx = (keys.has("Numpad6") ? 1 : 0) - (keys.has("Numpad4") ? 1 : 0);
    my = (keys.has("Numpad5") ? 1 : 0) - (keys.has("Numpad8") ? 1 : 0);
    jump = keys.has("Numpad0");
  }
  const gp = navigator.getGamepads?.()[playerIndex];
  if (gp && gp.connected) {
    if (Math.abs(gp.axes[0] || 0) > 0.15) mx += gp.axes[0];
    if (Math.abs(gp.axes[1] || 0) > 0.15) my += gp.axes[1];
    if (gp.buttons[0]?.pressed) jump = true;
  }
  return { x: Math.max(-1, Math.min(1, mx)), y: Math.max(-1, Math.min(1, my)), jump };
}

async function prepareSceneMeshes(renderer, state) {
  const glbCache = new Map();
  const assetEntries = state.scene.assets || {};
  for (const [key, decl] of Object.entries(assetEntries)) {
    const p = decl?.path || "";
    if (!p.toLowerCase().endsWith(".glb")) continue;
    try {
      const res = await fetch(`./${p}`);
      if (!res.ok) continue;
      const parsed = parseGlb(await res.arrayBuffer());
      const gpuPrims = [];
      for (let pi = 0; pi < parsed.primitives.length; pi++) {
        const prim = parsed.primitives[pi];
        const gpuMesh = renderer.uploadMesh(`${key}#${pi}`, prim);
        const texView = await renderer.uploadTexture(`${key}#${pi}`, prim.material.texture);
        gpuPrims.push({ gpuMesh, mat: prim.material, texView });
      }
      glbCache.set(key, gpuPrims);
    } catch (err) {
      console.warn(`Failed to load GLB asset '${key}' (${p}):`, err);
    }
  }

  const drawItems = [];
  for (const ent of state.entities) {
    const mc = ent.components?.mesh;
    const sc = ent.components?.sprite;
    if (mc) {
      const scale = colliderVisualScale(mc.asset, ent.components?.collider, ent.scale);
      const model = mat4TRS(ent.pos, ent.rot, scale);
      const normalMat = mat4NormalMat4(model);
      const overrideCol = mc.color ? parseHexColorLinear(mc.color) : null;
      const overrideEm = mc.emissive ? parseHexColorLinear(mc.emissive) : null;
      const overrideEmStr = mc.emissiveStrength;
      if (mc.asset.startsWith("builtin:")) {
        const mesh = buildBuiltinMesh(mc.asset);
        const gpuMesh = renderer.uploadMesh(mc.asset, mesh);
        const emStr = overrideEmStr ?? (overrideEm ? 1.0 : 0.0);
        drawItems.push({
          ent,
          scale,
          model,
          normalMat,
          gpuMesh,
          texView: null,
          hasTexture: false,
          worldPos: ent.pos,
          baseColor: overrideCol || [0.78, 0.82, 0.88, 1.0],
          metallic: mc.metallic ?? 0.0,
          roughness: mc.roughness ?? 0.55,
          emissive: overrideEm ? [overrideEm[0] * emStr, overrideEm[1] * emStr, overrideEm[2] * emStr] : [0, 0, 0],
          unlit2d: false,
          castShadow: mc.castShadow !== false,
          receiveShadow: mc.receiveShadow !== false,
        });
      } else if (glbCache.has(mc.asset)) {
        for (const prim of glbCache.get(mc.asset)) {
          const m = prim.mat;
          const base = overrideCol || m.baseColorFactor || [1, 1, 1, 1];
          const emRgb = overrideEm || m.emissiveFactor || [0, 0, 0];
          const emStr = overrideEm ? (overrideEmStr ?? 1.0) : (overrideEmStr ?? m.emissiveStrength ?? 1.0);
          drawItems.push({
            ent,
            scale,
            model,
            normalMat,
            gpuMesh: prim.gpuMesh,
            texView: prim.texView,
            hasTexture: Boolean(m.texture && prim.texView),
            worldPos: ent.pos,
            baseColor: base,
            metallic: mc.metallic ?? m.metallicFactor ?? 0.0,
            roughness: mc.roughness ?? m.roughnessFactor ?? 0.55,
            emissive: [emRgb[0] * emStr, emRgb[1] * emStr, emRgb[2] * emStr],
            unlit2d: false,
            castShadow: mc.castShadow !== false,
            receiveShadow: mc.receiveShadow !== false,
          });
        }
      }
    } else if (sc) {
      const sz = sc.size || [1, 1];
      const scale = [sz[0] * ent.scale[0], sz[1] * ent.scale[1], 1];
      const model = mat4TRS(ent.pos, ent.rot, scale);
      const gpuMesh = renderer.uploadMesh("builtin:quad", buildBuiltinMesh("builtin:quad"));
      drawItems.push({
        ent,
        scale,
        model,
        normalMat: mat4NormalMat4(model),
        gpuMesh,
        texView: null,
        hasTexture: false,
        worldPos: ent.pos,
        baseColor: parseHexColorLinear(sc.color || "#38bdf8"),
        metallic: 0.0,
        roughness: 1.0,
        emissive: [0, 0, 0],
        unlit2d: true,
        castShadow: false,
        receiveShadow: false,
      });
    }
  }
  return drawItems;
}

function updateDrawTransforms(drawItems) {
  for (const item of drawItems) {
    item.visible = item.ent.visible !== false;
    item.model = mat4TRS(item.ent.pos, item.ent.rot, item.scale);
    item.normalMat = mat4NormalMat4(item.model);
    item.worldPos = item.ent.pos;
  }
}

async function main() {
  const statusLine = document.getElementById("status-line");
  const gpuBadge = document.getElementById("gpu-badge");
  const wasmEl = document.getElementById("status-wasm");
  const pakEl = document.getElementById("status-pak");
  const entriesEl = document.getElementById("status-entries");
  const shaEl = document.getElementById("status-sha");
  const adapterEl = document.getElementById("status-adapter");
  const fpsEl = document.getElementById("stat-fps");

  const [wasmRes, pakRes, bundleRes] = await Promise.all([
    fetch("./zulvox_core.wasm"),
    fetch("./game.zpak"),
    fetch("./game.bundle.json"),
  ]);
  const [wasmBytes, pakBuf, bundle] = await Promise.all([
    wasmRes.arrayBuffer(),
    pakRes.arrayBuffer(),
    bundleRes.json(),
  ]);

  if (!WebAssembly.validate(wasmBytes)) throw new Error("zulvox_core.wasm failed validation");
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const core = instance.exports;
  wasmEl.textContent = `OK (v${core.version()}/api${core.api_version()})`;
  wasmEl.className = "ok";

  const pakManifest = await verifyZpak(pakBuf);
  pakEl.textContent = "VERIFIED";
  pakEl.className = "ok";
  entriesEl.textContent = String(pakManifest.entryCount);
  shaEl.textContent = pakManifest.archiveSha256.slice(0, 12);

  let sim = new ZulvoxWebSim(bundle, core, 1);
  let state = {
    scene: sim.scene,
    is3d: sim.is3d,
    entities: sim.entities,
    controllers: sim.controllers,
    mp: sim.scene.meta?.multiplayer || bundle.project?.multiplayer || null,
    get tick() { return sim.tick; },
    accumMs: 0,
    fixedMs: sim.fixedMs,
    gravity: sim.gravityY,
    get timeS() { return sim.timeS; },
  };
  document.getElementById("space-badge").textContent = state.is3d ? "3D PBR" : "2D";
  document.getElementById("stat-entities").textContent = String(state.entities.length);

  const localeSelect = document.getElementById("locale-select");
  const locales = Object.values(bundle.strings || {}).map((c) => c?.locale).filter(Boolean);
  for (const loc of locales.length ? [...new Set(locales)] : ["en"]) {
    const opt = document.createElement("option");
    opt.value = loc;
    opt.textContent = loc;
    localeSelect.appendChild(opt);
  }
  const activeStrings = (loc) => {
    const cat = Object.entries(bundle.strings || {}).find(([k, v]) => v?.locale === loc || k.endsWith(`/${loc}.strings.json`))?.[1];
    return { ...(state.scene.meta?.strings || {}), ...(cat?.entries || {}) };
  };
  const webUi = new ZulvoxWebUi(document.getElementById("ui-overlay"), sim, activeStrings(localeSelect.value));
  webUi.mount();
  renderStrings(bundle, state.scene, localeSelect.value);
  localeSelect.addEventListener("change", () => {
    renderStrings(bundle, state.scene, localeSelect.value);
    webUi.setStrings(activeStrings(localeSelect.value));
  });

  let audioCtx = null;
  let audioEnabled = false;
  let busFilter = null;
  let masterGain = null;
  const audioBuffers = new Map();
  const audioBtn = document.getElementById("audio-toggle");
  const preloadAudio = async () => {
    if (!audioCtx) return;
    for (const [key, decl] of Object.entries(state.scene.assets || {})) {
      if (decl?.kind !== "audio" || audioBuffers.has(key)) continue;
      try {
        const res = await fetch(`./${decl.path}`);
        if (!res.ok) continue;
        const buf = await audioCtx.decodeAudioData(await res.arrayBuffer());
        audioBuffers.set(key, buf);
      } catch {
        // Unsupported codec or autoplay block falls back gracefully.
      }
    }
  };
  audioBtn.addEventListener("click", async () => {
    audioEnabled = !audioEnabled;
    if (audioEnabled) {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      await audioCtx.resume();
      if (!busFilter) {
        busFilter = audioCtx.createBiquadFilter();
        busFilter.type = "lowpass";
        busFilter.frequency.value = 18000;
        masterGain = audioCtx.createGain();
        masterGain.gain.value = 0.25;
        busFilter.connect(masterGain).connect(audioCtx.destination);
      }
      await preloadAudio();
      const first = audioBuffers.values().next().value;
      if (first) {
        const src = audioCtx.createBufferSource();
        src.buffer = first;
        src.connect(busFilter);
        src.start();
      } else {
        playTone(audioCtx, 659.25, 0.08);
      }
      audioBtn.textContent = "Audio: On";
      audioBtn.classList.add("active");
    } else {
      audioBtn.textContent = "Audio: Off";
      audioBtn.classList.remove("active");
    }
  });

  let canvas = document.getElementById("viewport");
  const shaders = { pbr: PBR_WGSL, shadow: SHADOW_WGSL, sky: SKY_WGSL };
  const backendSelect = document.getElementById("backend-select");
  const initialPref = bundle.distribution?.webBackend || "auto";
  backendSelect.value = initialPref;

  let renderer = null;
  let drawItems = [];
  const initRenderer = async (pref) => {
    const prev = renderer;
    renderer = null;
    if (prev) {
      const fresh = canvas.cloneNode(false);
      canvas.replaceWith(fresh);
      canvas = fresh;
    }
    const nextRenderer = await createBestRenderer(canvas, pref, shaders);
    canvas = nextRenderer.canvas;
    gpuBadge.textContent = nextRenderer.kind.toUpperCase();
    gpuBadge.className = `badge gpu-${nextRenderer.kind}`;
    adapterEl.textContent = nextRenderer.adapterName || nextRenderer.kind;
    drawItems = await prepareSceneMeshes(nextRenderer, state);
    renderer = nextRenderer;
    statusLine.textContent = `Loaded ${pakManifest.projectName} (${pakManifest.entryCount} entries, ${nextRenderer.kind.toUpperCase()}, ${bundle.startupScene}).`;
  };
  await initRenderer(initialPref);

  backendSelect.addEventListener("change", () => initRenderer(backendSelect.value));

  let shadowsOn = true;
  const shadowBtn = document.getElementById("shadow-toggle");
  shadowBtn.addEventListener("click", () => {
    shadowsOn = !shadowsOn;
    shadowBtn.textContent = shadowsOn ? "Shadows: On" : "Shadows: Off";
    shadowBtn.classList.toggle("active", shadowsOn);
  });

  const splitSelect = document.getElementById("split-select");
  const resolveSplitCfg = () => {
    const mode = splitSelect.value;
    if (mode === "auto") return state.mp?.splitScreen || { enabled: false, players: 1, layout: "horizontal", dividerWidthPx: 4, dividerColor: "#0f172a" };
    if (mode === "1p") return { enabled: false, players: 1, layout: "horizontal", dividerWidthPx: 4, dividerColor: "#0f172a" };
    if (mode === "2h") return { enabled: true, players: 2, layout: "horizontal", dividerWidthPx: 4, dividerColor: "#0f172a", showPlayerBadges: true };
    if (mode === "2v") return { enabled: true, players: 2, layout: "vertical", dividerWidthPx: 4, dividerColor: "#0f172a", showPlayerBadges: true };
    return { enabled: true, players: 4, layout: "grid", dividerWidthPx: 4, dividerColor: "#0f172a", showPlayerBadges: true };
  };

  const touchState = { x: 0, y: 0, jump: false };
  const touchLayer = document.getElementById("touch-controls");
  const touchBtn = document.getElementById("touch-toggle");
  let touchVisible = window.matchMedia?.("(pointer: coarse)").matches || false;
  touchLayer.classList.toggle("visible", touchVisible);
  touchBtn.classList.toggle("active", touchVisible);
  touchBtn.addEventListener("click", () => {
    touchVisible = !touchVisible;
    touchLayer.classList.toggle("visible", touchVisible);
    touchBtn.classList.toggle("active", touchVisible);
  });
  for (const btn of touchLayer.querySelectorAll("[data-touch]")) {
    const act = btn.getAttribute("data-touch");
    const set = (on) => {
      if (act === "left") touchState.x = on ? -1 : 0;
      if (act === "right") touchState.x = on ? 1 : 0;
      if (act === "up") touchState.y = on ? -1 : 0;
      if (act === "down") touchState.y = on ? 1 : 0;
      if (act === "jump") touchState.jump = on;
    };
    btn.addEventListener("pointerdown", (e) => { e.preventDefault(); set(true); });
    btn.addEventListener("pointerup", () => set(false));
    btn.addEventListener("pointercancel", () => set(false));
    btn.addEventListener("pointerleave", () => set(false));
  }

  document.getElementById("reset-btn").addEventListener("click", async () => {
    sim.reset();
    state.entities = sim.entities;
    state.controllers = sim.controllers;
    webUi.mount();
    drawItems = await prepareSceneMeshes(renderer, state);
    if (audioEnabled) playTone(audioCtx, 392.0, 0.08);
  });

  const keys = new Set();
  window.addEventListener("keydown", (e) => keys.add(e.code));
  window.addEventListener("keyup", (e) => keys.delete(e.code));

  // Modern Web Guidance: pause rendering when off-screen or tab is hidden.
  let paused = false;
  const wrap = document.getElementById("viewport-wrap");
  if (wrap) {
    wrap.addEventListener("contentvisibilityautostatechange", (event) => {
      paused = Boolean(event.skipped);
    });
    if (!("contentVisibility" in document.documentElement.style) && "IntersectionObserver" in window) {
      new IntersectionObserver((entries) => {
        paused = !entries.some((e) => e.isIntersecting);
      }, { rootMargin: "200px" }).observe(wrap);
    }
  }
  document.addEventListener("visibilitychange", () => {
    paused = document.hidden;
  });

  const tickEl = document.getElementById("stat-tick");
  const playerEl = document.getElementById("stat-player");
  let lastTs = performance.now();
  let fpsFrames = 0;
  let fpsTimer = lastTs;

  function stepFixed() {
    const inp = samplePlayerInput(0, keys, touchState);
    // Browser samplePlayerInput uses -1 for KeyW (up); Zulvox sim move axis uses +1 for forward/up.
    sim.setInput([inp.x, -inp.y], inp.jump);
    sim.stepTick();
    if (audioEnabled && busFilter) {
      const cam0 = resolveCameraForPlayer(state, 0);
      const zone = sim.evaluateAudioZone(cam0.eye);
      if (zone.lowPassHz != null) {
        busFilter.frequency.setTargetAtTime(Math.max(80, zone.lowPassHz), audioCtx.currentTime, 0.05);
      } else {
        busFilter.frequency.setTargetAtTime(18000, audioCtx.currentTime, 0.05);
      }
      for (const cmd of sim.drainAudioDspCommands()) {
        if (cmd.kind === "setBusFilter" && cmd.lowPassHz != null) {
          busFilter.frequency.setTargetAtTime(Math.max(80, cmd.lowPassHz), audioCtx.currentTime, 0.04);
        }
      }
    }
    updateDrawTransforms(drawItems);
    webUi.update();
  }

  function frame(now) {
    requestAnimationFrame(frame);
    if (paused || !renderer) { lastTs = now; return; }
    const dtMs = Math.min(100, Math.max(0, now - lastTs));
    lastTs = now;
    const steps = core.step_accumulator(state.accumMs, dtMs, state.fixedMs);
    state.accumMs = Math.max(0, state.accumMs + dtMs - steps * state.fixedMs);
    for (let i = 0; i < steps; i++) stepFixed();

    const splitCfg = resolveSplitCfg();
    const viewports = computeSplitViewports(canvas.width, canvas.height, splitCfg);
    const cameras = viewports.map((vp) => resolveCameraForPlayer(state, vp.playerIndex));
    updateSplitBadges(viewports, canvas, splitCfg.showPlayerBadges !== false);
    const visibleItems = drawItems.filter((d) => d.ent.visible !== false);
    renderer.render(state.scene, visibleItems, viewports, cameras, {
      shadows: shadowsOn,
      timeS: state.timeS,
      dividerColor: splitCfg.dividerColor || "#0f172a",
    });

    tickEl.textContent = String(state.tick);
    if (state.controllers[0]) {
      playerEl.textContent = state.controllers[0].pos.map((v) => v.toFixed(1)).join(", ");
    }
    fpsFrames += 1;
    if (now - fpsTimer >= 500) {
      fpsEl.textContent = String(Math.round((fpsFrames * 1000) / (now - fpsTimer)));
      fpsFrames = 0;
      fpsTimer = now;
    }
  }

  statusLine.textContent = `Loaded ${pakManifest.projectName} (${pakManifest.entryCount} entries, ${renderer.kind.toUpperCase()}, ${bundle.startupScene}).`;
  requestAnimationFrame(frame);
}

main().catch((err) => {
  console.error(err);
  const el = document.getElementById("status-line");
  if (el) {
    el.textContent = `Error: ${err.message}`;
    el.className = "err";
  }
});
