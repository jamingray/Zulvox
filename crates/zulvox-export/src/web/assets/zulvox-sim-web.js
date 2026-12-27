// Zulvox Web Simulation Runtime (v3.4.0) — dual Browser + Node ESM deterministic gameplay core.
// Executes transpiled @zulvox/api TypeScript scripts, fixed-tick 3D/2D controllers & AABB collisions,
// tilemap solids, timeline sequences + moving-platform carry, triggers, goals, raycasts, and selftests.

import { resolveUiText } from "./zulvox-ui-web.js";

function normalizeQuat(q) {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len < 1e-6) return [0, 0, 0, 1];
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function lerpVec3(a, b, t) {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function slerpQuat(a, b, t) {
  let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  let bx = b[0], by = b[1], bz = b[2], bw = b[3];
  if (dot < 0) {
    dot = -dot;
    bx = -bx; by = -by; bz = -bz; bw = -bw;
  }
  if (dot > 0.9995) {
    return normalizeQuat([lerp(a[0], bx, t), lerp(a[1], by, t), lerp(a[2], bz, t), lerp(a[3], bw, t)]);
  }
  const theta = Math.acos(Math.min(1, Math.max(-1, dot)));
  const sinTheta = Math.sin(theta);
  const wa = Math.sin((1 - t) * theta) / sinTheta;
  const wb = Math.sin(t * theta) / sinTheta;
  return normalizeQuat([
    wa * a[0] + wb * bx,
    wa * a[1] + wb * by,
    wa * a[2] + wb * bz,
    wa * a[3] + wb * bw,
  ]);
}

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function compileScriptModule(jsSource) {
  // Strip ESM imports (type-only or @zulvox/api) and rewrite exports into a local exports bag.
  let code = String(jsSource || "");
  code = code.replace(/^\s*import\s[\s\S]*?from\s+["'][^"']+["'];?\s*$/gm, "");
  code = code.replace(/^\s*import\s+["'][^"']+["'];?\s*$/gm, "");
  code = code.replace(/export\s+default\s+/, "const __zv_default = ");
  const exportedNames = [];
  code = code.replace(/export\s+(?:async\s+)?function\s+([A-Za-z0-9_$]+)/g, (_m, name) => {
    exportedNames.push(name);
    return `function ${name}`;
  });
  code = code.replace(/export\s+(?:const|let|var)\s+([A-Za-z0-9_$]+)/g, (_m, name) => {
    exportedNames.push(name);
    return `const ${name}`;
  });
  code = code.replace(/export\s*\{([^}]+)\};?/g, (_m, body) => {
    const assigns = [];
    for (const part of body.split(",")) {
      const cleaned = part.trim();
      if (!cleaned) continue;
      const [local, alias] = cleaned.split(/\s+as\s+/);
      assigns.push(`__zv_exports[${JSON.stringify((alias || local).trim())}] = ${local.trim()};`);
    }
    return assigns.join("\n");
  });
  const tail = [
    `if (typeof __zv_default !== "undefined") __zv_exports.default = __zv_default;`,
    ...exportedNames.map((n) => `if (typeof ${n} !== "undefined") __zv_exports[${JSON.stringify(n)}] = ${n};`),
    `return __zv_exports;`,
  ].join("\n");
  // eslint-disable-next-line no-new-func
  const factory = new Function(`"use strict";\nconst __zv_exports = {};\n${code}\n${tail}`);
  return factory();
}

function colliderHalfExtents(col, scale, is3d) {
  if (!col) return null;
  const sx = Math.abs(scale?.[0] ?? 1);
  const sy = Math.abs(scale?.[1] ?? 1);
  const sz = Math.abs(scale?.[2] ?? 1);
  const shape = String(col.shape || "").toLowerCase();
  if (shape === "box" || shape === "rect2d") {
    const s = col.size || [1, 1, 1];
    return [
      Math.max(0.01, (s[0] ?? 1) * 0.5 * sx),
      Math.max(0.01, (s[1] ?? 1) * 0.5 * sy),
      is3d ? Math.max(0.01, (s[2] ?? 1) * 0.5 * sz) : 0.5,
    ];
  }
  if (shape === "sphere" || shape === "circle2d") {
    const r = (col.radius ?? 0.5) * Math.max(sx, sy, is3d ? sz : 1);
    return [r, r, is3d ? r : 0.5];
  }
  if (shape === "cylinder") {
    const r = (col.radius ?? 0.5) * Math.max(sx, is3d ? sz : 1);
    const totalH = (col.height ?? 1.0) * sy;
    return [r, Math.max(0.01, totalH * 0.5), is3d ? r : 0.5];
  }
  if (shape === "capsule" || shape === "capsule2d") {
    const r = (col.radius ?? 0.4) * Math.max(sx, is3d ? sz : 1);
    const totalH = (col.height ?? (r * 2)) * sy;
    const hh = Math.max(r, totalH * 0.5);
    return [r, hh, is3d ? r : 0.5];
  }
  return [0.5 * sx, 0.5 * sy, is3d ? 0.5 * sz : 0.5];
}

function aabbFromEntity(ent, is3d) {
  const col = ent.components?.collider;
  if (!col || !ent.colliderEnabled) return null;
  const he = colliderHalfExtents(col, ent.scale, is3d);
  if (!he) return null;
  const c = col.center || [0, 0, 0];
  const cx = ent.pos[0] + c[0];
  const cy = ent.pos[1] + c[1];
  const cz = ent.pos[2] + (is3d ? c[2] : 0);
  return {
    id: ent.id,
    ent,
    minX: cx - he[0], maxX: cx + he[0],
    minY: cy - he[1], maxY: cy + he[1],
    minZ: cz - he[2], maxZ: cz + he[2],
    isTrigger: Boolean(ent.isSensor),
    layer: ent.collisionLayer >>> 0,
    mask: ent.collisionMask >>> 0,
  };
}

function aabbOverlap(a, b, is3d) {
  if (a.maxX <= b.minX || a.minX >= b.maxX) return false;
  if (a.maxY <= b.minY || a.minY >= b.maxY) return false;
  if (is3d && (a.maxZ <= b.minZ || a.minZ >= b.maxZ)) return false;
  return true;
}

function rayIntersectAabb(origin, dir, maxDist, box, is3d) {
  let tmin = 0;
  let tmax = maxDist;
  const axes = is3d ? 3 : 2;
  const mins = [box.minX, box.minY, box.minZ];
  const maxs = [box.maxX, box.maxY, box.maxZ];
  let hitNormal = [0, 1, 0];
  for (let i = 0; i < axes; i++) {
    const d = dir[i];
    const o = origin[i];
    if (Math.abs(d) < 1e-8) {
      if (o < mins[i] || o > maxs[i]) return null;
    } else {
      const inv = 1 / d;
      let t1 = (mins[i] - o) * inv;
      let t2 = (maxs[i] - o) * inv;
      let nSign = -1;
      if (t1 > t2) {
        const tmp = t1; t1 = t2; t2 = tmp;
        nSign = 1;
      }
      if (t1 > tmin) {
        tmin = t1;
        hitNormal = [i === 0 ? nSign : 0, i === 1 ? nSign : 0, i === 2 ? nSign : 0];
      }
      tmax = Math.min(tmax, t2);
      if (tmin > tmax) return null;
    }
  }
  if (tmin < 0 || tmin > maxDist) return null;
  return {
    entityId: box.id,
    distance: tmin,
    point: [origin[0] + dir[0] * tmin, origin[1] + dir[1] * tmin, origin[2] + dir[2] * tmin],
    normal: hitNormal,
  };
}

function sampleTrack(track, t) {
  const kfs = track?.keyframes || [];
  if (kfs.length === 0) return null;
  const valOf = (kf) => kf.vec3 ?? kf.quat ?? kf.value ?? null;
  if (t <= (kfs[0].timeS ?? 0)) return valOf(kfs[0]);
  const last = kfs[kfs.length - 1];
  if (t >= (last.timeS ?? 0)) return valOf(last);
  for (let i = 0; i < kfs.length - 1; i++) {
    const a = kfs[i];
    const b = kfs[i + 1];
    const ta = a.timeS ?? 0;
    const tb = b.timeS ?? 0;
    if (t >= ta && t <= tb) {
      const span = Math.max(1e-6, tb - ta);
      const u = (t - ta) / span;
      if (a.vec3 && b.vec3) return lerpVec3(a.vec3, b.vec3, u);
      if (a.quat && b.quat) return slerpQuat(a.quat, b.quat, u);
      if (typeof a.value === "number" && typeof b.value === "number") return lerp(a.value, b.value, u);
      return valOf(a);
    }
  }
  return valOf(last);
}

export class ZulvoxWebSim {
  constructor(bundle, wasmExports = null, seed = 1) {
    this.bundle = bundle || {};
    this.wasm = wasmExports;
    this.seed = seed >>> 0;
    this.compiledModules = new Map();
    this._compileAllScripts();
    this.reset();
  }

  _compileAllScripts() {
    const scripts = this.bundle.compiledScripts || {};
    for (const [rel, js] of Object.entries(scripts)) {
      const norm = rel.replace(/\\/g, "/");
      try {
        const mod = compileScriptModule(js);
        this.compiledModules.set(norm, mod);
      } catch (err) {
        this.compileErrors = this.compileErrors || [];
        this.compileErrors.push(`${norm}: ${err.message}`);
      }
    }
  }

  reset(sceneOverridePath = null, seedSaveData = null, seedEntityState = null) {
    const normScene = sceneOverridePath ? String(sceneOverridePath).replace(/\\/g, "/") : null;
    const scene = (normScene && this.bundle.scenes?.[normScene])
      || this.bundle.startupSceneJson
      || { meta: { space: "3d", strings: {} }, assets: {}, entities: [] };
    this.physicsTier = "web-js-approx";
    this.scene = scene;
    this.is3d = (scene.meta?.space || "3d") === "3d";
    this.tickRate = Math.max(1, Math.min(240, scene.meta?.tickRate || this.bundle.project?.physics?.tickRate || 60));
    this.fixedDt = 1 / this.tickRate;
    this.fixedMs = 1000 / this.tickRate;
    const rawGrav = scene.meta?.gravity ?? this.bundle.project?.physics?.gravity ?? (this.is3d ? [0, -9.81, 0] : [0, -18.0, 0]);
    this.gravityVec = Array.isArray(rawGrav) ? rawGrav : [0, -Math.abs(rawGrav || 9.81), 0];
    this.gravityY = this.gravityVec[1] ?? (this.is3d ? -9.81 : -18.0);
    this.tick = 0;
    this.timeS = 0;
    this.accumMs = 0;
    this.paused = false;
    this.builtinOverlayOpen = false;
    this.nonfiniteScrubbed = 0;
    this.rng = makeRng(this.seed);
    this.events = [];
    this.eventLog = [];
    this.eventSeq = 1;
    this.logs = [];
    this.scriptErrors = [...(this.compileErrors || [])];
    this.audioCues = [];
    this.audioDspCommands = [];
    this.graphicsState = {
      preset: "high",
      windowMode: "windowed",
      renderWidth: null,
      renderHeight: null,
      uiScale: 1.0,
    };
    const lobbyCfg = this.scene?.meta?.multiplayer?.lobby || null;
    this.netLobby = {
      mode: "offline",
      addr: null,
      ready: false,
      players: [],
      spectators: 0,
      roomCode: lobbyCfg?.roomCode || "default",
    };
    this.saves = new Map();
    if (seedSaveData && typeof seedSaveData === "object") {
      for (const [slot, data] of Object.entries(seedSaveData)) {
        this.saves.set(String(slot), JSON.parse(JSON.stringify(data)));
      }
    }
    this.goalsReachedIds = new Set();
    this.goalsTotal = 0;
    this.overlaps = new Set();
    this.uiOverrides = { values: {}, checked: {}, selectedIndex: {}, texts: {}, scrollY: {} };
    this.input = {
      actions: new Set(),
      prevActions: new Set(),
      axes: { move: [0, 0], look: [0, 0] },
    };
    this.activeMusicState = null;
    this.dialogueState = {
      activeDialogue: null,
      activeNode: null,
      flags: {},
      counters: {},
    };
    this.cameraRig = {
      priorityOverrides: {},
      enabledOverrides: {},
      activeVcam: null,
      shakeTrauma: 0,
      shakeDecayPerS: 0,
      shakeTimeS: 0,
    };
    this.activeScenePath = normScene || this.bundle.startupScene || null;
    this.sceneGeneration = 0;
    this.loadedSubScenes = {};
    this.pendingSceneTransition = null;
    this.rumbleQueue = [];
    this.inputRebindOverrides = this.inputRebindOverrides || {};
    this.pendingRebindAction = null;
    this.inputHoldTicks = {};
    this.inputLastPressTick = {};
    this.inputTriggered = new Set();
    this.inputJustTriggered = new Set();

    this.entities = [];
    this.entityMap = new Map();
    this.tilemapSolids = [];

    for (const raw of scene.entities || []) {
      const col = raw.components?.collider || null;
      const ent = {
        ...raw,
        tags: [...(raw.tags || [])],
        pos: [...(raw.transform?.position || [0, 0, 0])],
        prevPos: [...(raw.transform?.position || [0, 0, 0])],
        rot: [...(raw.transform?.rotation || [0, 0, 0, 1])],
        scale: [...(raw.transform?.scale || [1, 1, 1])],
        vel: [0, 0, 0],
        grounded: false,
        alive: true,
        visible: true,
        colliderEnabled: Boolean(col),
        isSensor: Boolean(col?.isTrigger),
        collisionLayer: (col?.collisionLayer ?? 1) >>> 0,
        collisionMask: (col?.collisionMask ?? 0xffffffff) >>> 0,
        scriptState: (seedEntityState && seedEntityState[raw.id])
          ? JSON.parse(JSON.stringify(seedEntityState[raw.id]))
          : {},
        animParams: {},
        animState: raw.components?.animator?.clip || "idle",
        persistent: Boolean(raw.persistent),
        spriteAnimState: this._initSpriteAnimState(raw.components?.spriteAnimator),
        statsState: this._initStatsState(raw.components?.stats),
        combatState: (raw.components?.hitbox || raw.components?.hurtbox) ? { iFrameTimerS: 0, hitDedupe: new Set() } : null,
        inventoryState: this._initInventoryState(raw.components?.inventory),
        vehicleState: this._initVehicleState(raw.components?.vehicle),
        destructibleState: this._initDestructibleState(raw.components?.destructible),
        coyoteTimerS: 0,
        jumpBufferTimerS: 0,
        ikTargets: {},
        sequenceTime: raw.components?.sequencer?.startTimeS ?? 0,
        sequencePlaying: Boolean(raw.components?.sequencer?.playing ?? false),
        sequenceLoop: Boolean(raw.components?.sequencer?.loop ?? true),
        sequenceSpeed: raw.components?.sequencer?.speed ?? 1.0,
      };
      if (ent.components?.goal) {
        this.goalsTotal += 1;
      }
      if (ent.components?.adaptiveMusic?.activeState) {
        this.activeMusicState = ent.components.adaptiveMusic.activeState;
      }
      if (ent.components?.tilemap) {
        this._buildTilemapSolids(ent);
      }
      this.entities.push(ent);
      this.entityMap.set(ent.id, ent);
    }

    this.controllers = this.entities.filter((e) => e.components?.controller);
    // Run script init hooks.
    for (const ent of this.entities) {
      const sc = ent.components?.script;
      if (!sc) continue;
      this._callScriptHook(ent, "init", []);
    }
    this.eventQueue = [];
  }

  _buildTilemapSolids(ent) {
    const tm = ent.components.tilemap;
    const cellW = tm.cellSize?.[0] ?? 1;
    const cellH = tm.cellSize?.[1] ?? 1;
    for (const layer of tm.layers || []) {
      if (!layer.solid) continue;
      const rows = layer.rows || [];
      const rowCount = rows.length;
      for (let r = 0; r < rowCount; r++) {
        const line = String(rows[r] || "");
        for (let c = 0; c < line.length; c++) {
          const ch = line[c];
          if (ch === " " || ch === ".") continue;
          if (!(ch in (tm.legend || {}))) continue;
          const x0 = ent.pos[0] + c * cellW;
          const y0 = ent.pos[1] + (rowCount - 1 - r) * cellH;
          this.tilemapSolids.push({
            id: `${ent.id}:${r}:${c}`,
            minX: x0, maxX: x0 + cellW,
            minY: y0, maxY: y0 + cellH,
            minZ: -10, maxZ: 10,
            isTrigger: false,
            layer: 1,
            mask: 0xffffffff,
          });
        }
      }
    }
  }

  _resolveHook(mod, hookName) {
    if (!mod) return null;
    if (typeof mod[hookName] === "function") return { fn: mod[hookName], ctx: mod };
    if (mod.default && typeof mod.default[hookName] === "function") {
      return { fn: mod.default[hookName], ctx: mod.default };
    }
    return null;
  }

  _makeEntityHandle(ent) {
    const sim = this;
    return {
      get id() { return ent.id; },
      get name() { return ent.name; },
      get tags() { return [...ent.tags]; },
      hasTag(tag) { return ent.tags.includes(String(tag)); },
      get position() { return [...ent.pos]; },
      set position(v) { if (Array.isArray(v)) ent.pos = [Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0]; },
      get rotation() { return [...ent.rot]; },
      set rotation(v) { if (Array.isArray(v)) ent.rot = [Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0, Number(v[3] ?? 1)]; },
      get scale() { return [...ent.scale]; },
      set scale(v) { if (Array.isArray(v)) ent.scale = [Number(v[0]) || 1, Number(v[1]) || 1, Number(v[2]) || 1]; },
      get visible() { return ent.visible; },
      set visible(v) { ent.visible = Boolean(v); },
      setColliderEnabled(on) { ent.colliderEnabled = Boolean(on); return true; },
      setSensor(on) { ent.isSensor = Boolean(on); return true; },
      setCollisionGroups(layer, mask) { ent.collisionLayer = layer >>> 0; ent.collisionMask = mask >>> 0; return true; },
      setJointEnabled() { return Boolean(ent.components?.joint); },
      setJointMotor() { return Boolean(ent.components?.joint); },
      setJointMotorPosition() { return Boolean(ent.components?.joint); },
      sequencePlay() { ent.sequencePlaying = true; return Boolean(ent.components?.sequencer); },
      sequencePause() { ent.sequencePlaying = false; return Boolean(ent.components?.sequencer); },
      sequenceStop() { ent.sequencePlaying = false; ent.sequenceTime = 0; return Boolean(ent.components?.sequencer); },
      sequenceSeek(t) { ent.sequenceTime = Math.max(0, Number(t) || 0); return Boolean(ent.components?.sequencer); },
      sequenceTime() { return ent.components?.sequencer ? ent.sequenceTime : null; },
      sequenceIsPlaying() { return ent.components?.sequencer ? ent.sequencePlaying : null; },
      animState() { return ent.animState; },
      setAnimParam(name, val) { ent.animParams[String(name)] = val; return true; },
      getAnimParam(name) { return name in ent.animParams ? ent.animParams[name] : null; },
      setIkTarget(chain, target, weight = 1) { ent.ikTargets[String(chain)] = { target, weight }; return true; },
      clearIkTarget(chain) { delete ent.ikTargets[String(chain)]; return true; },
      setIkWeight(chain, weight) { if (ent.ikTargets[chain]) ent.ikTargets[chain].weight = weight; return true; },
      setMaterial(materialKey) {
        if (!ent.components?.mesh) return false;
        ent.components.mesh.material = materialKey ? String(materialKey) : undefined;
        return true;
      },
      triggerHitReaction(impulse, durationS = 0.35) {
        ent.hitReaction = { impulse: [...(impulse || [0, 0, -1])], elapsedS: 0, durationS: Number(durationS) || 0.35 };
        return true;
      },
      setTrailEmitting(emitting) {
        if (!ent.components?.trail) return false;
        ent.components.trail.emitting = Boolean(emitting);
        return true;
      },
      clearTrail() {
        return Boolean(ent.components?.trail);
      },
      despawn() { ent.alive = false; ent.visible = false; ent.colliderEnabled = false; return true; },
    };
  }

  _makeCtx(ent) {
    const sim = this;
    const sc = ent.components?.script;
    const props = sc?.props ? JSON.parse(JSON.stringify(sc.props)) : {};
    return {
      entity: this._makeEntityHandle(ent),
      world: {
        get space() { return sim.is3d ? "3d" : "2d"; },
        get count() { return sim.entities.filter((e) => e.alive).length; },
        find(id) {
          const t = sim.entityMap.get(String(id));
          return t && t.alive ? sim._makeEntityHandle(t) : null;
        },
        findByTag(tag) {
          return sim.entities.filter((e) => e.alive && e.tags.includes(String(tag))).map((e) => sim._makeEntityHandle(e));
        },
        all() {
          return sim.entities.filter((e) => e.alive).map((e) => sim._makeEntityHandle(e));
        },
        setNavObstacleEnabled(id, enabled) {
          const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id);
          if (!t?.components?.navObstacle) return false;
          t.components.navObstacle.enabled = Boolean(enabled);
          return true;
        },
        setNavLinkEnabled(id, enabled) {
          const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id);
          if (!t?.components?.navLink) return false;
          t.components.navLink.enabled = Boolean(enabled);
          return true;
        },
        sampleSpline(id, tVal) {
          const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id);
          const sp = t?.components?.spline;
          if (!sp || !Array.isArray(sp.points) || sp.points.length < 2) return null;
          const n = sp.points.length;
          const u = sp.closed ? (((Number(tVal) || 0) % 1) + 1) % 1 : Math.max(0, Math.min(1, Number(tVal) || 0));
          const f = u * (sp.closed ? n : n - 1);
          const i0 = Math.floor(f) % n;
          const i1 = sp.closed ? (i0 + 1) % n : Math.min(i0 + 1, n - 1);
          const a = f - Math.floor(f);
          const p0 = sp.points[i0], p1 = sp.points[i1];
          const off = sp.worldSpace ? [0, 0, 0] : t.pos;
          const pos = [off[0] + p0[0] + (p1[0] - p0[0]) * a, off[1] + p0[1] + (p1[1] - p0[1]) * a, off[2] + p0[2] + (p1[2] - p0[2]) * a];
          const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
          const dl = Math.hypot(dx, dy, dz) || 1;
          return { position: pos, tangent: [dx / dl, dy / dl, dz / dl], length: dl };
        },
        raycast(origin, dir, maxDist = 100, opts = {}) {
          const mask = (opts?.mask ?? 0xffffffff) >>> 0;
          const len = Math.hypot(dir[0] || 0, dir[1] || 0, dir[2] || 0) || 1;
          const nd = [(dir[0] || 0) / len, (dir[1] || 0) / len, (dir[2] || 0) / len];
          let best = null;
          for (const other of sim.entities) {
            if (!other.alive || !other.colliderEnabled) continue;
            const box = aabbFromEntity(other, sim.is3d);
            if (!box || (box.layer & mask) === 0) continue;
            const hit = rayIntersectAabb(origin, nd, maxDist, box, sim.is3d);
            if (hit && (!best || hit.distance < best.distance)) {
              best = hit;
            }
          }
          return best;
        },
        get activeScene() { return sim.activeScenePath; },
        get loadedSubScenes() { return { ...sim.loadedSubScenes }; },
        loadScene(path, fadeS = 0.25) { return sim.queueSceneTransition(String(path), Number(fadeS)); },
        loadSubScene(path, prefix) { return sim.loadSubScene(String(path), String(prefix)); },
        unloadSubScene(prefix) { return sim.unloadSubScene(String(prefix)); },
      },
      input: {
        isPressed(action) { return sim.input.actions.has(String(action)); },
        justPressed(action) { return sim.input.actions.has(String(action)) && !sim.input.prevActions.has(String(action)); },
        axis(name) { return [...(sim.input.axes[String(name)] || [0, 0])]; },
        isTriggered(action) { return sim.inputTriggered.has(String(action)); },
        justTriggered(action) { return sim.inputJustTriggered.has(String(action)); },
        rumble(low, high, durMs) { sim.queueRumble(Number(low), Number(high), Number(durMs) | 0); },
        rebind(action, keys) { return sim.setInputBinding(String(action), keys); },
        getBindings() { return sim.getInputBindings(); },
        resetBindings() { sim.resetInputBindings(); },
      },
      spriteAnim: {
        play(id, clip, opts = {}) { return sim.spriteAnimPlay(typeof id === "string" ? id : id?.id, String(clip), opts); },
        stop(id) { return sim.spriteAnimStop(typeof id === "string" ? id : id?.id); },
        setSpeed(id, speed) { return sim.spriteAnimSetSpeed(typeof id === "string" ? id : id?.id, Number(speed)); },
        currentClip(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t?.spriteAnimState?.clip ?? null; },
        currentFrame(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t?.spriteAnimState?.frameIndex ?? null; },
      },
      combat: {
        getStats(id) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); return t?.statsState ? { ...t.statsState } : null; },
        getStat(id, k) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); return t?.statsState ? (t.statsState[k] ?? t.statsState.attributes?.[k] ?? null) : null; },
        applyDamage(id, amt, opts = {}) { return sim.combatApplyDamage(typeof id === "string" ? id : id?.id, Number(amt), opts); },
        heal(id, amt) { return sim.combatHeal(typeof id === "string" ? id : id?.id, Number(amt)); },
        applyEffect(id, eff) { return sim.combatApplyEffect(typeof id === "string" ? id : id?.id, eff); },
        setHitboxActive(id, active) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); if (!t?.components?.hitbox) return false; t.components.hitbox.active = !!active; return true; },
        damageDestructible(id, amt) { return sim.destructibleDamage(typeof id === "string" ? id : id?.id, Number(amt)); },
        setForceVolumeEnabled(id, en) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); if (!t?.components?.forceVolume) return false; t.components.forceVolume.enabled = !!en; return true; },
      },
      inventory: {
        add(id, item, count = 1) { return sim.inventoryAdd(typeof id === "string" ? id : id?.id, String(item), Number(count) | 0); },
        remove(id, item, count = 1) { return sim.inventoryRemove(typeof id === "string" ? id : id?.id, String(item), Number(count) | 0); },
        count(id, item) { return sim.inventoryCount(typeof id === "string" ? id : id?.id, String(item)); },
        equip(id, slot, item) { return sim.inventoryEquip(typeof id === "string" ? id : id?.id, String(slot), String(item)); },
        unequip(id, slot) { return sim.inventoryUnequip(typeof id === "string" ? id : id?.id, String(slot)); },
        rollLoot(id, tableId) { return sim.inventoryRollLoot(typeof id === "string" ? id : id?.id, String(tableId)); },
        list(id) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); return t?.inventoryState ? t.inventoryState.items.map((s) => ({ ...s })) : []; },
      },
      vehicle: {
        setControls(id, throttle, steer, brake = 0) { return sim.vehicleSetControls(typeof id === "string" ? id : id?.id, Number(throttle), Number(steer), Number(brake)); },
        getState(id) { const t = sim.entityMap.get(typeof id === "string" ? id : id?.id); return t?.vehicleState ? { ...t.vehicleState } : null; },
      },
      events: {
        emit(name, data = {}) { sim.emitEvent(String(name), ent.id, null, data); },
        emitTo(targetId, name, data = {}) { sim.emitEvent(String(name), ent.id, String(targetId), data); },
      },
      graphics: {
        getSettings() { return { ...sim.graphicsState }; },
        getCapabilities() { return { backend: "web", rayTracingSupported: false }; },
        getDisplaySettings() { return { windowMode: sim.graphicsState.windowMode, renderWidth: sim.graphicsState.renderWidth, renderHeight: sim.graphicsState.renderHeight }; },
        setPreset(p) { sim.graphicsState.preset = String(p); return true; },
        apply(patch) { Object.assign(sim.graphicsState, patch || {}); return true; },
        setWindowMode(m) { sim.graphicsState.windowMode = String(m); return true; },
        setResolution() { return true; },
        setRenderResolution(w, h) { sim.graphicsState.renderWidth = w; sim.graphicsState.renderHeight = h; return true; },
        save() {},
        reset() {},
        openBuiltinOverlay() {},
        closeBuiltinOverlay() {},
      },
      save: {
        write(slot, data) { sim.saves.set(String(slot), JSON.parse(JSON.stringify(data))); return true; },
        read(slot) { return sim.saves.has(String(slot)) ? JSON.parse(JSON.stringify(sim.saves.get(String(slot)))) : null; },
        list() { return [...sim.saves.keys()]; },
        remove(slot) { return sim.saves.delete(String(slot)); },
      },
      anim: {
        state(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t ? t.animState : null; },
        setParam(id, name, val) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t) return false; t.animParams[name] = val; return true; },
        getParam(id, name) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t && name in t.animParams ? t.animParams[name] : null; },
        setIkTarget(id, chain, target, weight = 1) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t) return false; t.ikTargets[chain] = { target, weight }; return true; },
        clearIkTarget(id, chain) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t) return false; delete t.ikTargets[chain]; return true; },
        setIkWeight(id, chain, weight) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t || !t.ikTargets[chain]) return false; t.ikTargets[chain].weight = weight; return true; },
        triggerHitReaction(id, impulse, durationS = 0.35) {
          const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id);
          if (!t) return false;
          t.hitReaction = { impulse: [...(impulse || [0, 0, -1])], elapsedS: 0, durationS: Number(durationS) || 0.35 };
          return true;
        },
      },
      dialogue: {
        start(id) { return sim.dialogueStart(String(id)); },
        advance() { return sim.dialogueAdvance(); },
        choose(idx) { return sim.dialogueChoose(Number(idx) | 0); },
        stop() { sim.dialogueStop(); },
        isActive() { return Boolean(sim.dialogueState.activeDialogue); },
        currentNode() { return sim.dialogueState.activeNode; },
        getFlag(key) { return Boolean(sim.dialogueState.flags[String(key)]); },
        setFlag(key, value) { sim.dialogueState.flags[String(key)] = Boolean(value); },
        getCounter(key) { return sim.dialogueState.counters[String(key)] ?? 0; },
        setCounter(key, value) { sim.dialogueState.counters[String(key)] = Number(value) | 0; },
        addCounter(key, delta) {
          const k = String(key);
          sim.dialogueState.counters[k] = (sim.dialogueState.counters[k] ?? 0) + (Number(delta) | 0);
          return sim.dialogueState.counters[k];
        },
      },
      camera: {
        setPriority(id, priority) {
          const k = typeof id === "string" ? id : id?.id;
          if (!k || !sim.entityMap.get(k)?.components?.virtualCamera) return false;
          sim.cameraRig.priorityOverrides[k] = Number(priority) | 0;
          return true;
        },
        activate(id) {
          const k = typeof id === "string" ? id : id?.id;
          if (!k || !sim.entityMap.get(k)?.components?.virtualCamera) return false;
          sim.cameraRig.enabledOverrides[k] = true;
          sim.cameraRig.priorityOverrides[k] = 999;
          sim.cameraRig.activeVcam = k;
          return true;
        },
        setEnabled(id, enabled) {
          const k = typeof id === "string" ? id : id?.id;
          if (!k || !sim.entityMap.get(k)?.components?.virtualCamera) return false;
          sim.cameraRig.enabledOverrides[k] = Boolean(enabled);
          return true;
        },
        shake(trauma, durationS = 0.35) {
          const add = Math.max(0, Math.min(1, Number(trauma) || 0));
          if (add <= 0) return false;
          sim.cameraRig.shakeTrauma = Math.min(1, sim.cameraRig.shakeTrauma + add);
          sim.cameraRig.shakeDecayPerS = sim.cameraRig.shakeTrauma / Math.max(0.05, Number(durationS) || 0.35);
          return true;
        },
        activeId() { return sim.cameraRig.activeVcam; },
      },
      ai: {
        getBlackboard(id, key) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t?.aiBlackboard?.[key] ?? null; },
        setBlackboard(id, key, val) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t) return false; if (!t.aiBlackboard) t.aiBlackboard = {}; t.aiBlackboard[String(key)] = val; return true; },
        runningNode() { return null; },
        resetTree(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t) return false; t.aiBlackboard = {}; return true; },
        setEnabled(id, enabled) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t?.components?.behavior) return false; t.components.behavior.enabled = Boolean(enabled); return true; },
      },
      sequence: {
        play(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t?.components?.sequencer) return false; t.sequencePlaying = true; return true; },
        pause(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t?.components?.sequencer) return false; t.sequencePlaying = false; return true; },
        stop(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t?.components?.sequencer) return false; t.sequencePlaying = false; t.sequenceTime = 0; return true; },
        seek(id, s) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); if (!t?.components?.sequencer) return false; t.sequenceTime = Math.max(0, Number(s) || 0); return true; },
        time(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t?.components?.sequencer ? t.sequenceTime : null; },
        isPlaying(id) { const t = typeof id === "string" ? sim.entityMap.get(id) : sim.entityMap.get(id?.id); return t?.components?.sequencer ? t.sequencePlaying : null; },
      },
      audio: {
        setMusicState(state) {
          sim.activeMusicState = String(state);
          sim.audioDspCommands.push({ kind: "setMusicState", state: String(state) });
          return true;
        },
        setBusFilter(bus, opts = {}) {
          sim.audioDspCommands.push({ kind: "setBusFilter", bus: String(bus), lowPassHz: opts.lowPassHz ?? null, highPassHz: opts.highPassHz ?? null });
          return true;
        },
        setBusReverb(bus, preset, wet = 0.25) {
          sim.audioDspCommands.push({ kind: "setBusReverb", bus: String(bus), preset: String(preset), wet: Number(wet) || 0.25 });
          return true;
        },
        setBusDucking(sourceBus, targetBus, opts = {}) {
          sim.audioDspCommands.push({ kind: "setBusDucking", sourceBus: String(sourceBus), targetBus: String(targetBus), duckGain: opts.duckGain ?? 0.35 });
          return true;
        },
      },
      time: { tick: sim.tick, dt: sim.fixedDt, elapsed: sim.timeS },
      rng: { next: () => sim.rng() },
      get state() { return ent.scriptState; },
      set state(v) { ent.scriptState = v && typeof v === "object" ? v : {}; },
      props,
      log(message, data) { sim.logs.push({ entityId: ent.id, message: String(message), data }); },
    };
  }

  _callScriptHook(ent, hookName, args) {
    const sc = ent.components?.script;
    if (!sc?.module) return;
    const modKey = String(sc.module).replace(/\\/g, "/");
    const mod = this.compiledModules.get(modKey);
    const hook = this._resolveHook(mod, hookName);
    if (!hook) return;
    try {
      hook.fn.call(hook.ctx, this._makeCtx(ent), ...args);
    } catch (err) {
      this.scriptErrors.push(`${ent.id}:${hookName}: ${err.message}`);
    }
  }

  emitEvent(name, source, target, data) {
    const ev = { seq: this.eventSeq++, tick: this.tick, name, source, target, data: data || {} };
    this.eventLog.push(ev);
    if (name === "audio-play") {
      this.audioCues.push(ev.data);
    }
    if (this.eventQueue) {
      this.eventQueue.push(ev);
    }
  }

  _flushEvents() {
    let guard = 0;
    while (this.eventQueue.length > 0 && guard < 128) {
      guard += 1;
      const batch = this.eventQueue.splice(0, this.eventQueue.length);
      for (const ev of batch) {
        if (ev.target) {
          const t = this.entityMap.get(ev.target);
          if (t && t.alive && t.components?.script) {
            this._callScriptHook(t, "onEvent", [ev]);
          }
        } else {
          for (const ent of this.entities) {
            if (ent.alive && ent.components?.script) {
              this._callScriptHook(ent, "onEvent", [ev]);
            }
          }
        }
      }
    }
  }

  drainAudioDspCommands() {
    return this.audioDspCommands.splice(0, this.audioDspCommands.length);
  }

  drainAudioCues() {
    return this.audioCues.splice(0, this.audioCues.length);
  }

  evaluateAudioZone(listenerPos) {
    let best = null;
    for (const ent of this.entities) {
      const z = ent.components?.audioZone;
      if (!ent.alive || !z || z.enabled === false) continue;
      const dx = listenerPos[0] - ent.pos[0];
      const dy = listenerPos[1] - ent.pos[1];
      const dz = listenerPos[2] - ent.pos[2];
      let signed = 0;
      if ((z.shape || "sphere") === "box") {
        const ex = z.extents || [4, 4, 4];
        const qx = Math.abs(dx) - ex[0];
        const qy = Math.abs(dy) - ex[1];
        const qz = Math.abs(dz) - ex[2];
        const out = Math.hypot(Math.max(0, qx), Math.max(0, qy), Math.max(0, qz));
        const inside = Math.min(0, Math.max(qx, Math.max(qy, qz)));
        signed = out + inside;
      } else {
        signed = Math.hypot(dx, dy, dz) - (z.radius ?? 6);
      }
      const blend = Math.max(0, z.blendDistance ?? 2);
      let weight = 0;
      if (signed <= 0) weight = 1;
      else if (blend > 1e-4 && signed < blend) {
        const t = 1 - signed / blend;
        weight = t * t * (3 - 2 * t);
      }
      if (weight <= 0) continue;
      const cand = {
        priority: z.priority ?? 0,
        weight,
        reverbPreset: z.reverbPreset || "off",
        reverbWet: (z.reverbWet ?? 0) * weight,
        lowPassHz: z.lowPassHz != null ? z.lowPassHz + (20000 - z.lowPassHz) * (1 - weight) : null,
        highPassHz: z.highPassHz != null ? 20 + (z.highPassHz - 20) * weight : null,
      };
      if (!best || cand.priority > best.priority || (cand.priority === best.priority && cand.weight > best.weight)) {
        best = cand;
      }
    }
    return best || { priority: 0, weight: 0, reverbPreset: "off", reverbWet: 0, lowPassHz: null, highPassHz: null };
  }

  setInput(moveAxis, jumpPressed = false) {
    this.input.prevActions = new Set(this.input.actions);
    this.input.axes.move = [Number(moveAxis?.[0]) || 0, Number(moveAxis?.[1]) || 0];
    this.input.actions.clear();
    if (jumpPressed) this.input.actions.add("jump");
  }

  dialogueStart(id) {
    const doc = (this.bundle.dialogues || {})[id];
    if (!doc) return false;
    this.dialogueState.activeDialogue = id;
    this.dialogueState.activeNode = doc.entryNode;
    return true;
  }

  dialogueAdvance() {
    const did = this.dialogueState.activeDialogue;
    const nid = this.dialogueState.activeNode;
    const doc = did ? (this.bundle.dialogues || {})[did] : null;
    const node = doc?.nodes?.find((n) => n.id === nid);
    if (!node || node.end || !node.next) {
      this.dialogueStop();
      return Boolean(node);
    }
    this.dialogueState.activeNode = node.next;
    return true;
  }

  dialogueChoose(idx) {
    const did = this.dialogueState.activeDialogue;
    const nid = this.dialogueState.activeNode;
    const doc = did ? (this.bundle.dialogues || {})[did] : null;
    const node = doc?.nodes?.find((n) => n.id === nid);
    const ch = node?.choices?.[idx];
    if (!ch) return false;
    for (const eff of ch.effects || []) {
      if (eff.op === "set-flag") this.dialogueState.flags[eff.key] = Boolean(eff.value);
      if (eff.op === "set-counter") this.dialogueState.counters[eff.key] = Number(eff.value) | 0;
      if (eff.op === "add-counter") this.dialogueState.counters[eff.key] = (this.dialogueState.counters[eff.key] ?? 0) + (Number(eff.delta) | 0);
      if (eff.op === "give-item") { const owner = this._primaryInventoryOwner(); if (owner) this.inventoryAdd(owner, eff.item, eff.count ?? 1); }
      if (eff.op === "take-item") { const owner = this._primaryInventoryOwner(); if (owner) this.inventoryRemove(owner, eff.item, eff.count ?? 1); }
      if (eff.op === "emit-event") this.emitEvent(eff.event, "dialogue", eff.targetEntity || null, eff.data || {});
    }
    if (ch.next) this.dialogueState.activeNode = ch.next;
    else this.dialogueStop();
    return true;
  }

  _initStatsState(c) {
    if (!c) return null;
    return {
      hp: c.hp ?? 100, maxHp: c.maxHp ?? 100,
      stamina: c.stamina ?? 100, maxStamina: c.maxStamina ?? 100,
      mana: c.mana ?? 0, maxMana: c.maxMana ?? 0,
      team: c.team || "neutral",
      attributes: { ...(c.attributes || {}) },
      activeEffects: (c.activeEffects || []).map((e) => ({ ...e, remainingS: e.durationS ?? 1, tickAccumS: 0 })),
      destroyOnZeroHp: Boolean(c.destroyOnZeroHp),
    };
  }
  _initInventoryState(c) {
    if (!c) return null;
    return { database: c.database || "", capacity: c.capacity ?? 24, items: (c.items || []).map((s) => ({ ...s })), equipped: { ...(c.equipped || {}) } };
  }
  _initVehicleState(c) {
    if (!c) return null;
    return { throttle: 0, steer: 0, brake: 0, speed: 0, groundedWheels: 0, wheelCompressions: (c.wheels || []).map(() => 0) };
  }
  _initDestructibleState(c) {
    if (!c) return null;
    return { hp: c.hp ?? 30, maxHp: c.maxHp ?? 30, broken: Boolean(c.broken) };
  }
  _primaryInventoryOwner() {
    const p = this.entityMap.get("player");
    if (p?.alive && p.inventoryState) return p.id;
    return this.entities.find((e) => e.alive && e.inventoryState)?.id || null;
  }
  _primaryStatsOwner() {
    const p = this.entityMap.get("player");
    if (p?.alive && p.statsState) return p.id;
    return this.entities.find((e) => e.alive && e.statsState)?.id || null;
  }
  combatApplyDamage(id, amount, opts = {}) {
    const ent = this.entityMap.get(id);
    if (!ent?.alive || !(amount >= 0)) return false;
    const cb = ent.combatState || (ent.combatState = { iFrameTimerS: 0, hitDedupe: new Set() });
    if (cb.iFrameTimerS > 0) return false;
    if (opts.hitId && cb.hitDedupe.has(opts.hitId)) return false;
    if (opts.hitId) cb.hitDedupe.add(opts.hitId);
    const mult = ent.components?.hurtbox?.damageMultiplier ?? 1;
    if (ent.statsState) {
      ent.statsState.hp = Math.max(0, ent.statsState.hp - amount * mult);
      if (opts.statusEffect) this.combatApplyEffect(id, opts.statusEffect);
    }
    const ifr = ent.components?.hurtbox?.iFramesS ?? 0;
    if (ifr > 0) cb.iFrameTimerS = ifr;
    this.emitEvent("combat-hit", null, id, { damage: amount * mult, hitId: opts.hitId || null });
    return true;
  }
  combatHeal(id, amount) {
    const st = this.entityMap.get(id)?.statsState;
    if (!st || !(amount >= 0)) return false;
    st.hp = Math.min(st.maxHp, st.hp + amount);
    return true;
  }
  combatApplyEffect(id, eff) {
    const st = this.entityMap.get(id)?.statsState;
    if (!st || !eff?.id) return false;
    st.activeEffects = st.activeEffects.filter((e) => e.id !== eff.id);
    st.activeEffects.push({ ...eff, remainingS: eff.durationS ?? 1, tickAccumS: 0 });
    return true;
  }
  inventoryAdd(id, item, count = 1) {
    const inv = this.entityMap.get(id)?.inventoryState;
    if (!inv || !item || count <= 0) return 0;
    const existing = inv.items.find((s) => s.item === item);
    if (existing) existing.count += count;
    else if (inv.items.length < inv.capacity) inv.items.push({ item, count });
    else return 0;
    return count;
  }
  inventoryRemove(id, item, count = 1) {
    const inv = this.entityMap.get(id)?.inventoryState;
    if (!inv || !item || count <= 0) return 0;
    const existing = inv.items.find((s) => s.item === item);
    if (!existing) return 0;
    const take = Math.min(existing.count, count);
    existing.count -= take;
    inv.items = inv.items.filter((s) => s.count > 0);
    return take;
  }
  inventoryCount(id, item) {
    const inv = this.entityMap.get(id)?.inventoryState;
    return inv ? inv.items.filter((s) => s.item === item).reduce((a, b) => a + b.count, 0) : 0;
  }
  inventoryEquip(id, slot, item) {
    const inv = this.entityMap.get(id)?.inventoryState;
    if (!inv || !slot || !item) return false;
    inv.equipped[slot] = item;
    return true;
  }
  inventoryUnequip(id, slot) {
    const inv = this.entityMap.get(id)?.inventoryState;
    if (!inv || !inv.equipped[slot]) return false;
    delete inv.equipped[slot];
    return true;
  }
  inventoryRollLoot(id, tableId) {
    const inv = this.entityMap.get(id)?.inventoryState;
    const db = inv ? (this.bundle.items || {})[inv.database] : null;
    const table = db?.lootTables?.find((t) => t.id === tableId);
    if (!table || !table.entries?.length) return [];
    const total = table.entries.reduce((a, e) => a + Math.max(0, e.weight || 1), 0);
    const out = [];
    for (let i = 0; i < (table.rolls || 1); i++) {
      let r = this.rng() * total;
      let pick = table.entries[table.entries.length - 1];
      for (const e of table.entries) { r -= Math.max(0, e.weight || 1); if (r <= 0) { pick = e; break; } }
      const c = Math.max(1, pick.minCount || 1);
      this.inventoryAdd(id, pick.item, c);
      out.push({ item: pick.item, count: c });
    }
    return out;
  }
  vehicleSetControls(id, throttle, steer, brake = 0) {
    const vs = this.entityMap.get(id)?.vehicleState;
    if (!vs) return false;
    vs.throttle = Math.max(-1, Math.min(1, throttle || 0));
    vs.steer = Math.max(-1, Math.min(1, steer || 0));
    vs.brake = Math.max(0, Math.min(1, brake || 0));
    return true;
  }
  destructibleDamage(id, amount) {
    const ent = this.entityMap.get(id);
    if (!ent?.destructibleState || ent.destructibleState.broken || !(amount >= 0)) return false;
    ent.destructibleState.hp = Math.max(0, ent.destructibleState.hp - amount);
    if (ent.destructibleState.hp <= 0) {
      ent.destructibleState.broken = true;
      ent.visible = false;
      ent.colliderEnabled = false;
      this.emitEvent("destructible-broken", id, null, { entityId: id });
    }
    return true;
  }
  _stepV32Systems(dt) {
    for (const ent of this.entities) {
      if (!ent.alive) continue;
      if (ent.combatState && ent.combatState.iFrameTimerS > 0) {
        ent.combatState.iFrameTimerS = Math.max(0, ent.combatState.iFrameTimerS - dt);
      }
      const fv = ent.components?.forceVolume;
      if (fv?.enabled) {
        const ext = fv.extents || [3, 2, 3];
        for (const tgt of this.entities) {
          if (!tgt.alive || tgt === ent || !tgt.components?.controller) continue;
          const inside = fv.shape === "sphere"
            ? Math.hypot(tgt.pos[0] - ent.pos[0], tgt.pos[1] - ent.pos[1], tgt.pos[2] - ent.pos[2]) <= (fv.radius ?? 3)
            : Math.abs(tgt.pos[0] - ent.pos[0]) <= ext[0] && Math.abs(tgt.pos[1] - ent.pos[1]) <= ext[1] && Math.abs(tgt.pos[2] - ent.pos[2]) <= ext[2];
          if (!inside) continue;
          const f = fv.force || [0, 12, 0];
          if (fv.kind === "jumpPad" && tgt.vel[1] < f[1] * 0.5) {
            tgt.vel[0] += f[0]; tgt.vel[1] += f[1]; tgt.vel[2] += f[2];
          } else if (fv.kind !== "jumpPad") {
            tgt.vel[0] += f[0] * dt; tgt.vel[1] += f[1] * dt; tgt.vel[2] += f[2] * dt;
          }
        }
      }
      const veh = ent.components?.vehicle;
      if (veh?.enabled && ent.vehicleState) {
        const vs = ent.vehicleState;
        vs.speed = Math.max(-(veh.maxSpeed ?? 14) * 0.5, Math.min(veh.maxSpeed ?? 14, vs.speed + vs.throttle * (veh.engineForce ?? 18) * dt));
        ent.pos[2] -= vs.speed * dt;
      }
    }
  }

  dialogueStop() {
    this.dialogueState.activeDialogue = null;
    this.dialogueState.activeNode = null;
  }

  _sheetUvRect(sheet, frameIdx) {
    if (!sheet) return [0, 0, 1, 1];
    if (Array.isArray(sheet.frameRects) && sheet.frameRects.length > 0) {
      const r = sheet.frameRects[frameIdx];
      if (!r || !sheet.sheetWidth || !sheet.sheetHeight) return [0, 0, 1, 1];
      return [r.x / sheet.sheetWidth, r.y / sheet.sheetHeight, (r.x + r.w) / sheet.sheetWidth, (r.y + r.h) / sheet.sheetHeight];
    }
    const cols = sheet.columns || (sheet.frameWidth && sheet.sheetWidth ? Math.floor(sheet.sheetWidth / sheet.frameWidth) : 0);
    const rows = sheet.rows || (sheet.frameHeight && sheet.sheetHeight ? Math.floor(sheet.sheetHeight / sheet.frameHeight) : 0);
    if (!cols || !rows || frameIdx >= cols * rows) return [0, 0, 1, 1];
    const col = frameIdx % cols;
    const row = Math.floor(frameIdx / cols);
    return [col / cols, row / rows, (col + 1) / cols, (row + 1) / rows];
  }

  _initSpriteAnimState(comp) {
    if (!comp) return null;
    const sheet = (this.bundle.spritesheets || {})[comp.sheet] || null;
    const clipDoc = sheet?.clips?.find((c) => c.name === comp.clip) || sheet?.clips?.[0] || null;
    const sf = clipDoc?.frames?.[0] ?? 0;
    return {
      sheetId: comp.sheet,
      clip: clipDoc?.name || comp.clip || "idle",
      frameIndex: 0,
      sheetFrame: sf,
      elapsedS: 0,
      speed: 1.0,
      playing: comp.playing !== false,
      looped: comp.loop !== false,
      flipXOverride: null,
      uvRect: this._sheetUvRect(sheet, sf),
    };
  }

  spriteAnimPlay(id, clip, opts = {}) {
    const ent = this.entityMap.get(id);
    const comp = ent?.components?.spriteAnimator;
    if (!ent || !comp) return false;
    const sheet = (this.bundle.spritesheets || {})[comp.sheet];
    const clipDoc = sheet?.clips?.find((c) => c.name === clip);
    if (!sheet || !clipDoc) return false;
    if (!ent.spriteAnimState) ent.spriteAnimState = this._initSpriteAnimState(comp);
    const st = ent.spriteAnimState;
    if (st.clip !== clip || opts.restart) {
      st.clip = clip;
      st.frameIndex = 0;
      st.elapsedS = 0;
      st.sheetFrame = clipDoc.frames[0] ?? 0;
      st.uvRect = this._sheetUvRect(sheet, st.sheetFrame);
    }
    if (opts.loop !== undefined) st.looped = Boolean(opts.loop);
    st.playing = true;
    return true;
  }

  spriteAnimStop(id) {
    const st = this.entityMap.get(id)?.spriteAnimState;
    if (!st) return false;
    st.playing = false;
    return true;
  }

  spriteAnimSetSpeed(id, speed) {
    const st = this.entityMap.get(id)?.spriteAnimState;
    if (!st || !Number.isFinite(speed)) return false;
    st.speed = Math.max(0, speed);
    return true;
  }

  _stepSpriteAnimators(dt) {
    const sheets = this.bundle.spritesheets || {};
    for (const ent of this.entities) {
      const comp = ent.components?.spriteAnimator;
      if (!ent.alive || !comp) continue;
      const sheet = sheets[comp.sheet];
      if (!sheet) continue;
      if (!ent.spriteAnimState) ent.spriteAnimState = this._initSpriteAnimState(comp);
      const st = ent.spriteAnimState;
      if (comp.flipXFromVelocity) {
        if (ent.vel[0] > 0.05) st.flipXOverride = false;
        else if (ent.vel[0] < -0.05) st.flipXOverride = true;
      }
      if (comp.autoLocomotion) {
        const want = !ent.grounded ? comp.jumpClip : (Math.abs(ent.vel[0]) > 0.1 || Math.abs(ent.vel[1]) > 0.1 ? comp.walkClip : comp.idleClip);
        if (want && want !== st.clip && sheet.clips?.some((c) => c.name === want)) {
          st.clip = want;
          st.frameIndex = 0;
          st.elapsedS = 0;
          st.playing = true;
        }
      }
      const clip = sheet.clips?.find((c) => c.name === st.clip) || sheet.clips?.[0];
      if (!clip || !clip.frames?.length) continue;
      if (st.playing) {
        const dur = 1 / Math.max(0.001, clip.fps || 8);
        st.elapsedS += dt * Math.max(0, st.speed * (comp.speed ?? 1));
        while (st.elapsedS + 1e-6 >= dur) {
          st.elapsedS = Math.max(0, st.elapsedS - dur);
          if (st.frameIndex + 1 < clip.frames.length) {
            st.frameIndex += 1;
          } else if (st.looped && clip.loop !== false) {
            st.frameIndex = 0;
          } else {
            st.frameIndex = clip.frames.length - 1;
            st.elapsedS = 0;
            st.playing = false;
            break;
          }
          for (const ev of clip.events || []) {
            if (ev.frame === st.frameIndex) this.emitEvent(ev.event, ent.id, null, { frame: ev.frame, ...(ev.data || {}) });
          }
        }
      }
      st.sheetFrame = clip.frames[st.frameIndex] ?? 0;
      st.uvRect = this._sheetUvRect(sheet, st.sheetFrame);
    }
  }

  queueSceneTransition(scenePath, fadeS = 0.25) {
    const norm = String(scenePath || "").trim().replace(/\\/g, "/");
    if (!norm || norm.includes("..") || !(this.bundle.scenes || {})[norm]) return false;
    this.pendingSceneTransition = { scenePath: norm, fadeS: Math.max(0, fadeS || 0) };
    return true;
  }

  _applyPendingSceneTransition() {
    if (!this.pendingSceneTransition) return false;
    const { scenePath } = this.pendingSceneTransition;
    this.pendingSceneTransition = null;
    const nextScene = (this.bundle.scenes || {})[scenePath];
    if (!nextScene) return false;
    const carried = new Map();
    for (const ent of this.entities) {
      if (ent.alive && ent.persistent) carried.set(ent.id, ent);
    }
    this.scene = nextScene;
    this.activeScenePath = scenePath;
    this.is3d = (nextScene.meta?.space || "3d") === "3d";
    this.sceneGeneration += 1;
    this.loadedSubScenes = {};
    this.entities = [];
    this.entityMap = new Map();
    this.tilemapSolids = [];
    this.goalsTotal = 0;
    for (const raw of nextScene.entities || []) {
      const prev = carried.get(raw.id);
      const ent = {
        ...raw,
        tags: [...(raw.tags || [])],
        pos: [...(raw.transform?.position || [0, 0, 0])],
        prevPos: [...(raw.transform?.position || [0, 0, 0])],
        rot: [...(raw.transform?.rotation || [0, 0, 0, 1])],
        scale: [...(raw.transform?.scale || [1, 1, 1])],
        vel: [0, 0, 0],
        grounded: false,
        alive: true,
        visible: true,
        colliderEnabled: Boolean(raw.components?.collider),
        isSensor: Boolean(raw.components?.collider?.isTrigger),
        collisionLayer: (raw.components?.collider?.collisionLayer ?? 1) >>> 0,
        collisionMask: (raw.components?.collider?.collisionMask ?? 0xffffffff) >>> 0,
        scriptState: prev ? prev.scriptState : {},
        persistent: Boolean(raw.persistent || prev?.persistent),
        spriteAnimState: this._initSpriteAnimState(raw.components?.spriteAnimator),
        statsState: this._initStatsState(raw.components?.stats),
        combatState: (raw.components?.hitbox || raw.components?.hurtbox) ? { iFrameTimerS: 0, hitDedupe: new Set() } : null,
        inventoryState: this._initInventoryState(raw.components?.inventory),
        vehicleState: this._initVehicleState(raw.components?.vehicle),
        destructibleState: this._initDestructibleState(raw.components?.destructible),
        coyoteTimerS: 0,
        jumpBufferTimerS: 0,
        animParams: {},
        animState: raw.components?.animator?.clip || "idle",
        ikTargets: {},
      };
      if (ent.components?.goal) this.goalsTotal += 1;
      if (ent.components?.tilemap) this._buildTilemapSolids(ent);
      this.entities.push(ent);
      this.entityMap.set(ent.id, ent);
    }
    for (const [cid, cent] of carried) {
      if (!this.entityMap.has(cid)) {
        this.entities.push(cent);
        this.entityMap.set(cid, cent);
      }
    }
    this.controllers = this.entities.filter((e) => e.components?.controller);
    this.emitEvent("scene-loaded", "world", null, { scene: scenePath, generation: this.sceneGeneration });
    return true;
  }

  loadSubScene(subScenePath, prefix) {
    const pfx = String(prefix || "").trim();
    if (!pfx || pfx.includes("::")) return -1;
    if (this.loadedSubScenes[pfx]) return 0;
    const norm = String(subScenePath || "").trim().replace(/\\/g, "/");
    const doc = (this.bundle.scenes || {})[norm];
    if (!doc) return -1;
    let added = 0;
    for (const raw of doc.entities || []) {
      const nid = `${pfx}::${raw.id}`;
      if (this.entityMap.has(nid)) continue;
      const ent = {
        ...raw,
        id: nid,
        tags: [...(raw.tags || [])],
        pos: [...(raw.transform?.position || [0, 0, 0])],
        prevPos: [...(raw.transform?.position || [0, 0, 0])],
        rot: [...(raw.transform?.rotation || [0, 0, 0, 1])],
        scale: [...(raw.transform?.scale || [1, 1, 1])],
        vel: [0, 0, 0],
        grounded: false,
        alive: true,
        visible: true,
        colliderEnabled: Boolean(raw.components?.collider),
        isSensor: Boolean(raw.components?.collider?.isTrigger),
        collisionLayer: (raw.components?.collider?.collisionLayer ?? 1) >>> 0,
        collisionMask: (raw.components?.collider?.collisionMask ?? 0xffffffff) >>> 0,
        scriptState: (seedEntityState && seedEntityState[raw.id])
          ? JSON.parse(JSON.stringify(seedEntityState[raw.id]))
          : {},
        persistent: Boolean(raw.persistent),
        spriteAnimState: this._initSpriteAnimState(raw.components?.spriteAnimator),
        statsState: this._initStatsState(raw.components?.stats),
        combatState: (raw.components?.hitbox || raw.components?.hurtbox) ? { iFrameTimerS: 0, hitDedupe: new Set() } : null,
        inventoryState: this._initInventoryState(raw.components?.inventory),
        vehicleState: this._initVehicleState(raw.components?.vehicle),
        destructibleState: this._initDestructibleState(raw.components?.destructible),
        coyoteTimerS: 0,
        jumpBufferTimerS: 0,
        animParams: {},
        animState: raw.components?.animator?.clip || "idle",
        ikTargets: {},
      };
      this.entities.push(ent);
      this.entityMap.set(nid, ent);
      added += 1;
    }
    this.loadedSubScenes[pfx] = norm;
    this.emitEvent("subscene-loaded", "world", null, { prefix: pfx, scene: norm, count: added });
    return added;
  }

  unloadSubScene(prefix) {
    const needle = `${String(prefix || "").trim()}::`;
    const before = this.entities.length;
    this.entities = this.entities.filter((e) => {
      if (e.id.startsWith(needle)) {
        this.entityMap.delete(e.id);
        return false;
      }
      return true;
    });
    delete this.loadedSubScenes[prefix];
    const removed = before - this.entities.length;
    if (removed > 0) this.emitEvent("subscene-unloaded", "world", null, { prefix, count: removed });
    return removed;
  }

  _evaluateStreamVolumes() {
    const player = this.controllers.find((e) => e.alive);
    if (!player) return;
    for (const ent of this.entities) {
      const sv = ent.components?.streamVolume;
      if (!ent.alive || !sv || !sv.enabled || !sv.autoStream) continue;
      const dx = player.pos[0] - ent.pos[0];
      const dy = player.pos[1] - ent.pos[1];
      const dz = player.pos[2] - ent.pos[2];
      const d = Math.hypot(dx, dy, dz);
      const loaded = Boolean(this.loadedSubScenes[sv.prefix]);
      if (!loaded && d <= (sv.loadRadius ?? 20)) this.loadSubScene(sv.subScene, sv.prefix);
      else if (loaded && d > (sv.unloadRadius ?? 30)) this.unloadSubScene(sv.prefix);
    }
  }

  _evaluateActionTriggers(dt) {
    this.inputJustTriggered.clear();
    const triggers = this.scene.meta?.input?.actionTriggers;
    if (!triggers) { this.inputTriggered.clear(); return; }
    for (const [action, trig] of Object.entries(triggers)) {
      const held = this.input.actions.has(action);
      const pressed = held && !this.input.prevActions.has(action);
      const was = this.inputTriggered.has(action);
      let active = false;
      if (trig.kind === "press") active = pressed;
      else if (trig.kind === "hold") {
        const ticks = held ? (this.inputHoldTicks[action] || 0) + 1 : 0;
        this.inputHoldTicks[action] = ticks;
        active = ticks > 0 && ticks * dt + 1e-6 >= (trig.holdS ?? 0.35);
      } else if (trig.kind === "double-tap" || trig.kind === "doubleTap") {
        const winTicks = Math.ceil((trig.windowS ?? 0.3) / Math.max(1e-4, dt));
        if (pressed) {
          const prev = this.inputLastPressTick[action];
          if (prev !== undefined && this.tick - prev <= winTicks) { delete this.inputLastPressTick[action]; active = true; }
          else this.inputLastPressTick[action] = this.tick;
        }
      } else if (trig.kind === "chord") {
        active = held && Boolean(trig.chordWith && this.input.actions.has(trig.chordWith));
      }
      if (active) {
        this.inputTriggered.add(action);
        if (!was) this.inputJustTriggered.add(action);
      } else this.inputTriggered.delete(action);
    }
  }

  queueRumble(lowFreq, highFreq, durationMs) {
    if (durationMs > 0 && (lowFreq > 0 || highFreq > 0)) {
      this.rumbleQueue.push({
        lowFreq: Math.max(0, Math.min(1, lowFreq || 0)),
        highFreq: Math.max(0, Math.min(1, highFreq || 0)),
        durationMs: Math.max(0, durationMs | 0),
      });
    }
  }

  drainRumbleCommands() {
    const out = this.rumbleQueue;
    this.rumbleQueue = [];
    return out;
  }

  setInputBinding(action, keys) {
    if (!action || !Array.isArray(keys) || !keys.length) return false;
    this.inputRebindOverrides[String(action)] = keys.map(String);
    return true;
  }

  getInputBindings() { return { ...this.inputRebindOverrides }; }
  resetInputBindings() { this.inputRebindOverrides = {}; }

  resolveEntityMaterial(ent) {
    const mc = ent?.components?.mesh;
    if (!mc) return null;
    const tpl = mc.material ? (this.bundle.materials || {})[mc.material] : null;
    if (!tpl) return mc;
    return {
      ...tpl,
      ...mc,
      color: mc.color || tpl.baseColor,
      metallic: mc.metallic ?? tpl.metallic,
      roughness: mc.roughness ?? tpl.roughness,
      emissive: mc.emissive || tpl.emissive,
      emissiveStrength: mc.emissiveStrength ?? tpl.emissiveStrength,
    };
  }

  dispatchUiClick(nodeId, action) {
    this.emitEvent("ui-click", "ui", null, { nodeId, action: action || null });
    if (action === "ui-dialogue-advance") {
      this.dialogueAdvance();
      this._flushEvents();
      return { handled: true };
    }
    if (action === "ui-dialogue-close") {
      this.dialogueStop();
      this._flushEvents();
      return { handled: true };
    }
    if (action && action.startsWith("ui-dialogue-choose:")) {
      const idx = Number(action.slice("ui-dialogue-choose:".length));
      if (Number.isInteger(idx) && idx >= 0) this.dialogueChoose(idx);
      this._flushEvents();
      return { handled: true };
    }
    if (action && action.startsWith("ui-scene-load:")) {
      this.queueSceneTransition(action.slice("ui-scene-load:".length), 0.25);
      this._flushEvents();
      return { handled: true };
    }
    if (action && action.startsWith("ui-input-rebind:")) {
      this.pendingRebindAction = action.slice("ui-input-rebind:".length).trim() || null;
      this._flushEvents();
      return { handled: true };
    }
    if (action === "ui-input-rebind-reset") {
      this.resetInputBindings();
      this.pendingRebindAction = null;
      this._flushEvents();
      return { handled: true };
    }
    if (action === "ui-reset") {
      this.reset();
      return { handled: true, reset: true };
    }
    if (action === "ui-pause" || action === "ui-toggle-pause") {
      this.paused = !this.paused;
      return { handled: true, paused: this.paused };
    }
    if (action && action.startsWith("ui-net-")) {
      if (action === "ui-net-host") {
        this.netLobby.mode = "hosting";
        this.netLobby.addr = "0.0.0.0:7800";
        this.netLobby.ready = true;
        this.netLobby.spectators = 0;
        this.netLobby.players = [{ slotId: 0, playerIndex: 0, name: "Host", ready: true }];
      } else if (action.startsWith("ui-net-join:")) {
        const rawAddr = action.slice("ui-net-join:".length).trim();
        if (rawAddr.startsWith("spectator:")) {
          const target = rawAddr.slice("spectator:".length).trim();
          this.netLobby.mode = "spectating";
          this.netLobby.addr = target || null;
          this.netLobby.ready = true;
          this.netLobby.spectators += 1;
        } else if (rawAddr) {
          this.netLobby.mode = "joined";
          this.netLobby.addr = rawAddr;
          this.netLobby.ready = false;
          if (this.netLobby.players.length === 0) {
            this.netLobby.players.push({ slotId: 1, playerIndex: 1, name: "Guest", ready: false });
          }
        }
      } else if (action === "ui-net-ready") {
        if (this.netLobby.mode !== "offline") {
          this.netLobby.ready = !this.netLobby.ready;
          if (this.netLobby.players.length > 0) {
            this.netLobby.players[this.netLobby.players.length - 1].ready = this.netLobby.ready;
          }
        }
      } else if (action === "ui-net-leave") {
        this.netLobby.mode = "offline";
        this.netLobby.addr = null;
        this.netLobby.ready = false;
        this.netLobby.spectators = 0;
        this.netLobby.players = [];
      }
      this._flushEvents();
      return { handled: true };
    }
    if (action === "ui-open-graphics-settings") {
      this.builtinOverlayOpen = true;
      this._flushEvents();
      return { handled: true, overlayOpen: true };
    }
    if (action === "ui-close-graphics-settings") {
      this.builtinOverlayOpen = false;
      this._flushEvents();
      return { handled: true, overlayOpen: false };
    }
    if (action && action.startsWith("ui-graphics-")) {
      if (action.startsWith("ui-graphics-render-res:")) {
        const spec = action.slice("ui-graphics-render-res:".length);
        if (spec === "auto") {
          this.graphicsState.renderWidth = null;
          this.graphicsState.renderHeight = null;
        } else if (spec.includes("x")) {
          const [rw, rh] = spec.split("x").map(Number);
          if (Number.isFinite(rw) && Number.isFinite(rh)) {
            this.graphicsState.renderWidth = rw;
            this.graphicsState.renderHeight = rh;
          }
        }
      } else if (action.startsWith("ui-graphics-window-mode:")) {
        this.graphicsState.windowMode = action.slice("ui-graphics-window-mode:".length);
      }
      this._flushEvents();
      return { handled: true };
    }
    if (action) {
      this.emitEvent(action, "ui", null, { nodeId });
    }
    this._flushEvents();
    return { handled: true };
  }

  dispatchUiValueChange(nodeId, action, value) {
    this.uiOverrides.values[nodeId] = value;
    if (action) {
      this.emitEvent(action, "ui", null, { nodeId, value });
      this._flushEvents();
    }
  }

  uiBindings() {
    const out = {
      tick: String(this.tick),
      tickRate: String(this.tickRate),
      goalsReached: String(this.goalsReachedIds.size),
      goalsTotal: String(this.goalsTotal),
      "graphics.windowMode": this.graphicsState.windowMode,
      "graphics.renderResolution": this.graphicsState.renderWidth && this.graphicsState.renderHeight
        ? `${this.graphicsState.renderWidth}x${this.graphicsState.renderHeight}`
        : "Auto",
      "net.mode": this.netLobby.mode,
      "net.addr": this.netLobby.addr || "",
      "net.ready": String(this.netLobby.ready),
      "net.players": String(this.netLobby.players.length),
      "net.spectators": String(this.netLobby.spectators),
      "net.room": this.netLobby.roomCode || "",
    };
    if (this.activeMusicState) {
      out["audio.musicState"] = this.activeMusicState;
    }
    out["dialogue.active"] = String(Boolean(this.dialogueState.activeDialogue));
    out["dialogue.nodeId"] = this.dialogueState.activeNode || "";
    for (const [k, v] of Object.entries(this.dialogueState.flags)) {
      out[`quest.${k}`] = String(v);
    }
    for (const [k, v] of Object.entries(this.dialogueState.counters)) {
      out[`counter.${k}`] = String(v);
    }
    out["scene.active"] = this.activeScenePath || "";
    out["input.rebinding"] = this.pendingRebindAction || "";
    for (const [k, v] of Object.entries(this.inputRebindOverrides || {})) {
      out[`input.bind.${k}`] = v.join(",");
    }
    const statsOwner = this._primaryStatsOwner();
    if (statsOwner) {
      const st = this.entityMap.get(statsOwner)?.statsState;
      if (st) {
        out["stats.hp"] = String(Math.round(st.hp));
        out["stats.maxHp"] = String(Math.round(st.maxHp));
        out["stats.stamina"] = String(Math.round(st.stamina));
        out["stats.maxStamina"] = String(Math.round(st.maxStamina));
        out["stats.mana"] = String(Math.round(st.mana));
        out["stats.maxMana"] = String(Math.round(st.maxMana));
        out["stats.team"] = st.team;
      }
    }
    const invOwner = this._primaryInventoryOwner();
    if (invOwner) {
      const inv = this.entityMap.get(invOwner)?.inventoryState;
      if (inv) {
        out["inventory.count"] = String(inv.items.reduce((a, b) => a + b.count, 0));
        out["inventory.slots"] = String(inv.items.length);
        for (const s of inv.items) out[`inventory.item.${s.item}`] = String(this.inventoryCount(invOwner, s.item));
        for (const [sl, id] of Object.entries(inv.equipped)) out[`inventory.equipped.${sl}`] = id;
      }
    }
    for (const ent of this.entities) {
      for (const [k, v] of Object.entries(ent.scriptState || {})) {
        out[`state.${ent.id}.${k}`] = String(v);
      }
    }
    return out;
  }

  _stepSequences(dt) {
    const seqs = this.bundle.sequences || {};
    for (const ent of this.entities) {
      const sc = ent.components?.sequencer;
      if (!ent.alive || !sc || !ent.sequencePlaying) continue;
      const doc = seqs[sc.sequence];
      if (!doc || !doc.durationS) continue;
      const prevPos = [...ent.pos];
      ent.sequenceTime += dt * (ent.sequenceSpeed || 1);
      if (ent.sequenceTime >= doc.durationS) {
        ent.sequenceTime = ent.sequenceLoop ? ent.sequenceTime % doc.durationS : doc.durationS;
        if (!ent.sequenceLoop) ent.sequencePlaying = false;
      }
      for (const tr of doc.tracks || []) {
        const tgt = this.entityMap.get(tr.targetEntity || ent.id);
        if (!tgt) continue;
        const val = sampleTrack(tr, ent.sequenceTime);
        if (val == null) continue;
        if (tr.property === "position" && Array.isArray(val)) tgt.pos = [...val];
        else if (tr.property === "rotation" && Array.isArray(val)) tgt.rot = normalizeQuat(val);
        else if (tr.property === "scale" && Array.isArray(val)) tgt.scale = [...val];
        else if (tr.property === "splineProgress" && typeof val === "number" && tr.splineEntity) {
          const spEnt = this.entityMap.get(tr.splineEntity);
          const sp = spEnt?.components?.spline;
          if (sp && Array.isArray(sp.points) && sp.points.length >= 2) {
            const n = sp.points.length;
            const u = sp.closed ? (((val % 1) + 1) % 1) : Math.max(0, Math.min(1, val));
            const f = u * (sp.closed ? n : n - 1);
            const i0 = Math.floor(f) % n;
            const i1 = sp.closed ? (i0 + 1) % n : Math.min(i0 + 1, n - 1);
            const a = f - Math.floor(f);
            const p0 = sp.points[i0], p1 = sp.points[i1];
            const off = sp.worldSpace ? [0, 0, 0] : spEnt.pos;
            tgt.pos = [off[0] + p0[0] + (p1[0] - p0[0]) * a, off[1] + p0[1] + (p1[1] - p0[1]) * a, off[2] + p0[2] + (p1[2] - p0[2]) * a];
          }
        }
      }
      const dx = ent.pos[0] - prevPos[0];
      const dy = ent.pos[1] - prevPos[1];
      const dz = ent.pos[2] - prevPos[2];
      if (Math.hypot(dx, dy, dz) > 1e-6) {
        const platBox = aabbFromEntity({ ...ent, pos: prevPos }, this.is3d);
        if (platBox) {
          for (const p of this.controllers) {
            const pBox = aabbFromEntity(p, this.is3d);
            if (pBox && Math.abs(pBox.minY - platBox.maxY) < 0.15 &&
                pBox.maxX > platBox.minX && pBox.minX < platBox.maxX &&
                (!this.is3d || (pBox.maxZ > platBox.minZ && pBox.minZ < platBox.maxZ))) {
              p.pos[0] += dx; p.pos[1] += dy; p.pos[2] += dz;
            }
          }
        }
      }
    }
  }

  _collectSolidBoxes(ignoreId) {
    const out = [...this.tilemapSolids];
    for (const ent of this.entities) {
      if (!ent.alive || ent.id === ignoreId || !ent.colliderEnabled || ent.isSensor) continue;
      const box = aabbFromEntity(ent, this.is3d);
      if (box) out.push(box);
    }
    return out;
  }

  _moveAndSlide(ent, dx, dy, dz) {
    const solids = this._collectSolidBoxes(ent.id);
    const col = ent.components?.collider;
    const he = colliderHalfExtents(col, ent.scale, this.is3d) || [0.4, 0.8, 0.4];
    const c = col?.center || [0, 0, 0];
    const makeBox = (px, py, pz) => ({
      minX: px + c[0] - he[0], maxX: px + c[0] + he[0],
      minY: py + c[1] - he[1], maxY: py + c[1] + he[1],
      minZ: pz + (this.is3d ? c[2] : 0) - he[2], maxZ: pz + (this.is3d ? c[2] : 0) + he[2],
    });

    // X axis
    if (dx !== 0) {
      let nx = ent.pos[0] + dx;
      const test = makeBox(nx, ent.pos[1], ent.pos[2]);
      for (const s of solids) {
        if (aabbOverlap(test, s, this.is3d)) {
          nx = dx > 0 ? s.minX - he[0] - c[0] : s.maxX + he[0] - c[0];
          test.minX = nx + c[0] - he[0];
          test.maxX = nx + c[0] + he[0];
        }
      }
      ent.pos[0] = nx;
    }

    // Z axis (3D only)
    if (this.is3d && dz !== 0) {
      let nz = ent.pos[2] + dz;
      const test = makeBox(ent.pos[0], ent.pos[1], nz);
      for (const s of solids) {
        if (aabbOverlap(test, s, this.is3d)) {
          nz = dz > 0 ? s.minZ - he[2] - c[2] : s.maxZ + he[2] - c[2];
          test.minZ = nz + c[2] - he[2];
          test.maxZ = nz + c[2] + he[2];
        }
      }
      ent.pos[2] = nz;
    }

    // Y axis
    let grounded = false;
    let ny = ent.pos[1] + dy;
    const testY = makeBox(ent.pos[0], ny, ent.pos[2]);
    for (const s of solids) {
      if (aabbOverlap(testY, s, this.is3d)) {
        if (dy <= 0) {
          ny = s.maxY + he[1] - c[1];
          grounded = true;
          ent.vel[1] = 0;
        } else {
          ny = s.minY - he[1] - c[1];
          ent.vel[1] = 0;
        }
        testY.minY = ny + c[1] - he[1];
        testY.maxY = ny + c[1] + he[1];
      }
    }
    ent.pos[1] = ny;
    // Also detect resting right on top of a solid surface.
    if (!grounded && ent.vel[1] <= 0.05) {
      const foot = makeBox(ent.pos[0], ent.pos[1] - 0.04, ent.pos[2]);
      for (const s of solids) {
        if (aabbOverlap(foot, s, this.is3d)) {
          grounded = true;
          break;
        }
      }
    }
    ent.grounded = grounded;
  }

  stepTick() {
    if (this.paused) return;
    if (this.pendingSceneTransition) this._applyPendingSceneTransition();
    const dt = this.fixedDt;
    this.tick += 1;
    this.timeS = this.tick * dt;
    this._evaluateActionTriggers(dt);
    this._stepSequences(dt);
    if (this.cameraRig.shakeTrauma > 0) {
      this.cameraRig.shakeTimeS += dt;
      this.cameraRig.shakeTrauma = Math.max(0, this.cameraRig.shakeTrauma - this.cameraRig.shakeDecayPerS * dt);
    }

    const gravMag = Math.abs(this.gravityY);
    const moveAxis = this.input.axes.move || [0, 0];
    const jumpPressed = this.input.actions.has("jump");
    const jumpEdge = jumpPressed && !this.input.prevActions.has("jump");

    for (const ent of this.controllers) {
      if (!ent.alive) continue;
      ent.prevPos = [...ent.pos];
      const ctrl = ent.components.controller;
      const kind = String(ctrl.kind || "").toLowerCase();
      const speed = ctrl.speed ?? 6.0;
      const jump = ctrl.jump ?? 7.0;
      const mx = Math.max(-1, Math.min(1, moveAxis[0] || 0));
      const my = Math.max(-1, Math.min(1, moveAxis[1] || 0));
      const coyoteMax = ctrl.coyoteTimeS ?? 0;
      const bufMax = ctrl.jumpBufferS ?? 0;
      const useFeel = coyoteMax > 0 || bufMax > 0;
      let shouldJump = ent.grounded && jumpPressed && jump > 0;
      if (useFeel) {
        ent.coyoteTimerS = ent.grounded ? coyoteMax : Math.max(0, (ent.coyoteTimerS || 0) - dt);
        ent.jumpBufferTimerS = jumpEdge ? bufMax : Math.max(0, (ent.jumpBufferTimerS || 0) - dt);
        shouldJump = jump > 0 && (ent.grounded || ent.coyoteTimerS > 0) && (ent.jumpBufferTimerS > 0 || (bufMax <= 0 && jumpPressed));
        if (shouldJump) { ent.coyoteTimerS = 0; ent.jumpBufferTimerS = 0; }
      }

      if (kind === "character3d") {
        if (shouldJump) ent.vel[1] = jump;
        else if (ent.grounded && ent.vel[1] < 0) ent.vel[1] = -0.5;
        else ent.vel[1] = Math.max(-45, ent.vel[1] - gravMag * dt);
        const dx = mx * speed * dt;
        const dz = -my * speed * dt; // +Y move axis moves toward -Z (native convention)
        this._moveAndSlide(ent, dx, ent.vel[1] * dt, dz);
        if (Math.hypot(dx, dz) > 1e-4) {
          const yaw = Math.atan2(-dx, -dz);
          ent.rot = [0, Math.sin(yaw * 0.5), 0, Math.cos(yaw * 0.5)];
        }
      } else if (kind === "character2d" || kind === "platformer2d") {
        if (shouldJump) ent.vel[1] = jump;
        else if (ent.grounded && ent.vel[1] < 0) ent.vel[1] = -0.5;
        else ent.vel[1] = Math.max(-45, ent.vel[1] - gravMag * dt);
        const dy = this.wasm && ent.vel[1] < 0 && !ent.grounded
          ? this.wasm.physics_integrate_y(ent.pos[1], ent.vel[1], -gravMag, 0) - ent.pos[1] + ent.vel[1] * dt
          : ent.vel[1] * dt;
        this._moveAndSlide(ent, mx * speed * dt, dy, 0);
      } else {
        this._moveAndSlide(ent, mx * speed * dt, my * speed * dt, 0);
      }
    }
    for (const ent of this.entities) {
      if (!ent.alive || ent.components?.controller) continue;
      const rb = ent.components?.rigidbody;
      if (!rb || String(rb.kind || "").toLowerCase() !== "dynamic" || !ent.colliderEnabled) continue;
      ent.prevPos = [...ent.pos];
      if (ent.grounded && ent.vel[1] < 0) ent.vel[1] = 0;
      else ent.vel[1] = Math.max(-45, ent.vel[1] - gravMag * dt);
      this._moveAndSlide(ent, ent.vel[0] * dt, ent.vel[1] * dt, this.is3d ? ent.vel[2] * dt : 0);
    }
    this._stepSpriteAnimators(dt);
    this._stepV32Systems(dt);
    this._evaluateStreamVolumes();

    // Script update hooks.
    for (const ent of this.entities) {
      if (ent.alive && ent.components?.script) {
        this._callScriptHook(ent, "update", [dt]);
      }
    }

    // Trigger and goal overlap detection (controllers + dynamic rigidbodies).
    const nextOverlaps = new Set();
    const actors = this.entities.filter((e) =>
      e.alive && e.colliderEnabled && (e.components?.controller || String(e.components?.rigidbody?.kind || "").toLowerCase() === "dynamic")
    );
    for (const p of actors) {
      const pBox = aabbFromEntity(p, this.is3d);
      if (!pBox) continue;
      const isController = Boolean(p.components?.controller);
      for (const other of this.entities) {
        if (!other.alive || other.id === p.id || !other.colliderEnabled) continue;
        if (!other.isSensor && !other.components?.goal) continue;
        const oBox = aabbFromEntity(other, this.is3d);
        if (!oBox) continue;
        if (aabbOverlap(pBox, oBox, this.is3d)) {
          const pairKey = `${other.id}|${p.id}`;
          nextOverlaps.add(pairKey);
          if (!this.overlaps.has(pairKey)) {
            if (other.components?.script) {
              this._callScriptHook(other, "onTrigger", [this._makeEntityHandle(p), "enter"]);
            }
            const trig = other.components?.trigger;
            if (trig?.event && (!trig.once || !other._triggerFired)) {
              other._triggerFired = true;
              this.emitEvent(trig.event, other.id, null, { by: p.id });
            }
            if (isController && other.components?.goal && !this.goalsReachedIds.has(other.components.goal.id || other.id)) {
              const gid = other.components.goal.id || other.id;
              this.goalsReachedIds.add(gid);
              this.emitEvent("goal-reached", other.id, null, { goalId: gid, by: p.id });
            }
          }
        }
      }
    }
    for (const oldKey of this.overlaps) {
      if (!nextOverlaps.has(oldKey)) {
        const [otherId, pId] = oldKey.split("|");
        const other = this.entityMap.get(otherId);
        const p = this.entityMap.get(pId);
        if (other && p && other.alive && other.components?.script) {
          this._callScriptHook(other, "onTrigger", [this._makeEntityHandle(p), "exit"]);
        }
      }
    }
    this.overlaps = nextOverlaps;
    this._flushEvents();
  }

  _findUiNode(node, id) {
    if (!node) return null;
    if (node.id === id) return node;
    for (const c of node.children || []) {
      const hit = this._findUiNode(c, id);
      if (hit) return hit;
    }
    return null;
  }

  runSelfTest(scenario, scenarioName = "selftest") {
    this.reset(scenario?.scene || null, scenario?.saveData || null, scenario?.seedState || null);
    const maxFrames = scenario?.maxFrames ?? 3600;
    const steps = scenario?.steps || [];
    const startPositions = new Map(this.entities.map((e) => [e.id, [...e.pos]]));
    const failures = [];
    const stepTypes = [];
    let executedTicks = 0;
    let stepsExecuted = 0;

    if (!(maxFrames >= 1)) {
      failures.push(`invalid maxFrames (${maxFrames}): must be >= 1`);
    }

    for (const st of steps) {
      if (!(maxFrames >= 1) || executedTicks >= maxFrames) {
        if (maxFrames >= 1) failures.push(`exceeded maxFrames (${maxFrames})`);
        break;
      }
      let stepAborted = false;
      if (Object.prototype.hasOwnProperty.call(st, "frames") && !st.axis && !st.action && !st.uiClick) {
        stepTypes.push("frames");
        const count = st.frames;
        if (!(count >= 1)) {
          failures.push("invalid frames step: frames must be >= 1");
          stepAborted = true;
        } else {
          for (let i = 0; i < count; i++) {
            if (executedTicks >= maxFrames) {
              failures.push(`exceeded maxFrames (${maxFrames}) during frames step`);
              stepAborted = true;
              break;
            }
            this.setInput([0, 0], false);
            this.stepTick();
            executedTicks += 1;
          }
        }
      } else if (st.action) {
        stepTypes.push("action");
        const count = st.frames ?? 6;
        const jump = st.action === "jump";
        if (st.action !== "jump") {
          this.input.prevActions = new Set(this.input.actions);
          this.input.actions.clear();
          this.input.actions.add(String(st.action));
        }
        for (let i = 0; i < count; i++) {
          if (executedTicks >= maxFrames) {
            failures.push(`exceeded maxFrames (${maxFrames}) during action step '${st.action}'`);
            stepAborted = true;
            break;
          }
          if (jump) {
            this.setInput([0, 0], true);
          } else {
            this.input.prevActions = new Set(this.input.actions);
            this.input.actions.add(String(st.action));
          }
          this.stepTick();
          executedTicks += 1;
        }
        this.setInput([0, 0], false);
      } else if (st.axis) {
        stepTypes.push("axis");
        const count = st.frames ?? 6;
        const move = st.axis === "move" && Array.isArray(st.value) ? [st.value[0] || 0, st.value[1] || 0] : [0, 0];
        for (let i = 0; i < count; i++) {
          if (executedTicks >= maxFrames) {
            failures.push(`exceeded maxFrames (${maxFrames}) during axis step '${st.axis}'`);
            stepAborted = true;
            break;
          }
          this.setInput(move, false);
          this.stepTick();
          executedTicks += 1;
        }
        this.setInput([0, 0], false);
      } else if (st.wait) {
        stepTypes.push("wait");
        const timeout = st.timeoutFrames ?? 600;
        if (!(timeout >= 1)) {
          failures.push(`invalid wait step '${st.wait}': timeoutFrames must be >= 1`);
          stepAborted = true;
        } else {
          const targetName = st.name ?? st.wait;
          let found = false;
          for (let i = 0; i < timeout; i++) {
            if (executedTicks >= maxFrames) {
              failures.push(`exceeded maxFrames (${maxFrames}) while waiting for '${st.wait}' (${targetName})`);
              stepAborted = true;
              break;
            }
            this.setInput([0, 0], false);
            this.stepTick();
            executedTicks += 1;
            if (st.wait === "goal" && this.goalsReachedIds.size > 0) {
              found = true;
              break;
            }
            if (this.eventLog.some((e) => e.name === targetName)) {
              found = true;
              break;
            }
          }
          if (!found && !stepAborted) {
            failures.push(`timed out waiting for '${st.wait}' (${targetName}) after ${timeout} frames`);
            stepAborted = true;
          }
        }
      } else if (st.teleport) {
        stepTypes.push("teleport");
        const ent = this.entityMap.get(String(st.teleport));
        if (!ent || !Array.isArray(st.position)) {
          failures.push(`teleport failed: unknown entity '${st.teleport}'`);
          stepAborted = true;
        } else {
          ent.pos = [Number(st.position[0]) || 0, Number(st.position[1]) || 0, Number(st.position[2]) || 0];
        }
      } else if (st.uiClick) {
        stepTypes.push("uiClick");
        const uiNode = this._findUiNode(this.scene?.ui?.root, st.uiClick);
        if (!uiNode || uiNode.visible === false || (String(uiNode.kind || "").toLowerCase() !== "button" && !uiNode.action)) {
          failures.push(`uiClick '${st.uiClick}' failed: interactive visible node not found`);
          stepAborted = true;
        } else {
          this.dispatchUiClick(uiNode.id, uiNode.action ?? null);
          const count = st.frames ?? 1;
          if (count > 0 && !this.paused) {
            for (let i = 0; i < count; i++) {
              if (executedTicks >= maxFrames) {
                failures.push(`exceeded maxFrames (${maxFrames}) during uiClick '${st.uiClick}' step`);
                stepAborted = true;
                break;
              }
              this.setInput([0, 0], false);
              this.stepTick();
              executedTicks += 1;
            }
          }
        }
      } else if (Object.prototype.hasOwnProperty.call(st, "reset")) {
        stepTypes.push("reset");
        if (st.reset) {
          this.reset(scenario?.scene || null);
        }
      } else {
        stepTypes.push("unknown");
        failures.push(`unsupported selftest step: ${JSON.stringify(st)}`);
        stepAborted = true;
      }

      if (stepAborted) break;
      stepsExecuted += 1;
    }

    const unexecutedSteps = Math.max(0, steps.length - stepsExecuted);
    if (unexecutedSteps > 0) {
      failures.push(`aborted with ${unexecutedSteps} unexecutedSteps remaining (completed ${stepsExecuted}/${steps.length})`);
    }

    let assertionsChecked = 0;
    let assertionsPassed = 0;
    const exp = scenario?.expect || {};

    if (exp.goals != null) {
      assertionsChecked += 1;
      if (this.goalsReachedIds.size < exp.goals) {
        failures.push(`expected goals >= ${exp.goals}, got ${this.goalsReachedIds.size}`);
      } else {
        assertionsPassed += 1;
      }
    }
    if (exp.maxGoals != null) {
      assertionsChecked += 1;
      if (this.goalsReachedIds.size > exp.maxGoals) {
        failures.push(`expected maxGoals <= ${exp.maxGoals}, got ${this.goalsReachedIds.size}`);
      } else {
        assertionsPassed += 1;
      }
    }
    const evNames = new Set(this.eventLog.map((e) => e.name));
    if (Array.isArray(exp.events)) {
      for (const reqEv of exp.events) {
        assertionsChecked += 1;
        if (!evNames.has(reqEv)) {
          failures.push(`missing expected event '${reqEv}' (seen: ${[...evNames].join(", ")})`);
        } else {
          assertionsPassed += 1;
        }
      }
    }
    let nonfinite = 0;
    for (const e of this.entities) {
      for (const v of [...e.pos, ...e.rot, ...e.scale]) {
        if (!Number.isFinite(v)) nonfinite += 1;
      }
    }
    if (exp.maxNonfinite != null) {
      assertionsChecked += 1;
      if (nonfinite > exp.maxNonfinite) {
        failures.push(`nonfinite values ${nonfinite} > ${exp.maxNonfinite}`);
      } else {
        assertionsPassed += 1;
      }
    } else if (nonfinite > 0) {
      failures.push(`nonfinite values ${nonfinite} > 0`);
    }
    if (exp.maxScriptErrors != null) {
      assertionsChecked += 1;
      if (this.scriptErrors.length > exp.maxScriptErrors) {
        failures.push(`scriptErrors ${this.scriptErrors.length} > ${exp.maxScriptErrors}: ${this.scriptErrors.join("; ")}`);
      } else {
        assertionsPassed += 1;
      }
    } else if (this.scriptErrors.length > 0) {
      failures.push(`scriptErrors ${this.scriptErrors.length} > 0: ${this.scriptErrors.join("; ")}`);
    }
    if (exp.scriptState && typeof exp.scriptState === "object") {
      for (const [entId, expectedFields] of Object.entries(exp.scriptState)) {
        const ent = this.entityMap.get(entId);
        const entries = Object.entries(expectedFields || {});
        if (!ent) {
          assertionsChecked += Math.max(1, entries.length);
          failures.push(`missing entity '${entId}' for scriptState assertion`);
          continue;
        }
        for (const [k, v] of entries) {
          assertionsChecked += 1;
          if (ent.scriptState[k] !== v) {
            failures.push(`scriptState.${entId}.${k}: expected ${JSON.stringify(v)}, got ${JSON.stringify(ent.scriptState[k])}`);
          } else {
            assertionsPassed += 1;
          }
        }
      }
    }
    if (exp.entityMoved && typeof exp.entityMoved === "object") {
      for (const [entId, minDist] of Object.entries(exp.entityMoved)) {
        assertionsChecked += 1;
        const s = startPositions.get(entId);
        const e = this.entityMap.get(entId);
        if (!s || !e) {
          failures.push(`entityMoved references unknown entity '${entId}'`);
        } else {
          const dist = Math.hypot(e.pos[0] - s[0], e.pos[1] - s[1], e.pos[2] - s[2]);
          if (dist < minDist) {
            failures.push(`entity '${entId}' moved ${dist.toFixed(3)} m (< required ${Number(minDist).toFixed(3)} m)`);
          } else {
            assertionsPassed += 1;
          }
        }
      }
    }
    if (exp.overlayOpen != null) {
      assertionsChecked += 1;
      if (this.builtinOverlayOpen !== exp.overlayOpen) {
        failures.push(`expected overlayOpen=${exp.overlayOpen}, got ${this.builtinOverlayOpen}`);
      } else {
        assertionsPassed += 1;
      }
    }
    if (exp.paused != null) {
      assertionsChecked += 1;
      if (this.paused !== exp.paused) {
        failures.push(`expected paused=${exp.paused}, got ${this.paused}`);
      } else {
        assertionsPassed += 1;
      }
    }
    if (exp.spriteAnimClip && typeof exp.spriteAnimClip === "object") {
      for (const [entId, expectedClip] of Object.entries(exp.spriteAnimClip)) {
        assertionsChecked += 1;
        const actual = this.entityMap.get(entId)?.spriteAnimState?.clip ?? null;
        if (actual !== expectedClip) {
          failures.push(`spriteAnimClip['${entId}'] expected '${expectedClip}', got ${JSON.stringify(actual)}`);
        } else {
          assertionsPassed += 1;
        }
      }
    }
    if (exp.entityVisible && typeof exp.entityVisible === "object") {
      for (const [entId, expectedVis] of Object.entries(exp.entityVisible)) {
        assertionsChecked += 1;
        const ent = this.entityMap.get(entId);
        if (!ent) {
          failures.push(`entityVisible references unknown entity '${entId}'`);
        } else if (Boolean(ent.visible) !== Boolean(expectedVis)) {
          failures.push(`entityVisible['${entId}'] expected ${expectedVis}, got ${ent.visible}`);
        } else {
          assertionsPassed += 1;
        }
      }
    }
    if (exp.uiTextContains || exp.uiVisible || exp.uiImageAsset) {
      const uiRoot = this.scene?.ui?.root;
      const mergedStrings = { ...(this.scene?.meta?.strings || {}) };
      const bindings = this.uiBindings();
      for (const [nodeId, needle] of Object.entries(exp.uiTextContains || {})) {
        assertionsChecked += 1;
        const node = this._findUiNode(uiRoot, nodeId);
        if (!node) {
          failures.push(`uiTextContains references unknown UI node '${nodeId}'`);
        } else {
          const actual = resolveUiText(node, mergedStrings, bindings);
          if (!actual.includes(String(needle))) {
            failures.push(`uiTextContains['${nodeId}'] expected '${needle}', got '${actual}'`);
          } else {
            assertionsPassed += 1;
          }
        }
      }
      for (const [nodeId, expectedVis] of Object.entries(exp.uiVisible || {})) {
        assertionsChecked += 1;
        const node = this._findUiNode(uiRoot, nodeId);
        if (!node) {
          failures.push(`uiVisible references unknown UI node '${nodeId}'`);
        } else {
          const actualVis = node.visible !== false;
          if (actualVis !== Boolean(expectedVis)) {
            failures.push(`uiVisible['${nodeId}'] expected ${expectedVis}, got ${actualVis}`);
          } else {
            assertionsPassed += 1;
          }
        }
      }
      for (const [nodeId, expectedImg] of Object.entries(exp.uiImageAsset || {})) {
        assertionsChecked += 1;
        const node = this._findUiNode(uiRoot, nodeId);
        if (!node) {
          failures.push(`uiImageAsset references unknown UI node '${nodeId}'`);
        } else if ((node.imageAsset ?? null) !== (expectedImg ?? null)) {
          failures.push(`uiImageAsset['${nodeId}'] expected ${JSON.stringify(expectedImg)}, got ${JSON.stringify(node.imageAsset ?? null)}`);
        } else {
          assertionsPassed += 1;
        }
      }
    }

    if (assertionsChecked === 0) {
      failures.push("scenario checked 0 explicit assertions (empty expect is rejected)");
    }

    return {
      name: scenarioName,
      ok: failures.length === 0,
      physicsTier: this.physicsTier,
      ticks: this.tick,
      executedTicks,
      stepsExecuted,
      totalSteps: steps.length,
      unexecutedSteps,
      stepTypes,
      assertionsChecked,
      assertionsPassed,
      goalsReached: this.goalsReachedIds.size,
      events: [...evNames],
      scriptErrors: [...this.scriptErrors],
      failures,
    };
  }
}
