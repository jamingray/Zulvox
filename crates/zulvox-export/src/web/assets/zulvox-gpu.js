// WebGPU + WebGL2 + Canvas2D PBR renderer backends for Zulvox Web exports (v2.1.0).
// Pure ESM: safe to import from Node.js selftest harnesses (no DOM access at module load).

import {
  mat4Invert,
  mat4LookAt,
  mat4Mul,
  mat4NormalMat4,
  mat4OrthoWebGl2,
  mat4OrthoWebGpu,
  mat4PerspectiveWebGl2,
  mat4PerspectiveWebGpu,
  mat4TRS,
  parseHexColorLinear,
} from "./zulvox-meshes.js";

export const GLSL_SHADOW_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
uniform mat4 u_light_vp;
uniform mat4 u_model;
void main() {
  gl_Position = u_light_vp * u_model * vec4(a_pos, 1.0);
}
`;

export const GLSL_SHADOW_FRAG = `#version 300 es
precision highp float;
void main() {}
`;

export const GLSL_SKY_VERT = `#version 300 es
precision highp float;
out vec2 v_ndc;
void main() {
  vec2 verts[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vec2 p = verts[gl_VertexID];
  v_ndc = p;
  gl_Position = vec4(p, 0.9999, 1.0);
}
`;

export const GLSL_SKY_FRAG = `#version 300 es
precision highp float;
in vec2 v_ndc;
uniform mat4 u_inv_vp;
uniform vec4 u_camera_pos;
uniform vec4 u_sky_top;
uniform vec4 u_horizon;
uniform vec4 u_ground;
uniform vec4 u_sun_dir;
out vec4 frag_color;
void main() {
  vec4 far_clip = vec4(v_ndc, 1.0, 1.0);
  vec4 world_far = u_inv_vp * far_clip;
  vec3 dir = normalize(world_far.xyz / max(abs(world_far.w), 0.0001) - u_camera_pos.xyz);
  float up_t = smoothstep(0.0, 0.65, max(dir.y, 0.0));
  float down_t = smoothstep(0.0, 0.45, max(-dir.y, 0.0));
  vec3 col = mix(u_horizon.rgb, u_sky_top.rgb, up_t);
  col = mix(col, u_ground.rgb, down_t);
  float sun_d = max(dot(dir, normalize(u_sun_dir.xyz)), 0.0);
  float sun_glow = pow(sun_d, 64.0) * 0.45 * u_sky_top.w;
  float sun_disc = smoothstep(0.9985, 0.9996, sun_d) * 3.0 * u_sky_top.w;
  col += vec3(1.0, 0.95, 0.85) * (sun_glow + sun_disc);
  vec3 mapped = clamp((col * (2.51 * col + vec3(0.03))) / (col * (2.43 * col + vec3(0.59)) + vec3(0.14)), vec3(0.0), vec3(1.0));
  frag_color = vec4(pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2)), 1.0);
}
`;

export const GLSL_PBR_VERT = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
uniform mat4 u_view_proj;
uniform mat4 u_light_vp;
uniform mat4 u_model;
uniform mat4 u_normal_mat;
out vec3 v_world_pos;
out vec3 v_world_normal;
out vec2 v_uv;
out vec4 v_light_clip;
void main() {
  vec4 wp = u_model * vec4(a_pos, 1.0);
  v_world_pos = wp.xyz;
  v_world_normal = normalize((u_normal_mat * vec4(a_normal, 0.0)).xyz);
  v_uv = a_uv;
  v_light_clip = u_light_vp * wp;
  gl_Position = u_view_proj * wp;
}
`;

export const GLSL_PBR_FRAG = `#version 300 es
precision highp float;
precision highp sampler2D;
precision highp sampler2DShadow;
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec2 v_uv;
in vec4 v_light_clip;
uniform vec4 u_camera_pos;
uniform vec4 u_ambient_color;
uniform vec4 u_sky_color;
uniform vec4 u_horizon_color;
uniform vec4 u_fog_color_density;
uniform vec4 u_shadow_params;
uniform vec4 u_light_count_time;
uniform vec4 u_light_pos_kind[8];
uniform vec4 u_light_dir_range[8];
uniform vec4 u_light_color_int[8];
uniform vec4 u_base_color;
uniform vec4 u_pbr_flags;
uniform vec4 u_emissive_factor;
uniform sampler2D u_albedo_tex;
uniform sampler2DShadow u_shadow_tex;
out vec4 frag_color;
const float PI = 3.14159265359;

float dist_ggx(float ndoth, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 0.0001);
}
float geom_schlick(float ndotx, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return ndotx / max(ndotx * (1.0 - k) + k, 0.0001);
}
vec3 fresnel_schlick(float ct, vec3 f0) {
  float t = clamp(1.0 - ct, 0.0, 1.0);
  float t2 = t * t;
  return f0 + (vec3(1.0) - f0) * (t2 * t2 * t);
}
vec3 aces(vec3 c) {
  c = max(c, vec3(0.0));
  return clamp((c * (2.51 * c + vec3(0.03))) / (c * (2.43 * c + vec3(0.59)) + vec3(0.14)), vec3(0.0), vec3(1.0));
}
float sample_shadow(vec4 lc, float ndotl) {
  if (u_shadow_params.x < 0.5 || u_emissive_factor.w < 0.5) return 1.0;
  float inv_w = 1.0 / max(abs(lc.w), 0.0001);
  vec3 ndc = lc.xyz * inv_w;
  vec2 uv = ndc.xy * 0.5 + 0.5;
  float z = ndc.z * 0.5 + 0.5;
  if (lc.w <= 0.0 || uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || z < 0.0 || z > 1.0) return 1.0;
  float bias = u_shadow_params.y * (1.0 + 1.5 * (1.0 - clamp(ndotl, 0.0, 1.0)));
  float cmp_z = clamp(z - bias, 0.0, 1.0);
  float texel_step = u_shadow_params.z;
  float sum = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 suv = clamp(uv + vec2(float(x), float(y)) * texel_step, vec2(0.001), vec2(0.999));
      sum += texture(u_shadow_tex, vec3(suv, cmp_z));
    }
  }
  return mix(1.0, sum / 9.0, clamp(u_shadow_params.w, 0.0, 1.0));
}
void main() {
  vec4 ts = texture(u_albedo_tex, v_uv);
  vec4 tl = u_pbr_flags.w > 0.5 ? vec4(pow(max(ts.rgb, vec3(0.0)), vec3(2.2)), ts.a) : vec4(1.0);
  vec3 albedo = u_base_color.rgb * tl.rgb;
  float alpha = u_base_color.a * tl.a;
  if (u_pbr_flags.z > 0.5) {
    frag_color = vec4(pow(max(albedo, vec3(0.0)), vec3(1.0 / 2.2)), alpha);
    return;
  }
  vec3 n = normalize(v_world_normal);
  vec3 v = normalize(u_camera_pos.xyz - v_world_pos);
  float ndotv = max(dot(n, v), 0.001);
  float metallic = clamp(u_pbr_flags.x, 0.0, 1.0);
  float roughness = clamp(u_pbr_flags.y, 0.05, 1.0);
  vec3 f0 = mix(vec3(0.04), albedo, metallic);
  vec3 first_l = normalize(-u_light_dir_range[0].xyz);
  float vis0 = sample_shadow(v_light_clip, max(dot(n, first_l), 0.0));
  int count = int(clamp(u_light_count_time.x, 0.0, 8.0));
  vec3 lo = vec3(0.0);
  for (int i = 0; i < 8; i++) {
    if (i >= count) break;
    float kind = u_light_pos_kind[i].w;
    vec3 l_dir = normalize(-u_light_dir_range[i].xyz);
    float atten = 1.0;
    if (kind > 0.5) {
      vec3 to_l = u_light_pos_kind[i].xyz - v_world_pos;
      float d = max(length(to_l), 0.001);
      l_dir = to_l / d;
      float rng = max(u_light_dir_range[i].w, 0.5);
      float rt = clamp(d / rng, 0.0, 1.0);
      float win = max(1.0 - rt * rt * rt * rt, 0.0);
      atten = (win * win) / (1.0 + d * d * 0.25);
    }
    float ndotl = max(dot(n, l_dir), 0.0);
    if (ndotl <= 0.0) continue;
    vec3 h = normalize(v + l_dir);
    float ndoth = max(dot(n, h), 0.0);
    float vdoth = max(dot(v, h), 0.0);
    float d = dist_ggx(ndoth, roughness);
    float g = geom_schlick(ndotv, roughness) * geom_schlick(ndotl, roughness);
    vec3 f = fresnel_schlick(vdoth, f0);
    vec3 spec = (d * g * f) / max(4.0 * ndotv * ndotl, 0.001);
    vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
    vec3 diff = kd * albedo / PI;
    vec3 rad = u_light_color_int[i].rgb * u_light_color_int[i].w * atten;
    float vis = (i == 0 && kind < 0.5) ? vis0 : 1.0;
    lo += (diff + spec) * rad * ndotl * vis;
  }
  float hemi = n.y * 0.5 + 0.5;
  vec3 env_diff = mix(u_horizon_color.rgb * 0.55, u_sky_color.rgb, hemi) * u_sky_color.w;
  vec3 r = reflect(-v, n);
  vec3 env_spec = mix(u_horizon_color.rgb * 0.45, u_sky_color.rgb * 1.4, clamp(r.y * 0.5 + 0.5, 0.0, 1.0)) * u_sky_color.w;
  vec3 f_env = fresnel_schlick(ndotv, f0);
  vec3 kd_env = (vec3(1.0) - f_env) * (1.0 - metallic);
  vec3 ambient = (u_ambient_color.rgb * u_ambient_color.w + env_diff) * kd_env * albedo;
  vec3 hdr = ambient + env_spec * f_env * (1.0 - roughness * 0.85) + lo + u_emissive_factor.rgb;
  float fog_f = clamp(1.0 - exp(-length(u_camera_pos.xyz - v_world_pos) * max(u_fog_color_density.w, 0.0)), 0.0, 1.0);
  hdr = mix(hdr, u_fog_color_density.rgb, fog_f);
  vec3 mapped = aces(hdr * max(u_horizon_color.w, 0.1));
  frag_color = vec4(pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2)), alpha);
}
`;

export function computeSplitViewports(width, height, cfg) {
  const w = Math.max(1, Math.floor(width));
  const h = Math.max(1, Math.floor(height));
  if (!cfg || !cfg.enabled || (cfg.players || 1) <= 1) {
    return [{ playerIndex: 0, x: 0, y: 0, w, h }];
  }
  const players = Math.min(4, Math.max(1, cfg.players || 1));
  const div = Math.max(0, Math.min(16, cfg.dividerWidthPx ?? 4));
  const layout = cfg.layout || "horizontal";
  const out = [];
  if (players === 2) {
    if (layout === "vertical") {
      const tw = Math.max(1, Math.floor((w - div) / 2));
      out.push({ playerIndex: 0, x: 0, y: 0, w: tw, h });
      out.push({ playerIndex: 1, x: tw + div, y: 0, w: w - tw - div, h });
    } else {
      const th = Math.max(1, Math.floor((h - div) / 2));
      out.push({ playerIndex: 0, x: 0, y: 0, w, h: th });
      out.push({ playerIndex: 1, x: 0, y: th + div, w, h: h - th - div });
    }
    return out;
  }
  const tw = Math.max(1, Math.floor((w - div) / 2));
  const th = Math.max(1, Math.floor((h - div) / 2));
  const rw = w - tw - div;
  const bh = h - th - div;
  out.push({ playerIndex: 0, x: 0, y: 0, w: tw, h: th });
  out.push({ playerIndex: 1, x: tw + div, y: 0, w: rw, h: th });
  if (players === 3) {
    out.push({ playerIndex: 2, x: 0, y: th + div, w, h: bh });
  } else {
    out.push({ playerIndex: 2, x: 0, y: th + div, w: tw, h: bh });
    out.push({ playerIndex: 3, x: tw + div, y: th + div, w: rw, h: bh });
  }
  return out;
}

function packInterleaved(mesh) {
  const vc = mesh.positions.length / 3;
  const buf = new Float32Array(vc * 8);
  for (let i = 0; i < vc; i++) {
    buf[i * 8 + 0] = mesh.positions[i * 3 + 0];
    buf[i * 8 + 1] = mesh.positions[i * 3 + 1];
    buf[i * 8 + 2] = mesh.positions[i * 3 + 2];
    buf[i * 8 + 3] = mesh.normals[i * 3 + 0];
    buf[i * 8 + 4] = mesh.normals[i * 3 + 1];
    buf[i * 8 + 5] = mesh.normals[i * 3 + 2];
    buf[i * 8 + 6] = mesh.uvs[i * 2 + 0];
    buf[i * 8 + 7] = mesh.uvs[i * 2 + 1];
  }
  return buf;
}

function buildLightViewProj(sunDirToSun, isWebGpu) {
  const eye = [sunDirToSun[0] * 28, sunDirToSun[1] * 28, sunDirToSun[2] * 28];
  const view = mat4LookAt(eye, [0, 0, 0], [0, 1, 0]);
  const proj = isWebGpu
    ? mat4OrthoWebGpu(-24, 24, -24, 24, 1.0, 72.0)
    : mat4OrthoWebGl2(-24, 24, -24, 24, 1.0, 72.0);
  return mat4Mul(proj, view);
}

function normalizeLights(scene) {
  const lights = [];
  for (const ent of scene.entities || []) {
    const l = ent.components?.light;
    if (!l) continue;
    const pos = ent.transform?.position || [0, 10, 0];
    const col = parseHexColorLinear(l.color || "#ffffff");
    const kind = l.kind === "directional" ? 0 : l.kind === "point" ? 1 : 2;
    let dir = [0.45, -0.78, 0.42];
    if (l.kind === "directional") {
      // Derive direction from entity rotation forward (-Z) or fallback gentle studio angle.
      const q = ent.transform?.rotation || [0, 0, 0, 1];
      const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
      const tx = 2 * (qy * -1 - qz * 0);
      const ty = 2 * (qz * 0 - qx * -1);
      const tz = 2 * (qx * 0 - qy * 0);
      let dx = 0 + qw * tx + (qy * tz - qz * ty);
      let dy = 0 + qw * ty + (qz * tx - qx * tz);
      let dz = -1 + qw * tz + (qx * ty - qy * tx);
      if (Math.hypot(dx, dy, dz) < 0.01 || Math.abs(dy) < 0.05) { dx = -0.35; dy = -0.82; dz = -0.45; }
      const len = Math.hypot(dx, dy, dz) || 1;
      dir = [dx / len, dy / len, dz / len];
    }
    lights.push({ pos, dir, kind, range: l.range || 18.0, color: col, intensity: l.intensity ?? 2.2 });
    if (lights.length >= 8) break;
  }
  if (lights.length === 0) {
    lights.push({
      pos: [10, 16, 12],
      dir: [-0.38, -0.80, -0.46],
      kind: 0,
      range: 50,
      color: [1.0, 0.96, 0.9, 1.0],
      intensity: 2.6,
    });
  }
  // Ensure first slot is directional when available so shadow mapping matches the sun.
  const dirIdx = lights.findIndex((x) => x.kind === 0);
  if (dirIdx > 0) {
    const [d] = lights.splice(dirIdx, 1);
    lights.unshift(d);
  }
  const sun = lights[0];
  const dl = Math.hypot(sun.dir[0], sun.dir[1], sun.dir[2]) || 1;
  const sunDirToSun = [-sun.dir[0] / dl, -sun.dir[1] / dl, -sun.dir[2] / dl];
  return { lights, sunDirToSun, sunIntensity: sun.intensity };
}

function getEnvParams(scene) {
  const env = scene.meta?.environment || {};
  const skyTop = parseHexColorLinear(env.skyColor || "#6ca6dc");
  const horizon = parseHexColorLinear(env.horizonColor || env.fog?.color || "#dbe8f5");
  const ground = parseHexColorLinear("#394352");
  const ambient = parseHexColorLinear(env.ambientColor || "#b7c9e2");
  const fogCol = parseHexColorLinear(env.fog?.color || env.horizonColor || "#cbd8e6");
  const iblIntensity = env.ibl?.enabled === false ? 0.0 : (env.ibl?.intensity ?? 0.65);
  const exposure = env.postFx?.exposure ?? 1.05;
  const fogDensity = env.fog?.density ?? 0.0;
  return { skyTop, horizon, ground, ambient, ambientIntensity: env.ambientIntensity ?? 0.45, fogCol, fogDensity, iblIntensity, exposure };
}

const KTX2_MAGIC = [0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a];
const BC7_WEIGHTS_4 = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

export function isKtx2Bytes(bytes) {
  if (!bytes || bytes.length < 12) return false;
  for (let i = 0; i < 12; i++) if (bytes[i] !== KTX2_MAGIC[i]) return false;
  return true;
}

export function parseKtx2Header(raw) {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (!isKtx2Bytes(bytes) || bytes.length < 104) throw new Error("Invalid KTX2 header");
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const vkFormat = dv.getUint32(12, true);
  const pixelWidth = dv.getUint32(20, true);
  const pixelHeight = dv.getUint32(24, true);
  const levelCount = Math.max(1, dv.getUint32(40, true));
  const supercompression = dv.getUint32(44, true);
  const levelOffset = Number(dv.getBigUint64(80, true));
  const levelLength = Number(dv.getBigUint64(88, true));
  return { vkFormat, pixelWidth, pixelHeight, levelCount, supercompression, levelOffset, levelLength };
}

function readBitsLE(block, bitPos, count) {
  let val = 0;
  for (let i = 0; i < count; i++) {
    const bp = bitPos + i;
    const byte = block[bp >> 3];
    val |= ((byte >> (bp & 7)) & 1) << i;
  }
  return val;
}

function decodeBc7Mode6Block(block) {
  const out = new Uint8Array(16 * 4);
  const r0 = readBitsLE(block, 7, 7), r1 = readBitsLE(block, 14, 7);
  const g0 = readBitsLE(block, 21, 7), g1 = readBitsLE(block, 28, 7);
  const b0 = readBitsLE(block, 35, 7), b1 = readBitsLE(block, 42, 7);
  const a0 = readBitsLE(block, 49, 7), a1 = readBitsLE(block, 56, 7);
  const p0 = readBitsLE(block, 63, 1), p1 = readBitsLE(block, 64, 1);
  const c0 = [(r0 << 1) | p0, (g0 << 1) | p0, (b0 << 1) | p0, (a0 << 1) | p0];
  const c1 = [(r1 << 1) | p1, (g1 << 1) | p1, (b1 << 1) | p1, (a1 << 1) | p1];
  let bit = 65;
  for (let i = 0; i < 16; i++) {
    const bits = i === 0 ? 3 : 4;
    const idx = readBitsLE(block, bit, bits);
    bit += bits;
    const w = BC7_WEIGHTS_4[idx & 15];
    const off = i * 4;
    for (let ch = 0; ch < 4; ch++) {
      out[off + ch] = ((64 - w) * c0[ch] + w * c1[ch] + 32) >> 6;
    }
  }
  return out;
}

export function decodeKtx2ToRgba(raw) {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  const hdr = parseKtx2Header(bytes);
  if (hdr.supercompression !== 0) {
    throw new Error(`Unsupported KTX2 supercompression scheme ${hdr.supercompression}`);
  }
  const src = bytes.subarray(hdr.levelOffset, hdr.levelOffset + hdr.levelLength);
  if (hdr.vkFormat === 37 || hdr.vkFormat === 43) {
    return { width: hdr.pixelWidth, height: hdr.pixelHeight, srgb: hdr.vkFormat === 43, rgba: src.slice() };
  }
  if (hdr.vkFormat === 145 || hdr.vkFormat === 146) {
    const w = hdr.pixelWidth, h = hdr.pixelHeight;
    const bxCount = Math.max(1, Math.ceil(w / 4));
    const byCount = Math.max(1, Math.ceil(h / 4));
    const rgba = new Uint8Array(w * h * 4);
    for (let by = 0; by < byCount; by++) {
      for (let bx = 0; bx < bxCount; bx++) {
        const boff = (by * bxCount + bx) * 16;
        const blk = src.subarray(boff, boff + 16);
        const mode6 = blk.length === 16 && (blk[0] & 0x7f) === 0x40;
        const pixels = mode6 ? decodeBc7Mode6Block(blk) : null;
        for (let py = 0; py < 4; py++) {
          const y = by * 4 + py;
          if (y >= h) continue;
          for (let px = 0; px < 4; px++) {
            const x = bx * 4 + px;
            if (x >= w) continue;
            const dst = (y * w + x) * 4;
            if (pixels) {
              const s = (py * 4 + px) * 4;
              rgba[dst] = pixels[s];
              rgba[dst + 1] = pixels[s + 1];
              rgba[dst + 2] = pixels[s + 2];
              rgba[dst + 3] = pixels[s + 3];
            } else {
              rgba[dst] = 180; rgba[dst + 1] = 180; rgba[dst + 2] = 180; rgba[dst + 3] = 255;
            }
          }
        }
      }
    }
    return { width: w, height: h, srgb: hdr.vkFormat === 146, rgba };
  }
  throw new Error(`Unsupported KTX2 vkFormat ${hdr.vkFormat}`);
}

async function decodeImageBitmapSafe(tex) {
  if (!tex || !tex.bytes || typeof createImageBitmap !== "function") return null;
  try {
    const blob = new Blob([tex.bytes], { type: tex.mimeType || "image/png" });
    return await createImageBitmap(blob);
  } catch {
    return null;
  }
}

export class WebGpuRenderer {
  constructor(canvas, adapter, device, shaders) {
    this.kind = "webgpu";
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.context = canvas.getContext("webgpu");
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.adapterName = adapter?.info?.description || adapter?.info?.architecture || "WebGPU Adapter";
    this.context.configure({ device, format: this.format, alphaMode: "opaque" });
    this.lost = false;
    device.lost.then(() => { this.lost = true; });

    this.depthTex = null;
    this.depthW = 0;
    this.depthH = 0;
    this.shadowRes = 1024;
    this.shadowTex = device.createTexture({
      size: [this.shadowRes, this.shadowRes],
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSampler = device.createSampler({
      compare: "less-equal",
      magFilter: "linear",
      minFilter: "linear",
    });
    this.whiteTex = device.createTexture({
      size: [1, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture({ texture: this.whiteTex }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, [1, 1]);
    this.whiteView = this.whiteTex.createView();
    this.albedoSampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      addressModeU: "repeat",
      addressModeV: "repeat",
    });

    const pbrMod = device.createShaderModule({ code: shaders.pbr });
    const shadowMod = device.createShaderModule({ code: shaders.shadow });
    const skyMod = device.createShaderModule({ code: shaders.sky });

    this.frameLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    this.drawLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    const vtxLayout = [{
      arrayStride: 32,
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x2" },
      ],
    }];
    this.pbrPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.frameLayout, this.drawLayout] }),
      vertex: { module: pbrMod, entryPoint: "vs_main", buffers: vtxLayout },
      fragment: {
        module: pbrMod,
        entryPoint: "fs_main",
        targets: [{
          format: this.format,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none", frontFace: "ccw" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less-equal" },
    });

    this.shadowFrameLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });
    this.shadowDrawLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
    });
    this.shadowPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.shadowFrameLayout, this.shadowDrawLayout] }),
      vertex: { module: shadowMod, entryPoint: "vs_shadow", buffers: [{ arrayStride: 32, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less-equal" },
    });

    this.skyLayout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }],
    });
    this.skyPipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.skyLayout] }),
      vertex: { module: skyMod, entryPoint: "vs_sky" },
      fragment: { module: skyMod, entryPoint: "fs_sky", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    this.shadowFrameBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.shadowFrameBG = device.createBindGroup({
      layout: this.shadowFrameLayout,
      entries: [{ binding: 0, resource: { buffer: this.shadowFrameBuf } }],
    });
    this.vpPool = [];
    this.drawPool = [];
    this.shadowDrawPool = [];
    this.meshCache = new Map();
    this.texCache = new WeakMap();
    this.texMap = new Map();
  }

  ensureDepth(w, h) {
    if (this.depthTex && this.depthW === w && this.depthH === h) return;
    if (this.depthTex) this.depthTex.destroy();
    this.depthTex = this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTex.createView();
    this.depthW = w;
    this.depthH = h;
  }

  getVpSlot(idx) {
    if (!this.vpPool[idx]) {
      const frameBuf = this.device.createBuffer({ size: 624, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const skyBuf = this.device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.vpPool[idx] = {
        frameBuf,
        skyBuf,
        frameBG: this.device.createBindGroup({
          layout: this.frameLayout,
          entries: [
            { binding: 0, resource: { buffer: frameBuf } },
            { binding: 1, resource: this.shadowView },
            { binding: 2, resource: this.shadowSampler },
          ],
        }),
        skyBG: this.device.createBindGroup({
          layout: this.skyLayout,
          entries: [{ binding: 0, resource: { buffer: skyBuf } }],
        }),
      };
    }
    return this.vpPool[idx];
  }

  getDrawSlot(idx, texView) {
    if (!this.drawPool[idx]) {
      const buf = this.device.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.drawPool[idx] = { buf, bg: null, lastView: null };
    }
    const slot = this.drawPool[idx];
    if (slot.lastView !== texView) {
      slot.lastView = texView;
      slot.bg = this.device.createBindGroup({
        layout: this.drawLayout,
        entries: [
          { binding: 0, resource: { buffer: slot.buf } },
          { binding: 1, resource: texView },
          { binding: 2, resource: this.albedoSampler },
        ],
      });
    }
    return slot;
  }

  getShadowDrawSlot(idx) {
    if (!this.shadowDrawPool[idx]) {
      const buf = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bg = this.device.createBindGroup({
        layout: this.shadowDrawLayout,
        entries: [{ binding: 0, resource: { buffer: buf } }],
      });
      this.shadowDrawPool[idx] = { buf, bg };
    }
    return this.shadowDrawPool[idx];
  }

  uploadMesh(key, mesh) {
    if (this.meshCache.has(key)) return this.meshCache.get(key);
    const interleaved = packInterleaved(mesh);
    const vbo = this.device.createBuffer({ size: Math.max(32, interleaved.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(vbo, 0, interleaved);
    const ibo = this.device.createBuffer({ size: Math.max(16, mesh.indices.byteLength), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(ibo, 0, mesh.indices);
    const gpuMesh = { vbo, ibo, indexCount: mesh.indices.length, material: mesh.material };
    this.meshCache.set(key, gpuMesh);
    return gpuMesh;
  }

  async uploadTexture(key, tex) {
    if (!tex) return this.whiteView;
    if (this.texMap.has(key)) return this.texMap.get(key);
    const bytes = tex.bytes ? (tex.bytes instanceof Uint8Array ? tex.bytes : new Uint8Array(tex.bytes)) : null;
    if (bytes && isKtx2Bytes(bytes)) {
      const hdr = parseKtx2Header(bytes);
      const canBc = this.device.features?.has?.("texture-compression-bc");
      if ((hdr.vkFormat === 145 || hdr.vkFormat === 146) && canBc && hdr.supercompression === 0) {
        const format = hdr.vkFormat === 146 ? "bc7-rgba-unorm-srgb" : "bc7-rgba-unorm";
        const level = bytes.subarray(hdr.levelOffset, hdr.levelOffset + hdr.levelLength);
        const gpuTex = this.device.createTexture({
          size: [Math.max(4, hdr.pixelWidth), Math.max(4, hdr.pixelHeight)],
          format,
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const bpr = Math.ceil(Math.max(4, hdr.pixelWidth) / 4) * 16;
        this.device.queue.writeTexture({ texture: gpuTex }, level, { bytesPerRow: bpr }, [Math.max(4, hdr.pixelWidth), Math.max(4, hdr.pixelHeight)]);
        const view = gpuTex.createView();
        this.texMap.set(key, view);
        return view;
      }
      const dec = decodeKtx2ToRgba(bytes);
      const gpuTex = this.device.createTexture({
        size: [dec.width, dec.height],
        format: dec.srgb ? "rgba8unorm-srgb" : "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture({ texture: gpuTex }, dec.rgba, { bytesPerRow: dec.width * 4 }, [dec.width, dec.height]);
      const view = gpuTex.createView();
      this.texMap.set(key, view);
      return view;
    }
    const bmp = await decodeImageBitmapSafe(tex);
    if (!bmp) return this.whiteView;
    const gpuTex = this.device.createTexture({
      size: [bmp.width, bmp.height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.device.queue.copyExternalImageToTexture({ source: bmp }, { texture: gpuTex }, [bmp.width, bmp.height]);
    const view = gpuTex.createView();
    this.texMap.set(key, view);
    return view;
  }

  render(scene, drawItems, viewports, cameras, opts) {
    if (this.lost) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ensureDepth(w, h);
    const env = getEnvParams(scene);
    const { lights, sunDirToSun, sunIntensity } = normalizeLights(scene);
    const lightVp = buildLightViewProj(sunDirToSun, true);
    const shadowsEnabled = opts.shadows && (scene.meta?.space || "3d") === "3d";

    const enc = this.device.createCommandEncoder();

    if (shadowsEnabled) {
      this.device.queue.writeBuffer(this.shadowFrameBuf, 0, lightVp);
      const sp = enc.beginRenderPass({
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowView,
          depthClearValue: 1.0,
          depthLoadOp: "clear",
          depthStoreOp: "store",
        },
      });
      sp.setPipeline(this.shadowPipeline);
      sp.setBindGroup(0, this.shadowFrameBG);
      for (let i = 0; i < drawItems.length; i++) {
        const item = drawItems[i];
        if (!item.castShadow || item.unlit2d) continue;
        const sSlot = this.getShadowDrawSlot(i);
        this.device.queue.writeBuffer(sSlot.buf, 0, item.model);
        sp.setBindGroup(1, sSlot.bg);
        sp.setVertexBuffer(0, item.gpuMesh.vbo);
        sp.setIndexBuffer(item.gpuMesh.ibo, "uint32");
        sp.drawIndexed(item.gpuMesh.indexCount);
      }
      sp.end();
    }

    const divCol = parseHexColorLinear(opts.dividerColor || "#0f172a");
    const targetView = this.context.getCurrentTexture().createView();
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: targetView,
        clearValue: { r: viewports.length > 1 ? divCol[0] : env.skyTop[0], g: viewports.length > 1 ? divCol[1] : env.skyTop[1], b: viewports.length > 1 ? divCol[2] : env.skyTop[2], a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    let drawIdx = 0;
    for (let v = 0; v < viewports.length; v++) {
      const vp = viewports[v];
      const cam = cameras[v];
      const aspect = Math.max(1, vp.w) / Math.max(1, vp.h);
      const view = mat4LookAt(cam.eye, cam.target, cam.up);
      const proj = cam.ortho
        ? mat4OrthoWebGpu(-cam.orthoSize * 0.5 * aspect, cam.orthoSize * 0.5 * aspect, -cam.orthoSize * 0.5, cam.orthoSize * 0.5, cam.near, cam.far)
        : mat4PerspectiveWebGpu((cam.fovDeg * Math.PI) / 180, aspect, cam.near, cam.far);
      const viewProj = mat4Mul(proj, view);
      const invVp = mat4Invert(viewProj);

      const fu = new Float32Array(156); // 624 bytes
      fu.set(viewProj, 0);
      fu.set(lightVp, 16);
      fu.set([cam.eye[0], cam.eye[1], cam.eye[2], 1.0], 32);
      fu.set([env.ambient[0], env.ambient[1], env.ambient[2], env.ambientIntensity], 36);
      fu.set([env.skyTop[0], env.skyTop[1], env.skyTop[2], env.iblIntensity], 40);
      fu.set([env.horizon[0], env.horizon[1], env.horizon[2], env.exposure], 44);
      fu.set([env.fogCol[0], env.fogCol[1], env.fogCol[2], env.fogDensity], 48);
      fu.set([shadowsEnabled ? 1.0 : 0.0, 0.0028, 1.0 / this.shadowRes, 0.78], 52);
      fu.set([lights.length, opts.timeS, 1.0, 0.0], 56);
      for (let li = 0; li < lights.length; li++) {
        const l = lights[li];
        fu.set([l.pos[0], l.pos[1], l.pos[2], l.kind], 60 + li * 4);
        fu.set([l.dir[0], l.dir[1], l.dir[2], l.range], 92 + li * 4);
        fu.set([l.color[0], l.color[1], l.color[2], l.intensity], 124 + li * 4);
      }

      const su = new Float32Array(36); // 144 bytes
      su.set(invVp, 0);
      su.set([cam.eye[0], cam.eye[1], cam.eye[2], 1.0], 16);
      su.set([env.skyTop[0], env.skyTop[1], env.skyTop[2], sunIntensity], 20);
      su.set([env.horizon[0], env.horizon[1], env.horizon[2], 1.0], 24);
      su.set([env.ground[0], env.ground[1], env.ground[2], 1.0], 28);
      su.set([sunDirToSun[0], sunDirToSun[1], sunDirToSun[2], 0.0], 32);

      const vpSlot = this.getVpSlot(v);
      this.device.queue.writeBuffer(vpSlot.frameBuf, 0, fu);
      this.device.queue.writeBuffer(vpSlot.skyBuf, 0, su);

      pass.setViewport(vp.x, vp.y, vp.w, vp.h, 0, 1);
      pass.setScissorRect(vp.x, vp.y, vp.w, vp.h);

      if ((scene.meta?.space || "3d") === "3d") {
        pass.setPipeline(this.skyPipeline);
        pass.setBindGroup(0, vpSlot.skyBG);
        pass.draw(3);
      }

      pass.setPipeline(this.pbrPipeline);
      pass.setBindGroup(0, vpSlot.frameBG);
      for (const item of drawItems) {
        const dSlot = this.getDrawSlot(drawIdx++, item.texView || this.whiteView);
        const du = new Float32Array(44); // 176 bytes
        du.set(item.model, 0);
        du.set(item.normalMat, 16);
        du.set(item.baseColor, 32);
        du.set([item.metallic, item.roughness, item.unlit2d ? 1.0 : 0.0, item.hasTexture ? 1.0 : 0.0], 36);
        du.set([item.emissive[0], item.emissive[1], item.emissive[2], item.receiveShadow ? 1.0 : 0.0], 40);
        this.device.queue.writeBuffer(dSlot.buf, 0, du);
        pass.setBindGroup(1, dSlot.bg);
        pass.setVertexBuffer(0, item.gpuMesh.vbo);
        pass.setIndexBuffer(item.gpuMesh.ibo, "uint32");
        pass.drawIndexed(item.gpuMesh.indexCount);
      }
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }
}

function compileProgram(gl, vsSrc, fsSrc) {
  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) || "shader compile error";
      gl.deleteShader(sh);
      throw new Error(log);
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, vsSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || "program link error";
    gl.deleteProgram(prog);
    throw new Error(log);
  }
  return prog;
}

export class WebGl2Renderer {
  constructor(canvas, gl) {
    this.kind = "webgl2";
    this.canvas = canvas;
    this.gl = gl;
    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    this.adapterName = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    this.lost = false;
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); this.lost = true; });

    this.pbrProg = compileProgram(gl, GLSL_PBR_VERT, GLSL_PBR_FRAG);
    this.shadowProg = compileProgram(gl, GLSL_SHADOW_VERT, GLSL_SHADOW_FRAG);
    this.skyProg = compileProgram(gl, GLSL_SKY_VERT, GLSL_SKY_FRAG);
    this.skyVao = gl.createVertexArray();

    this.pbrLoc = {};
    for (const u of [
      "u_view_proj", "u_light_vp", "u_model", "u_normal_mat", "u_camera_pos",
      "u_ambient_color", "u_sky_color", "u_horizon_color", "u_fog_color_density",
      "u_shadow_params", "u_light_count_time", "u_light_pos_kind", "u_light_dir_range",
      "u_light_color_int", "u_base_color", "u_pbr_flags", "u_emissive_factor",
      "u_albedo_tex", "u_shadow_tex",
    ]) this.pbrLoc[u] = gl.getUniformLocation(this.pbrProg, u);

    this.shLoc = {
      u_light_vp: gl.getUniformLocation(this.shadowProg, "u_light_vp"),
      u_model: gl.getUniformLocation(this.shadowProg, "u_model"),
    };
    this.skyLoc = {};
    for (const u of ["u_inv_vp", "u_camera_pos", "u_sky_top", "u_horizon", "u_ground", "u_sun_dir"]) {
      this.skyLoc[u] = gl.getUniformLocation(this.skyProg, u);
    }

    this.whiteTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.whiteTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    this.shadowRes = 1024;
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, this.shadowRes, this.shadowRes, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    this.shadowSupported = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.meshCache = new Map();
    this.texMap = new Map();
  }

  uploadMesh(key, mesh) {
    if (this.meshCache.has(key)) return this.meshCache.get(key);
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, packInterleaved(mesh), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    const gpuMesh = { vao, indexCount: mesh.indices.length, material: mesh.material };
    this.meshCache.set(key, gpuMesh);
    return gpuMesh;
  }

  async uploadTexture(key, tex) {
    if (!tex) return this.whiteTex;
    if (this.texMap.has(key)) return this.texMap.get(key);
    const bytes = tex.bytes ? (tex.bytes instanceof Uint8Array ? tex.bytes : new Uint8Array(tex.bytes)) : null;
    if (bytes && isKtx2Bytes(bytes)) {
      const dec = decodeKtx2ToRgba(bytes);
      const gl = this.gl;
      const gt = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, gt);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, dec.width, dec.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, dec.rgba);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      this.texMap.set(key, gt);
      return gt;
    }
    const bmp = await decodeImageBitmapSafe(tex);
    if (!bmp) return this.whiteTex;
    const gl = this.gl;
    const gt = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, gt);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this.texMap.set(key, gt);
    return gt;
  }

  render(scene, drawItems, viewports, cameras, opts) {
    if (this.lost) return;
    const gl = this.gl;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const env = getEnvParams(scene);
    const { lights, sunDirToSun, sunIntensity } = normalizeLights(scene);
    const lightVp = buildLightViewProj(sunDirToSun, false);
    const shadowsEnabled = this.shadowSupported && opts.shadows && (scene.meta?.space || "3d") === "3d";

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);

    if (shadowsEnabled) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
      gl.viewport(0, 0, this.shadowRes, this.shadowRes);
      gl.disable(gl.SCISSOR_TEST);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.shadowProg);
      gl.uniformMatrix4fv(this.shLoc.u_light_vp, false, lightVp);
      for (const item of drawItems) {
        if (!item.castShadow || item.unlit2d) continue;
        gl.uniformMatrix4fv(this.shLoc.u_model, false, item.model);
        gl.bindVertexArray(item.gpuMesh.vao);
        gl.drawElements(gl.TRIANGLES, item.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    const divCol = parseHexColorLinear(opts.dividerColor || "#0f172a");
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, w, h);
    gl.clearColor(viewports.length > 1 ? divCol[0] : env.skyTop[0], viewports.length > 1 ? divCol[1] : env.skyTop[1], viewports.length > 1 ? divCol[2] : env.skyTop[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.SCISSOR_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    const posArr = new Float32Array(32);
    const dirArr = new Float32Array(32);
    const colArr = new Float32Array(32);
    for (let i = 0; i < lights.length; i++) {
      const l = lights[i];
      posArr.set([l.pos[0], l.pos[1], l.pos[2], l.kind], i * 4);
      dirArr.set([l.dir[0], l.dir[1], l.dir[2], l.range], i * 4);
      colArr.set([l.color[0], l.color[1], l.color[2], l.intensity], i * 4);
    }

    for (let v = 0; v < viewports.length; v++) {
      const vp = viewports[v];
      const cam = cameras[v];
      const glY = h - vp.y - vp.h;
      gl.viewport(vp.x, glY, vp.w, vp.h);
      gl.scissor(vp.x, glY, vp.w, vp.h);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      const aspect = Math.max(1, vp.w) / Math.max(1, vp.h);
      const view = mat4LookAt(cam.eye, cam.target, cam.up);
      const proj = cam.ortho
        ? mat4OrthoWebGl2(-cam.orthoSize * 0.5 * aspect, cam.orthoSize * 0.5 * aspect, -cam.orthoSize * 0.5, cam.orthoSize * 0.5, cam.near, cam.far)
        : mat4PerspectiveWebGl2((cam.fovDeg * Math.PI) / 180, aspect, cam.near, cam.far);
      const viewProj = mat4Mul(proj, view);
      const invVp = mat4Invert(viewProj);

      if ((scene.meta?.space || "3d") === "3d") {
        gl.depthMask(false);
        gl.useProgram(this.skyProg);
        gl.uniformMatrix4fv(this.skyLoc.u_inv_vp, false, invVp);
        gl.uniform4f(this.skyLoc.u_camera_pos, cam.eye[0], cam.eye[1], cam.eye[2], 1.0);
        gl.uniform4f(this.skyLoc.u_sky_top, env.skyTop[0], env.skyTop[1], env.skyTop[2], sunIntensity);
        gl.uniform4f(this.skyLoc.u_horizon, env.horizon[0], env.horizon[1], env.horizon[2], 1.0);
        gl.uniform4f(this.skyLoc.u_ground, env.ground[0], env.ground[1], env.ground[2], 1.0);
        gl.uniform4f(this.skyLoc.u_sun_dir, sunDirToSun[0], sunDirToSun[1], sunDirToSun[2], 0.0);
        gl.bindVertexArray(this.skyVao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.depthMask(true);
      }

      gl.useProgram(this.pbrProg);
      gl.uniformMatrix4fv(this.pbrLoc.u_view_proj, false, viewProj);
      gl.uniformMatrix4fv(this.pbrLoc.u_light_vp, false, lightVp);
      gl.uniform4f(this.pbrLoc.u_camera_pos, cam.eye[0], cam.eye[1], cam.eye[2], 1.0);
      gl.uniform4f(this.pbrLoc.u_ambient_color, env.ambient[0], env.ambient[1], env.ambient[2], env.ambientIntensity);
      gl.uniform4f(this.pbrLoc.u_sky_color, env.skyTop[0], env.skyTop[1], env.skyTop[2], env.iblIntensity);
      gl.uniform4f(this.pbrLoc.u_horizon_color, env.horizon[0], env.horizon[1], env.horizon[2], env.exposure);
      gl.uniform4f(this.pbrLoc.u_fog_color_density, env.fogCol[0], env.fogCol[1], env.fogCol[2], env.fogDensity);
      gl.uniform4f(this.pbrLoc.u_shadow_params, shadowsEnabled ? 1.0 : 0.0, 0.0032, 1.0 / this.shadowRes, 0.78);
      gl.uniform4f(this.pbrLoc.u_light_count_time, lights.length, opts.timeS, 1.0, 0.0);
      gl.uniform4fv(this.pbrLoc.u_light_pos_kind, posArr);
      gl.uniform4fv(this.pbrLoc.u_light_dir_range, dirArr);
      gl.uniform4fv(this.pbrLoc.u_light_color_int, colArr);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
      gl.uniform1i(this.pbrLoc.u_shadow_tex, 1);

      for (const item of drawItems) {
        gl.uniformMatrix4fv(this.pbrLoc.u_model, false, item.model);
        gl.uniformMatrix4fv(this.pbrLoc.u_normal_mat, false, item.normalMat);
        gl.uniform4fv(this.pbrLoc.u_base_color, item.baseColor);
        gl.uniform4f(this.pbrLoc.u_pbr_flags, item.metallic, item.roughness, item.unlit2d ? 1.0 : 0.0, item.hasTexture ? 1.0 : 0.0);
        gl.uniform4f(this.pbrLoc.u_emissive_factor, item.emissive[0], item.emissive[1], item.emissive[2], item.receiveShadow ? 1.0 : 0.0);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, item.texView || this.whiteTex);
        gl.uniform1i(this.pbrLoc.u_albedo_tex, 0);
        gl.bindVertexArray(item.gpuMesh.vao);
        gl.drawElements(gl.TRIANGLES, item.gpuMesh.indexCount, gl.UNSIGNED_INT, 0);
      }
    }
    gl.disable(gl.SCISSOR_TEST);
  }
}

export class Canvas2DRenderer {
  constructor(canvas) {
    this.kind = "canvas2d";
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.adapterName = "Canvas 2D Fallback";
    this.lost = false;
  }
  uploadMesh(_key, mesh) { return mesh; }
  async uploadTexture() { return null; }
  render(scene, drawItems, viewports, cameras, opts) {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.fillStyle = opts.dividerColor || "#0d121c";
    ctx.fillRect(0, 0, w, h);
    const is3d = (scene.meta?.space || "3d") === "3d";
    for (let v = 0; v < viewports.length; v++) {
      const vp = viewports[v];
      const cam = cameras[v];
      ctx.save();
      ctx.beginPath();
      ctx.rect(vp.x, vp.y, vp.w, vp.h);
      ctx.clip();
      const grad = ctx.createLinearGradient(0, vp.y, 0, vp.y + vp.h);
      grad.addColorStop(0, "#1c2a42");
      grad.addColorStop(1, "#0d121c");
      ctx.fillStyle = grad;
      ctx.fillRect(vp.x, vp.y, vp.w, vp.h);
      const sorted = [...drawItems].sort((a, b) => a.worldPos[2] - b.worldPos[2]);
      for (const item of sorted) {
        const dx = item.worldPos[0] - cam.eye[0];
        const dy = item.worldPos[1] - cam.eye[1];
        let sx, sy, sz;
        if (!is3d) {
          sz = 36;
          sx = vp.x + vp.w * 0.5 + dx * sz;
          sy = vp.y + vp.h * 0.5 - dy * sz;
        } else {
          const dz = Math.max(0.75, cam.eye[2] - item.worldPos[2]);
          const f = vp.h * 0.78;
          sx = vp.x + vp.w * 0.5 + (dx / dz) * f;
          sy = vp.y + vp.h * 0.52 - (dy / dz) * f;
          sz = Math.max(5, Math.min(110, (f / dz) * 0.5));
        }
        const lin = item.baseColor;
        const r = Math.round(Math.min(1, Math.pow(Math.max(lin[0], 0), 1 / 2.2)) * 255);
        const g = Math.round(Math.min(1, Math.pow(Math.max(lin[1], 0), 1 / 2.2)) * 255);
        const b = Math.round(Math.min(1, Math.pow(Math.max(lin[2], 0), 1 / 2.2)) * 255);
        ctx.fillStyle = `rgba(${r},${g},${b},${lin[3] ?? 1})`;
        ctx.fillRect(sx - sz * 0.5, sy - sz * 0.5, sz, sz);
      }
      ctx.restore();
    }
  }
}

export async function createBestRenderer(canvas, preference, shaders) {
  const pref = (preference || "auto").toLowerCase();
  let curCanvas = canvas;
  const freshCanvas = () => {
    if (typeof curCanvas.cloneNode === "function" && curCanvas.parentNode) {
      const next = curCanvas.cloneNode(false);
      curCanvas.replaceWith(next);
      curCanvas = next;
    }
    return curCanvas;
  };
  const tryWebGpu = async (target) => {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    return new WebGpuRenderer(target, adapter, device, shaders);
  };
  const tryWebGl2 = (target) => {
    const gl = target.getContext("webgl2", { antialias: true, alpha: false, depth: true });
    if (!gl) return null;
    return new WebGl2Renderer(target, gl);
  };

  const order = pref === "webgpu" ? ["webgpu", "webgl2", "canvas2d"]
    : pref === "webgl2" ? ["webgl2", "canvas2d"]
    : pref === "canvas2d" ? ["canvas2d"]
    : ["webgpu", "webgl2", "canvas2d"];

  for (let i = 0; i < order.length; i++) {
    const kind = order[i];
    const target = i === 0 ? curCanvas : freshCanvas();
    try {
      if (kind === "webgpu") {
        const r = await tryWebGpu(target);
        if (r) return r;
      } else if (kind === "webgl2") {
        const r = tryWebGl2(target);
        if (r) return r;
      } else {
        return new Canvas2DRenderer(target);
      }
    } catch (err) {
      console.warn(`Zulvox backend '${kind}' unavailable, falling back:`, err);
    }
  }
  return new Canvas2DRenderer(freshCanvas());
}

export { mat4Mul, mat4NormalMat4, mat4TRS };
