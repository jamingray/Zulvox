// Pure ESM math, built-in PBR procedural meshes, and binary glTF 2.0 (.glb) loader.
// Zero DOM dependencies at import time so Node.js selftest harnesses can import directly.

export function mat4Identity() {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

export function mat4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    o[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    o[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    o[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    o[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return o;
}

export function mat4Invert(m) {
  const inv = new Float32Array(16);
  inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
  let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
  if (Math.abs(det) < 1e-12) return mat4Identity();
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

export function mat4Transpose(m) {
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) o[c * 4 + r] = m[r * 4 + c];
  }
  return o;
}

export function mat4NormalMat4(model) {
  return mat4Transpose(mat4Invert(model));
}

export function mat4TRS(pos, quat, scale) {
  const x = quat[0], y = quat[1], z = quat[2], w = quat[3];
  const sx = scale[0], sy = scale[1], sz = scale[2];
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2;
  const yy = y * y2, yz = y * z2, zz = z * z2;
  const wx = w * x2, wy = w * y2, wz = w * z2;
  const m = new Float32Array(16);
  m[0] = (1 - (yy + zz)) * sx;
  m[1] = (xy + wz) * sx;
  m[2] = (xz - wy) * sx;
  m[3] = 0;
  m[4] = (xy - wz) * sy;
  m[5] = (1 - (xx + zz)) * sy;
  m[6] = (yz + wx) * sy;
  m[7] = 0;
  m[8] = (xz + wy) * sz;
  m[9] = (yz - wx) * sz;
  m[10] = (1 - (xx + yy)) * sz;
  m[11] = 0;
  m[12] = pos[0];
  m[13] = pos[1];
  m[14] = pos[2];
  m[15] = 1;
  return m;
}

export function mat4LookAt(eye, target, up) {
  let fx = target[0] - eye[0], fy = target[1] - eye[1], fz = target[2] - eye[2];
  let fl = Math.hypot(fx, fy, fz);
  if (fl < 1e-6) { fx = 0; fy = 0; fz = -1; fl = 1; }
  fx /= fl; fy /= fl; fz /= fl;
  let sx = fy * up[2] - fz * up[1];
  let sy = fz * up[0] - fx * up[2];
  let sz = fx * up[1] - fy * up[0];
  let sl = Math.hypot(sx, sy, sz);
  if (sl < 1e-6) { sx = 1; sy = 0; sz = 0; sl = 1; }
  sx /= sl; sy /= sl; sz /= sl;
  const ux = sy * fz - sz * fy;
  const uy = sz * fx - sx * fz;
  const uz = sx * fy - sy * fx;
  const m = new Float32Array(16);
  m[0] = sx; m[4] = sy; m[8]  = sz; m[12] = -(sx*eye[0] + sy*eye[1] + sz*eye[2]);
  m[1] = ux; m[5] = uy; m[9]  = uz; m[13] = -(ux*eye[0] + uy*eye[1] + uz*eye[2]);
  m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] = (fx*eye[0] + fy*eye[1] + fz*eye[2]);
  m[3] = 0; m[7] = 0; m[11] = 0; m[15] = 1;
  return m;
}

export function mat4PerspectiveWebGpu(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(aspect, 0.01);
  m[5] = f;
  m[10] = far * nf;
  m[11] = -1;
  m[14] = far * near * nf;
  return m;
}

export function mat4PerspectiveWebGl2(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(aspect, 0.01);
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

export function mat4OrthoWebGpu(left, right, bottom, top, near, far) {
  const lr = 1.0 / (right - left);
  const bt = 1.0 / (top - bottom);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = 2 * lr;
  m[5] = 2 * bt;
  m[10] = nf;
  m[12] = -(right + left) * lr;
  m[13] = -(top + bottom) * bt;
  m[14] = near * nf;
  m[15] = 1;
  return m;
}

export function mat4OrthoWebGl2(left, right, bottom, top, near, far) {
  const lr = 1.0 / (right - left);
  const bt = 1.0 / (top - bottom);
  const nf = 1.0 / (near - far);
  const m = new Float32Array(16);
  m[0] = 2 * lr;
  m[5] = 2 * bt;
  m[10] = 2 * nf;
  m[12] = -(right + left) * lr;
  m[13] = -(top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}

export function quatRotateVec3(q, v) {
  const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const tx = 2 * (qy * v[2] - qz * v[1]);
  const ty = 2 * (qz * v[0] - qx * v[2]);
  const tz = 2 * (qx * v[1] - qy * v[0]);
  return [
    v[0] + qw * tx + (qy * tz - qz * ty),
    v[1] + qw * ty + (qz * tx - qx * tz),
    v[2] + qw * tz + (qx * ty - qy * tx),
  ];
}

export function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function parseHexColorLinear(hexStr) {
  const s = String(hexStr || "#cbd5e1").trim().replace(/^#/, "");
  const pair = (i) => parseInt(s.slice(i, i + 2), 16) / 255.0;
  let r = 0.8, g = 0.83, b = 0.88, a = 1.0;
  if (s.length === 3) {
    r = (parseInt(s[0], 16) * 17) / 255.0;
    g = (parseInt(s[1], 16) * 17) / 255.0;
    b = (parseInt(s[2], 16) * 17) / 255.0;
  } else if (s.length === 6) {
    r = pair(0); g = pair(2); b = pair(4);
  } else if (s.length === 8) {
    r = pair(0); g = pair(2); b = pair(4); a = pair(6);
  }
  return [
    Number.isFinite(r) ? srgbToLinear(r) : 0.8,
    Number.isFinite(g) ? srgbToLinear(g) : 0.8,
    Number.isFinite(b) ? srgbToLinear(b) : 0.8,
    Number.isFinite(a) ? a : 1.0,
  ];
}

export function colliderVisualScale(asset, col, scale) {
  if (!col) return scale;
  const dx = scale[0] - 1, dy = scale[1] - 1, dz = scale[2] - 1;
  if (dx * dx + dy * dy + dz * dz >= 1e-4) return scale;
  if (asset === "builtin:box" && col.shape === "box") {
    const s = col.size || [1, 1, 1];
    return [s[0], s[1], s[2]];
  }
  if (asset === "builtin:sphere" && col.shape === "sphere") {
    const d = (col.radius ?? 0.5) * 2;
    return [d, d, d];
  }
  if (asset === "builtin:cylinder" && col.shape === "cylinder") {
    const d = (col.radius ?? 0.5) * 2;
    return [d, col.height ?? 1.0, d];
  }
  if (asset === "builtin:capsule" && col.shape === "capsule") {
    const d = (col.radius ?? 0.4) * 2;
    return [d, col.height ?? 1.8, d];
  }
  return scale;
}

function makeMesh(pos, norm, uv, idx, doubleSided = false) {
  return {
    positions: new Float32Array(pos),
    normals: new Float32Array(norm),
    uvs: new Float32Array(uv),
    indices: new Uint32Array(idx),
    doubleSided,
    material: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 0.0,
      roughnessFactor: 0.55,
      emissiveFactor: [0, 0, 0],
      emissiveStrength: 1.0,
      texture: null,
    },
  };
}

function buildBox() {
  const p = [], n = [], u = [], i = [];
  const pushFace = (v0, v1, v2, v3, nf) => {
    const b = p.length / 3;
    p.push(...v0, ...v1, ...v2, ...v3);
    n.push(...nf, ...nf, ...nf, ...nf);
    u.push(0, 1, 1, 1, 1, 0, 0, 0);
    i.push(b, b + 1, b + 2, b, b + 2, b + 3);
  };
  const h = 0.5;
  pushFace([-h,-h, h], [ h,-h, h], [ h, h, h], [-h, h, h], [0,0,1]);
  pushFace([ h,-h,-h], [-h,-h,-h], [-h, h,-h], [ h, h,-h], [0,0,-1]);
  pushFace([ h,-h, h], [ h,-h,-h], [ h, h,-h], [ h, h, h], [1,0,0]);
  pushFace([-h,-h,-h], [-h,-h, h], [-h, h, h], [-h, h,-h], [-1,0,0]);
  pushFace([-h, h, h], [ h, h, h], [ h, h,-h], [-h, h,-h], [0,1,0]);
  pushFace([-h,-h,-h], [ h,-h,-h], [ h,-h, h], [-h,-h, h], [0,-1,0]);
  return makeMesh(p, n, u, i);
}

function buildSphere(seg = 20, rings = 14) {
  const p = [], n = [], u = [], idx = [];
  for (let y = 0; y <= rings; y++) {
    const v = y / rings;
    const phi = v * Math.PI;
    for (let x = 0; x <= seg; x++) {
      const uu = x / seg;
      const th = uu * Math.PI * 2;
      const nx = Math.sin(phi) * Math.cos(th);
      const ny = Math.cos(phi);
      const nz = Math.sin(phi) * Math.sin(th);
      p.push(nx * 0.5, ny * 0.5, nz * 0.5);
      n.push(nx, ny, nz);
      u.push(uu, v);
    }
  }
  const stride = seg + 1;
  for (let y = 0; y < rings; y++) {
    for (let x = 0; x < seg; x++) {
      const a = y * stride + x;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, b, d, a, d, c);
    }
  }
  return makeMesh(p, n, u, idx);
}

function buildCylinder(seg = 20) {
  const p = [], n = [], u = [], idx = [];
  for (let y = 0; y <= 1; y++) {
    const py = y === 0 ? -0.5 : 0.5;
    for (let x = 0; x <= seg; x++) {
      const uu = x / seg;
      const th = uu * Math.PI * 2;
      const nx = Math.cos(th), nz = Math.sin(th);
      p.push(nx * 0.5, py, nz * 0.5);
      n.push(nx, 0, nz);
      u.push(uu, 1 - y);
    }
  }
  const s = seg + 1;
  for (let x = 0; x < seg; x++) {
    const a = x, b = x + 1, c = s + x, d = c + 1;
    idx.push(a, c, d, a, d, b);
  }
  const topC = p.length / 3;
  p.push(0, 0.5, 0); n.push(0, 1, 0); u.push(0.5, 0.5);
  for (let x = 0; x <= seg; x++) {
    const th = (x / seg) * Math.PI * 2;
    p.push(Math.cos(th) * 0.5, 0.5, Math.sin(th) * 0.5);
    n.push(0, 1, 0); u.push(0.5 + Math.cos(th) * 0.5, 0.5 + Math.sin(th) * 0.5);
  }
  for (let x = 0; x < seg; x++) idx.push(topC, topC + 1 + x + 1, topC + 1 + x);
  const botC = p.length / 3;
  p.push(0, -0.5, 0); n.push(0, -1, 0); u.push(0.5, 0.5);
  for (let x = 0; x <= seg; x++) {
    const th = (x / seg) * Math.PI * 2;
    p.push(Math.cos(th) * 0.5, -0.5, Math.sin(th) * 0.5);
    n.push(0, -1, 0); u.push(0.5 + Math.cos(th) * 0.5, 0.5 + Math.sin(th) * 0.5);
  }
  for (let x = 0; x < seg; x++) idx.push(botC, botC + 1 + x, botC + 1 + x + 1);
  return makeMesh(p, n, u, idx);
}

function buildCapsule(seg = 18, halfRings = 6) {
  const p = [], n = [], u = [], idx = [];
  const r = 0.5;
  const hh = 0.25;
  const rings = [];
  for (let i = 0; i <= halfRings; i++) {
    const phi = (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: hh + Math.cos(phi) * r * 0.5, rad: Math.sin(phi) * r, ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  for (let i = 0; i <= halfRings; i++) {
    const phi = Math.PI * 0.5 + (i / halfRings) * (Math.PI * 0.5);
    rings.push({ y: -hh + Math.cos(phi) * r * 0.5, rad: Math.sin(phi) * r, ny: Math.cos(phi), nr: Math.sin(phi) });
  }
  for (let ry = 0; ry < rings.length; ry++) {
    const rg = rings[ry];
    for (let x = 0; x <= seg; x++) {
      const uu = x / seg;
      const th = uu * Math.PI * 2;
      const cx = Math.cos(th), sz = Math.sin(th);
      p.push(cx * rg.rad, rg.y, sz * rg.rad);
      const nl = Math.hypot(cx * rg.nr, rg.ny, sz * rg.nr) || 1;
      n.push((cx * rg.nr) / nl, rg.ny / nl, (sz * rg.nr) / nl);
      u.push(uu, ry / (rings.length - 1));
    }
  }
  const stride = seg + 1;
  for (let ry = 0; ry < rings.length - 1; ry++) {
    for (let x = 0; x < seg; x++) {
      const a = ry * stride + x;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      idx.push(a, b, d, a, d, c);
    }
  }
  return makeMesh(p, n, u, idx);
}

function buildPlaneXZ() {
  return makeMesh(
    [-0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0, 0.5, 0.5, 0, -0.5],
    [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    [0, 0, 0, 1, 1, 1, 1, 0],
    [0, 1, 2, 0, 2, 3],
    true,
  );
}

function buildQuadXY() {
  return makeMesh(
    [-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0],
    [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1],
    [0, 1, 1, 1, 1, 0, 0, 0],
    [0, 1, 2, 0, 2, 3],
    true,
  );
}

const BUILTIN_CACHE = new Map();
export function buildBuiltinMesh(name) {
  const key = name || "builtin:box";
  if (BUILTIN_CACHE.has(key)) return BUILTIN_CACHE.get(key);
  let mesh;
  switch (key) {
    case "builtin:box": mesh = buildBox(); break;
    case "builtin:sphere": mesh = buildSphere(20, 14); break;
    case "builtin:capsule": mesh = buildCapsule(18, 6); break;
    case "builtin:cylinder": mesh = buildCylinder(20); break;
    case "builtin:plane": mesh = buildPlaneXZ(); break;
    case "builtin:quad":
    case "builtin:pixel": mesh = buildQuadXY(); break;
    default: mesh = buildBox(); break;
  }
  BUILTIN_CACHE.set(key, mesh);
  return mesh;
}

function readAccessor(gltf, binView, accessorIdx) {
  const acc = gltf.accessors[accessorIdx];
  if (!acc) throw new Error(`Missing glTF accessor ${accessorIdx}`);
  const bv = gltf.bufferViews[acc.bufferView];
  if (!bv) throw new Error(`Missing glTF bufferView ${acc.bufferView}`);
  const compCount = acc.type === "SCALAR" ? 1 : acc.type === "VEC2" ? 2 : acc.type === "VEC3" ? 3 : acc.type === "VEC4" ? 4 : 1;
  const byteSize = acc.componentType === 5126 ? 4 : acc.componentType === 5125 ? 4 : acc.componentType === 5123 ? 2 : 1;
  const stride = bv.byteStride || compCount * byteSize;
  const start = (bv.byteOffset || 0) + (acc.byteOffset || 0);
  const out = acc.componentType === 5126 ? new Float32Array(acc.count * compCount) : new Uint32Array(acc.count * compCount);
  for (let i = 0; i < acc.count; i++) {
    const base = start + i * stride;
    for (let c = 0; c < compCount; c++) {
      const off = base + c * byteSize;
      if (acc.componentType === 5126) out[i * compCount + c] = binView.getFloat32(off, true);
      else if (acc.componentType === 5125) out[i * compCount + c] = binView.getUint32(off, true);
      else if (acc.componentType === 5123) out[i * compCount + c] = binView.getUint16(off, true);
      else out[i * compCount + c] = binView.getUint8(off);
    }
  }
  return out;
}

function computeFlatNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let k = 0; k + 2 < indices.length; k += 3) {
    const i0 = indices[k] * 3, i1 = indices[k + 1] * 3, i2 = indices[k + 2] * 3;
    const ax = positions[i1] - positions[i0], ay = positions[i1 + 1] - positions[i0 + 1], az = positions[i1 + 2] - positions[i0 + 2];
    const bx = positions[i2] - positions[i0], by = positions[i2 + 1] - positions[i0 + 1], bz = positions[i2 + 2] - positions[i0 + 2];
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    normals[i0] += nx; normals[i0 + 1] += ny; normals[i0 + 2] += nz;
    normals[i1] += nx; normals[i1 + 1] += ny; normals[i1 + 2] += nz;
    normals[i2] += nx; normals[i2 + 1] += ny; normals[i2 + 2] += nz;
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
    if (l > 1e-6) { normals[i] /= l; normals[i + 1] /= l; normals[i + 2] /= l; }
    else { normals[i] = 0; normals[i + 1] = 1; normals[i + 2] = 0; }
  }
  return normals;
}

function nodeLocalMatrix(node) {
  if (node.matrix && node.matrix.length === 16) return new Float32Array(node.matrix);
  const t = node.translation || [0, 0, 0];
  const r = node.rotation || [0, 0, 0, 1];
  const s = node.scale || [1, 1, 1];
  return mat4TRS(t, r, s);
}

/// Parses a binary glTF 2.0 (.glb) buffer including node hierarchy transforms,
/// PBR metallic-roughness scalars, KHR_materials_emissive_strength, and embedded textures.
export function parseGlb(arrayBuffer) {
  const buf = arrayBuffer instanceof ArrayBuffer ? arrayBuffer : arrayBuffer.buffer.slice(arrayBuffer.byteOffset, arrayBuffer.byteOffset + arrayBuffer.byteLength);
  if (buf.byteLength < 20) throw new Error("GLB buffer too small");
  const view = new DataView(buf);
  const magic = view.getUint32(0, true);
  if (magic !== 0x46546c67) throw new Error("Invalid GLB magic (expected glTF)");
  const version = view.getUint32(4, true);
  if (version !== 2) throw new Error(`Unsupported GLB version ${version} (expected 2)`);

  let offset = 12;
  let gltf = null;
  let binSlice = null;
  while (offset + 8 <= buf.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const chunkStart = offset + 8;
    const chunkEnd = chunkStart + chunkLen;
    if (chunkEnd > buf.byteLength) throw new Error("GLB chunk exceeds buffer bounds");
    if (chunkType === 0x4e4f534a) {
      gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, chunkStart, chunkLen)));
    } else if (chunkType === 0x004e4942) {
      binSlice = buf.slice(chunkStart, chunkEnd);
    }
    offset = chunkEnd;
  }
  if (!gltf || !binSlice) throw new Error("GLB missing JSON or BIN chunk");
  const binView = new DataView(binSlice);
  const binBytes = new Uint8Array(binSlice);

  const extractTex = (texInfo) => {
    if (!texInfo || !gltf.textures || !gltf.images) return null;
    const tex = gltf.textures[texInfo.index];
    if (!tex || tex.source === undefined) return null;
    const img = gltf.images[tex.source];
    if (!img || img.bufferView === undefined) return null;
    const bv = gltf.bufferViews[img.bufferView];
    if (!bv) return null;
    const start = bv.byteOffset || 0;
    return {
      bytes: binBytes.slice(start, start + bv.byteLength),
      mimeType: img.mimeType || "image/png",
    };
  };

  const materials = (gltf.materials || []).map((mat) => {
    const pbr = mat.pbrMetallicRoughness || {};
    const emExt = mat.extensions?.KHR_materials_emissive_strength;
    const emStrength = Number.isFinite(emExt?.emissiveStrength) ? emExt.emissiveStrength : 1.0;
    return {
      baseColorFactor: pbr.baseColorFactor || [1, 1, 1, 1],
      metallicFactor: Number.isFinite(pbr.metallicFactor) ? pbr.metallicFactor : 1.0,
      roughnessFactor: Number.isFinite(pbr.roughnessFactor) ? pbr.roughnessFactor : 1.0,
      emissiveFactor: mat.emissiveFactor || [0, 0, 0],
      emissiveStrength: emStrength,
      doubleSided: Boolean(mat.doubleSided),
      texture: extractTex(pbr.baseColorTexture),
    };
  });

  const primitives = [];
  const pushMeshWithMatrix = (meshIdx, worldMat) => {
    const mesh = gltf.meshes?.[meshIdx];
    if (!mesh) return;
    const normMat = mat4NormalMat4(worldMat);
    for (const prim of mesh.primitives || []) {
      const posIdx = prim.attributes?.POSITION;
      if (posIdx === undefined) continue;
      const rawPos = readAccessor(gltf, binView, posIdx);
      const vcount = rawPos.length / 3;
      const rawIdx = prim.indices !== undefined
        ? readAccessor(gltf, binView, prim.indices)
        : Uint32Array.from({ length: vcount }, (_, k) => k);
      const rawNorm = prim.attributes?.NORMAL !== undefined
        ? readAccessor(gltf, binView, prim.attributes.NORMAL)
        : computeFlatNormals(rawPos, rawIdx);
      const rawUv = prim.attributes?.TEXCOORD_0 !== undefined
        ? readAccessor(gltf, binView, prim.attributes.TEXCOORD_0)
        : new Float32Array(vcount * 2);

      // Bake node world transform into primitive vertices so each draw uses entity transform cleanly.
      const positions = new Float32Array(rawPos.length);
      const normals = new Float32Array(rawNorm.length);
      for (let v = 0; v < vcount; v++) {
        const px = rawPos[v * 3], py = rawPos[v * 3 + 1], pz = rawPos[v * 3 + 2];
        positions[v * 3 + 0] = worldMat[0]*px + worldMat[4]*py + worldMat[8]*pz + worldMat[12];
        positions[v * 3 + 1] = worldMat[1]*px + worldMat[5]*py + worldMat[9]*pz + worldMat[13];
        positions[v * 3 + 2] = worldMat[2]*px + worldMat[6]*py + worldMat[10]*pz + worldMat[14];
        let nx = normMat[0]*rawNorm[v*3] + normMat[4]*rawNorm[v*3+1] + normMat[8]*rawNorm[v*3+2];
        let ny = normMat[1]*rawNorm[v*3] + normMat[5]*rawNorm[v*3+1] + normMat[9]*rawNorm[v*3+2];
        let nz = normMat[2]*rawNorm[v*3] + normMat[6]*rawNorm[v*3+1] + normMat[10]*rawNorm[v*3+2];
        const nl = Math.hypot(nx, ny, nz) || 1;
        normals[v * 3 + 0] = nx / nl;
        normals[v * 3 + 1] = ny / nl;
        normals[v * 3 + 2] = nz / nl;
      }

      const mat = prim.material !== undefined && materials[prim.material]
        ? materials[prim.material]
        : {
            baseColorFactor: [1, 1, 1, 1],
            metallicFactor: 0.0,
            roughnessFactor: 0.65,
            emissiveFactor: [0, 0, 0],
            emissiveStrength: 1.0,
            doubleSided: false,
            texture: null,
          };
      primitives.push({
        positions,
        normals,
        uvs: rawUv,
        indices: rawIdx,
        doubleSided: Boolean(mat.doubleSided),
        material: mat,
      });
    }
  };

  const nodes = gltf.nodes || [];
  const visitNode = (nodeIdx, parentMat) => {
    const node = nodes[nodeIdx];
    if (!node) return;
    const worldMat = mat4Mul(parentMat, nodeLocalMatrix(node));
    if (node.mesh !== undefined) pushMeshWithMatrix(node.mesh, worldMat);
    for (const child of node.children || []) visitNode(child, worldMat);
  };

  const scene = gltf.scenes?.[gltf.scene ?? 0];
  if (scene?.nodes?.length) {
    for (const rootIdx of scene.nodes) visitNode(rootIdx, mat4Identity());
  } else if (gltf.meshes?.length) {
    for (let m = 0; m < gltf.meshes.length; m++) pushMeshWithMatrix(m, mat4Identity());
  }

  return {
    primitiveCount: primitives.length,
    primitives,
    materials,
    hasEmissiveStrength: materials.some((m) => m.emissiveStrength > 1.0),
  };
}
