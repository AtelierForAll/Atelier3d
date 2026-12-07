#!/usr/bin/env node
// Bake CC0 MakeHuman/MPFB2 base.obj + young adult gender targets into:
//   public/avatars/{female,male}.bin  (smooth-normal indexed mesh)
//   public/avatars/{female,male}.sdf  (64x112x48 float16 3D Signed Distance Field for WebGPU)

import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const SRC_DIR = process.argv[2] || '/Users/raine/.gemini/antigravity-cli/brain/491d4a7b-9591-4c46-8645-ef269151fc36/scratch/mh';
const OUT_DIR = process.argv[3] || '/Users/raine/atelier-3d/public/avatars';
fs.mkdirSync(OUT_DIR, { recursive: true });

// IEEE 754 float32 -> float16 encoder
const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);
function f32ToF16(val) {
  f32View[0] = val;
  const x = u32View[0];
  const sign = (x >> 16) & 0x8000;
  let exp = ((x >> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >> (1 - exp);
    return sign | ((mant + 0x00001000) >> 13);
  }
  if (exp >= 31) return sign | 0x7bff;
  return sign | (exp << 10) | ((mant + 0x00001000) >> 13);
}

function loadBaseObj(objPath) {
  const lines = fs.readFileSync(objPath, 'utf8').split(/\r?\n/);
  const allVerts = [];
  const bodyQuads = [];
  let inBody = false;
  for (const line of lines) {
    if (line.startsWith('v ')) {
      const p = line.trim().split(/\s+/);
      allVerts.push([parseFloat(p[1]), parseFloat(p[2]), parseFloat(p[3])]);
    } else if (line.startsWith('g ')) {
      inBody = line.slice(2).trim() === 'body';
    } else if (inBody && line.startsWith('f ')) {
      const parts = line.trim().split(/\s+/).slice(1);
      const idx = parts.map((s) => parseInt(s.split('/')[0], 10) - 1);
      bodyQuads.push(idx);
    }
  }
  return { allVerts, bodyQuads };
}

function applyTargets(baseVerts, targetFiles) {
  const verts = baseVerts.map((v) => [v[0], v[1], v[2]]);
  const weight = 1.0 / targetFiles.length;
  for (const file of targetFiles) {
    const raw = zlib.gunzipSync(fs.readFileSync(file)).toString('utf8');
    for (const line of raw.split(/\r?\n/)) {
      if (!line || line.startsWith('#')) continue;
      const p = line.trim().split(/\s+/);
      if (p.length < 4) continue;
      const idx = parseInt(p[0], 10);
      if (idx >= 0 && idx < verts.length) {
        verts[idx][0] += weight * parseFloat(p[1]);
        verts[idx][1] += weight * parseFloat(p[2]);
        verts[idx][2] += weight * parseFloat(p[3]);
      }
    }
  }
  return verts;
}

function pointTriDistSq(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;

  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) return apx * apx + apy * apy + apz * apz;

  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return bpx * bpx + bpy * bpy + bpz * bpz;

  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const dx = px - (ax + v * abx), dy = py - (ay + v * aby), dz = pz - (az + v * abz);
    return dx * dx + dy * dy + dz * dz;
  }

  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return cpx * cpx + cpy * cpy + cpz * cpz;

  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const dx = px - (ax + w * acx), dy = py - (ay + w * acy), dz = pz - (az + w * acz);
    return dx * dx + dy * dy + dz * dz;
  }

  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const dx = px - (bx + w * (cx - bx)), dy = py - (by + w * (cy - by)), dz = pz - (bz + w * (cz - bz));
    return dx * dx + dy * dy + dz * dz;
  }

  const denom = 1.0 / (va + vb + vc);
  const v = vb * denom;
  const w = vc * denom;
  const dx = px - (ax + abx * v + acx * w);
  const dy = py - (ay + aby * v + acy * w);
  const dz = pz - (az + abz * v + acz * w);
  return dx * dx + dy * dy + dz * dz;
}

// 1D exact squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
function edt1d(f, n, stepSq, out, vBuf, zBuf) {
  let k = 0;
  vBuf[0] = 0;
  zBuf[0] = -Infinity;
  zBuf[1] = Infinity;
  for (let q = 1; q < n; q++) {
    const fq = f[q];
    if (fq >= 1e29) continue;
    let s;
    while (true) {
      const r = vBuf[k];
      s = ((fq + q * q * stepSq) - (f[r] + r * r * stepSq)) / (2 * (q - r) * stepSq);
      if (s <= zBuf[k]) {
        k--;
        if (k < 0) { k = 0; break; }
      } else {
        break;
      }
    }
    k++;
    vBuf[k] = q;
    zBuf[k] = s;
    zBuf[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (zBuf[k + 1] < q) k++;
    const r = vBuf[k];
    const dq = q - r;
    out[q] = dq * dq * stepSq + f[r];
  }
}

function bakeSdf(positions, indices, nx = 64, ny = 112, nz = 48) {
  const numVerts = positions.length / 3;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < numVerts; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const pad = 0.08;
  minX -= pad; minY -= pad; minZ -= pad;
  maxX += pad; maxY += pad; maxZ += pad;

  const dx = (maxX - minX) / (nx - 1);
  const dy = (maxY - minY) / (ny - 1);
  const dz = (maxZ - minZ) / (nz - 1);

  const total = nx * ny * nz;
  const distSq = new Float32Array(total);
  distSq.fill(1e30);

  // Build XY bin grid for fast +Z ray-cast sign & local exact triangle distance
  const xyBins = Array.from({ length: nx * ny }, () => []);
  const numTris = indices.length / 3;

  for (let t = 0; t < numTris; t++) {
    const i0 = indices[t * 3] * 3, i1 = indices[t * 3 + 1] * 3, i2 = indices[t * 3 + 2] * 3;
    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
    const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];

    const tMinX = Math.min(ax, bx, cx), tMaxX = Math.max(ax, bx, cx);
    const tMinY = Math.min(ay, by, cy), tMaxY = Math.max(ay, by, cy);
    const tMinZ = Math.min(az, by, cz), tMaxZ = Math.max(az, bz, cz);
    const tMinZReal = Math.min(az, bz, cz);

    // Register in XY bins for raycasting
    const bx0 = Math.max(0, Math.floor((tMinX - minX) / dx));
    const bx1 = Math.min(nx - 1, Math.ceil((tMaxX - minX) / dx));
    const by0 = Math.max(0, Math.floor((tMinY - minY) / dy));
    const by1 = Math.min(ny - 1, Math.ceil((tMaxY - minY) / dy));
    for (let iy = by0; iy <= by1; iy++) {
      for (let ix = bx0; ix <= bx1; ix++) {
        xyBins[iy * nx + ix].push(t);
      }
    }

    // Exact narrow-band point-to-triangle distance within +/- 2 voxels
    const ix0 = Math.max(0, Math.floor((tMinX - minX) / dx) - 2);
    const ix1 = Math.min(nx - 1, Math.ceil((tMaxX - minX) / dx) + 2);
    const iy0 = Math.max(0, Math.floor((tMinY - minY) / dy) - 2);
    const iy1 = Math.min(ny - 1, Math.ceil((tMaxY - minY) / dy) + 2);
    const iz0 = Math.max(0, Math.floor((tMinZReal - minZ) / dz) - 2);
    const iz1 = Math.min(nz - 1, Math.ceil((tMaxZ - minZ) / dz) + 2);

    for (let iz = iz0; iz <= iz1; iz++) {
      const pz = minZ + iz * dz;
      const zOff = iz * nx * ny;
      for (let iy = iy0; iy <= iy1; iy++) {
        const py = minY + iy * dy;
        const yOff = zOff + iy * nx;
        for (let ix = ix0; ix <= ix1; ix++) {
          const px = minX + ix * dx;
          const d2 = pointTriDistSq(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz);
          const idx = yOff + ix;
          if (d2 < distSq[idx]) distSq[idx] = d2;
        }
      }
    }
  }

  // Propagate exact Euclidean distance everywhere via 3D separable EDT
  const maxN = Math.max(nx, ny, nz);
  const fBuf = new Float64Array(maxN);
  const oBuf = new Float64Array(maxN);
  const vBuf = new Int32Array(maxN);
  const zBuf = new Float64Array(maxN + 1);

  // X pass
  for (let iz = 0; iz < nz; iz++) {
    for (let iy = 0; iy < ny; iy++) {
      const off = (iz * ny + iy) * nx;
      for (let ix = 0; ix < nx; ix++) fBuf[ix] = distSq[off + ix];
      edt1d(fBuf, nx, dx * dx, oBuf, vBuf, zBuf);
      for (let ix = 0; ix < nx; ix++) distSq[off + ix] = oBuf[ix];
    }
  }
  // Y pass
  for (let iz = 0; iz < nz; iz++) {
    for (let ix = 0; ix < nx; ix++) {
      const zOff = iz * ny * nx + ix;
      for (let iy = 0; iy < ny; iy++) fBuf[iy] = distSq[zOff + iy * nx];
      edt1d(fBuf, ny, dy * dy, oBuf, vBuf, zBuf);
      for (let iy = 0; iy < ny; iy++) distSq[zOff + iy * nx] = oBuf[iy];
    }
  }
  // Z pass
  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const xyOff = iy * nx + ix;
      for (let iz = 0; iz < nz; iz++) fBuf[iz] = distSq[iz * ny * nx + xyOff];
      edt1d(fBuf, nz, dz * dz, oBuf, vBuf, zBuf);
      for (let iz = 0; iz < nz; iz++) distSq[iz * ny * nx + xyOff] = oBuf[iz];
    }
  }

  // Exact inside/outside sign via +Z ray parity per (ix, iy) column
  const sdfF16 = new Uint16Array(total);
  const hits = [];
  for (let iy = 0; iy < ny; iy++) {
    const py = minY + iy * dy + 1e-6; // tiny jitter avoids exact edge hits
    for (let ix = 0; ix < nx; ix++) {
      const px = minX + ix * dx + 1.3e-6;
      const tris = xyBins[iy * nx + ix];
      hits.length = 0;
      for (let k = 0; k < tris.length; k++) {
        const t = tris[k];
        const i0 = indices[t * 3] * 3, i1 = indices[t * 3 + 1] * 3, i2 = indices[t * 3 + 2] * 3;
        const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
        const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
        const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
        // 2D barycentric in XY
        const v0x = bx - ax, v0y = by - ay;
        const v1x = cx - ax, v1y = cy - ay;
        const det = v0x * v1y - v0y * v1x;
        if (Math.abs(det) < 1e-12) continue;
        const pxa = px - ax, pya = py - ay;
        const u = (pxa * v1y - pya * v1x) / det;
        const v = (v0x * pya - v0y * pxa) / det;
        if (u >= 0 && v >= 0 && u + v <= 1) {
          hits.push(az + u * (bz - az) + v * (cz - az));
        }
      }
      hits.sort((a, b) => a - b);
      let hIdx = 0;
      let inside = false;
      const xyOff = iy * nx + ix;
      for (let iz = 0; iz < nz; iz++) {
        const pz = minZ + iz * dz;
        while (hIdx < hits.length && hits[hIdx] < pz) {
          inside = !inside;
          hIdx++;
        }
        const idx = iz * ny * nx + xyOff;
        const d = Math.sqrt(Math.max(0, distSq[idx])) * (inside ? -1 : 1);
        sdfF16[idx] = f32ToF16(d);
      }
    }
  }

  return { nx, ny, nz, minX, minY, minZ, maxX, maxY, maxZ, sdfF16 };
}

function buildAvatar(gender, allVerts, bodyQuads) {
  const targetFiles = ['african', 'asian', 'caucasian'].map((eth) =>
    path.join(SRC_DIR, `${eth}-${gender}-young.target.gz`),
  );
  const morphed = applyTargets(allVerts, targetFiles);

  // Remap only vertices used by `g body`
  const oldToNew = new Map();
  const posList = [];
  const indices = [];

  const getNew = (oldIdx) => {
    let ni = oldToNew.get(oldIdx);
    if (ni === undefined) {
      ni = posList.length / 3;
      oldToNew.set(oldIdx, ni);
      const v = morphed[oldIdx];
      // MakeHuman decimeters -> meters
      posList.push(v[0] * 0.1, v[1] * 0.1, v[2] * 0.1);
    }
    return ni;
  };

  for (const q of bodyQuads) {
    if (q.length === 4) {
      const a = getNew(q[0]), b = getNew(q[1]), c = getNew(q[2]), d = getNew(q[3]);
      indices.push(a, b, c, a, c, d);
    } else if (q.length === 3) {
      indices.push(getNew(q[0]), getNew(q[1]), getNew(q[2]));
    }
  }

  const numVerts = posList.length / 3;
  const positions = new Float32Array(posList);

  // Find Y bounds & anatomical waist (narrowest torso X-span around 58%-63% of height from feet)
  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < numVerts; i++) {
    const y = positions[i * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const height = maxY - minY;
  const waistY = minY + height * (gender === 'female' ? 0.61 : 0.59);

  // Center torso Z around waist
  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < numVerts; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (Math.abs(y - waistY) < 0.04 && Math.abs(x) < 0.18) {
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;
    }
  }
  const centerZ = 0.5 * (zMin + zMax);

  for (let i = 0; i < numVerts; i++) {
    positions[i * 3 + 1] -= waistY;
    positions[i * 3 + 2] -= centerZ;
  }
  const floorY = minY - waistY;
  const headY = maxY - waistY;

  // Compute smooth area-weighted vertex normals
  const normals = new Float32Array(numVerts * 3);
  for (let t = 0; t < indices.length; t += 3) {
    const a = indices[t] * 3, b = indices[t + 1] * 3, c = indices[t + 2] * 3;
    const abx = positions[b] - positions[a], aby = positions[b + 1] - positions[a + 1], abz = positions[b + 2] - positions[a + 2];
    const acx = positions[c] - positions[a], acy = positions[c + 1] - positions[a + 1], acz = positions[c + 2] - positions[a + 2];
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
  for (let i = 0; i < numVerts; i++) {
    const off = i * 3;
    const len = Math.hypot(normals[off], normals[off + 1], normals[off + 2]) || 1;
    normals[off] /= len; normals[off + 1] /= len; normals[off + 2] /= len;
  }

  // Write binary mesh: [numVerts:u32, numIndices:u32, floorY:f32, headY:f32] + interleaved pos(3)+norm(3) + indices(u32)
  const headerBuf = new ArrayBuffer(16);
  new Uint32Array(headerBuf, 0, 2).set([numVerts, indices.length]);
  new Float32Array(headerBuf, 8, 2).set([floorY, headY]);

  const interleaved = new Float32Array(numVerts * 6);
  for (let i = 0; i < numVerts; i++) {
    interleaved[i * 6 + 0] = positions[i * 3 + 0];
    interleaved[i * 6 + 1] = positions[i * 3 + 1];
    interleaved[i * 6 + 2] = positions[i * 3 + 2];
    interleaved[i * 6 + 3] = normals[i * 3 + 0];
    interleaved[i * 6 + 4] = normals[i * 3 + 1];
    interleaved[i * 6 + 5] = normals[i * 3 + 2];
  }
  const idxBuf = new Uint32Array(indices);
  const meshPath = path.join(OUT_DIR, `${gender}.bin`);
  fs.writeFileSync(meshPath, Buffer.concat([
    Buffer.from(headerBuf),
    Buffer.from(interleaved.buffer),
    Buffer.from(idxBuf.buffer),
  ]));

  // Bake 3D SDF
  const t0 = performance.now();
  const sdf = bakeSdf(positions, indices, 64, 112, 48);
  const sdfHeader = new ArrayBuffer(48);
  new Uint32Array(sdfHeader, 0, 4).set([sdf.nx, sdf.ny, sdf.nz, 0]);
  new Float32Array(sdfHeader, 16, 8).set([sdf.minX, sdf.minY, sdf.minZ, 0, sdf.maxX, sdf.maxY, sdf.maxZ, 0]);
  const sdfPath = path.join(OUT_DIR, `${gender}.sdf`);
  fs.writeFileSync(sdfPath, Buffer.concat([
    Buffer.from(sdfHeader),
    Buffer.from(sdf.sdfF16.buffer),
  ]));

  const dt = ((performance.now() - t0) / 1000).toFixed(2);
  console.log(
    `${gender}: ${numVerts} verts, ${indices.length / 3} tris, height=${height.toFixed(3)}m, ` +
    `floorY=${floorY.toFixed(3)}m, headY=${headY.toFixed(3)}m | ` +
    `mesh=${(fs.statSync(meshPath).size / 1024).toFixed(0)}KB, sdf=${(fs.statSync(sdfPath).size / 1024).toFixed(0)}KB (${dt}s)`,
  );
}

const { allVerts, bodyQuads } = loadBaseObj(path.join(SRC_DIR, 'base.obj'));
buildAvatar('female', allVerts, bodyQuads);
buildAvatar('male', allVerts, bodyQuads);
