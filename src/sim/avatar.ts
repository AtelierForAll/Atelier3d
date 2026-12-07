// Parametric Full-Body Female & Male Fashion Avatars (relaxed A-pose)
// Coordinates in meters: waist = 0.0m, floor = -0.98m, top of head ≈ +0.69m (total height ~1.68m F / 1.78m M)
// Proportions & limb capsules match public/shaders/physics.wgsl SDFs exactly.
import type { AvatarMeasurements } from '../types';

export type AvatarGender = 'female' | 'male';

export function getDefaultMeasurements(gender: AvatarGender): AvatarMeasurements {
  return gender === 'male'
    ? { bustCm: 100, waistCm: 84, hipCm: 98, heightCm: 178 }
    : { bustCm: 88, waistCm: 68, hipCm: 96, heightCm: 168 };
}

export function measurementScales(
  gender: AvatarGender,
  m?: AvatarMeasurements,
): { bust: number; waist: number; hip: number; height: number } {
  const def = getDefaultMeasurements(gender);
  if (!m) return { bust: 1, waist: 1, hip: 1, height: 1 };
  const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
  return {
    bust: clamp(m.bustCm / def.bustCm, 0.78, 1.32),
    waist: clamp(m.waistCm / def.waistCm, 0.74, 1.38),
    hip: clamp(m.hipCm / def.hipCm, 0.78, 1.32),
    height: clamp(m.heightCm / def.heightCm, 0.85, 1.18),
  };
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export interface AvatarLimb {
  a: [number, number, number];
  b: [number, number, number];
  ra: number;
  rb: number;
}

export interface AvatarSpec {
  gender: AvatarGender;
  floorY: number;
  torsoMinY: number;
  torsoMaxY: number;
  headCenter: [number, number, number];
  headRadii: [number, number, number];
  limbs: AvatarLimb[]; // 8 tapered capsules: L/R upper arm, L/R forearm, L/R thigh, L/R calf
}

export function getAvatarSpec(gender: AvatarGender): AvatarSpec {
  if (gender === 'male') {
    return {
      gender: 'male',
      floorY: -1.02,
      torsoMinY: -0.24,
      torsoMaxY: 0.48,
      headCenter: [0, 0.59, 0.008],
      headRadii: [0.082, 0.105, 0.092],
      limbs: [
        // Left & Right Upper Arms (relaxed A-pose ~20 deg)
        { a: [-0.205, 0.36, -0.005], b: [-0.285, 0.09, -0.015], ra: 0.056, rb: 0.046 },
        { a: [0.205, 0.36, -0.005], b: [0.285, 0.09, -0.015], ra: 0.056, rb: 0.046 },
        // Left & Right Forearms + Hands
        { a: [-0.285, 0.09, -0.015], b: [-0.345, -0.17, 0.02], ra: 0.044, rb: 0.030 },
        { a: [0.285, 0.09, -0.015], b: [0.345, -0.17, 0.02], ra: 0.044, rb: 0.030 },
        // Left & Right Thighs
        { a: [-0.095, -0.19, 0.0], b: [-0.105, -0.58, 0.008], ra: 0.088, rb: 0.058 },
        { a: [0.095, -0.19, 0.0], b: [0.105, -0.58, 0.008], ra: 0.088, rb: 0.058 },
        // Left & Right Calves
        { a: [-0.105, -0.58, 0.008], b: [-0.108, -0.98, -0.012], ra: 0.056, rb: 0.037 },
        { a: [0.105, -0.58, 0.008], b: [0.108, -0.98, -0.012], ra: 0.056, rb: 0.037 },
      ],
    };
  }
  return {
    gender: 'female',
    floorY: -0.96,
    torsoMinY: -0.24,
    torsoMaxY: 0.45,
    headCenter: [0, 0.56, 0.008],
    headRadii: [0.076, 0.098, 0.086],
    limbs: [
      // Left & Right Upper Arms (relaxed A-pose ~20 deg)
      { a: [-0.178, 0.34, -0.005], b: [-0.255, 0.08, -0.012], ra: 0.046, rb: 0.038 },
      { a: [0.178, 0.34, -0.005], b: [0.255, 0.08, -0.012], ra: 0.046, rb: 0.038 },
      // Left & Right Forearms + Hands
      { a: [-0.255, 0.08, -0.012], b: [-0.310, -0.16, 0.02], ra: 0.037, rb: 0.025 },
      { a: [0.255, 0.08, -0.012], b: [0.310, -0.16, 0.02], ra: 0.037, rb: 0.025 },
      // Left & Right Thighs
      { a: [-0.094, -0.19, 0.0], b: [-0.098, -0.55, 0.008], ra: 0.084, rb: 0.052 },
      { a: [0.094, -0.19, 0.0], b: [0.098, -0.55, 0.008], ra: 0.084, rb: 0.052 },
      // Left & Right Calves
      { a: [-0.098, -0.55, 0.008], b: [-0.100, -0.92, -0.010], ra: 0.050, rb: 0.032 },
      { a: [0.098, -0.55, 0.008], b: [0.100, -0.92, -0.010], ra: 0.050, rb: 0.032 },
    ],
  };
}

function torsoRadii(y: number, gender: AvatarGender): [number, number, number] {
  if (gender === 'male') {
    const yc = Math.max(-0.24, Math.min(0.48, y));
    let rx = 0.150, rz = 0.108;
    if (yc < -0.14) {
      const t = smoothstep(-0.24, -0.14, yc);
      rx = mix(0.168, 0.175, t);
      rz = mix(0.112, 0.118, t);
    } else if (yc < 0.02) {
      const t = smoothstep(-0.14, 0.02, yc);
      rx = mix(0.175, 0.152, t);
      rz = mix(0.118, 0.108, t);
    } else if (yc < 0.24) {
      const t = smoothstep(0.02, 0.24, yc);
      rx = mix(0.152, 0.195, t);
      rz = mix(0.108, 0.128, t);
    } else if (yc < 0.37) {
      const t = smoothstep(0.24, 0.37, yc);
      rx = mix(0.195, 0.212, t);
      rz = mix(0.128, 0.096, t);
    } else {
      const t = smoothstep(0.37, 0.48, yc);
      rx = mix(0.212, 0.062, t);
      rz = mix(0.096, 0.058, t);
    }
    const chestZ = 0.008 * Math.exp(-((y - 0.22) ** 2) / 0.016);
    return [rx, rz, chestZ];
  }

  // Female size-M hourglass proportions
  const yc = Math.max(-0.24, Math.min(0.45, y));
  let rx = 0.125, rz = 0.095;
  if (yc < -0.15) {
    const t = smoothstep(-0.24, -0.15, yc);
    rx = mix(0.175, 0.186, t);
    rz = mix(0.118, 0.128, t);
  } else if (yc < 0.0) {
    const t = smoothstep(-0.15, 0.0, yc);
    rx = mix(0.186, 0.125, t);
    rz = mix(0.128, 0.095, t);
  } else if (yc < 0.19) {
    const t = smoothstep(0.0, 0.19, yc);
    rx = mix(0.125, 0.168, t);
    rz = mix(0.095, 0.132, t);
  } else if (yc < 0.34) {
    const t = smoothstep(0.19, 0.34, yc);
    rx = mix(0.168, 0.176, t);
    rz = mix(0.132, 0.090, t);
  } else {
    const t = smoothstep(0.34, 0.45, yc);
    rx = mix(0.176, 0.054, t);
    rz = mix(0.090, 0.052, t);
  }
  const bustZ = 0.014 * Math.exp(-((y - 0.18) ** 2) / 0.012);
  return [rx, rz, bustZ];
}

function appendEllipsoid(
  verts: number[],
  indices: number[],
  center: [number, number, number],
  radii: [number, number, number],
  latBands = 18,
  lonBands = 24,
): void {
  const base = verts.length / 6;
  for (let lat = 0; lat <= latBands; lat++) {
    const theta = (lat / latBands) * Math.PI;
    const st = Math.sin(theta);
    const ct = Math.cos(theta);
    for (let lon = 0; lon <= lonBands; lon++) {
      const phi = (lon / lonBands) * Math.PI * 2;
      const ux = Math.cos(phi) * st;
      const uy = ct;
      const uz = Math.sin(phi) * st;
      const px = center[0] + ux * radii[0];
      const py = center[1] + uy * radii[1];
      const pz = center[2] + uz * radii[2];
      let nx = ux / radii[0], ny = uy / radii[1], nz = uz / radii[2];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      verts.push(px, py, pz, nx, ny, nz);
    }
  }
  for (let lat = 0; lat < latBands; lat++) {
    for (let lon = 0; lon < lonBands; lon++) {
      const a = base + lat * (lonBands + 1) + lon;
      const b = a + (lonBands + 1);
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
}

function appendTaperedCapsule(
  verts: number[],
  indices: number[],
  limb: AvatarLimb,
  rings = 14,
  segs = 18,
): void {
  const ax = limb.a[0], ay = limb.a[1], az = limb.a[2];
  const bx = limb.b[0], by = limb.b[1], bz = limb.b[2];
  let dx = bx - ax, dy = by - ay, dz = bz - az;
  const len = Math.hypot(dx, dy, dz) || 1;
  dx /= len; dy /= len; dz /= len;

  // Orthonormal basis (u, v, d)
  const up = Math.abs(dy) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let ux = up[1] * dz - up[2] * dy;
  let uy = up[2] * dx - up[0] * dz;
  let uz = up[0] * dy - up[1] * dx;
  const ul = Math.hypot(ux, uy, uz) || 1;
  ux /= ul; uy /= ul; uz /= ul;
  const vx = dy * uz - dz * uy;
  const vy = dz * ux - dx * uz;
  const vz = dx * uy - dy * ux;

  // Shaft
  const base = verts.length / 6;
  for (let r = 0; r <= rings; r++) {
    const t = r / rings;
    const rad = mix(limb.ra, limb.rb, t);
    const cx = ax + dx * len * t;
    const cy = ay + dy * len * t;
    const cz = az + dz * len * t;
    for (let s = 0; s <= segs; s++) {
      const phi = (s / segs) * Math.PI * 2;
      const c = Math.cos(phi), sn = Math.sin(phi);
      const nx = ux * c + vx * sn;
      const ny = uy * c + vy * sn;
      const nz = uz * c + vz * sn;
      verts.push(cx + nx * rad, cy + ny * rad, cz + nz * rad, nx, ny, nz);
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = base + r * (segs + 1) + s;
      const b = a + (segs + 1);
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }

  // Smooth spherical end caps
  appendEllipsoid(verts, indices, limb.a, [limb.ra, limb.ra, limb.ra], 8, segs);
  appendEllipsoid(verts, indices, limb.b, [limb.rb, limb.rb, limb.rb], 8, segs);
}

export function buildFullBodyAvatarMesh(
  gender: AvatarGender,
  measurements?: AvatarMeasurements,
): {
  vertices: Float32Array;
  indices: Uint32Array;
} {
  const spec = getAvatarSpec(gender);
  const sc = measurementScales(gender, measurements);
  const verts: number[] = [];
  const indices: number[] = [];
  const shrink = 0.003;

  // Smooth regional radial scale matching physics.wgsl
  const regionalScale = (y: number): number => {
    const wHip = Math.exp(-((y + 0.18) ** 2) / 0.018);
    const wWaist = Math.exp(-((y - 0.0) ** 2) / 0.012);
    const wBust = Math.exp(-((y - 0.20) ** 2) / 0.018);
    const sum = wHip + wWaist + wBust + 0.15;
    return (wHip * sc.hip + wWaist * sc.waist + wBust * sc.bust + 0.15) / sum;
  };

  // 1. Sculpted Torso loft
  const rings = 44;
  const segs = 44;
  const sampleTorso = (y: number, phi: number): [number, number, number] => {
    const [rx, rz, zOff] = torsoRadii(y, gender);
    const rs = regionalScale(y);
    return [(rx * rs - shrink) * Math.cos(phi), y * sc.height, (rz * rs - shrink) * Math.sin(phi) + zOff * rs];
  };

  for (let r = 0; r <= rings; r++) {
    const y = mix(spec.torsoMinY, spec.torsoMaxY, r / rings);
    const dy = 0.004;
    for (let s = 0; s <= segs; s++) {
      const phi = (s / segs) * Math.PI * 2;
      const p = sampleTorso(y, phi);
      const pu = sampleTorso(y, phi + 0.01);
      const pv = sampleTorso(Math.min(spec.torsoMaxY, y + dy), phi);
      const tu = [pu[0] - p[0], pu[1] - p[1], pu[2] - p[2]];
      const tv = [pv[0] - p[0], pv[1] - p[1], pv[2] - p[2]];
      let nx = tv[1] * tu[2] - tv[2] * tu[1];
      let ny = tv[2] * tu[0] - tv[0] * tu[2];
      let nz = tv[0] * tu[1] - tv[1] * tu[0];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      verts.push(p[0], p[1], p[2], nx, ny, nz);
    }
  }
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + (segs + 1);
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }

  // Pelvis / hip rounded bottom cap
  const [pelvisRx, pelvisRz] = torsoRadii(spec.torsoMinY, gender);
  const pelvisScale = regionalScale(spec.torsoMinY);
  appendEllipsoid(verts, indices, [0, spec.torsoMinY * sc.height, 0], [pelvisRx * pelvisScale - shrink, 0.08 * sc.height, pelvisRz * pelvisScale - shrink], 10, 24);

  // 2. Neck & Head
  appendTaperedCapsule(verts, indices, {
    a: [0, (spec.torsoMaxY - 0.03) * sc.height, 0],
    b: [0, (spec.headCenter[1] - 0.05) * sc.height, 0.004],
    ra: gender === 'male' ? 0.060 : 0.052,
    rb: gender === 'male' ? 0.056 : 0.048,
  }, 8, 18);
  appendEllipsoid(verts, indices, [spec.headCenter[0], spec.headCenter[1] * sc.height, spec.headCenter[2]], spec.headRadii, 18, 26);

  // 3. Arms & Legs (tapered capsules scaled with height & hip/bust width)
  for (let i = 0; i < spec.limbs.length; i++) {
    const limb = spec.limbs[i]!;
    const isArm = i < 4;
    const xScale = isArm ? Math.max(0.95, (sc.bust + 1) * 0.5) : Math.max(0.92, (sc.hip + 1) * 0.5);
    const rScale = isArm ? Math.sqrt(sc.bust) : Math.sqrt(sc.hip);
    appendTaperedCapsule(verts, indices, {
      a: [limb.a[0] * xScale, limb.a[1] * sc.height, limb.a[2]],
      b: [limb.b[0] * xScale, limb.b[1] * sc.height, limb.b[2]],
      ra: limb.ra * rScale - shrink,
      rb: limb.rb * rScale - shrink,
    });
  }

  // 4. Sculpted Feet resting on floorY
  const footY = spec.floorY * sc.height + 0.025;
  const footX = (gender === 'male' ? 0.108 : 0.100) * Math.max(0.92, (sc.hip + 1) * 0.5);
  appendEllipsoid(verts, indices, [-footX, footY, 0.042], [0.040, 0.026, 0.095], 10, 18);
  appendEllipsoid(verts, indices, [footX, footY, 0.042], [0.040, 0.026, 0.095], 10, 18);

  return {
    vertices: new Float32Array(verts),
    indices: new Uint32Array(indices),
  };
}
