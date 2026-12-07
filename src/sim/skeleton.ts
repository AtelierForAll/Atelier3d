// Skeletal FK + procedural animation for the baked avatar rigs.
//
// The rig is a small, fixed hierarchy (23 bones for the female rig): every bone
// stores its rest head/tail in world space, parents always come before children,
// and bone 1 is the pelvis. Poses are authored as per-bone XYZ Euler rotations
// (radians) applied around each bone's rest head, plus an optional pelvis-space
// root translation (Y is up and the avatar faces +Z).
//
// Matrices are column-major 4x4 (the same layout as WebGPU / WGSL mat4x4<f32>).

export interface RigBone {
  name: string;
  parent: number;
  head: [number, number, number];
  tail: [number, number, number];
}

export interface RigData {
  gender: 'female' | 'male';
  floorY: number;
  headY: number;
  bones: RigBone[];
}

export interface BonePose {
  /** Pelvis-space root translation (metres, Y up). */
  rootTranslation: [number, number, number];
  /** XYZ Euler rotations in radians, keyed by bone name. Missing = rest. */
  rotations: Record<string, [number, number, number]>;
}

export type SkeletalAnimationMode = 'idle' | 'walk' | 'jump' | 'dance';

export interface SkinOutput {
  /** 24 * 16 column-major mat4x4 (bones 0..22, slot 23 = identity). */
  skinMatrices: Float32Array;
  /** 16 column-major inverse of the pelvis skin matrix (bone index 1). */
  invPelvisMat: Float32Array;
  /**
   * 8 * 8 floats: [ax, ay, az, ra, bx, by, bz, rb] in world space for
   * upperarm_l, lowerarm_l, upperarm_r, lowerarm_r, thigh_l, calf_l,
   * thigh_r, calf_r.
   */
  limbCapsules: Float32Array;
}

const BONE_SLOTS = 24;
const MAT4_FLOATS = 16;
const IDENTITY_PELVIS_INDEX = 1;

function writeIdentity(out: Float32Array, offset: number): void {
  out[offset] = 1;
  out[offset + 1] = 0;
  out[offset + 2] = 0;
  out[offset + 3] = 0;
  out[offset + 4] = 0;
  out[offset + 5] = 1;
  out[offset + 6] = 0;
  out[offset + 7] = 0;
  out[offset + 8] = 0;
  out[offset + 9] = 0;
  out[offset + 10] = 1;
  out[offset + 11] = 0;
  out[offset + 12] = 0;
  out[offset + 13] = 0;
  out[offset + 14] = 0;
  out[offset + 15] = 1;
}

/**
 * Build T(head) * Rz(rz) * Ry(ry) * Rx(rx) * T(-head) directly in column-major
 * form. The translation column is head - R * head, which is exactly zero when
 * all three Euler angles are zero, keeping the rest pose bit-exact identity.
 */
function writeLocalMatrix(
  head: readonly [number, number, number],
  rx: number,
  ry: number,
  rz: number,
  out: Float32Array,
  offset: number,
): void {
  const sx = Math.sin(rx);
  const cx = Math.cos(rx);
  const sy = Math.sin(ry);
  const cy = Math.cos(ry);
  const sz = Math.sin(rz);
  const cz = Math.cos(rz);

  // R = Rz * Ry * Rx
  const r00 = cz * cy;
  const r01 = cz * sy * sx - sz * cx;
  const r02 = cz * sy * cx + sz * sx;
  const r10 = sz * cy;
  const r11 = sz * sy * sx + cz * cx;
  const r12 = sz * sy * cx - cz * sx;
  const r20 = -sy;
  const r21 = cy * sx;
  const r22 = cy * cx;

  out[offset] = r00;
  out[offset + 1] = r10;
  out[offset + 2] = r20;
  out[offset + 3] = 0;
  out[offset + 4] = r01;
  out[offset + 5] = r11;
  out[offset + 6] = r21;
  out[offset + 7] = 0;
  out[offset + 8] = r02;
  out[offset + 9] = r12;
  out[offset + 10] = r22;
  out[offset + 11] = 0;

  const hx = head[0];
  const hy = head[1];
  const hz = head[2];
  out[offset + 12] = hx - (r00 * hx + r01 * hy + r02 * hz);
  out[offset + 13] = hy - (r10 * hx + r11 * hy + r12 * hz);
  out[offset + 14] = hz - (r20 * hx + r21 * hy + r22 * hz);
  out[offset + 15] = 1;
}

/** out = a * b, all column-major. out must not alias a or b. */
function multiplyMat4(
  a: Float32Array,
  aOffset: number,
  b: Float32Array,
  bOffset: number,
  out: Float32Array,
  outOffset: number,
): void {
  const a00 = a[aOffset]!;
  const a01 = a[aOffset + 1]!;
  const a02 = a[aOffset + 2]!;
  const a03 = a[aOffset + 3]!;
  const a10 = a[aOffset + 4]!;
  const a11 = a[aOffset + 5]!;
  const a12 = a[aOffset + 6]!;
  const a13 = a[aOffset + 7]!;
  const a20 = a[aOffset + 8]!;
  const a21 = a[aOffset + 9]!;
  const a22 = a[aOffset + 10]!;
  const a23 = a[aOffset + 11]!;
  const a30 = a[aOffset + 12]!;
  const a31 = a[aOffset + 13]!;
  const a32 = a[aOffset + 14]!;
  const a33 = a[aOffset + 15]!;

  const b00 = b[bOffset]!;
  const b01 = b[bOffset + 1]!;
  const b02 = b[bOffset + 2]!;
  const b03 = b[bOffset + 3]!;
  const b10 = b[bOffset + 4]!;
  const b11 = b[bOffset + 5]!;
  const b12 = b[bOffset + 6]!;
  const b13 = b[bOffset + 7]!;
  const b20 = b[bOffset + 8]!;
  const b21 = b[bOffset + 9]!;
  const b22 = b[bOffset + 10]!;
  const b23 = b[bOffset + 11]!;
  const b30 = b[bOffset + 12]!;
  const b31 = b[bOffset + 13]!;
  const b32 = b[bOffset + 14]!;
  const b33 = b[bOffset + 15]!;

  out[outOffset] = a00 * b00 + a10 * b01 + a20 * b02 + a30 * b03;
  out[outOffset + 1] = a01 * b00 + a11 * b01 + a21 * b02 + a31 * b03;
  out[outOffset + 2] = a02 * b00 + a12 * b01 + a22 * b02 + a32 * b03;
  out[outOffset + 3] = a03 * b00 + a13 * b01 + a23 * b02 + a33 * b03;
  out[outOffset + 4] = a00 * b10 + a10 * b11 + a20 * b12 + a30 * b13;
  out[outOffset + 5] = a01 * b10 + a11 * b11 + a21 * b12 + a31 * b13;
  out[outOffset + 6] = a02 * b10 + a12 * b11 + a22 * b12 + a32 * b13;
  out[outOffset + 7] = a03 * b10 + a13 * b11 + a23 * b12 + a33 * b13;
  out[outOffset + 8] = a00 * b20 + a10 * b21 + a20 * b22 + a30 * b23;
  out[outOffset + 9] = a01 * b20 + a11 * b21 + a21 * b22 + a31 * b23;
  out[outOffset + 10] = a02 * b20 + a12 * b21 + a22 * b22 + a32 * b23;
  out[outOffset + 11] = a03 * b20 + a13 * b21 + a23 * b22 + a33 * b23;
  out[outOffset + 12] = a00 * b30 + a10 * b31 + a20 * b32 + a30 * b33;
  out[outOffset + 13] = a01 * b30 + a11 * b31 + a21 * b32 + a31 * b33;
  out[outOffset + 14] = a02 * b30 + a12 * b31 + a22 * b32 + a32 * b33;
  out[outOffset + 15] = a03 * b30 + a13 * b31 + a23 * b32 + a33 * b33;
}

/** Exact rigid-body inverse: [R^T | -R^T t]. */
function writeRigidInverse(src: Float32Array, srcOffset: number, out: Float32Array): void {
  const r00 = src[srcOffset]!;
  const r01 = src[srcOffset + 1]!;
  const r02 = src[srcOffset + 2]!;
  const r10 = src[srcOffset + 4]!;
  const r11 = src[srcOffset + 5]!;
  const r12 = src[srcOffset + 6]!;
  const r20 = src[srcOffset + 8]!;
  const r21 = src[srcOffset + 9]!;
  const r22 = src[srcOffset + 10]!;
  const tx = src[srcOffset + 12]!;
  const ty = src[srcOffset + 13]!;
  const tz = src[srcOffset + 14]!;

  out[0] = r00;
  out[1] = r10;
  out[2] = r20;
  out[3] = 0;
  out[4] = r01;
  out[5] = r11;
  out[6] = r21;
  out[7] = 0;
  out[8] = r02;
  out[9] = r12;
  out[10] = r22;
  out[11] = 0;
  out[12] = -(r00 * tx + r01 * ty + r02 * tz);
  out[13] = -(r10 * tx + r11 * ty + r12 * tz);
  out[14] = -(r20 * tx + r21 * ty + r22 * tz);
  out[15] = 1;
}

interface CapsuleSpec {
  name: string;
  headRadius: number;
  tailRadius: number;
}

// Realistic limb radii (metres). Male rigs get a slight +10% thickness bump.
const CAPSULE_SPECS: readonly CapsuleSpec[] = [
  { name: 'upperarm_l', headRadius: 0.044, tailRadius: 0.036 },
  { name: 'lowerarm_l', headRadius: 0.035, tailRadius: 0.025 },
  { name: 'upperarm_r', headRadius: 0.044, tailRadius: 0.036 },
  { name: 'lowerarm_r', headRadius: 0.035, tailRadius: 0.025 },
  { name: 'thigh_l', headRadius: 0.078, tailRadius: 0.052 },
  { name: 'calf_l', headRadius: 0.05, tailRadius: 0.032 },
  { name: 'thigh_r', headRadius: 0.078, tailRadius: 0.052 },
  { name: 'calf_r', headRadius: 0.05, tailRadius: 0.032 },
];

function writeLimbCapsules(
  rig: RigData,
  skinMatrices: Float32Array,
  out: Float32Array,
): void {
  const radiusScale = rig.gender === 'male' ? 1.1 : 1;
  for (let capsule = 0; capsule < CAPSULE_SPECS.length; capsule++) {
    const spec = CAPSULE_SPECS[capsule]!;
    const boneIndex = rig.bones.findIndex((bone) => bone.name === spec.name);
    const base = capsule * 8;

    if (boneIndex < 0) {
      // Keep the buffer well-formed even for a rig that lacks an optional bone.
      out.fill(0, base, base + 8);
      out[base + 3] = spec.headRadius * radiusScale;
      out[base + 7] = spec.tailRadius * radiusScale;
      continue;
    }

    const bone = rig.bones[boneIndex]!;
    const m = boneIndex * MAT4_FLOATS;
    const [hx, hy, hz] = bone.head;
    const [tx, ty, tz] = bone.tail;

    out[base] = skinMatrices[m]! * hx + skinMatrices[m + 4]! * hy + skinMatrices[m + 8]! * hz + skinMatrices[m + 12]!;
    out[base + 1] = skinMatrices[m + 1]! * hx + skinMatrices[m + 5]! * hy + skinMatrices[m + 9]! * hz + skinMatrices[m + 13]!;
    out[base + 2] = skinMatrices[m + 2]! * hx + skinMatrices[m + 6]! * hy + skinMatrices[m + 10]! * hz + skinMatrices[m + 14]!;
    out[base + 3] = spec.headRadius * radiusScale;
    out[base + 4] = skinMatrices[m]! * tx + skinMatrices[m + 4]! * ty + skinMatrices[m + 8]! * tz + skinMatrices[m + 12]!;
    out[base + 5] = skinMatrices[m + 1]! * tx + skinMatrices[m + 5]! * ty + skinMatrices[m + 9]! * tz + skinMatrices[m + 13]!;
    out[base + 6] = skinMatrices[m + 2]! * tx + skinMatrices[m + 6]! * ty + skinMatrices[m + 10]! * tz + skinMatrices[m + 14]!;
    out[base + 7] = spec.tailRadius * radiusScale;
  }
}

export function computeSkinMatrices(rig: RigData, pose: BonePose): SkinOutput {
  const skinMatrices = new Float32Array(BONE_SLOTS * MAT4_FLOATS);
  for (let slot = 0; slot < BONE_SLOTS; slot++) {
    writeIdentity(skinMatrices, slot * MAT4_FLOATS);
  }

  const local = new Float32Array(MAT4_FLOATS);
  const rootTranslation = pose.rootTranslation;
  const boneCount = Math.min(rig.bones.length, BONE_SLOTS - 1);

  for (let i = 0; i < boneCount; i++) {
    const bone = rig.bones[i]!;
    const rotation = pose.rotations[bone.name];
    const rx = rotation ? rotation[0] : 0;
    const ry = rotation ? rotation[1] : 0;
    const rz = rotation ? rotation[2] : 0;

    writeLocalMatrix(bone.head, rx, ry, rz, local, 0);

    // The root translation lives in pelvis space: T(root) * M_local.
    if (i === IDENTITY_PELVIS_INDEX) {
      local[12] = local[12]! + rootTranslation[0];
      local[13] = local[13]! + rootTranslation[1];
      local[14] = local[14]! + rootTranslation[2];
    }

    const parent = bone.parent;
    const destination = i * MAT4_FLOATS;
    if (parent >= 0 && parent < i) {
      multiplyMat4(skinMatrices, parent * MAT4_FLOATS, local, 0, skinMatrices, destination);
    } else {
      skinMatrices.set(local, destination);
    }
  }

  const invPelvisMat = new Float32Array(MAT4_FLOATS);
  writeRigidInverse(skinMatrices, IDENTITY_PELVIS_INDEX * MAT4_FLOATS, invPelvisMat);

  const limbCapsules = new Float32Array(CAPSULE_SPECS.length * 8);
  writeLimbCapsules(rig, skinMatrices, limbCapsules);

  return { skinMatrices, invPelvisMat, limbCapsules };
}

// ---------------------------------------------------------------------------
// Procedural animation clips
//
// Sign conventions (avatar faces +Z, Y is up):
//   * positive X on a hanging limb swings it BACKWARD, negative swings FORWARD;
//   * positive X on a calf bends the knee BACKWARD (never negative for knees);
//   * positive Y yaws toward the avatar's left;
//   * positive Z raises the left arm and lowers the right arm.
// ---------------------------------------------------------------------------

/** Smooth 0..1 ease with zero velocity at both ends. */
function smooth01(value: number): number {
  const x = Math.min(1, Math.max(0, value));
  return x * x * (3 - 2 * x);
}

function max0(value: number): number {
  return value > 0 ? value : 0;
}

function walkPose(t: number): BonePose {
  // Relaxed runway walk at ~1.0 Hz.
  const phase = Math.PI * 2 * 1.0 * t;
  const s = Math.sin(phase);
  const c = Math.cos(phase);

  const stride = 0.34; // ~20 deg alternating thigh swing
  // Non-negative knee flexion, peaking while the leg passes under the body.
  const kneeL = 0.05 + 0.45 * Math.pow(0.5 - 0.5 * c, 2);
  const kneeR = 0.05 + 0.45 * Math.pow(0.5 + 0.5 * c, 2);

  return {
    rootTranslation: [
      0.022 * s, // gentle lateral sway over the stance foot
      0.016 * (0.5 - 0.5 * Math.cos(2 * phase)), // two bobs per gait cycle
      0,
    ],
    rotations: {
      pelvis: [
        0.015 * (0.5 - 0.5 * Math.cos(2 * phase)),
        0.07 * s, // pelvis yaw: hip on the back leg leads
        -0.025 * s, // subtle hip drop
      ],
      spine_01: [0, -0.02 * s, 0.012 * s],
      spine_02: [0.015 * c, -0.05 * s, 0.01 * s], // counter-rotates the shoulders
      neck_01: [0, 0.02 * s, 0],
      upperarm_l: [-0.2 * s, 0, 0.02],
      upperarm_r: [0.2 * s, 0, -0.02],
      lowerarm_l: [-(0.14 + 0.05 * (0.5 - 0.5 * c)), 0, 0],
      lowerarm_r: [-(0.14 + 0.05 * (0.5 + 0.5 * c)), 0, 0],
      thigh_l: [stride * s, 0, 0],
      thigh_r: [-stride * s, 0, 0],
      calf_l: [kneeL, 0, 0],
      calf_r: [kneeR, 0, 0],
      foot_l: [0.1 * s, 0, 0], // toe-off as the leg trails, heel-strike as it leads
      foot_r: [-0.1 * s, 0, 0],
    },
  };
}

function jumpPose(t: number): BonePose {
  // Athletic hop: crouch -> launch -> parabolic flight -> soft landing.
  const period = 1 / 0.75; // ~0.75 Hz
  const u = (((t % period) + period) % period) / period;

  let rootY = 0;
  let pelvisPitch = 0;
  let spinePitch = 0;
  let thigh = 0;
  let calf = 0;
  let foot = 0;
  let armSwing = 0;
  let armLift = 0;
  let elbow = 0;

  if (u < 0.18) {
    // Anticipation: sink into a knee-bent crouch, arms drift back.
    const k = smooth01(u / 0.18);
    rootY = -0.085 * k;
    pelvisPitch = 0.07 * k;
    spinePitch = 0.09 * k;
    thigh = -0.45 * k;
    calf = 0.95 * k;
    foot = -0.12 * k;
    armSwing = 0.32 * k;
    armLift = 0.1 * k;
    elbow = -0.12 * k;
  } else if (u < 0.26) {
    // Launch: legs extend and arms sweep upward.
    const k = smooth01((u - 0.18) / 0.08);
    rootY = -0.085 * (1 - k) + 0.015 * k;
    pelvisPitch = 0.07 * (1 - k);
    spinePitch = 0.09 * (1 - k) - 0.02 * k;
    thigh = -0.45 * (1 - k) - 0.02 * k;
    calf = 0.95 * (1 - k) + 0.08 * k;
    foot = -0.12 * (1 - k) + 0.18 * k;
    armSwing = 0.32 * (1 - k) - 0.1 * k;
    armLift = 0.1 * (1 - k) + 0.55 * k;
    elbow = -0.12 * (1 - k) - 0.18 * k;
  } else if (u < 0.76) {
    // Flight: parabolic rise and fall with a knee tuck and lifted arms.
    const p = (u - 0.26) / 0.5;
    const arc = 4 * p * (1 - p);
    const tuck = Math.sin(Math.PI * p);
    rootY = 0.015 * (1 - p) + 0.3 * arc;
    spinePitch = -0.02 - 0.05 * tuck;
    thigh = -0.02 - 0.34 * tuck;
    calf = 0.08 + 0.62 * tuck;
    foot = 0.18 + 0.12 * tuck;
    armSwing = -0.1 - 0.1 * tuck;
    armLift = 0.55 + 1.05 * tuck;
    elbow = -0.18 - 0.22 * tuck;
  } else if (u < 0.88) {
    // Landing: feet touch, knees absorb the impact.
    const k = smooth01((u - 0.76) / 0.12);
    rootY = -0.075 * k;
    pelvisPitch = 0.07 * k;
    spinePitch = 0.09 * k;
    thigh = -0.02 - 0.46 * k;
    calf = 0.08 + 0.92 * k;
    foot = 0.18 - 0.28 * k;
    armSwing = -0.1 + 0.28 * k;
    armLift = 0.55 - 0.2 * k;
    elbow = -0.18 + 0.04 * k;
  } else {
    // Recovery to the standing rest pose.
    const k = smooth01((u - 0.88) / 0.12);
    rootY = -0.075 * (1 - k);
    pelvisPitch = 0.07 * (1 - k);
    spinePitch = 0.09 * (1 - k);
    thigh = -0.48 * (1 - k);
    calf = 1.0 * (1 - k);
    foot = -0.1 * (1 - k);
    armSwing = 0.18 * (1 - k);
    armLift = 0.35 * (1 - k);
    elbow = -0.14 * (1 - k);
  }

  return {
    rootTranslation: [0, rootY, 0],
    rotations: {
      pelvis: [pelvisPitch, 0, 0],
      spine_01: [0.5 * spinePitch, 0, 0],
      spine_02: [0.5 * spinePitch, 0, 0],
      upperarm_l: [armSwing, 0, armLift],
      upperarm_r: [armSwing, 0, -armLift],
      lowerarm_l: [elbow, 0, 0],
      lowerarm_r: [elbow, 0, 0],
      thigh_l: [thigh, 0, 0],
      thigh_r: [thigh, 0, 0],
      calf_l: [max0(calf), 0, 0],
      calf_r: [max0(calf), 0, 0],
      foot_l: [foot, 0, 0],
      foot_r: [foot, 0, 0],
    },
  };
}

function dancePose(t: number): BonePose {
  // Graceful rumba/ballet twirl at ~0.6 Hz with a continuous pelvis spin.
  const w = Math.PI * 2 * 0.6;
  const phase = w * t;
  const s = Math.sin(phase);
  const c = Math.cos(phase);
  const s2 = Math.sin(2 * phase);
  const spin = w * t;

  // Curved, lifted arms with soft rhythmic offsets.
  const leftLift = 1.05 + 0.12 * s;
  const rightLift = 1.05 - 0.12 * s;
  const leftElbow = -0.45 - 0.1 * s;
  const rightElbow = -0.45 + 0.1 * s;

  return {
    rootTranslation: [
      0.03 * s, // hip sway
      0.014 * (0.5 - 0.5 * Math.cos(2 * phase)), // gentle rise and fall
      0.012 * s2,
    ],
    rotations: {
      pelvis: [0.02 * s2, spin + 0.05 * s, 0.06 * s],
      spine_01: [0.015 * s2, -0.03 * s, -0.02 * s],
      spine_02: [0.03 * s2, -0.12 * s - 0.03 * s2, -0.02 * s], // counter-twist
      neck_01: [0, 0.04 * s, 0],
      upperarm_l: [-0.18 + 0.06 * s, 0, leftLift],
      upperarm_r: [-0.18 - 0.06 * s, 0, -rightLift],
      lowerarm_l: [leftElbow, 0, 0.35],
      lowerarm_r: [rightElbow, 0, -0.35],
      thigh_l: [0.14 * s, 0, 0],
      thigh_r: [-0.14 * s, 0, 0],
      calf_l: [0.1 + 0.16 * (0.5 - 0.5 * c), 0, 0], // rhythmic knee bend
      calf_r: [0.1 + 0.16 * (0.5 + 0.5 * c), 0, 0],
      foot_l: [0.16 + 0.05 * s, 0, 0], // softly pointed toes
      foot_r: [0.16 - 0.05 * s, 0, 0],
    },
  };
}

export function evaluateSkeletalClip(mode: SkeletalAnimationMode, t: number): BonePose {
  switch (mode) {
    case 'walk':
      return walkPose(t);
    case 'jump':
      return jumpPose(t);
    case 'dance':
      return dancePose(t);
    case 'idle':
    default:
      return {
        rootTranslation: [0, 0, 0],
        rotations: {},
      };
  }
}
