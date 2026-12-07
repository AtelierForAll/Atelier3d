import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import {
  computeSkinMatrices,
  evaluateSkeletalClip,
  type BonePose,
  type RigData,
  type SkeletalAnimationMode,
  type SkinOutput,
} from '../src/sim/skeleton';

const rig = JSON.parse(
  readFileSync(new URL('../public/avatars/female.rig.json', import.meta.url), 'utf8'),
) as RigData;

const BONE_COUNT = 23;
const MAT4_FLOATS = 16;
const SLOT_COUNT = 24;
const LIMB_CAPSULE_COUNT = 8;

const ZERO_POSE: BonePose = {
  rootTranslation: [0, 0, 0],
  rotations: {},
};

function maxIdentityError(matrix: Float32Array, offset: number): number {
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  let error = 0;
  for (let i = 0; i < MAT4_FLOATS; i++) {
    error = Math.max(error, Math.abs(matrix[offset + i]! - identity[i]!));
  }
  return error;
}

/** Column-major a * b, returned as a fresh matrix. */
function multiplyMat4(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(MAT4_FLOATS);
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row]! * b[column * 4 + k]!;
      }
      out[column * 4 + row] = sum;
    }
  }
  return out;
}

function maxMatrixDifference(a: Float32Array, b: Float32Array): number {
  let error = 0;
  for (let i = 0; i < MAT4_FLOATS; i++) {
    error = Math.max(error, Math.abs(a[i]! - b[i]!));
  }
  return error;
}

function expectFiniteSkinOutput(output: SkinOutput): void {
  expect(output.skinMatrices).toBeInstanceOf(Float32Array);
  expect(output.skinMatrices.length).toBe(SLOT_COUNT * MAT4_FLOATS);
  expect(output.invPelvisMat.length).toBe(MAT4_FLOATS);
  expect(output.limbCapsules.length).toBe(LIMB_CAPSULE_COUNT * 8);

  for (const value of output.skinMatrices) {
    expect(Number.isFinite(value)).toBe(true);
  }
  for (const value of output.invPelvisMat) {
    expect(Number.isFinite(value)).toBe(true);
  }
  for (const value of output.limbCapsules) {
    expect(Number.isFinite(value)).toBe(true);
  }
}

describe('skeleton rig loading', () => {
  it('loads the 23-bone female rig with the pelvis at index 1', () => {
    expect(rig.gender).toBe('female');
    expect(rig.bones.length).toBe(BONE_COUNT);
    expect(rig.bones[1]!.name).toBe('pelvis');
    for (let i = 0; i < rig.bones.length; i++) {
      const parent = rig.bones[i]!.parent;
      expect(parent).toBeLessThan(i);
    }
  });
});

describe('computeSkinMatrices rest pose', () => {
  it('produces exact identity skin matrices for all bones', () => {
    const output = computeSkinMatrices(rig, ZERO_POSE);

    for (let i = 0; i < SLOT_COUNT; i++) {
      const error = maxIdentityError(output.skinMatrices, i * MAT4_FLOATS);
      expect(error, `slot ${i} should be identity`).toBeLessThan(1e-6);
    }

    // Pelvis inverse must also be identity at rest.
    expect(maxMatrixDifference(output.invPelvisMat, new Float32Array([
      1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    ]))).toBeLessThan(1e-6);
  });
});

describe('computeSkinMatrices inverse pelvis', () => {
  it('inverts the pelvis skin matrix on non-zero walk and dance poses', () => {
    const cases: Array<[SkeletalAnimationMode, number]> = [
      ['walk', 0.37],
      ['dance', 1.1],
    ];

    for (const [mode, time] of cases) {
      const pose = evaluateSkeletalClip(mode, time);

      let rotationEnergy = 0;
      for (const rotation of Object.values(pose.rotations)) {
        rotationEnergy += Math.abs(rotation[0]) + Math.abs(rotation[1]) + Math.abs(rotation[2]);
      }
      expect(rotationEnergy, `${mode} pose must be non-zero`).toBeGreaterThan(0.01);

      const output = computeSkinMatrices(rig, pose);
      const pelvis = output.skinMatrices.subarray(
        1 * MAT4_FLOATS,
        2 * MAT4_FLOATS,
      );
      const product = multiplyMat4(output.invPelvisMat, pelvis);
      const identity = new Float32Array([
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
      ]);

      expect(maxMatrixDifference(product, identity), `${mode} inverse`).toBeLessThan(1e-6);
    }
  });
});

describe('computeSkinMatrices limb capsules', () => {
  it('emits 8 world-space capsules with finite coordinates and positive radii', () => {
    const pose = evaluateSkeletalClip('walk', 0.42);
    const output = computeSkinMatrices(rig, pose);
    const capsules = output.limbCapsules;

    expect(capsules.length).toBe(LIMB_CAPSULE_COUNT * 8);

    for (let capsule = 0; capsule < LIMB_CAPSULE_COUNT; capsule++) {
      const base = capsule * 8;
      const ax = capsules[base]!;
      const ay = capsules[base + 1]!;
      const az = capsules[base + 2]!;
      const ra = capsules[base + 3]!;
      const bx = capsules[base + 4]!;
      const by = capsules[base + 5]!;
      const bz = capsules[base + 6]!;
      const rb = capsules[base + 7]!;

      expect(Number.isFinite(ax)).toBe(true);
      expect(Number.isFinite(ay)).toBe(true);
      expect(Number.isFinite(az)).toBe(true);
      expect(Number.isFinite(bx)).toBe(true);
      expect(Number.isFinite(by)).toBe(true);
      expect(Number.isFinite(bz)).toBe(true);

      expect(ra).toBeGreaterThan(0);
      expect(rb).toBeGreaterThan(0);
      expect(Number.isFinite(ra)).toBe(true);
      expect(Number.isFinite(rb)).toBe(true);

      // A capsule must have non-zero length in world space.
      const length = Math.hypot(bx - ax, by - ay, bz - az);
      expect(length).toBeGreaterThan(1e-4);
    }
  });
});

describe('evaluateSkeletalClip', () => {
  const modes: SkeletalAnimationMode[] = ['idle', 'walk', 'jump', 'dance'];
  const times = [0, 0.21, 0.75, 1.4, 3.3];

  it('produces finite matrices for every mode at several times', () => {
    for (const mode of modes) {
      for (const time of times) {
        const pose = evaluateSkeletalClip(mode, time);
        expect(pose.rootTranslation.length).toBe(3);
        for (const value of pose.rootTranslation) {
          expect(Number.isFinite(value)).toBe(true);
        }

        const output = computeSkinMatrices(rig, pose);
        expectFiniteSkinOutput(output);
      }
    }
  });

  it('keeps idle at the untouched rest pose', () => {
    const idle = evaluateSkeletalClip('idle', 2.75);
    expect(idle.rootTranslation).toEqual([0, 0, 0]);
    expect(Object.keys(idle.rotations)).toHaveLength(0);

    const rest = computeSkinMatrices(rig, ZERO_POSE);
    const output = computeSkinMatrices(rig, idle);
    expect(maxMatrixDifference(output.skinMatrices, rest.skinMatrices)).toBe(0);
  });

  it('never bends a knee forward during the walk cycle', () => {
    for (let i = 0; i < 120; i++) {
      const pose = evaluateSkeletalClip('walk', i / 60);
      expect(pose.rotations['calf_l']![0]).toBeGreaterThanOrEqual(0);
      expect(pose.rotations['calf_r']![0]).toBeGreaterThanOrEqual(0);
    }
  });
});
