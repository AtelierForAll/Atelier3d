import { describe, expect, it } from 'vitest';

import {
  FIGURE_FINISHES,
  STUDIO_SCENES,
  STUDIO_UNIFORM_BYTES,
  buildDirectionalShadowMatrix,
  getFigureColor,
  packStudioUniforms,
  type FigureFinishId,
  type StudioLight,
  type StudioSceneConfig,
  type StudioSceneId,
  type Vec3Tuple,
} from '../src/sim/studioScenes';

const SCENE_IDS: StudioSceneId[] = [
  'daylight-loft',
  'white-cyclorama',
  'golden-editorial',
  'dark-runway',
  'home',
  'industrial',
  'forest',
  'courtyard',
];

const FINISH_IDS: FigureFinishId[] = ['bisque', 'porcelain', 'linen-form', 'warm-skin'];

function expectFiniteTuple(value: Vec3Tuple, label: string): void {
  expect(value, label).toHaveLength(3);
  for (const channel of value) {
    expect(Number.isFinite(channel), `${label} channel`).toBe(true);
  }
}

function expectFiniteUnit(value: Vec3Tuple, label: string): void {
  expectFiniteTuple(value, label);
  expect(Math.hypot(value[0], value[1], value[2]), `${label} length`).toBeCloseTo(1, 6);
}

function expectVec3Close(actual: ArrayLike<number>, expected: Vec3Tuple, label: string): void {
  expect(actual).toHaveLength(3);
  for (let i = 0; i < 3; i++) {
    expect(actual[i], `${label}[${i}]`).toBeCloseTo(expected[i]!, 6);
  }
}

function expectUnitLight(light: StudioLight, label: string): void {
  expectFiniteUnit(light.direction, `${label} direction`);
  expectFiniteTuple(light.color, `${label} color`);
  for (const channel of light.color) {
    expect(channel, `${label} radiance`).toBeGreaterThan(0);
  }
}

function expectSceneConfig(scene: StudioSceneConfig): void {
  expectFiniteTuple(scene.backgroundTop, `${scene.id} backgroundTop`);
  expectFiniteTuple(scene.backgroundBottom, `${scene.id} backgroundBottom`);
  expect(scene.exposure).toBeGreaterThan(0);
  expect(Number.isFinite(scene.exposure)).toBe(true);

  expectUnitLight(scene.key, `${scene.id} key`);
  expectUnitLight(scene.fill, `${scene.id} fill`);
  expectUnitLight(scene.rim, `${scene.id} rim`);

  expectFiniteTuple(scene.hemisphereSky, `${scene.id} hemisphereSky`);
  expectFiniteTuple(scene.hemisphereGround, `${scene.id} hemisphereGround`);
  expectFiniteTuple(scene.floorColor, `${scene.id} floorColor`);

  expect(scene.floorRoughness).toBeGreaterThanOrEqual(0);
  expect(scene.floorRoughness).toBeLessThanOrEqual(1);
  expect(scene.shadowStrength).toBeGreaterThanOrEqual(0);
  expect(scene.shadowStrength).toBeLessThanOrEqual(1);
}

/** Apply a column-major 4x4 matrix to a point; perspective divide into NDC. */
function projectPoint(matrix: Float32Array, point: Vec3Tuple): Vec3Tuple {
  const [x, y, z] = point;
  const clipX = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
  const clipY = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
  const clipZ = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
  const clipW = matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!;
  expect(clipW).not.toBe(0);
  return [clipX / clipW, clipY / clipW, clipZ / clipW];
}

describe('STUDIO_SCENES', () => {
  it('defines exactly the four curated scenes', () => {
    expect(Object.keys(STUDIO_SCENES).sort()).toEqual([...SCENE_IDS].sort());
    for (const id of SCENE_IDS) {
      expect(STUDIO_SCENES[id].id).toBe(id);
      expect(STUDIO_SCENES[id].name.length).toBeGreaterThan(0);
      expect(STUDIO_SCENES[id].description.length).toBeGreaterThan(0);
    }
  });

  it('has finite, calibrated values and unit light directions in every scene', () => {
    for (const id of SCENE_IDS) {
      expectSceneConfig(STUDIO_SCENES[id]);
    }
  });

  it('uses distinct backgrounds so the four looks read differently', () => {
    const tops = SCENE_IDS.map((id) => STUDIO_SCENES[id].backgroundTop.join(','));
    expect(new Set(tops).size).toBe(SCENE_IDS.length);
  });
});

describe('FIGURE_FINISHES', () => {
  it('defines exactly the four curated finishes', () => {
    expect(Object.keys(FIGURE_FINISHES).sort()).toEqual([...FINISH_IDS].sort());
    for (const id of FINISH_IDS) {
      const finish = FIGURE_FINISHES[id];
      expect(finish.id).toBe(id);
      expect(finish.name.length).toBeGreaterThan(0);
      expect(finish.description.length).toBeGreaterThan(0);
      expectFiniteTuple(finish.color, `${id} color`);
      for (const channel of finish.color) {
        expect(channel).toBeGreaterThanOrEqual(0);
        expect(channel).toBeLessThanOrEqual(1);
      }
      expect(finish.roughness).toBeGreaterThanOrEqual(0);
      expect(finish.roughness).toBeLessThanOrEqual(1);
      expect(finish.subsurface).toBeGreaterThanOrEqual(0);
      expect(finish.subsurface).toBeLessThanOrEqual(1);
      expect(finish.clearcoat).toBeGreaterThanOrEqual(0);
      expect(finish.clearcoat).toBeLessThanOrEqual(1);
    }
  });

  it('matches the specified hex albedos', () => {
    expect(getFigureColor('bisque')).toEqual([203 / 255, 184 / 255, 166 / 255]);
    expect(getFigureColor('porcelain')).toEqual([230 / 255, 227 / 255, 221 / 255]);
    expect(getFigureColor('linen-form')).toEqual([207 / 255, 197 / 255, 180 / 255]);
    expect(getFigureColor('warm-skin')).toEqual([214 / 255, 169 / 255, 140 / 255]);

    for (const id of FINISH_IDS) {
      expect(getFigureColor(id)).toEqual(FIGURE_FINISHES[id].color);
    }
  });
});

describe('buildDirectionalShadowMatrix', () => {
  const floorHeights = [0, -0.02, 0.05];

  it('returns a finite 16-float column-major matrix for every scene', () => {
    for (const id of SCENE_IDS) {
      for (const floorY of floorHeights) {
        const matrix = buildDirectionalShadowMatrix(STUDIO_SCENES[id].key.direction, floorY);
        expect(matrix).toBeInstanceOf(Float32Array);
        expect(matrix).toHaveLength(16);
        for (const value of matrix) {
          expect(Number.isFinite(value)).toBe(true);
        }
      }
    }
  });

  it('maps the floor origin into NDC x/y in [-1,1] and z in [0,1]', () => {
    for (const id of SCENE_IDS) {
      for (const floorY of floorHeights) {
        const matrix = buildDirectionalShadowMatrix(STUDIO_SCENES[id].key.direction, floorY);
        const [x, y, z] = projectPoint(matrix, [0, 0, 0]);
        expect(x, `${id} floorY=${floorY} x`).toBeGreaterThanOrEqual(-1);
        expect(x, `${id} floorY=${floorY} x`).toBeLessThanOrEqual(1);
        expect(y, `${id} floorY=${floorY} y`).toBeGreaterThanOrEqual(-1);
        expect(y, `${id} floorY=${floorY} y`).toBeLessThanOrEqual(1);
        expect(z, `${id} floorY=${floorY} z`).toBeGreaterThanOrEqual(0);
        expect(z, `${id} floorY=${floorY} z`).toBeLessThanOrEqual(1);
      }
    }
  });

  it('centres the look-at target and keeps it inside the depth range', () => {
    for (const id of SCENE_IDS) {
      const floorY = 0.1;
      const matrix = buildDirectionalShadowMatrix(STUDIO_SCENES[id].key.direction, floorY);
      const [x, y, z] = projectPoint(matrix, [0, floorY + 0.85, 0]);
      expect(x).toBeCloseTo(0, 6);
      expect(y).toBeCloseTo(0, 6);
      expect(z).toBeGreaterThan(0);
      expect(z).toBeLessThan(1);
    }
  });

  it('handles a vertical key direction without a degenerate look-at', () => {
    const matrix = buildDirectionalShadowMatrix([0, 1, 0], 0);
    for (const value of matrix) {
      expect(Number.isFinite(value)).toBe(true);
    }
    const [x, y, z] = projectPoint(matrix, [0, 0, 0]);
    expect(Math.abs(x)).toBeLessThanOrEqual(1);
    expect(Math.abs(y)).toBeLessThanOrEqual(1);
    expect(z).toBeGreaterThanOrEqual(0);
    expect(z).toBeLessThanOrEqual(1);
  });

  it('normalises a non-unit key direction', () => {
    const unit = buildDirectionalShadowMatrix([0, 1, 0], 0);
    const scaled = buildDirectionalShadowMatrix([0, 4, 0], 0);
    expect(Array.from(scaled)).toEqual(Array.from(unit));
  });
});

describe('packStudioUniforms', () => {
  it('declares a 256-byte uniform block', () => {
    expect(STUDIO_UNIFORM_BYTES).toBe(256);
  });

  it('packs exactly 64 floats / 256 bytes for every scene + finish pair', () => {
    for (const sceneId of SCENE_IDS) {
      for (const finishId of FINISH_IDS) {
        const data = packStudioUniforms(sceneId, finishId, 0);
        expect(data).toBeInstanceOf(Float32Array);
        expect(data).toHaveLength(64);
        expect(data.byteLength).toBe(STUDIO_UNIFORM_BYTES);
        for (const value of data) {
          expect(Number.isFinite(value)).toBe(true);
        }
      }
    }
  });

  it('follows the exact 64-float layout', () => {
    const floorY = -0.015;
    const scene = STUDIO_SCENES['golden-editorial'];
    const finish = FIGURE_FINISHES['warm-skin'];
    const data = packStudioUniforms('golden-editorial', 'warm-skin', floorY);

    // [0..15] light_view_proj
    expect(Array.from(data.slice(0, 16))).toEqual(
      Array.from(buildDirectionalShadowMatrix(scene.key.direction, floorY)),
    );

    // [16..19] bg_top.rgb, exposure
    expectVec3Close(data.slice(16, 19), scene.backgroundTop, 'bg_top');
    expect(data[19]).toBeCloseTo(scene.exposure, 6);

    // [20..23] bg_bottom.rgb, floorY
    expectVec3Close(data.slice(20, 23), scene.backgroundBottom, 'bg_bottom');
    expect(data[23]).toBeCloseTo(floorY, 6);

    // [24..27] key_dir, shadow_strength
    expectVec3Close(data.slice(24, 27), scene.key.direction, 'key_dir');
    expect(data[27]).toBeCloseTo(scene.shadowStrength, 6);

    // [28..31] key_color, pad
    expectVec3Close(data.slice(28, 31), scene.key.color, 'key_color');
    expect(data[31]).toBe(0);

    // [32..35] fill_dir, pad
    expectVec3Close(data.slice(32, 35), scene.fill.direction, 'fill_dir');
    expect(data[35]).toBe(0);

    // [36..39] fill_color, pad
    expectVec3Close(data.slice(36, 39), scene.fill.color, 'fill_color');
    expect(data[39]).toBe(0);

    // [40..43] rim_dir, pad
    expectVec3Close(data.slice(40, 43), scene.rim.direction, 'rim_dir');
    expect(data[43]).toBe(0);

    // [44..47] rim_color, pad
    expectVec3Close(data.slice(44, 47), scene.rim.color, 'rim_color');
    expect(data[47]).toBe(0);

    // [48..51] hemi_sky, pad
    expectVec3Close(data.slice(48, 51), scene.hemisphereSky, 'hemi_sky');
    expect(data[51]).toBe(0);

    // [52..55] hemi_ground, pad
    expectVec3Close(data.slice(52, 55), scene.hemisphereGround, 'hemi_ground');
    expect(data[55]).toBe(0);

    // [56..59] floor_color, floor_roughness
    expectVec3Close(data.slice(56, 59), scene.floorColor, 'floor_color');
    expect(data[59]).toBeCloseTo(scene.floorRoughness, 6);

    // [60..63] figure roughness, subsurface, clearcoat, pad
    expect(data[60]).toBeCloseTo(finish.roughness, 6);
    expect(data[61]).toBeCloseTo(finish.subsurface, 6);
    expect(data[62]).toBeCloseTo(finish.clearcoat, 6);
    expect(data[63]).toBe(0);
  });

  it('keeps light directions unit-length inside the packed uniform', () => {
    for (const sceneId of SCENE_IDS) {
      const data = packStudioUniforms(sceneId, 'porcelain', 0);
      for (const offset of [24, 32, 40]) {
        const direction: Vec3Tuple = [data[offset]!, data[offset + 1]!, data[offset + 2]!];
        expect(Math.hypot(...direction)).toBeCloseTo(1, 6);
      }
    }
  });
});
