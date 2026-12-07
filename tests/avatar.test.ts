import { describe, expect, it } from 'vitest';

import { buildFullBodyAvatarMesh } from '../src/sim/avatar';
import type { AvatarMeasurements } from '../src/types';

const FLOATS_PER_VERTEX = 6; // xyz position + xyz normal

interface AvatarMesh {
  vertices: Float32Array;
  indices: Uint32Array;
}

function ySpan(mesh: AvatarMesh): number {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < mesh.vertices.length; i += FLOATS_PER_VERTEX) {
    const y = mesh.vertices[i + 1]!;
    if (y < min) min = y;
    if (y > max) max = y;
  }
  return max - min;
}

function expectValidAvatarMesh(mesh: AvatarMesh): void {
  expect(mesh.vertices.length).toBeGreaterThan(0);
  expect(mesh.vertices.length % FLOATS_PER_VERTEX).toBe(0);

  const vertexCount = mesh.vertices.length / FLOATS_PER_VERTEX;
  expect(vertexCount).toBeGreaterThan(100);

  for (const value of mesh.vertices) {
    expect(Number.isFinite(value)).toBe(true);
  }

  expect(mesh.indices.length).toBeGreaterThan(0);
  expect(mesh.indices.length % 3).toBe(0);
  for (const index of mesh.indices) {
    expect(Number.isInteger(index)).toBe(true);
    expect(index).toBeLessThan(vertexCount);
  }
}

describe('buildFullBodyAvatarMesh', () => {
  it('builds a finite, index-valid female avatar', () => {
    const mesh = buildFullBodyAvatarMesh('female');
    expectValidAvatarMesh(mesh);
    expect(ySpan(mesh)).toBeGreaterThan(1.4);
  });

  it('builds a finite, index-valid male avatar taller than the female mesh', () => {
    const female = buildFullBodyAvatarMesh('female');
    const male = buildFullBodyAvatarMesh('male');

    expectValidAvatarMesh(female);
    expectValidAvatarMesh(male);
    expect(ySpan(male)).toBeGreaterThan(ySpan(female));
  });

  it('accepts custom measurements and validates the resulting mesh', () => {
    const custom: AvatarMeasurements = {
      bustCm: 100,
      waistCm: 76,
      hipCm: 104,
      heightCm: 180,
    };
    const mesh = buildFullBodyAvatarMesh('female', custom);
    expectValidAvatarMesh(mesh);
    expect(ySpan(mesh)).toBeGreaterThan(1.4);
  });

  it('scales the vertical span when heightCm increases', () => {
    const base: AvatarMeasurements = {
      bustCm: 88,
      waistCm: 68,
      hipCm: 96,
      heightCm: 160,
    };
    const tall: AvatarMeasurements = {
      ...base,
      heightCm: 192,
    };

    const shortMesh = buildFullBodyAvatarMesh('female', base);
    const tallMesh = buildFullBodyAvatarMesh('female', tall);

    expectValidAvatarMesh(shortMesh);
    expectValidAvatarMesh(tallMesh);
    expect(ySpan(tallMesh)).toBeGreaterThan(ySpan(shortMesh));
  });
});
