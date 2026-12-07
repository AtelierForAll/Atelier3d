import { describe, expect, it } from 'vitest';

import { DEFAULT_FABRICS, hexToRgb, rgbToHex } from '../src/fabric/presets';

describe('DEFAULT_FABRICS', () => {
  it('ships eight unique, physically valid presets', () => {
    expect(DEFAULT_FABRICS).toHaveLength(8);
    expect(new Set(DEFAULT_FABRICS.map((fabric) => fabric.id)).size).toBe(8);
    expect(new Set(DEFAULT_FABRICS.map((fabric) => fabric.name)).size).toBe(8);

    for (const fabric of DEFAULT_FABRICS) {
      expect(fabric.id.length).toBeGreaterThan(0);
      expect(['woven', 'knit', 'sheer', 'heavy']).toContain(fabric.category);

      expect(fabric.density).toBeGreaterThan(0);
      expect(fabric.triKe).toBeGreaterThan(0);
      expect(fabric.triKa).toBeGreaterThan(0);
      expect(fabric.edgeKe).toBeGreaterThan(0);
      expect(fabric.friction).toBeGreaterThan(0);

      expect(fabric.sheen).toBeGreaterThanOrEqual(0);
      expect(fabric.sheen).toBeLessThanOrEqual(1);
      expect(fabric.roughness).toBeGreaterThanOrEqual(0);
      expect(fabric.roughness).toBeLessThanOrEqual(1);
      expect(fabric.weaveScale).toBeGreaterThan(0);

      expect(Number.isFinite(fabric.density)).toBe(true);
      expect(Number.isFinite(fabric.triKe)).toBe(true);
      expect(Number.isFinite(fabric.triKa)).toBe(true);
      expect(Number.isFinite(fabric.edgeKe)).toBe(true);
      expect(Number.isFinite(fabric.friction)).toBe(true);

      for (const channel of fabric.color) {
        expect(Number.isFinite(channel)).toBe(true);
        expect(channel).toBeGreaterThanOrEqual(0);
        expect(channel).toBeLessThanOrEqual(1);
      }
    }
  });
});

describe('colour conversion', () => {
  it('formats 0..1 channels as lowercase #rrggbb and clamps out-of-range input', () => {
    expect(rgbToHex([0, 0, 0])).toBe('#000000');
    expect(rgbToHex([1, 1, 1])).toBe('#ffffff');
    expect(rgbToHex([0.39, 0.58, 0.93])).toBe('#6394ed');
    expect(rgbToHex([-1, 2, 0.5])).toBe('#00ff80');
  });

  it('parses #rgb, #rrggbb and #rrggbbaa forms', () => {
    expect(hexToRgb('#000000')).toEqual([0, 0, 0]);
    expect(hexToRgb('#ffffff')).toEqual([1, 1, 1]);
    expect(hexToRgb('#f00')).toEqual([1, 0, 0]);
    expect(hexToRgb('#6394edff')).toEqual(hexToRgb('#6394ed'));
    expect(hexToRgb('not-a-colour')).toEqual([0, 0, 0]);
  });

  it('round-trips every preset colour through hex', () => {
    for (const fabric of DEFAULT_FABRICS) {
      const hex = rgbToHex(fabric.color);
      expect(hex).toMatch(/^#[0-9a-f]{6}$/);

      const restored = hexToRgb(hex);
      expect(restored).toHaveLength(3);
      for (let i = 0; i < 3; i += 1) {
        expect(restored[i]!).toBeCloseTo(fabric.color[i]!, 2);
        expect(Math.abs(restored[i]! - fabric.color[i]!)).toBeLessThanOrEqual(1 / 255);
      }
    }
  });

  it('round-trips 8-bit quantised channel values exactly', () => {
    for (let byte = 0; byte <= 255; byte += 17) {
      const channel = byte / 255;
      const hex = rgbToHex([channel, channel, channel]);
      expect(hexToRgb(hex)).toEqual([channel, channel, channel]);
    }
  });
});
