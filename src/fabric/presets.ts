import type { FabricPreset } from '../types';

/**
 * Curated, physically calibrated fabric library for NeDO cloth simulation.
 *
 * Densities are real-world areal mass (kg/m²), bending values are NeDO edge
 * stiffness (`edgeKe`), and stretch values map to the triangle stretch
 * stiffness (`triKe`). Colours are stored as linear-ish sRGB triplets in 0..1.
 */
export const DEFAULT_FABRICS: FabricPreset[] = [
  {
    id: 'silk-charmeuse',
    name: 'Silk Charmeuse',
    category: 'sheer',
    description:
      'Liquid-drape mulberry silk with a mirrored face and matte reverse. Catches light like poured champagne.',
    density: 0.09,
    triKe: 4.0,
    triKa: 12.0,
    edgeKe: 0.00025,
    friction: 0.35,
    color: [0.93, 0.87, 0.73],
    sheen: 0.85,
    roughness: 0.28,
    weaveScale: 10,
  },
  {
    id: 'cotton-poplin',
    name: 'Cotton Poplin',
    category: 'woven',
    description:
      'Crisp, tightly woven shirting cotton with a dry hand and clean architectural folds.',
    density: 0.14,
    triKe: 7.5,
    triKa: 20.0,
    edgeKe: 0.0012,
    friction: 0.48,
    color: [0.39, 0.58, 0.93],
    sheen: 0.12,
    roughness: 0.72,
    weaveScale: 16,
  },
  {
    id: 'belgian-linen',
    name: 'Belgian Linen',
    category: 'woven',
    description:
      'Slubby long-staple flax with body and breathability. Softens with every wash while keeping its dry structure.',
    density: 0.21,
    triKe: 9.0,
    triKa: 24.0,
    edgeKe: 0.0018,
    friction: 0.56,
    color: [0.82, 0.76, 0.63],
    sheen: 0.18,
    roughness: 0.78,
    weaveScale: 18,
  },
  {
    id: 'raw-indigo-denim',
    name: 'Raw Indigo Denim',
    category: 'heavy',
    description:
      '14 oz rigid selvedge denim, rope-dyed indigo with a stiff, sculpting hand that fades with wear.',
    density: 0.38,
    triKe: 22.0,
    triKa: 45.0,
    edgeKe: 0.0045,
    friction: 0.72,
    color: [0.1, 0.14, 0.3],
    sheen: 0.04,
    roughness: 0.9,
    weaveScale: 22,
  },
  {
    id: 'cotton-jersey',
    name: 'Cotton Jersey',
    category: 'knit',
    description:
      'Fine-gauge single knit with four-way recovery and a fluid, second-skin drape.',
    density: 0.18,
    triKe: 5.5,
    triKa: 14.0,
    edgeKe: 0.0005,
    friction: 0.52,
    color: [0.55, 0.64, 0.51],
    sheen: 0.08,
    roughness: 0.82,
    weaveScale: 12,
  },
  {
    id: 'silk-organza',
    name: 'Silk Organza',
    category: 'sheer',
    description:
      'Featherweight sheer silk with a papery snap. Holds volume and translucency at once.',
    density: 0.05,
    triKe: 3.5,
    triKa: 9.5,
    edgeKe: 0.0022,
    friction: 0.3,
    color: [0.94, 0.71, 0.73],
    sheen: 0.65,
    roughness: 0.32,
    weaveScale: 24,
  },
  {
    id: 'wool-crepe',
    name: 'Wool Crepe',
    category: 'heavy',
    description:
      'Dense worsted wool crepe with a pebbled surface and a fluid, weighty fall.',
    density: 0.28,
    triKe: 8.5,
    triKa: 26.0,
    edgeKe: 0.0014,
    friction: 0.6,
    color: [0.4, 0.09, 0.16],
    sheen: 0.06,
    roughness: 0.86,
    weaveScale: 20,
  },
  {
    id: 'scuba-neoprene',
    name: 'Scuba Neoprene',
    category: 'heavy',
    description:
      'Bonded double-knit with memory and structure. Sculpts clean architectural shapes without a hem.',
    density: 0.34,
    triKe: 14.0,
    triKa: 32.0,
    edgeKe: 0.0055,
    friction: 0.78,
    color: [0.18, 0.2, 0.23],
    sheen: 0.03,
    roughness: 0.92,
    weaveScale: 8,
  },
];

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

/** Convert a 0..1 sRGB triplet to a lowercase `#rrggbb` string. */
export function rgbToHex(rgb: [number, number, number]): string {
  const toByte = (channel: number): string =>
    Math.round(clamp01(channel) * 255)
      .toString(16)
      .padStart(2, '0');

  return `#${toByte(rgb[0])}${toByte(rgb[1])}${toByte(rgb[2])}`;
}

/** Convert a `#rgb`, `#rrggbb`, or `#rrggbbaa` string to a 0..1 sRGB triplet. */
export function hexToRgb(hex: string): [number, number, number] {
  let normalized = hex.trim().replace(/^#/, '');

  if (normalized.length === 3) {
    normalized = normalized
      .split('')
      .map((character) => character + character)
      .join('');
  }

  if (normalized.length === 8) {
    normalized = normalized.slice(0, 6);
  }

  if (!/^[0-9a-fA-F]{6}$/.test(normalized)) {
    return [0, 0, 0];
  }

  const r = parseInt(normalized.slice(0, 2), 16) / 255;
  const g = parseInt(normalized.slice(2, 4), 16) / 255;
  const b = parseInt(normalized.slice(4, 6), 16) / 255;

  return [r, g, b];
}
