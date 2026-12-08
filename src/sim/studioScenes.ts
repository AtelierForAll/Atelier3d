// Atelier 3D — Studio Scenes & Figure Finishes
//
// Curated photographic studio presets for the WebGPU viewport. Every scene is
// authored as linear-ish RGB radiance (0..1 base colours, HDR light intensities)
// so the WGSL shader can consume the values directly without gamma surprises.
//
// The studio uniform block is intentionally fixed at 64 floats (16 x vec4<f32>)
// so it maps 1:1 onto a single WGSL `struct` with 256-byte size / alignment.

export type StudioSceneId = 'daylight-loft' | 'white-cyclorama' | 'golden-editorial' | 'dark-runway';

export type FigureFinishId = 'bisque' | 'porcelain' | 'linen-form' | 'warm-skin';

/** 64 floats = 16 x vec4<f32> = 256 bytes. Must match the WGSL uniform struct. */
export const STUDIO_UNIFORM_BYTES = 256;

export type Vec3Tuple = [number, number, number];

export interface StudioLight {
  /** Unit vector pointing *toward* the light (from the figure). */
  direction: Vec3Tuple;
  /** Linear-ish RGB radiance of the light. */
  color: Vec3Tuple;
}

/** A fully calibrated fashion-studio lighting environment. */
export interface StudioSceneConfig {
  id: StudioSceneId;
  name: string;
  description: string;
  /** Upper backdrop / cyc colour. */
  backgroundTop: Vec3Tuple;
  /** Lower backdrop / cyc colour, blended toward the floor. */
  backgroundBottom: Vec3Tuple;
  /** Exposure multiplier applied to the lit result. */
  exposure: number;
  /** Primary key light. */
  key: StudioLight;
  /** Soft fill light opposite the key. */
  fill: StudioLight;
  /** Rim / hair light for figure separation. */
  rim: StudioLight;
  /** Hemisphere ambient sky colour. */
  hemisphereSky: Vec3Tuple;
  /** Hemisphere ambient bounce / ground colour. */
  hemisphereGround: Vec3Tuple;
  /** Matte studio floor albedo. */
  floorColor: Vec3Tuple;
  /** Floor roughness (0 = mirror, 1 = fully diffuse). */
  floorRoughness: number;
  /** Strength of the projected key-light floor shadow (0..1). */
  shadowStrength: number;
}

/** A mannequin / figure material finish. */
export interface FigureFinishConfig {
  id: FigureFinishId;
  name: string;
  description: string;
  /** Linear-ish base albedo (0..1). */
  color: Vec3Tuple;
  /** Surface roughness (0 = gloss, 1 = matte). */
  roughness: number;
  /** Subtle subsurface / light-wrap amount (0..1). */
  subsurface: number;
  /** Subtle clearcoat layer (0..1). */
  clearcoat: number;
}

/** Normalise a direction and return it as a unit tuple. */
function dir(towardX: number, towardY: number, towardZ: number): Vec3Tuple {
  const length = Math.hypot(towardX, towardY, towardZ) || 1;
  return [towardX / length, towardY / length, towardZ / length];
}

/** Convert a hex sRGB triplet into a 0..1 linear-ish tuple. */
function hexToRgb(hex: string): Vec3Tuple {
  const value = Number.parseInt(hex.replace('#', ''), 16);
  return [((value >> 16) & 0xff) / 255, ((value >> 8) & 0xff) / 255, (value & 0xff) / 255];
}

// ---------------------------------------------------------------------------
// Studio scenes
// ---------------------------------------------------------------------------

export const STUDIO_SCENES: Record<StudioSceneId, StudioSceneConfig> = {
  'daylight-loft': {
    id: 'daylight-loft',
    name: 'Tokyo Daylight Loft',
    description:
      'Warm cream-plaster loft washed by a soft side window key, with cool open-sky fill and a pale oak-and-concrete floor.',
    backgroundTop: [0.88, 0.83, 0.74],
    backgroundBottom: [0.66, 0.59, 0.5],
    exposure: 1.05,
    key: {
      direction: dir(-0.62, 0.46, 0.64),
      color: [2.55, 2.34, 2.02],
    },
    fill: {
      direction: dir(0.56, 0.28, -0.58),
      color: [0.62, 0.74, 0.92],
    },
    rim: {
      direction: dir(0.08, 0.52, -0.85),
      color: [0.92, 0.85, 0.72],
    },
    hemisphereSky: [0.54, 0.62, 0.74],
    hemisphereGround: [0.42, 0.36, 0.29],
    floorColor: [0.56, 0.48, 0.37],
    floorRoughness: 0.72,
    shadowStrength: 0.54,
  },

  'white-cyclorama': {
    id: 'white-cyclorama',
    name: 'White Cyclorama',
    description:
      'Bright, seamless white e-commerce sweep with balanced wrap lighting and the soft grounded shadow of a CLO3D lookbook.',
    backgroundTop: [0.97, 0.97, 0.98],
    backgroundBottom: [0.86, 0.87, 0.89],
    exposure: 1.16,
    key: {
      direction: dir(-0.36, 0.72, 0.59),
      color: [2.08, 2.08, 2.14],
    },
    fill: {
      direction: dir(0.64, 0.44, 0.36),
      color: [1.24, 1.28, 1.36],
    },
    rim: {
      direction: dir(0.1, 0.5, -0.86),
      color: [1.02, 1.02, 1.04],
    },
    hemisphereSky: [0.86, 0.88, 0.93],
    hemisphereGround: [0.72, 0.73, 0.76],
    floorColor: [0.83, 0.84, 0.86],
    floorRoughness: 0.6,
    shadowStrength: 0.32,
  },

  'golden-editorial': {
    id: 'golden-editorial',
    name: 'Golden Editorial',
    description:
      'Low-angle sunset key rakes across the figure while a twilight-blue fill holds the shadows, carving rich fold contrast.',
    backgroundTop: [0.82, 0.53, 0.3],
    backgroundBottom: [0.28, 0.25, 0.33],
    exposure: 1.1,
    key: {
      direction: dir(-0.72, 0.29, 0.63),
      color: [3.2, 2.06, 1.04],
    },
    fill: {
      direction: dir(0.68, 0.34, -0.52),
      color: [0.56, 0.66, 1.0],
    },
    rim: {
      direction: dir(0.04, 0.2, -0.98),
      color: [1.48, 1.08, 0.9],
    },
    hemisphereSky: [0.38, 0.43, 0.63],
    hemisphereGround: [0.35, 0.24, 0.16],
    floorColor: [0.43, 0.32, 0.25],
    floorRoughness: 0.58,
    shadowStrength: 0.58,
  },

  'dark-runway': {
    id: 'dark-runway',
    name: 'Dark Runway',
    description:
      'Dramatic overhead spot and a hard rim isolate the silhouette on a charcoal stage, with only the faintest cool fill.',
    backgroundTop: [0.085, 0.09, 0.105],
    backgroundBottom: [0.024, 0.027, 0.034],
    exposure: 1.0,
    key: {
      direction: dir(0.06, 0.95, 0.3),
      color: [2.82, 2.76, 2.66],
    },
    fill: {
      direction: dir(-0.56, 0.2, 0.62),
      color: [0.3, 0.36, 0.48],
    },
    rim: {
      direction: dir(0.24, 0.36, -0.9),
      color: [3.2, 3.08, 2.94],
    },
    hemisphereSky: [0.14, 0.16, 0.21],
    hemisphereGround: [0.05, 0.05, 0.06],
    floorColor: [0.13, 0.135, 0.15],
    floorRoughness: 0.44,
    shadowStrength: 0.72,
  },
};

// ---------------------------------------------------------------------------
// Figure finishes
// ---------------------------------------------------------------------------

export const FIGURE_FINISHES: Record<FigureFinishId, FigureFinishConfig> = {
  bisque: {
    id: 'bisque',
    name: 'Warm Bisque Mannequin',
    description:
      'Warm clay-and-terracotta cream with a completely matte hand, like an unglazed sculpting mannequin.',
    color: hexToRgb('#cbb8a6'),
    roughness: 0.82,
    subsurface: 0.12,
    clearcoat: 0.02,
  },
  porcelain: {
    id: 'porcelain',
    name: 'Porcelain White',
    description:
      'Clean gallery-white porcelain with a soft matte body and a whisper of clearcoat catching the key light.',
    color: hexToRgb('#e6e3dd'),
    roughness: 0.42,
    subsurface: 0.05,
    clearcoat: 0.35,
  },
  'linen-form': {
    id: 'linen-form',
    name: "Linen Dress Form",
    description:
      'Natural tailor’s oatmeal linen with a dry, very matte weave that reads like a padded dress form.',
    color: hexToRgb('#cfc5b4'),
    roughness: 0.9,
    subsurface: 0.0,
    clearcoat: 0.0,
  },
  'warm-skin': {
    id: 'warm-skin',
    name: 'Natural Warm Skin',
    description:
      'Soft warm skin tone with a gentle subsurface wrap that keeps edges luminous under low-angle light.',
    color: hexToRgb('#d6a98c'),
    roughness: 0.62,
    subsurface: 0.45,
    clearcoat: 0.06,
  },
};

/** Linear-ish RGB albedo for a figure finish. */
export function getFigureColor(finishId: FigureFinishId): Vec3Tuple {
  const color = FIGURE_FINISHES[finishId].color;
  return [color[0], color[1], color[2]];
}

// ---------------------------------------------------------------------------
// Shadow matrix
// ---------------------------------------------------------------------------

/** Column-major 4x4 view matrix (right-handed, camera looks down -Z). */
function mat4LookAt(eye: Vec3Tuple, target: Vec3Tuple, up: Vec3Tuple): Float32Array {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl;
  zy /= zl;
  zz /= zl;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl;
  xy /= xl;
  xz /= xl;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
    -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
    -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
    1,
  ]);
}

/** Column-major orthographic projection with WebGPU clip depth in [0, 1]. */
function mat4OrthoOffCenter(
  halfWidth: number,
  halfHeight: number,
  near: number,
  far: number,
): Float32Array {
  const depth = 1 / (far - near);
  return new Float32Array([
    1 / halfWidth, 0, 0, 0,
    0, 1 / halfHeight, 0, 0,
    0, 0, -depth, 0,
    0, 0, -near * depth, 1,
  ]);
}

/** Column-major 4x4 matrix product `a * b`. */
function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

/**
 * Orthographic light view-projection for the studio floor shadow.
 *
 * The virtual light camera sits at `keyDir * 2.5` and looks at the figure's
 * mid-torso (`[0, floorY + 0.85, 0]`). The 1.9 x 2.3 m frustum fully contains
 * the avatar, garment and the ground shadow it casts.
 *
 * Returns a column-major 4x4 matrix with WebGPU depth in [0, 1].
 */
export function buildDirectionalShadowMatrix(
  keyDir: Vec3Tuple,
  floorY: number,
): Float32Array {
  const length = Math.hypot(keyDir[0], keyDir[1], keyDir[2]) || 1;
  const direction: Vec3Tuple = [keyDir[0] / length, keyDir[1] / length, keyDir[2] / length];

  const eye: Vec3Tuple = [direction[0] * 2.5, direction[1] * 2.5, direction[2] * 2.5];
  const target: Vec3Tuple = [0, floorY + 0.85, 0];

  // Avoid a degenerate look-at when the key is almost perfectly vertical.
  const up: Vec3Tuple = Math.abs(direction[1]) > 0.999 ? [0, 0, 1] : [0, 1, 0];

  const view = mat4LookAt(eye, target, up);
  const projection = mat4OrthoOffCenter(0.95, 1.15, 0.2, 6.0);
  return mat4Mul(projection, view);
}

// ---------------------------------------------------------------------------
// Uniform packing
// ---------------------------------------------------------------------------

/** Writes a vec3 into `out` at float offset `offset`. */
function writeVec3(out: Float32Array, offset: number, value: Vec3Tuple): void {
  out[offset] = value[0];
  out[offset + 1] = value[1];
  out[offset + 2] = value[2];
}

/**
 * Pack the selected scene + finish into the exact 64-float studio uniform.
 *
 * Layout (floats):
 *   [ 0..15] light_view_proj (column-major mat4x4)
 *   [16..19] bg_top.rgb, exposure
 *   [20..23] bg_bottom.rgb, floorY
 *   [24..27] key_dir.xyz (unit, toward light), shadow_strength
 *   [28..31] key_color.rgb (radiance), 0
 *   [32..35] fill_dir.xyz (unit, toward light), 0
 *   [36..39] fill_color.rgb, 0
 *   [40..43] rim_dir.xyz (unit, toward light), 0
 *   [44..47] rim_color.rgb, 0
 *   [48..51] hemi_sky.rgb, 0
 *   [52..55] hemi_ground.rgb, 0
 *   [56..59] floor_color.rgb, floor_roughness
 *   [60..63] figure.roughness, figure.subsurface, figure.clearcoat, 0
 */
export function packStudioUniforms(
  sceneId: StudioSceneId,
  finishId: FigureFinishId,
  floorY: number,
): Float32Array {
  const scene = STUDIO_SCENES[sceneId];
  const finish = FIGURE_FINISHES[finishId];
  const out = new Float32Array(64);

  const shadowMatrix = buildDirectionalShadowMatrix(scene.key.direction, floorY);
  out.set(shadowMatrix, 0);

  writeVec3(out, 16, scene.backgroundTop);
  out[19] = scene.exposure;

  writeVec3(out, 20, scene.backgroundBottom);
  out[23] = floorY;

  writeVec3(out, 24, scene.key.direction);
  out[27] = scene.shadowStrength;

  writeVec3(out, 28, scene.key.color);

  writeVec3(out, 32, scene.fill.direction);
  writeVec3(out, 36, scene.fill.color);

  writeVec3(out, 40, scene.rim.direction);
  writeVec3(out, 44, scene.rim.color);

  writeVec3(out, 48, scene.hemisphereSky);
  writeVec3(out, 52, scene.hemisphereGround);

  writeVec3(out, 56, scene.floorColor);
  out[59] = scene.floorRoughness;

  out[60] = finish.roughness;
  out[61] = finish.subsurface;
  out[62] = finish.clearcoat;
  out[63] = 0;

  return out;
}
