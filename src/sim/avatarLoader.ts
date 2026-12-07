// Loader for baked CC0 MakeHuman/MPFB2 avatar meshes (.bin) and 3D float16 SDF volumes (.sdf)
import type { AvatarMeasurements } from '../types';
import { measurementScales, type AvatarGender } from './avatar';

export interface LoadedAvatarMesh {
  vertices: Float32Array; // interleaved pos.xyz + norm.xyz (numVerts * 6)
  indices: Uint32Array;
  floorY: number;
  headY: number;
}

export interface LoadedAvatarSdf {
  nx: number;
  ny: number;
  nz: number;
  min: [number, number, number];
  max: [number, number, number];
  dataF16: Uint16Array;
}

export interface LoadedAvatar {
  gender: AvatarGender;
  mesh: LoadedAvatarMesh;
  sdf: LoadedAvatarSdf;
}

export async function loadAvatar(baseUrl: string, gender: AvatarGender): Promise<LoadedAvatar> {
  const [meshBuf, sdfBuf] = await Promise.all([
    fetch(`${baseUrl}avatars/${gender}.bin`).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch avatars/${gender}.bin (${r.status})`);
      return r.arrayBuffer();
    }),
    fetch(`${baseUrl}avatars/${gender}.sdf`).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch avatars/${gender}.sdf (${r.status})`);
      return r.arrayBuffer();
    }),
  ]);

  const mU32 = new Uint32Array(meshBuf, 0, 2);
  const mF32 = new Float32Array(meshBuf, 8, 2);
  const numVerts = mU32[0]!;
  const numIndices = mU32[1]!;
  const floorY = mF32[0]!;
  const headY = mF32[1]!;

  const vertByteLen = numVerts * 6 * 4;
  const vertices = new Float32Array(meshBuf, 16, numVerts * 6);
  const indices = new Uint32Array(meshBuf, 16 + vertByteLen, numIndices);

  const sU32 = new Uint32Array(sdfBuf, 0, 4);
  const sF32 = new Float32Array(sdfBuf, 16, 8);
  const nx = sU32[0]!;
  const ny = sU32[1]!;
  const nz = sU32[2]!;
  const min: [number, number, number] = [sF32[0]!, sF32[1]!, sF32[2]!];
  const max: [number, number, number] = [sF32[4]!, sF32[5]!, sF32[6]!];
  const dataF16 = new Uint16Array(sdfBuf, 48, nx * ny * nz);

  return {
    gender,
    mesh: { vertices, indices, floorY, headY },
    sdf: { nx, ny, nz, min, max, dataF16 },
  };
}

/** Apply live parametric Bust/Waist/Hip/Height deformation matching physics.wgsl regional_scale(). */
export function deformAvatarVertices(
  baseVerts: Float32Array,
  gender: AvatarGender,
  measurements?: AvatarMeasurements,
): Float32Array {
  const sc = measurementScales(gender, measurements);
  if (
    Math.abs(sc.bust - 1) < 1e-4 &&
    Math.abs(sc.waist - 1) < 1e-4 &&
    Math.abs(sc.hip - 1) < 1e-4 &&
    Math.abs(sc.height - 1) < 1e-4
  ) {
    return baseVerts;
  }
  const out = new Float32Array(baseVerts.length);
  const numVerts = baseVerts.length / 6;
  for (let i = 0; i < numVerts; i++) {
    const off = i * 6;
    const x = baseVerts[off + 0]!;
    const y = baseVerts[off + 1]!;
    const z = baseVerts[off + 2]!;
    const wHip = Math.exp(-((y + 0.18) ** 2) / 0.018);
    const wWaist = Math.exp(-(y * y) / 0.012);
    const wBust = Math.exp(-((y - 0.20) ** 2) / 0.018);
    const rs = (wHip * sc.hip + wWaist * sc.waist + wBust * sc.bust + 0.15) / (wHip + wWaist + wBust + 0.15);

    out[off + 0] = x * rs;
    out[off + 1] = y * sc.height;
    out[off + 2] = z * rs;
    // Transform normal by inverse-transpose of local scale
    let nx = baseVerts[off + 3]! / rs;
    let ny = baseVerts[off + 4]! / sc.height;
    let nz = baseVerts[off + 5]! / rs;
    const nl = Math.hypot(nx, ny, nz) || 1;
    out[off + 3] = nx / nl;
    out[off + 4] = ny / nl;
    out[off + 5] = nz / nl;
  }
  return out;
}
