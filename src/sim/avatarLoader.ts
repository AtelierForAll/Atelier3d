// Loader for baked CC0 MakeHuman/MPFB2 skinned avatar meshes (.bin), 23-bone rigs (.rig.json), and 3D SDFs (.sdf)
import type { AvatarMeasurements } from '../types';
import { measurementScales, type AvatarGender } from './avatar';
import type { RigData } from './skeleton';

export const SKINNED_VERTEX_STRIDE = 44; // pos(3f) + norm(3f) + joints(4u8) + weights(4f)

export interface LoadedAvatarMesh {
  numVerts: number;
  vertexBytes: Uint8Array; // numVerts * 44 bytes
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
  rig: RigData;
  sdf: LoadedAvatarSdf;
}

export const AVATAR_ASSET_VERSION = 'v0.2.1';

export async function loadAvatar(baseUrl: string, gender: AvatarGender): Promise<LoadedAvatar> {
  const q = `?v=${AVATAR_ASSET_VERSION}`;
  const [meshBuf, rig, sdfBuf] = await Promise.all([
    fetch(`${baseUrl}avatars/${gender}.bin${q}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch avatars/${gender}.bin (${r.status})`);
      return r.arrayBuffer();
    }),
    fetch(`${baseUrl}avatars/${gender}.rig.json${q}`).then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch avatars/${gender}.rig.json (${r.status})`);
      return r.json() as Promise<RigData>;
    }),
    fetch(`${baseUrl}avatars/${gender}.sdf${q}`).then((r) => {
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

  const vertByteLen = numVerts * SKINNED_VERTEX_STRIDE;
  const vertexBytes = new Uint8Array(meshBuf, 16, vertByteLen);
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
    mesh: { numVerts, vertexBytes, indices, floorY, headY },
    rig,
    sdf: { nx, ny, nz, min, max, dataF16 },
  };
}

/** Apply live parametric Bust/Waist/Hip/Height deformation to 44-byte skinned vertices (preserving joints/weights). */
export function deformSkinnedVertices(
  mesh: LoadedAvatarMesh,
  gender: AvatarGender,
  measurements?: AvatarMeasurements,
): Uint8Array {
  const sc = measurementScales(gender, measurements);
  if (
    Math.abs(sc.bust - 1) < 1e-4 &&
    Math.abs(sc.waist - 1) < 1e-4 &&
    Math.abs(sc.hip - 1) < 1e-4 &&
    Math.abs(sc.height - 1) < 1e-4
  ) {
    return mesh.vertexBytes;
  }
  const outBytes = new Uint8Array(mesh.vertexBytes);
  const f32 = new Float32Array(outBytes.buffer, outBytes.byteOffset, outBytes.byteLength / 4);
  for (let i = 0; i < mesh.numVerts; i++) {
    const fo = i * 11;
    const x = f32[fo + 0]!;
    const y = f32[fo + 1]!;
    const z = f32[fo + 2]!;
    const wHip = Math.exp(-((y + 0.18) ** 2) / 0.018);
    const wWaist = Math.exp(-(y * y) / 0.012);
    const wBust = Math.exp(-((y - 0.20) ** 2) / 0.018);
    const rs = (wHip * sc.hip + wWaist * sc.waist + wBust * sc.bust + 0.15) / (wHip + wWaist + wBust + 0.15);

    f32[fo + 0] = x * rs;
    f32[fo + 1] = y * sc.height;
    f32[fo + 2] = z * rs;
    let nx = f32[fo + 3]! / rs;
    let ny = f32[fo + 4]! / sc.height;
    let nz = f32[fo + 5]! / rs;
    const nl = Math.hypot(nx, ny, nz) || 1;
    f32[fo + 3] = nx / nl;
    f32[fo + 4] = ny / nl;
    f32[fo + 5] = nz / nl;
  }
  return outBytes;
}
