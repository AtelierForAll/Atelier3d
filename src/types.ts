// Shared domain contracts for Atelier 3D (OSS CLO 3D alternative powered by NeDO WebGPU)

export interface Vec2 {
  x: number; // centimeters in 2D pattern space
  y: number;
}

export interface Vec3 {
  x: number; // meters in 3D simulation space
  y: number;
  z: number;
}

/** A vertex on a 2D pattern outline, with optional cubic Bezier control handles relative to (x, y). */
export interface PatternPoint {
  x: number; // cm
  y: number; // cm
  /** Outgoing handle offset from (x, y) toward next point (cm). Undefined = straight line. */
  outHandle?: Vec2;
  /** Incoming handle offset from (x, y) from previous point (cm). Undefined = straight line. */
  inHandle?: Vec2;
}

export type PlacementZone = 'front' | 'back' | 'left' | 'right' | 'flat';

/** 3D initial placement of a 2D pattern panel around the dress form (in meters). */
export interface PanelPlacement {
  zone: PlacementZone;
  position: Vec3;   // center position in meters (y up, dress form waist ~ 1.0m)
  rotationY: number; // radians around Y axis
  curvature: number; // gentle cylindrical wrap radius (0 = flat, >0 = wrap around Y)
}

/** A single 2D sewing pattern piece. */
export interface PatternPanel {
  id: string;
  name: string;
  points: PatternPoint[]; // closed CCW loop in cm
  fabricId: string;
  /** 2D canvas offset (cm) so panels don't overlap on the 2D drafting table. */
  canvasOffset: Vec2;
  placement: PanelPlacement;
  /** Optional indices of boundary edges pinned during simulation (e.g. shoulder/waist tack). */
  pinnedEdges?: number[];
}

/** A seam connecting edge `edgeA` of `panelA` to edge `edgeB` of `panelB`. */
export interface Seam {
  id: string;
  panelA: string;
  edgeA: number; // index into panelA.points (segment from edgeA -> (edgeA+1)%len)
  panelB: string;
  edgeB: number;
  /** Reverse direction along edgeB so seams don't twist. */
  reversed: boolean;
}

/** Physical + visual fabric definition mapped directly to NeDO parameters. */
export interface FabricPreset {
  id: string;
  name: string;
  category: 'woven' | 'knit' | 'sheer' | 'heavy';
  description: string;
  // NeDO physical parameters
  density: number;     // kg/m^2 (e.g. 0.08 organza .. 0.45 denim)
  triKe: number;       // stretching stiffness N/m (default 10.0)
  triKa: number;       // area/shear stiffness N/m (default 20.0)
  edgeKe: number;      // bending stiffness (default 1e-3)
  friction: number;    // contact friction (0.2 .. 0.9)
  // Visual PBR-ish properties
  color: [number, number, number]; // linear-ish sRGB 0..1
  sheen: number;       // 0..1 rim/silk luster
  roughness: number;   // 0..1
  weaveScale: number;  // UV tile density for subtle fabric weave
  textureUrl?: string; // optional user-uploaded print data URL
}

/** Triangulated multi-panel garment mesh ready for NedoWebGPUSolver. */
export interface GarmentMeshData {
  numVerts: number;
  numFaces: number;
  numHinges: number;
  numStitches: number;
  positions: Float32Array;       // numVerts * 4 (xyz, 1)
  velocities: Float32Array;      // numVerts * 4 (0, 0, 0, 0)
  pinTargets: Float32Array;      // numVerts * 4 (xyz, pinned ? 1 : 0)
  uvs: Float32Array;             // numVerts * 2
  panelIds: Uint32Array;         // numVerts (which panel index each vertex belongs to)
  facesU32: Uint32Array;         // numFaces * 4 (i, j, k, 0)
  indexBuffer: Uint32Array;      // numFaces * 3
  dmInv: Float32Array;           // numFaces * 4 (dm00, dm10, dm01, dm11)
  faceArea: Float32Array;        // numFaces
  vertexMass: Float32Array;      // numVerts
  hingesU32: Uint32Array;        // max(numHinges,1) * 4 (h0, h1, h2, h3)
  hingeWeightF32: Float32Array;  // max(numHinges,1)
  rowPtr: Uint32Array;           // numVerts + 1
  neighbors: Uint32Array;        // CSR MeshGraph with self-loops
  vertElemPtr: Uint32Array;      // numVerts + 1
  vertElemSlots: Uint32Array;    // combined face + hinge + stitch gradient CSR
  stitchesU32: Uint32Array;      // max(numStitches,1) * 2 (vA, vB)
  // Per-face material params (so different panels can have different fabrics!)
  faceMu: Float32Array;          // numFaces
  faceBulk: Float32Array;        // numFaces
  faceSlope: Float32Array;       // numFaces
  // Per-vertex color (from panel fabric)
  vertexColors: Float32Array;    // numVerts * 4 (r, g, b, sheen)
}

export interface AvatarMeasurements {
  bustCm: number;   // default 88 (F) / 100 (M)
  waistCm: number;  // default 68 (F) / 84 (M)
  hipCm: number;    // default 96 (F) / 98 (M)
  heightCm: number; // default 168 (F) / 178 (M)
}

export interface GarmentProject {
  name: string;
  panels: PatternPanel[];
  seams: Seam[];
  fabrics: FabricPreset[];
  selectedPanelId: string | null;
  avatarGender?: 'female' | 'male';
  measurements?: AvatarMeasurements;
}
