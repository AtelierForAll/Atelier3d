// Pattern outline sampling, constrained Delaunay triangulation and garment
// mesh assembly for the Atelier 3D solver.
//
// Conventions:
//   * 2D pattern coordinates are centimetres, +Y up and CCW.
//   * 3D simulation coordinates are metres, +Y up.
//   * `dmInv` is the inverse of the 2x2 rest-shape matrix, packed column-major
//     as [dm00, dm10, dm01, dm11] (matching ModelBuilder._build_geometry).

import type {
  FabricPreset,
  GarmentMeshData,
  PatternPanel,
  Seam,
  Vec2,
  Vec3,
} from '../types';

interface EdgeRange {
  edgeIdx: number;
  start: number;
  count: number;
}

export interface SampledOutline {
  pts: Vec2[];
  edgeRanges: EdgeRange[];
}

interface Triangle {
  a: number;
  b: number;
  c: number;
}

interface PanelInfo {
  globalStart: number;
  boundaryCount: number;
  edgeRanges: EdgeRange[];
}

const FALLBACK_FABRIC: FabricPreset = {
  id: '__default-fabric',
  name: 'Default Fabric',
  category: 'woven',
  description: 'Internal fallback fabric',
  density: 0.2,
  triKe: 10,
  triKa: 20,
  edgeKe: 0.001,
  friction: 0.5,
  color: [0.8, 0.8, 0.8],
  sheen: 0,
  roughness: 0.8,
  weaveScale: 20,
};

/* ------------------------------------------------------------------ */
/* Outline sampling                                                    */
/* ------------------------------------------------------------------ */

function cubicAt(p0: Vec2, c1: Vec2, c2: Vec2, p1: Vec2, t: number): Vec2 {
  const mt = 1 - t;
  const a = mt * mt * mt;
  const b = 3 * mt * mt * t;
  const c = 3 * mt * t * t;
  const d = t * t * t;
  return {
    x: a * p0.x + b * c1.x + c * c2.x + d * p1.x,
    y: a * p0.y + b * c1.y + c * c2.y + d * p1.y,
  };
}

function edgeCurve(p: Vec2, q: Vec2, outHandle?: Vec2, inHandle?: Vec2): {
  c1: Vec2;
  c2: Vec2;
  curved: boolean;
} {
  const c1 = { x: p.x + (outHandle?.x ?? 0), y: p.y + (outHandle?.y ?? 0) };
  const c2 = { x: q.x + (inHandle?.x ?? 0), y: q.y + (inHandle?.y ?? 0) };
  return { c1, c2, curved: Boolean(outHandle || inHandle) };
}

function approximateEdgeLength(p: Vec2, q: Vec2, c1: Vec2, c2: Vec2, curved: boolean): number {
  if (!curved) return Math.hypot(q.x - p.x, q.y - p.y);
  let length = 0;
  let prev = p;
  for (let i = 1; i <= 8; i += 1) {
    const current = cubicAt(p, c1, c2, q, i / 8);
    length += Math.hypot(current.x - prev.x, current.y - prev.y);
    prev = current;
  }
  return length;
}

/**
 * Sample a closed panel outline at approximately `stepCm` spacing.
 *
 * Each edge contributes its start point and intermediate points, but not its
 * end point (the next edge starts there), so `pts` has no duplicate corners and
 * the sum of `edgeRanges.count` equals `pts.length`.
 */
export function samplePanelOutline(panel: PatternPanel, stepCm: number): SampledOutline {
  const points = panel.points;
  const n = points.length;
  const pts: Vec2[] = [];
  const edgeRanges: EdgeRange[] = [];
  if (n < 3) return { pts, edgeRanges };

  const step = Math.max(Number.isFinite(stepCm) ? stepCm : 3, 0.05);

  for (let edgeIdx = 0; edgeIdx < n; edgeIdx += 1) {
    const p = points[edgeIdx];
    const q = points[(edgeIdx + 1) % n];
    if (!p || !q) {
      edgeRanges.push({ edgeIdx, start: pts.length, count: 0 });
      continue;
    }

    const p0: Vec2 = { x: p.x, y: p.y };
    const p1: Vec2 = { x: q.x, y: q.y };
    const { c1, c2, curved } = edgeCurve(p0, p1, p.outHandle, q.inHandle);
    const length = approximateEdgeLength(p0, p1, c1, c2, curved);
    const count = Math.max(1, Math.ceil(length / step));
    const start = pts.length;

    for (let j = 0; j < count; j += 1) {
      const t = j / count;
      pts.push(curved ? cubicAt(p0, c1, c2, p1, t) : {
        x: p0.x + (p1.x - p0.x) * t,
        y: p0.y + (p1.y - p0.y) * t,
      });
    }
    edgeRanges.push({ edgeIdx, start, count });
  }

  return { pts, edgeRanges };
}

/* ------------------------------------------------------------------ */
/* Polygon helpers                                                     */
/* ------------------------------------------------------------------ */

function cross2(ax: number, ay: number, bx: number, by: number): number {
  return ax * by - ay * bx;
}

function orient2D(a: Vec2, b: Vec2, c: Vec2): number {
  return cross2(b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y);
}

function pointOnSegment(p: Vec2, a: Vec2, b: Vec2, eps = 1e-9): boolean {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < eps) return Math.hypot(p.x - a.x, p.y - a.y) <= eps;
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  const x = a.x + t * dx;
  const y = a.y + t * dy;
  return Math.hypot(p.x - x, p.y - y) <= Math.sqrt(eps);
}

function pointInPolygon(p: Vec2, poly: Vec2[]): boolean {
  const n = poly.length;
  if (n < 3) return false;
  let inside = false;
  for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
    const a = poly[i];
    const b = poly[j];
    if (!a || !b) continue;
    if (pointOnSegment(p, a, b)) return true;
    if ((a.y > p.y) !== (b.y > p.y)) {
      const x = ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x;
      if (p.x < x) inside = !inside;
    }
  }
  return inside;
}

function distanceToSegment(p: Vec2, a: Vec2, b: Vec2): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len2 = dx * dx + dy * dy;
  if (len2 < 1e-18) return Math.hypot(p.x - a.x, p.y - a.y);
  let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

function distanceToPolygonBoundary(p: Vec2, poly: Vec2[]): number {
  let best = Infinity;
  const n = poly.length;
  for (let i = 0; i < n; i += 1) {
    const a = poly[i];
    const b = poly[(i + 1) % n];
    if (!a || !b) continue;
    const d = distanceToSegment(p, a, b);
    if (d < best) best = d;
  }
  return best;
}

/* ------------------------------------------------------------------ */
/* Interior Steiner grid                                               */
/* ------------------------------------------------------------------ */

function generateInteriorPoints(poly: Vec2[], step: number): Vec2[] {
  if (poly.length < 3) return [];
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of poly) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return [];

  const spacing = Math.max(step, 0.1);
  const margin = 0.45 * spacing;
  const out: Vec2[] = [];
  let row = 0;

  for (let y = minY + spacing * 0.5; y < maxY; y += spacing, row += 1) {
    const stagger = row % 2 === 0 ? 0 : spacing * 0.5;
    for (let x = minX + spacing * 0.5 + stagger; x < maxX; x += spacing) {
      const p: Vec2 = { x, y };
      if (!pointInPolygon(p, poly)) continue;
      if (distanceToPolygonBoundary(p, poly) < margin) continue;
      out.push(p);
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Bowyer-Watson Delaunay triangulation                                */
/* ------------------------------------------------------------------ */

function inCircumcircle(p: Vec2, a: Vec2, b: Vec2, c: Vec2): boolean {
  const ax = a.x - p.x;
  const ay = a.y - p.y;
  const bx = b.x - p.x;
  const by = b.y - p.y;
  const cx = c.x - p.x;
  const cy = c.y - p.y;
  const a2 = ax * ax + ay * ay;
  const b2 = bx * bx + by * by;
  const c2 = cx * cx + cy * cy;
  const det =
    a2 * (bx * cy - by * cx) -
    b2 * (ax * cy - ay * cx) +
    c2 * (ax * by - ay * bx);
  return det > -1e-9;
}

function delaunay(points: Vec2[]): Triangle[] {
  const n = points.length;
  if (n < 3) return [];

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of points) {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  const span = Math.max(maxX - minX, maxY - minY, 1);
  const midX = (minX + maxX) * 0.5;
  const midY = (minY + maxY) * 0.5;

  // Super triangle, CCW in a y-up coordinate system.
  const superLeft: Vec2 = { x: midX - 20 * span, y: midY - span };
  const superRight: Vec2 = { x: midX + 20 * span, y: midY - span };
  const superTop: Vec2 = { x: midX, y: midY + 20 * span };
  const all = points.concat([superLeft, superRight, superTop]);

  const triangles: Triangle[] = [{ a: n, b: n + 1, c: n + 2 }];

  for (let pi = 0; pi < n; pi += 1) {
    const p = all[pi];
    if (!p) continue;

    const bad: number[] = [];
    for (let ti = 0; ti < triangles.length; ti += 1) {
      const t = triangles[ti];
      if (!t) continue;
      const a = all[t.a];
      const b = all[t.b];
      const c = all[t.c];
      if (!a || !b || !c) continue;
      if (inCircumcircle(p, a, b, c)) bad.push(ti);
    }
    if (bad.length === 0) continue;

    const edgeMap = new Map<string, { u: number; v: number; count: number }>();
    const addEdge = (u: number, v: number): void => {
      const key = u < v ? `${u}:${v}` : `${v}:${u}`;
      const existing = edgeMap.get(key);
      if (existing) {
        existing.count += 1;
      } else {
        // Preserve the direction of the first occurrence.
        edgeMap.set(key, { u, v, count: 1 });
      }
    };

    for (const ti of bad) {
      const t = triangles[ti];
      if (!t) continue;
      addEdge(t.a, t.b);
      addEdge(t.b, t.c);
      addEdge(t.c, t.a);
    }

    const badSet = new Set(bad);
    const kept: Triangle[] = [];
    for (let ti = 0; ti < triangles.length; ti += 1) {
      if (!badSet.has(ti)) {
        const t = triangles[ti];
        if (t) kept.push(t);
      }
    }

    for (const edge of edgeMap.values()) {
      if (edge.count !== 1) continue;
      let a = all[edge.u];
      let b = all[edge.v];
      const c = p;
      if (!a || !b) continue;
      let triangle: Triangle = { a: edge.u, b: edge.v, c: pi };
      if (orient2D(a, b, c) < 0) {
        const tmp = a;
        a = b;
        b = tmp;
        triangle = { a: edge.v, b: edge.u, c: pi };
      }
      if (Math.abs(orient2D(a, b, c)) < 1e-12) continue;
      kept.push(triangle);
    }
    triangles.length = 0;
    triangles.push(...kept);
  }

  return triangles.filter((t) => t.a < n && t.b < n && t.c < n);
}

/* ------------------------------------------------------------------ */
/* 3D placement                                                        */
/* ------------------------------------------------------------------ */

function wrappingRadius(curvature: number, maxAbsXm: number): number {
  if (!(curvature > 0)) return 0;
  // The placement value is a cylinder radius.  For very wide panels we gently
  // widen the effective radius so the wrap never folds past ~69 degrees.
  return Math.max(curvature, maxAbsXm / 1.2, 1e-4);
}

function make3DMapper(panel: PatternPanel, maxAbsXm: number): (p: Vec2) => Vec3 {
  const placement = panel.placement;
  const radius = wrappingRadius(placement.curvature, maxAbsXm);
  const cosR = Math.cos(placement.rotationY);
  const sinR = Math.sin(placement.rotationY);

  return (p: Vec2): Vec3 => {
    const xm = p.x * 0.01;
    let x = xm;
    let z = 0;
    if (radius > 0) {
      const theta = xm / radius;
      x = radius * Math.sin(theta);
      z = -radius * (1 - Math.cos(theta));
    }
    return {
      x: placement.position.x + cosR * x - sinR * z,
      y: placement.position.y + p.y * 0.01,
      z: placement.position.z + sinR * x + cosR * z,
    };
  };
}

/* ------------------------------------------------------------------ */
/* Fabric + material helpers                                           */
/* ------------------------------------------------------------------ */

function fabricFor(panel: PatternPanel, fabrics: FabricPreset[], byId: Map<string, FabricPreset>): FabricPreset {
  const direct = byId.get(panel.fabricId);
  if (direct) return direct;
  const fallback = fabrics[0];
  return fallback ?? FALLBACK_FABRIC;
}

/* ------------------------------------------------------------------ */
/* Mesh assembly                                                       */
/* ------------------------------------------------------------------ */

function emptyMesh(): GarmentMeshData {
  return {
    numVerts: 0,
    numFaces: 0,
    numHinges: 0,
    numStitches: 0,
    positions: new Float32Array(0),
    velocities: new Float32Array(0),
    pinTargets: new Float32Array(0),
    uvs: new Float32Array(0),
    panelIds: new Uint32Array(0),
    facesU32: new Uint32Array(0),
    indexBuffer: new Uint32Array(0),
    dmInv: new Float32Array(0),
    faceArea: new Float32Array(0),
    vertexMass: new Float32Array(0),
    hingesU32: new Uint32Array(4),
    hingeWeightF32: new Float32Array(1),
    rowPtr: new Uint32Array(1),
    neighbors: new Uint32Array(0),
    vertElemPtr: new Uint32Array(1),
    vertElemSlots: new Uint32Array(0),
    stitchesU32: new Uint32Array(2),
    faceMu: new Float32Array(0),
    faceBulk: new Float32Array(0),
    faceSlope: new Float32Array(0),
    vertexColors: new Float32Array(0),
  };
}

/**
 * Triangulate all panels, stitch seams and produce the packed mesh expected by
 * the WebGPU solver.
 */
export function buildGarmentMesh(
  panels: PatternPanel[],
  seams: Seam[],
  fabrics: FabricPreset[],
  targetEdgeCm = 3.0,
): GarmentMeshData {
  if (panels.length === 0) return emptyMesh();

  const step = Math.max(Number.isFinite(targetEdgeCm) ? targetEdgeCm : 3, 0.1);
  const fabricById = new Map<string, FabricPreset>();
  for (const fabric of fabrics) {
    if (!fabricById.has(fabric.id)) fabricById.set(fabric.id, fabric);
  }

  const panelFabric: FabricPreset[] = panels.map((panel) => fabricFor(panel, fabrics, fabricById));
  const panelInfoByPanelId = new Map<string, PanelInfo>();

  const positionValues: number[] = [];
  const uvValues: number[] = [];
  const panelIdValues: number[] = [];
  const pinned = new Set<number>();

  const faceValues: number[] = [];
  const facePanelValues: number[] = [];
  const faceDmValues: number[] = [];
  const faceAreaValues: number[] = [];
  const faceMuValues: number[] = [];
  const faceBulkValues: number[] = [];
  const faceSlopeValues: number[] = [];

  for (let panelIndex = 0; panelIndex < panels.length; panelIndex += 1) {
    const panel = panels[panelIndex];
    if (!panel || panel.points.length < 3) continue;

    const sampled = samplePanelOutline(panel, step);
    const boundary = sampled.pts;
    if (boundary.length < 3) continue;

    const globalStart = positionValues.length / 4;
    const boundaryCount = boundary.length;

    let maxAbsXm = 0;
    let bboxMinX = Infinity;
    let bboxMinY = Infinity;
    let bboxMaxX = -Infinity;
    let bboxMaxY = -Infinity;
    for (const p of boundary) {
      const xm = p.x * 0.01;
      if (Math.abs(xm) > maxAbsXm) maxAbsXm = Math.abs(xm);
      if (p.x < bboxMinX) bboxMinX = p.x;
      if (p.y < bboxMinY) bboxMinY = p.y;
      if (p.x > bboxMaxX) bboxMaxX = p.x;
      if (p.y > bboxMaxY) bboxMaxY = p.y;
    }
    const bboxW = bboxMaxX - bboxMinX;
    const bboxH = bboxMaxY - bboxMinY;
    const invW = bboxW > 1e-9 ? 1 / bboxW : 0;
    const invH = bboxH > 1e-9 ? 1 / bboxH : 0;

    const map3D = make3DMapper(panel, maxAbsXm);

    const addVertex = (p: Vec2): void => {
      const p3 = map3D(p);
      positionValues.push(p3.x, p3.y, p3.z, 1);
      uvValues.push((p.x - bboxMinX) * invW, (p.y - bboxMinY) * invH);
      panelIdValues.push(panelIndex);
    };

    for (const p of boundary) addVertex(p);

    // Pin the shoulder (or other requested) edges, including both corners.
    if (panel.pinnedEdges && panel.pinnedEdges.length > 0) {
      const pinnedSet = new Set(panel.pinnedEdges);
      for (const range of sampled.edgeRanges) {
        if (!pinnedSet.has(range.edgeIdx) || range.count <= 0) continue;
        for (let k = 0; k < range.count; k += 1) {
          pinned.add(globalStart + range.start + k);
        }
        // The edge's end corner is the next edge's start point.
        const endLocal = (range.start + range.count) % boundaryCount;
        pinned.add(globalStart + endLocal);
      }
    }

    const interior = generateInteriorPoints(boundary, step);
    for (const p of interior) addVertex(p);

    const localPoints = boundary.concat(interior);
    const rawTriangles = delaunay(localPoints);

    for (const raw of rawTriangles) {
      let ia = raw.a;
      let ib = raw.b;
      let ic = raw.c;
      const pa = localPoints[ia];
      const pb = localPoints[ib];
      const pc = localPoints[ic];
      if (!pa || !pb || !pc) continue;

      // Keep only triangles whose centroid is inside the panel.
      const centroid: Vec2 = {
        x: (pa.x + pb.x + pc.x) / 3,
        y: (pa.y + pb.y + pc.y) / 3,
      };
      if (!pointInPolygon(centroid, boundary)) continue;

      // CCW winding in plan view.
      if (orient2D(pa, pb, pc) < 0) {
        const tmp = ib;
        ib = ic;
        ic = tmp;
      }
      const qa = localPoints[ia];
      const qb = localPoints[ib];
      const qc = localPoints[ic];
      if (!qa || !qb || !qc) continue;

      const e1x = (qb.x - qa.x) * 0.01;
      const e1y = (qb.y - qa.y) * 0.01;
      const e2x = (qc.x - qa.x) * 0.01;
      const e2y = (qc.y - qa.y) * 0.01;
      let det = e1x * e2y - e1y * e2x;
      if (det <= 1e-12) continue;

      const area = 0.5 * det;
      if (area < 1e-12) continue;

      const inv00 = e2y / det;
      const inv10 = -e1y / det;
      const inv01 = -e2x / det;
      const inv11 = e1x / det;

      const fabric = panelFabric[panelIndex] ?? FALLBACK_FABRIC;

      faceValues.push(globalStart + ia, globalStart + ib, globalStart + ic);
      facePanelValues.push(panelIndex);
      faceDmValues.push(inv00, inv10, inv01, inv11);
      faceAreaValues.push(area);
      faceMuValues.push(fabric.triKe);
      const bulk = fabric.triKa + fabric.triKe;
      faceBulkValues.push(bulk);
      faceSlopeValues.push((bulk * (1e-10 - 1) - fabric.triKe) / 2e-10);
    }

    panelInfoByPanelId.set(panel.id, {
      globalStart,
      boundaryCount,
      edgeRanges: sampled.edgeRanges,
    });
  }

  const numVerts = panelIdValues.length;
  if (numVerts === 0) return emptyMesh();

  const numFaces = faceAreaValues.length;

  /* -------- stitches -------- */

  const stitchValues: number[] = [];
  const seenStitches = new Set<string>();

  for (const seam of seams) {
    const infoA = panelInfoByPanelId.get(seam.panelA);
    const infoB = panelInfoByPanelId.get(seam.panelB);
    if (!infoA || !infoB) continue;
    const rangeA = infoA.edgeRanges[seam.edgeA];
    const rangeB = infoB.edgeRanges[seam.edgeB];
    if (!rangeA || !rangeB || rangeA.count <= 0 || rangeB.count <= 0) continue;

    const intervals = Math.max(rangeA.count, rangeB.count);
    const pairCount = intervals + 1;
    for (let k = 0; k < pairCount; k += 1) {
      const t = pairCount <= 1 ? 0 : k / (pairCount - 1);
      const tB = seam.reversed ? 1 - t : t;

      const posA = Math.round(t * rangeA.count);
      const localA = (rangeA.start + posA) % infoA.boundaryCount;
      const idxA = infoA.globalStart + localA;

      const posB = Math.round(tB * rangeB.count);
      const localB = (rangeB.start + posB) % infoB.boundaryCount;
      const idxB = infoB.globalStart + localB;

      if (idxA === idxB) continue;
      const key = idxA < idxB ? `${idxA}:${idxB}` : `${idxB}:${idxA}`;
      if (seenStitches.has(key)) continue;
      seenStitches.add(key);
      stitchValues.push(idxA, idxB);
    }
  }

  const numStitches = stitchValues.length / 2;

  /* -------- bending hinges -------- */

  interface HingeRecord {
    u: number;
    v: number;
    opp0: number;
    face0: number;
    opp1?: number;
  }

  const hingeMap = new Map<string, HingeRecord>();
  for (let f = 0; f < numFaces; f += 1) {
    const a = faceValues[f * 3];
    const b = faceValues[f * 3 + 1];
    const c = faceValues[f * 3 + 2];
    if (a === undefined || b === undefined || c === undefined) continue;

    const record = (u: number, v: number, opp: number): void => {
      const key = u < v ? `${u}:${v}` : `${v}:${u}`;
      const existing = hingeMap.get(key);
      if (!existing) {
        hingeMap.set(key, {
          u: Math.min(u, v),
          v: Math.max(u, v),
          opp0: opp,
          face0: f,
        });
      } else if (existing.opp1 === undefined) {
        existing.opp1 = opp;
      }
    };

    record(a, b, c);
    record(b, c, a);
    record(c, a, b);
  }

  const hingeValues: number[] = [];
  const hingeWeights: number[] = [];
  for (const record of hingeMap.values()) {
    if (record.opp1 === undefined) continue;
    hingeValues.push(record.opp0, record.opp1, record.u, record.v);
    const fabric = panelFabric[facePanelValues[record.face0] ?? 0] ?? FALLBACK_FABRIC;
    const ux = positionValues[record.u * 4];
    const uy = positionValues[record.u * 4 + 1];
    const uz = positionValues[record.u * 4 + 2];
    const vx = positionValues[record.v * 4];
    const vy = positionValues[record.v * 4 + 1];
    const vz = positionValues[record.v * 4 + 2];
    let restLength = 0;
    if (
      ux !== undefined &&
      uy !== undefined &&
      uz !== undefined &&
      vx !== undefined &&
      vy !== undefined &&
      vz !== undefined
    ) {
      restLength = Math.hypot(vx - ux, vy - uy, vz - uz);
    }
    hingeWeights.push(fabric.edgeKe * restLength);
  }
  const numHinges = hingeWeights.length;

  /* -------- vertex lumped areas, masses and colours -------- */

  const vertexArea = new Float64Array(numVerts);
  for (let f = 0; f < numFaces; f += 1) {
    const area = faceAreaValues[f] ?? 0;
    const third = area / 3;
    const a = faceValues[f * 3];
    const b = faceValues[f * 3 + 1];
    const c = faceValues[f * 3 + 2];
    if (a !== undefined) vertexArea[a] += third;
    if (b !== undefined) vertexArea[b] += third;
    if (c !== undefined) vertexArea[c] += third;
  }

  const vertexMass = new Float32Array(numVerts);
  const vertexColors = new Float32Array(numVerts * 4);
  for (let v = 0; v < numVerts; v += 1) {
    const pIndex = panelIdValues[v] ?? 0;
    const fabric = panelFabric[pIndex] ?? FALLBACK_FABRIC;
    vertexMass[v] = (vertexArea[v] ?? 0) * fabric.density;
    const color = fabric.color;
    vertexColors[v * 4] = color[0];
    vertexColors[v * 4 + 1] = color[1];
    vertexColors[v * 4 + 2] = color[2];
    vertexColors[v * 4 + 3] = fabric.sheen;
  }

  /* -------- CSR mesh graph (self loops + mesh + stitch edges) -------- */

  const adj: Array<Set<number>> = new Array(numVerts);
  for (let v = 0; v < numVerts; v += 1) adj[v] = new Set<number>([v]);

  const addAdj = (u: number, v: number): void => {
    if (u < 0 || v < 0 || u >= numVerts || v >= numVerts) return;
    adj[u]?.add(v);
    adj[v]?.add(u);
  };

  for (let f = 0; f < numFaces; f += 1) {
    const a = faceValues[f * 3];
    const b = faceValues[f * 3 + 1];
    const c = faceValues[f * 3 + 2];
    if (a === undefined || b === undefined || c === undefined) continue;
    addAdj(a, b);
    addAdj(b, c);
    addAdj(c, a);
  }
  for (let h = 0; h < numHinges; h += 1) {
    const u = hingeValues[h * 4 + 2];
    const v = hingeValues[h * 4 + 3];
    if (u !== undefined && v !== undefined) addAdj(u, v);
  }
  for (let s = 0; s < numStitches; s += 1) {
    const a = stitchValues[s * 2];
    const b = stitchValues[s * 2 + 1];
    if (a !== undefined && b !== undefined) addAdj(a, b);
  }

  const rowPtr = new Uint32Array(numVerts + 1);
  for (let v = 0; v < numVerts; v += 1) {
    rowPtr[v + 1] = (rowPtr[v] ?? 0) + (adj[v]?.size ?? 0);
  }
  const neighbors = new Uint32Array(rowPtr[numVerts] ?? 0);
  for (let v = 0; v < numVerts; v += 1) {
    const sorted = Array.from(adj[v] ?? []).sort((a, b) => a - b);
    let cursor = rowPtr[v] ?? 0;
    for (const neighbor of sorted) {
      neighbors[cursor] = neighbor;
      cursor += 1;
    }
  }

  /* -------- combined face + hinge + stitch element CSR -------- */

  const faceSlotBase = 0;
  const hingeSlotBase = numFaces * 3;
  const stitchSlotBase = hingeSlotBase + numHinges * 4;
  const slotCount = stitchSlotBase + numStitches * 2;

  const elemCounts = new Uint32Array(numVerts);
  for (let f = 0; f < numFaces; f += 1) {
    for (let c = 0; c < 3; c += 1) {
      const v = faceValues[f * 3 + c];
      if (v !== undefined) elemCounts[v] = (elemCounts[v] ?? 0) + 1;
    }
  }
  for (let h = 0; h < numHinges; h += 1) {
    for (let c = 0; c < 4; c += 1) {
      const v = hingeValues[h * 4 + c];
      if (v !== undefined) elemCounts[v] = (elemCounts[v] ?? 0) + 1;
    }
  }
  for (let s = 0; s < numStitches; s += 1) {
    for (let c = 0; c < 2; c += 1) {
      const v = stitchValues[s * 2 + c];
      if (v !== undefined) elemCounts[v] = (elemCounts[v] ?? 0) + 1;
    }
  }

  const vertElemPtr = new Uint32Array(numVerts + 1);
  for (let v = 0; v < numVerts; v += 1) {
    vertElemPtr[v + 1] = (vertElemPtr[v] ?? 0) + (elemCounts[v] ?? 0);
  }
  const vertElemSlots = new Uint32Array(slotCount);
  const elemCursor = new Uint32Array(numVerts);
  for (let v = 0; v < numVerts; v += 1) elemCursor[v] = vertElemPtr[v] ?? 0;

  const writeSlot = (v: number | undefined, slot: number): void => {
    if (v === undefined || v >= numVerts) return;
    const cursor = elemCursor[v] ?? 0;
    if (cursor >= vertElemSlots.length) return;
    vertElemSlots[cursor] = slot;
    elemCursor[v] = cursor + 1;
  };

  for (let f = 0; f < numFaces; f += 1) {
    for (let c = 0; c < 3; c += 1) {
      writeSlot(faceValues[f * 3 + c], faceSlotBase + f * 3 + c);
    }
  }
  for (let h = 0; h < numHinges; h += 1) {
    for (let c = 0; c < 4; c += 1) {
      writeSlot(hingeValues[h * 4 + c], hingeSlotBase + h * 4 + c);
    }
  }
  for (let s = 0; s < numStitches; s += 1) {
    for (let c = 0; c < 2; c += 1) {
      writeSlot(stitchValues[s * 2 + c], stitchSlotBase + s * 2 + c);
    }
  }

  /* -------- packed typed arrays -------- */

  const positions = new Float32Array(numVerts * 4);
  for (let v = 0; v < numVerts; v += 1) {
    positions[v * 4] = positionValues[v * 4] ?? 0;
    positions[v * 4 + 1] = positionValues[v * 4 + 1] ?? 0;
    positions[v * 4 + 2] = positionValues[v * 4 + 2] ?? 0;
    positions[v * 4 + 3] = 1;
  }

  const pinTargets = new Float32Array(numVerts * 4);
  for (const v of pinned) {
    if (v < 0 || v >= numVerts) continue;
    pinTargets[v * 4] = positions[v * 4] ?? 0;
    pinTargets[v * 4 + 1] = positions[v * 4 + 1] ?? 0;
    pinTargets[v * 4 + 2] = positions[v * 4 + 2] ?? 0;
    pinTargets[v * 4 + 3] = 1;
  }

  const uvs = new Float32Array(numVerts * 2);
  for (let v = 0; v < numVerts * 2; v += 1) uvs[v] = uvValues[v] ?? 0;

  const panelIds = new Uint32Array(numVerts);
  for (let v = 0; v < numVerts; v += 1) panelIds[v] = panelIdValues[v] ?? 0;

  const facesU32 = new Uint32Array(numFaces * 4);
  const indexBuffer = new Uint32Array(numFaces * 3);
  for (let f = 0; f < numFaces; f += 1) {
    const a = faceValues[f * 3] ?? 0;
    const b = faceValues[f * 3 + 1] ?? 0;
    const c = faceValues[f * 3 + 2] ?? 0;
    facesU32[f * 4] = a;
    facesU32[f * 4 + 1] = b;
    facesU32[f * 4 + 2] = c;
    facesU32[f * 4 + 3] = 0;
    indexBuffer[f * 3] = a;
    indexBuffer[f * 3 + 1] = b;
    indexBuffer[f * 3 + 2] = c;
  }

  const dmInv = new Float32Array(numFaces * 4);
  for (let i = 0; i < numFaces * 4; i += 1) dmInv[i] = faceDmValues[i] ?? 0;

  const faceArea = new Float32Array(numFaces);
  const faceMu = new Float32Array(numFaces);
  const faceBulk = new Float32Array(numFaces);
  const faceSlope = new Float32Array(numFaces);
  for (let f = 0; f < numFaces; f += 1) {
    faceArea[f] = faceAreaValues[f] ?? 0;
    faceMu[f] = faceMuValues[f] ?? FALLBACK_FABRIC.triKe;
    faceBulk[f] = faceBulkValues[f] ?? FALLBACK_FABRIC.triKa + FALLBACK_FABRIC.triKe;
    faceSlope[f] = faceSlopeValues[f] ?? 0;
  }

  const hingesU32 = new Uint32Array(Math.max(numHinges, 1) * 4);
  for (let i = 0; i < numHinges * 4; i += 1) hingesU32[i] = hingeValues[i] ?? 0;
  const hingeWeightF32 = new Float32Array(Math.max(numHinges, 1));
  for (let h = 0; h < numHinges; h += 1) hingeWeightF32[h] = hingeWeights[h] ?? 0;

  const stitchesU32 = new Uint32Array(Math.max(numStitches, 1) * 2);
  for (let i = 0; i < numStitches * 2; i += 1) stitchesU32[i] = stitchValues[i] ?? 0;

  return {
    numVerts,
    numFaces,
    numHinges,
    numStitches,
    positions,
    velocities: new Float32Array(numVerts * 4),
    pinTargets,
    uvs,
    panelIds,
    facesU32,
    indexBuffer,
    dmInv,
    faceArea,
    vertexMass,
    hingesU32,
    hingeWeightF32,
    rowPtr,
    neighbors,
    vertElemPtr,
    vertElemSlots,
    stitchesU32,
    faceMu,
    faceBulk,
    faceSlope,
    vertexColors,
  };
}
