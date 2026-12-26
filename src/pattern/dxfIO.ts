// DXF <-> PatternPanel conversion (AAMA/ASTM & standard CAD DXF).
//
// Zero-dependency ASCII DXF importer and exporter.
//
// Supported import entities:
//   - LWPOLYLINE (with bulge arcs)
//   - POLYLINE / VERTEX / SEQEND (classic R12 / AAMA, with bulge arcs)
//   - LINE, ARC, CIRCLE, ELLIPSE
//   - SPLINE (B-spline / NURBS evaluated via Cox-de Boor)
//   - BLOCKS + INSERT (with base point, translation, scale, rotation)
//   - TEXT / MTEXT (used to label imported panels)
//   - HEADER $INSUNITS (in, ft, mm, cm, m) -> centimetres (+Y up)
//
// Export produces a clean 1:1 centimetre ASCII DXF (R12 / AAMA-compatible)
// with closed cut-line polylines on layer `1`, optional seam allowance on
// `SEAM_ALLOWANCE`, grainlines on layer `7`, and labels on layer `15`.

import type { PatternPanel, PatternPoint, Vec2 } from '../types';

const EPS = 1e-3;
const CHAIN_TOL_CM = 0.05; // 0.5 mm endpoint stitching tolerance for loose LINE/ARC chains

interface Pair {
  code: number;
  value: string;
}

interface RawVertex {
  x: number;
  y: number;
  /** Absolute control point arriving at this vertex. */
  inC?: Vec2;
  /** Absolute control point leaving this vertex. */
  outC?: Vec2;
}

interface RawSubpath {
  verts: RawVertex[];
  closed: boolean;
  layer: string;
  blockName?: string;
}

interface RawText {
  text: string;
  x: number;
  y: number;
  layer: string;
  blockName?: string;
}

interface Matrix {
  a: number;
  b: number;
  c: number;
  d: number;
  e: number;
  f: number;
}

const IDENTITY: Matrix = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };

function multiply(m: Matrix, n: Matrix): Matrix {
  return {
    a: m.a * n.a + m.c * n.b,
    b: m.b * n.a + m.d * n.b,
    c: m.a * n.c + m.c * n.d,
    d: m.b * n.c + m.d * n.d,
    e: m.a * n.e + m.c * n.f + m.e,
    f: m.b * n.e + m.d * n.f + m.f,
  };
}

function applyMatrix(m: Matrix, p: Vec2): Vec2 {
  return {
    x: m.a * p.x + m.c * p.y + m.e,
    y: m.b * p.x + m.d * p.y + m.f,
  };
}

function dist(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function num(s: string | undefined, fallback = 0): number {
  if (s === undefined) return fallback;
  const n = Number(s.trim());
  return Number.isFinite(n) ? n : fallback;
}

function int(s: string | undefined, fallback = 0): number {
  if (s === undefined) return fallback;
  const n = Number.parseInt(s.trim(), 10);
  return Number.isFinite(n) ? n : fallback;
}

/* ------------------------------------------------------------------ */
/* Geometry helpers                                                    */
/* ------------------------------------------------------------------ */

/** Convert a circular arc (center, radius, startRad -> endRad CCW or CW) into cubic Bezier segments. */
function circularArcToCubics(
  cx: number,
  cy: number,
  r: number,
  startRad: number,
  sweepRad: number,
): Array<{ start: Vec2; c1: Vec2; c2: Vec2; end: Vec2 }> {
  if (r < 1e-9 || Math.abs(sweepRad) < 1e-9) return [];
  const segCount = Math.max(1, Math.ceil(Math.abs(sweepRad) / (Math.PI / 2)));
  const segAngle = sweepRad / segCount;
  const alpha = (4 / 3) * Math.tan(segAngle / 4);

  const out: Array<{ start: Vec2; c1: Vec2; c2: Vec2; end: Vec2 }> = [];
  let theta = startRad;
  for (let i = 0; i < segCount; i += 1) {
    const nextTheta = theta + segAngle;
    const cos0 = Math.cos(theta);
    const sin0 = Math.sin(theta);
    const cos1 = Math.cos(nextTheta);
    const sin1 = Math.sin(nextTheta);

    const p0: Vec2 = { x: cx + r * cos0, y: cy + r * sin0 };
    const p1: Vec2 = { x: cx + r * cos1, y: cy + r * sin1 };
    const c1: Vec2 = { x: p0.x - alpha * r * sin0, y: p0.y + alpha * r * cos0 };
    const c2: Vec2 = { x: p1.x + alpha * r * sin1, y: p1.y - alpha * r * cos1 };
    out.push({ start: p0, c1, c2, end: p1 });
    theta = nextTheta;
  }
  return out;
}

/** Convert a DXF polyline bulge segment between p0 and p1 into cubic Bezier segments. */
function bulgeToCubics(
  p0: Vec2,
  p1: Vec2,
  bulge: number,
): Array<{ c1: Vec2; c2: Vec2; end: Vec2 }> {
  if (Math.abs(bulge) < 1e-6) return [];
  const chord = dist(p0, p1);
  if (chord < 1e-9) return [];

  const sweep = 4 * Math.atan(bulge);
  const halfSweep = sweep / 2;
  const sinHalf = Math.sin(halfSweep);
  if (Math.abs(sinHalf) < 1e-9) return [];

  const r = Math.abs(chord / (2 * sinHalf));
  const midX = (p0.x + p1.x) * 0.5;
  const midY = (p0.y + p1.y) * 0.5;
  const dx = (p1.x - p0.x) / chord;
  const dy = (p1.y - p0.y) / chord;
  // Left normal of chord
  const nx = -dy;
  const ny = dx;
  const sagittaCenterDist = (chord * 0.5) / Math.tan(halfSweep);
  const cx = midX + nx * sagittaCenterDist;
  const cy = midY + ny * sagittaCenterDist;
  const startRad = Math.atan2(p0.y - cy, p0.x - cx);

  const cubics = circularArcToCubics(cx, cy, r, startRad, sweep);
  if (cubics.length > 0) {
    // Snap final endpoint exactly to p1
    cubics[cubics.length - 1]!.end = { x: p1.x, y: p1.y };
  }
  return cubics.map(({ c1, c2, end }) => ({ c1, c2, end }));
}

function polylineVertsToSubpath(
  rawPts: Array<{ x: number; y: number; bulge: number }>,
  closed: boolean,
  layer: string,
): RawSubpath | null {
  if (rawPts.length < 2) return null;

  // Drop trailing vertex if it coincides with the first on a closed loop
  const pts = rawPts.slice();
  if (pts.length >= 2 && dist(pts[0]!, pts[pts.length - 1]!) < EPS) {
    closed = true;
    pts.pop();
  }
  if (pts.length < 2) return null;

  const verts: RawVertex[] = [{ x: pts[0]!.x, y: pts[0]!.y }];
  const segCount = closed ? pts.length : pts.length - 1;

  for (let i = 0; i < segCount; i += 1) {
    const a = pts[i]!;
    const b = pts[(i + 1) % pts.length]!;
    const isClosing = closed && i === segCount - 1;
    const prevVert = verts[verts.length - 1]!;

    if (Math.abs(a.bulge) > 1e-6 && dist(a, b) > EPS) {
      const cubics = bulgeToCubics(a, b, a.bulge);
      let curr = prevVert;
      for (let k = 0; k < cubics.length; k += 1) {
        const seg = cubics[k]!;
        curr.outC = seg.c1;
        if (isClosing && k === cubics.length - 1) {
          verts[0]!.inC = seg.c2;
        } else {
          const next: RawVertex = { x: seg.end.x, y: seg.end.y, inC: seg.c2 };
          verts.push(next);
          curr = next;
        }
      }
    } else if (!isClosing) {
      verts.push({ x: b.x, y: b.y });
    }
  }

  return { verts, closed, layer };
}

/** Evaluate a B-spline (or NURBS) at parameter u using Cox-de Boor. */
function evalBSpline(
  degree: number,
  knots: number[],
  ctrl: Vec2[],
  weights: number[] | null,
  u: number,
): Vec2 {
  const n = ctrl.length - 1;
  const p = Math.min(degree, n);
  if (n < 0) return { x: 0, y: 0 };

  // Basis functions N_{i,0}
  const N = new Float64Array(n + 1);
  const uMax = knots[n + 1] ?? 1;
  for (let i = 0; i <= n; i += 1) {
    const k0 = knots[i] ?? 0;
    const k1 = knots[i + 1] ?? 0;
    if ((u >= k0 && u < k1) || (Math.abs(u - uMax) < 1e-9 && u >= k0 && u <= k1 && i === n)) {
      N[i] = 1;
    }
  }
  // Handle right endpoint when multiple knots exist at the end
  if (Math.abs(u - uMax) < 1e-9) {
    N.fill(0);
    N[n] = 1;
  }

  for (let d = 1; d <= p; d += 1) {
    for (let i = 0; i <= n; i += 1) {
      const k_i = knots[i] ?? 0;
      const k_id = knots[i + d] ?? 0;
      const k_i1 = knots[i + 1] ?? 0;
      const k_id1 = knots[i + d + 1] ?? 0;
      const leftDenom = k_id - k_i;
      const rightDenom = k_id1 - k_i1;
      const left = leftDenom > 1e-12 ? ((u - k_i) / leftDenom) * (N[i] ?? 0) : 0;
      const right =
        rightDenom > 1e-12 && i + 1 <= n ? ((k_id1 - u) / rightDenom) * (N[i + 1] ?? 0) : 0;
      N[i] = left + right;
    }
  }

  let x = 0;
  let y = 0;
  let wSum = 0;
  for (let i = 0; i <= n; i += 1) {
    const wi = weights ? (weights[i] ?? 1) : 1;
    const bw = (N[i] ?? 0) * wi;
    x += bw * ctrl[i]!.x;
    y += bw * ctrl[i]!.y;
    wSum += bw;
  }
  if (Math.abs(wSum) < 1e-12) return ctrl[0]!;
  return { x: x / wSum, y: y / wSum };
}

function splineToSubpath(
  degree: number,
  flags: number,
  knots: number[],
  ctrl: Vec2[],
  fitPts: Vec2[],
  weights: number[],
  layer: string,
): RawSubpath | null {
  const closed = (flags & 1) !== 0;

  if (ctrl.length >= 2) {
    // Fast path: single cubic Bezier span (4 control points, degree 3)
    if (degree === 3 && ctrl.length === 4 && !closed && weights.length === 0) {
      return {
        verts: [
          { x: ctrl[0]!.x, y: ctrl[0]!.y, outC: { x: ctrl[1]!.x, y: ctrl[1]!.y } },
          { x: ctrl[3]!.x, y: ctrl[3]!.y, inC: { x: ctrl[2]!.x, y: ctrl[2]!.y } },
        ],
        closed: false,
        layer,
      };
    }

    // Build uniform clamped knot vector if missing or malformed
    const p = Math.max(1, Math.min(degree, ctrl.length - 1));
    let k = knots;
    if (k.length < ctrl.length + p + 1) {
      k = [];
      const total = ctrl.length + p + 1;
      for (let i = 0; i < total; i += 1) {
        if (i <= p) k.push(0);
        else if (i >= ctrl.length) k.push(1);
        else k.push((i - p) / (ctrl.length - p));
      }
    }

    const uMin = k[p] ?? 0;
    const uMax = k[ctrl.length] ?? 1;
    if (uMax <= uMin) return null;

    const wArr = weights.length === ctrl.length ? weights : null;
    const samples = Math.max(16, Math.min(96, ctrl.length * 6));
    const verts: RawVertex[] = [];
    for (let i = 0; i <= samples; i += 1) {
      const u = uMin + ((uMax - uMin) * i) / samples;
      const pt = evalBSpline(p, k, ctrl, wArr, u);
      const prev = verts[verts.length - 1];
      if (!prev || dist(prev, pt) >= EPS) {
        verts.push({ x: pt.x, y: pt.y });
      }
    }
    const isClosed =
      closed || (verts.length >= 3 && dist(verts[0]!, verts[verts.length - 1]!) < EPS);
    if (isClosed && verts.length >= 2 && dist(verts[0]!, verts[verts.length - 1]!) < EPS) {
      verts.pop();
    }
    if (verts.length < 2) return null;
    return { verts, closed: isClosed, layer };
  }

  if (fitPts.length >= 2) {
    const verts: RawVertex[] = fitPts.map((pt) => ({ x: pt.x, y: pt.y }));
    const isClosed =
      closed || (verts.length >= 3 && dist(verts[0]!, verts[verts.length - 1]!) < EPS);
    if (isClosed && verts.length >= 2 && dist(verts[0]!, verts[verts.length - 1]!) < EPS) {
      verts.pop();
    }
    return { verts, closed: isClosed, layer };
  }

  return null;
}

function ellipseToSubpath(
  cx: number,
  cy: number,
  mx: number,
  my: number,
  ratio: number,
  startParam: number,
  endParam: number,
  layer: string,
): RawSubpath | null {
  const rx = Math.hypot(mx, my);
  const ry = rx * Math.abs(ratio);
  if (rx < 1e-6 || ry < 1e-6) return null;

  const rot = Math.atan2(my, mx);
  const cosR = Math.cos(rot);
  const sinR = Math.sin(rot);

  let sweep = endParam - startParam;
  if (sweep <= 0) sweep += Math.PI * 2;
  const full = Math.abs(sweep - Math.PI * 2) < 1e-4;
  if (full) sweep = Math.PI * 2;

  const segCount = Math.max(4, Math.ceil(Math.abs(sweep) / (Math.PI / 2)));
  const segAngle = sweep / segCount;
  const alpha = (4 / 3) * Math.tan(segAngle / 4);

  const ptAt = (t: number): Vec2 => {
    const lx = rx * Math.cos(t);
    const ly = ry * Math.sin(t);
    return {
      x: cx + cosR * lx - sinR * ly,
      y: cy + sinR * lx + cosR * ly,
    };
  };
  const derivAt = (t: number): Vec2 => {
    const lx = -rx * Math.sin(t);
    const ly = ry * Math.cos(t);
    return {
      x: cosR * lx - sinR * ly,
      y: sinR * lx + cosR * ly,
    };
  };

  const verts: RawVertex[] = [];
  let theta = startParam;
  const pFirst = ptAt(theta);
  verts.push({ x: pFirst.x, y: pFirst.y });

  for (let i = 0; i < segCount; i += 1) {
    const nextTheta = theta + segAngle;
    const p0 = ptAt(theta);
    const p1 = ptAt(nextTheta);
    const d0 = derivAt(theta);
    const d1 = derivAt(nextTheta);
    const c1: Vec2 = { x: p0.x + alpha * d0.x, y: p0.y + alpha * d0.y };
    const c2: Vec2 = { x: p1.x - alpha * d1.x, y: p1.y - alpha * d1.y };

    const curr = verts[verts.length - 1]!;
    curr.outC = c1;
    if (full && i === segCount - 1) {
      verts[0]!.inC = c2;
    } else {
      verts.push({ x: p1.x, y: p1.y, inC: c2 });
    }
    theta = nextTheta;
  }

  return { verts, closed: full, layer };
}

function transformSubpath(sub: RawSubpath, m: Matrix): RawSubpath {
  return {
    closed: sub.closed,
    layer: sub.layer,
    blockName: sub.blockName,
    verts: sub.verts.map<RawVertex>((v) => {
      const p = applyMatrix(m, v);
      const out: RawVertex = { x: p.x, y: p.y };
      if (v.inC) out.inC = applyMatrix(m, v.inC);
      if (v.outC) out.outC = applyMatrix(m, v.outC);
      return out;
    }),
  };
}

function reverseRawVerts(verts: RawVertex[]): RawVertex[] {
  const out: RawVertex[] = [];
  for (let i = verts.length - 1; i >= 0; i -= 1) {
    const v = verts[i]!;
    const next: RawVertex = { x: v.x, y: v.y };
    if (v.inC) next.outC = { x: v.inC.x, y: v.inC.y };
    if (v.outC) next.inC = { x: v.outC.x, y: v.outC.y };
    out.push(next);
  }
  return out;
}

/** Stitch open segment chains (LINE, ARC, open POLYLINE/SPLINE) into closed loops. */
function stitchOpenSubpaths(openSubs: RawSubpath[], tol: number): RawSubpath[] {
  if (openSubs.length === 0) return [];

  // Group by (blockName, layer) so we don't accidentally weld unrelated pieces
  const groups = new Map<string, RawSubpath[]>();
  for (const sub of openSubs) {
    const key = `${sub.blockName ?? ''}\0${sub.layer}`;
    const list = groups.get(key) ?? [];
    list.push(sub);
    groups.set(key, list);
  }

  const closedLoops: RawSubpath[] = [];

  for (const list of groups.values()) {
    const remaining = list.map((s) => ({
      verts: s.verts.map((v) => ({
        x: v.x,
        y: v.y,
        ...(v.inC ? { inC: { ...v.inC } } : {}),
        ...(v.outC ? { outC: { ...v.outC } } : {}),
      })),
      layer: s.layer,
      blockName: s.blockName,
    }));

    while (remaining.length > 0) {
      const seed = remaining.shift()!;
      const chain = seed.verts;
      let grew = true;

      while (grew) {
        grew = false;
        const head = chain[0]!;
        const tail = chain[chain.length - 1]!;
        if (chain.length >= 3 && dist(head, tail) <= tol) break;

        let bestIdx = -1;
        let bestDist = tol;
        let bestMode: 'tail-head' | 'tail-tail' | 'head-tail' | 'head-head' = 'tail-head';

        for (let i = 0; i < remaining.length; i += 1) {
          const cand = remaining[i]!.verts;
          const cHead = cand[0]!;
          const cTail = cand[cand.length - 1]!;

          const dTH = dist(tail, cHead);
          if (dTH <= bestDist) {
            bestDist = dTH;
            bestIdx = i;
            bestMode = 'tail-head';
          }
          const dTT = dist(tail, cTail);
          if (dTT <= bestDist) {
            bestDist = dTT;
            bestIdx = i;
            bestMode = 'tail-tail';
          }
          const dHT = dist(head, cTail);
          if (dHT <= bestDist) {
            bestDist = dHT;
            bestIdx = i;
            bestMode = 'head-tail';
          }
          const dHH = dist(head, cHead);
          if (dHH <= bestDist) {
            bestDist = dHH;
            bestIdx = i;
            bestMode = 'head-head';
          }
        }

        if (bestIdx >= 0) {
          const picked = remaining.splice(bestIdx, 1)[0]!.verts;
          if (bestMode === 'tail-head') {
            if (picked[0]!.outC) tail.outC = picked[0]!.outC;
            chain.push(...picked.slice(1));
          } else if (bestMode === 'tail-tail') {
            const rev = reverseRawVerts(picked);
            if (rev[0]!.outC) tail.outC = rev[0]!.outC;
            chain.push(...rev.slice(1));
          } else if (bestMode === 'head-tail') {
            if (picked[picked.length - 1]!.inC) head.inC = picked[picked.length - 1]!.inC;
            chain.unshift(...picked.slice(0, -1));
          } else {
            const rev = reverseRawVerts(picked);
            if (rev[rev.length - 1]!.inC) head.inC = rev[rev.length - 1]!.inC;
            chain.unshift(...rev.slice(0, -1));
          }
          grew = true;
        }
      }

      if (chain.length >= 3 && dist(chain[0]!, chain[chain.length - 1]!) <= tol) {
        const last = chain.pop()!;
        if (last.inC) chain[0]!.inC = last.inC;
        if (chain.length >= 3) {
          closedLoops.push({
            verts: chain,
            closed: true,
            layer: seed.layer,
            blockName: seed.blockName,
          });
        }
      }
    }
  }

  return closedLoops;
}

/* ------------------------------------------------------------------ */
/* DXF tokenizer & entity parser                                       */
/* ------------------------------------------------------------------ */

function tokenizeDxf(dxfText: string): Pair[] {
  const rawLines = dxfText.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const pairs: Pair[] = [];
  for (let i = 0; i + 1 < rawLines.length; i += 2) {
    const code = Number.parseInt(rawLines[i]!.trim(), 10);
    if (!Number.isFinite(code)) continue;
    pairs.push({ code, value: rawLines[i + 1] ?? '' });
  }
  return pairs;
}

/** Convert DXF $INSUNITS code to centimetres per drawing unit. */
function insUnitsToCm(code: number): number {
  switch (code) {
    case 1: // Inches
      return 2.54;
    case 2: // Feet
      return 30.48;
    case 4: // Millimeters
      return 0.1;
    case 5: // Centimeters
      return 1.0;
    case 6: // Meters
      return 100.0;
    case 10: // Yards
      return 91.44;
    default:
      return 1.0; // Default: centimetres
  }
}

interface ParsedBlock {
  name: string;
  baseX: number;
  baseY: number;
  subpaths: RawSubpath[];
  texts: RawText[];
  inserts: InsertRef[];
}

interface InsertRef {
  blockName: string;
  x: number;
  y: number;
  scaleX: number;
  scaleY: number;
  rotationDeg: number;
}

interface EntityCollection {
  subpaths: RawSubpath[];
  texts: RawText[];
  inserts: InsertRef[];
}

/** Parse a sequence of DXF entities until `stopPredicate` returns true. */
function parseEntities(
  pairs: Pair[],
  startIdx: number,
  stopValues: Set<string>,
): { nextIdx: number; result: EntityCollection } {
  const result: EntityCollection = { subpaths: [], texts: [], inserts: [] };
  let i = startIdx;

  while (i < pairs.length) {
    const p = pairs[i]!;
    if (p.code === 0 && stopValues.has(p.value.trim().toUpperCase())) {
      break;
    }
    if (p.code !== 0) {
      i += 1;
      continue;
    }

    const type = p.value.trim().toUpperCase();
    i += 1;

    // Collect this entity's group pairs up to the next code 0
    const fields: Pair[] = [];
    while (i < pairs.length && pairs[i]!.code !== 0) {
      fields.push(pairs[i]!);
      i += 1;
    }

    const getFirst = (code: number): string | undefined =>
      fields.find((f) => f.code === code)?.value;
    const layer = (getFirst(8) ?? '0').trim();

    if (type === 'LWPOLYLINE') {
      const flags = int(getFirst(70), 0);
      const closed = (flags & 1) !== 0;
      const pts: Array<{ x: number; y: number; bulge: number }> = [];
      let cur: { x: number; y: number; bulge: number } | null = null;
      for (const f of fields) {
        if (f.code === 10) {
          if (cur) pts.push(cur);
          cur = { x: num(f.value), y: 0, bulge: 0 };
        } else if (f.code === 20 && cur) {
          cur.y = num(f.value);
        } else if (f.code === 42 && cur) {
          cur.bulge = num(f.value);
        }
      }
      if (cur) pts.push(cur);
      const sub = polylineVertsToSubpath(pts, closed, layer);
      if (sub) result.subpaths.push(sub);
    } else if (type === 'POLYLINE') {
      const flags = int(getFirst(70), 0);
      const closed = (flags & 1) !== 0;
      const isMesh = (flags & 16) !== 0 || (flags & 64) !== 0;
      const pts: Array<{ x: number; y: number; bulge: number }> = [];

      while (i < pairs.length) {
        const subPair = pairs[i]!;
        if (subPair.code !== 0) {
          i += 1;
          continue;
        }
        const subType = subPair.value.trim().toUpperCase();
        i += 1;
        const vFields: Pair[] = [];
        while (i < pairs.length && pairs[i]!.code !== 0) {
          vFields.push(pairs[i]!);
          i += 1;
        }
        if (subType === 'SEQEND') break;
        if (subType === 'VERTEX' && !isMesh) {
          const vx = num(vFields.find((f) => f.code === 10)?.value);
          const vy = num(vFields.find((f) => f.code === 20)?.value);
          const bulge = num(vFields.find((f) => f.code === 42)?.value);
          pts.push({ x: vx, y: vy, bulge });
        }
      }

      if (!isMesh) {
        const sub = polylineVertsToSubpath(pts, closed, layer);
        if (sub) result.subpaths.push(sub);
      }
    } else if (type === 'LINE') {
      const x1 = num(getFirst(10));
      const y1 = num(getFirst(20));
      const x2 = num(getFirst(11));
      const y2 = num(getFirst(21));
      if (Math.hypot(x2 - x1, y2 - y1) > EPS) {
        result.subpaths.push({
          verts: [
            { x: x1, y: y1 },
            { x: x2, y: y2 },
          ],
          closed: false,
          layer,
        });
      }
    } else if (type === 'ARC') {
      const cx = num(getFirst(10));
      const cy = num(getFirst(20));
      const r = num(getFirst(40));
      const startDeg = num(getFirst(50));
      const endDeg = num(getFirst(51));
      let sweepDeg = endDeg - startDeg;
      if (sweepDeg <= 0) sweepDeg += 360;
      const cubics = circularArcToCubics(
        cx,
        cy,
        r,
        (startDeg * Math.PI) / 180,
        (sweepDeg * Math.PI) / 180,
      );
      if (cubics.length > 0) {
        const verts: RawVertex[] = [{ x: cubics[0]!.start.x, y: cubics[0]!.start.y }];
        for (const seg of cubics) {
          verts[verts.length - 1]!.outC = seg.c1;
          verts.push({ x: seg.end.x, y: seg.end.y, inC: seg.c2 });
        }
        result.subpaths.push({ verts, closed: false, layer });
      }
    } else if (type === 'CIRCLE') {
      const cx = num(getFirst(10));
      const cy = num(getFirst(20));
      const r = num(getFirst(40));
      const cubics = circularArcToCubics(cx, cy, r, 0, Math.PI * 2);
      if (cubics.length >= 4) {
        const verts: RawVertex[] = [{ x: cubics[0]!.start.x, y: cubics[0]!.start.y }];
        for (let k = 0; k < cubics.length; k += 1) {
          const seg = cubics[k]!;
          verts[verts.length - 1]!.outC = seg.c1;
          if (k === cubics.length - 1) {
            verts[0]!.inC = seg.c2;
          } else {
            verts.push({ x: seg.end.x, y: seg.end.y, inC: seg.c2 });
          }
        }
        result.subpaths.push({ verts, closed: true, layer });
      }
    } else if (type === 'ELLIPSE') {
      const cx = num(getFirst(10));
      const cy = num(getFirst(20));
      const mx = num(getFirst(11));
      const my = num(getFirst(21));
      const ratio = num(getFirst(40), 1);
      const startParam = num(getFirst(41), 0);
      const endParam = num(getFirst(42), Math.PI * 2);
      const sub = ellipseToSubpath(cx, cy, mx, my, ratio, startParam, endParam, layer);
      if (sub) result.subpaths.push(sub);
    } else if (type === 'SPLINE') {
      const flags = int(getFirst(70), 0);
      const degree = int(getFirst(71), 3);
      const knots: number[] = [];
      const ctrl: Vec2[] = [];
      const fitPts: Vec2[] = [];
      const weights: number[] = [];
      let curCtrl: Vec2 | null = null;
      let curFit: Vec2 | null = null;
      for (const f of fields) {
        if (f.code === 40) knots.push(num(f.value));
        else if (f.code === 41) weights.push(num(f.value, 1));
        else if (f.code === 10) {
          if (curCtrl) ctrl.push(curCtrl);
          curCtrl = { x: num(f.value), y: 0 };
        } else if (f.code === 20 && curCtrl) {
          curCtrl.y = num(f.value);
        } else if (f.code === 11) {
          if (curFit) fitPts.push(curFit);
          curFit = { x: num(f.value), y: 0 };
        } else if (f.code === 21 && curFit) {
          curFit.y = num(f.value);
        }
      }
      if (curCtrl) ctrl.push(curCtrl);
      if (curFit) fitPts.push(curFit);
      const sub = splineToSubpath(degree, flags, knots, ctrl, fitPts, weights, layer);
      if (sub) result.subpaths.push(sub);
    } else if (type === 'TEXT' || type === 'MTEXT') {
      const x = num(getFirst(10));
      const y = num(getFirst(20));
      let rawText = '';
      for (const f of fields) {
        if (f.code === 3 || f.code === 1) rawText += f.value;
      }
      // Strip MTEXT formatting codes like {\fArial;...} or \P
      const cleaned = rawText
        .replace(/\\P/g, ' ')
        .replace(/\\[A-Za-z][^;]*;/g, '')
        .replace(/[{}]/g, '')
        .trim();
      if (cleaned) {
        result.texts.push({ text: cleaned, x, y, layer });
      }
    } else if (type === 'INSERT') {
      const blockName = (getFirst(2) ?? '').trim();
      if (blockName) {
        result.inserts.push({
          blockName,
          x: num(getFirst(10)),
          y: num(getFirst(20)),
          scaleX: num(getFirst(41), 1) || 1,
          scaleY: num(getFirst(42), 1) || 1,
          rotationDeg: num(getFirst(50), 0),
        });
      }
    }
  }

  return { nextIdx: i, result };
}

function isIgnoredLayer(layer: string): boolean {
  const up = layer.trim().toUpperCase();
  return (
    up === 'SEAM_ALLOWANCE' ||
    up === 'ALLOWANCE' ||
    up === 'GRAINLINE' ||
    up === 'GRAIN' ||
    up === 'NOTCH' ||
    up === 'NOTCHES' ||
    up === 'TEXT' ||
    up === 'LABEL' ||
    up === 'LABELS' ||
    up === 'ANNOTATION' ||
    up === 'DEFPOINTS' ||
    up === '4' || // AAMA notch
    up === '7' || // AAMA grainline
    up === '15' // AAMA annotation/text
  );
}

function signedArea(points: PatternPoint[]): number {
  let area2 = 0;
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i]!;
    const q = points[(i + 1) % points.length]!;
    area2 += p.x * q.y - q.x * p.y;
  }
  return area2 * 0.5;
}

function reversePoints(points: PatternPoint[]): PatternPoint[] {
  const out: PatternPoint[] = [];
  for (let i = points.length - 1; i >= 0; i -= 1) {
    const p = points[i]!;
    const next: PatternPoint = { x: p.x, y: p.y };
    if (p.inHandle) next.outHandle = { x: p.inHandle.x, y: p.inHandle.y };
    if (p.outHandle) next.inHandle = { x: p.outHandle.x, y: p.outHandle.y };
    out.push(next);
  }
  return out;
}

function ensureCCW(points: PatternPoint[]): PatternPoint[] {
  return signedArea(points) < 0 ? reversePoints(points) : points;
}

function cleanLabel(raw: string): string {
  return raw
    .replace(/^Piece\s*Name\s*:\s*/i, '')
    .replace(/\s*\(\+[\d.]+cm\s*SA\)\s*$/i, '')
    .trim();
}

export interface DxfImportOptions {
  /** Override drawing unit scale (cm per DXF unit). If omitted, reads HEADER $INSUNITS (default 1.0 = cm). */
  unitScaleCm?: number;
}

/**
 * Parse an ASCII DXF file into closed CCW PatternPanels in centimetres (+Y up).
 *
 * Handles standard CAD DXF and AAMA/ASTM apparel DXF (including BLOCK/INSERT
 * pieces, LWPOLYLINE/POLYLINE with bulges, SPLINE, CIRCLE, ELLIPSE, and loose
 * LINE/ARC loops).
 */
export function importDxfToPanels(
  dxfText: string,
  defaultFabricId: string,
  options?: DxfImportOptions,
): PatternPanel[] {
  const pairs = tokenizeDxf(dxfText);
  if (pairs.length === 0) return [];

  let insUnits = 5; // default cm
  const blocks = new Map<string, ParsedBlock>();
  const modelSpace: EntityCollection = { subpaths: [], texts: [], inserts: [] };

  let i = 0;
  while (i < pairs.length) {
    const p = pairs[i]!;
    if (p.code === 0 && p.value.trim().toUpperCase() === 'SECTION') {
      i += 1;
      const namePair = pairs[i];
      if (!namePair || namePair.code !== 2) continue;
      const sectionName = namePair.value.trim().toUpperCase();
      i += 1;

      if (sectionName === 'HEADER') {
        let currentVar = '';
        while (i < pairs.length) {
          const hp = pairs[i]!;
          if (hp.code === 0 && hp.value.trim().toUpperCase() === 'ENDSEC') {
            i += 1;
            break;
          }
          if (hp.code === 9) {
            currentVar = hp.value.trim().toUpperCase();
          } else if (currentVar === '$INSUNITS' && hp.code === 70) {
            insUnits = int(hp.value, 5);
          }
          i += 1;
        }
      } else if (sectionName === 'BLOCKS') {
        while (i < pairs.length) {
          const bp = pairs[i]!;
          if (bp.code === 0 && bp.value.trim().toUpperCase() === 'ENDSEC') {
            i += 1;
            break;
          }
          if (bp.code === 0 && bp.value.trim().toUpperCase() === 'BLOCK') {
            i += 1;
            let blockName = '';
            let baseX = 0;
            let baseY = 0;
            while (i < pairs.length && pairs[i]!.code !== 0) {
              const f = pairs[i]!;
              if (f.code === 2) blockName = f.value.trim();
              else if (f.code === 10) baseX = num(f.value);
              else if (f.code === 20) baseY = num(f.value);
              i += 1;
            }
            const parsed = parseEntities(pairs, i, new Set(['ENDBLK', 'ENDSEC']));
            i = parsed.nextIdx;
            if (i < pairs.length && pairs[i]!.value.trim().toUpperCase() === 'ENDBLK') {
              i += 1;
              while (i < pairs.length && pairs[i]!.code !== 0) i += 1;
            }
            if (blockName && !blockName.startsWith('*')) {
              blocks.set(blockName, {
                name: blockName,
                baseX,
                baseY,
                subpaths: parsed.result.subpaths,
                texts: parsed.result.texts,
                inserts: parsed.result.inserts,
              });
            }
          } else {
            i += 1;
          }
        }
      } else if (sectionName === 'ENTITIES') {
        const parsed = parseEntities(pairs, i, new Set(['ENDSEC', 'EOF']));
        modelSpace.subpaths.push(...parsed.result.subpaths);
        modelSpace.texts.push(...parsed.result.texts);
        modelSpace.inserts.push(...parsed.result.inserts);
        i = parsed.nextIdx;
        if (i < pairs.length && pairs[i]!.value.trim().toUpperCase() === 'ENDSEC') i += 1;
      } else {
        // Skip TABLES, CLASSES, OBJECTS, etc.
        while (i < pairs.length) {
          const sp = pairs[i]!;
          i += 1;
          if (sp.code === 0 && sp.value.trim().toUpperCase() === 'ENDSEC') break;
        }
      }
    } else {
      i += 1;
    }
  }

  const unitScale = options?.unitScaleCm ?? insUnitsToCm(insUnits);
  const scaleMat: Matrix = { a: unitScale, b: 0, c: 0, d: unitScale, e: 0, f: 0 };

  const allSubpaths: RawSubpath[] = [];
  const allTexts: RawText[] = [];

  // Flatten model-space entities
  for (const sub of modelSpace.subpaths) {
    allSubpaths.push(transformSubpath(sub, scaleMat));
  }
  for (const t of modelSpace.texts) {
    const p = applyMatrix(scaleMat, { x: t.x, y: t.y });
    allTexts.push({ ...t, x: p.x, y: p.y });
  }

  // Expand INSERT references recursively (with cycle guard)
  const expandInsert = (ins: InsertRef, parentMat: Matrix, depth: number): void => {
    if (depth > 8) return;
    const block = blocks.get(ins.blockName);
    if (!block) return;

    const rad = (ins.rotationDeg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const toBase: Matrix = { a: 1, b: 0, c: 0, d: 1, e: -block.baseX, f: -block.baseY };
    const scaleM: Matrix = { a: ins.scaleX, b: 0, c: 0, d: ins.scaleY, e: 0, f: 0 };
    const rotM: Matrix = { a: cos, b: sin, c: -sin, d: cos, e: 0, f: 0 };
    const transM: Matrix = { a: 1, b: 0, c: 0, d: 1, e: ins.x, f: ins.y };
    const localMat = multiply(transM, multiply(rotM, multiply(scaleM, toBase)));
    const worldMat = multiply(parentMat, localMat);

    for (const sub of block.subpaths) {
      const tSub = transformSubpath(sub, worldMat);
      tSub.blockName = block.name;
      allSubpaths.push(tSub);
    }
    for (const t of block.texts) {
      const p = applyMatrix(worldMat, { x: t.x, y: t.y });
      allTexts.push({ ...t, x: p.x, y: p.y, blockName: block.name });
    }
    for (const childIns of block.inserts) {
      expandInsert(childIns, worldMat, depth + 1);
    }
  };

  for (const ins of modelSpace.inserts) {
    expandInsert(ins, scaleMat, 0);
  }

  // Filter out non-boundary layers (seam allowance, grainline, notches, text)
  const filtered = allSubpaths.filter((s) => !isIgnoredLayer(s.layer));

  // If AAMA layer `1` exists within a block (or model space), drop layer `14` (sew line)
  // in that same scope so we don't import duplicate outlines.
  const scopesWithLayer1 = new Set<string>();
  for (const s of filtered) {
    if (s.layer.trim() === '1') scopesWithLayer1.add(s.blockName ?? '');
  }
  const active = filtered.filter((s) => {
    if (s.layer.trim() === '14' && scopesWithLayer1.has(s.blockName ?? '')) return false;
    return true;
  });

  const closedSubs: RawSubpath[] = [];
  const openSubs: RawSubpath[] = [];
  for (const s of active) {
    if (s.closed) closedSubs.push(s);
    else openSubs.push(s);
  }

  const stitched = stitchOpenSubpaths(openSubs, CHAIN_TOL_CM);
  const candidates = [...closedSubs, ...stitched];

  const panels: PatternPanel[] = [];
  const usedIds = new Set<string>();

  for (let idx = 0; idx < candidates.length; idx += 1) {
    const raw = candidates[idx]!;
    // Deduplicate consecutive vertices
    const verts: RawVertex[] = [];
    for (const v of raw.verts) {
      const prev = verts[verts.length - 1];
      if (prev && dist(prev, v) < EPS) {
        if (v.inC) prev.inC = v.inC;
        if (v.outC) prev.outC = v.outC;
        continue;
      }
      verts.push(v);
    }
    if (verts.length >= 2 && dist(verts[0]!, verts[verts.length - 1]!) < EPS) {
      const last = verts.pop()!;
      if (last.inC) verts[0]!.inC = last.inC;
      if (last.outC) verts[0]!.outC = last.outC;
    }
    if (verts.length < 3) continue;

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    const include = (pt: Vec2) => {
      if (pt.x < minX) minX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y > maxY) maxY = pt.y;
    };
    for (const v of verts) {
      include(v);
      if (v.inC) include(v.inC);
      if (v.outC) include(v.outC);
    }

    const center: Vec2 = { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5 };
    let points: PatternPoint[] = verts.map<PatternPoint>((v) => {
      const pt: PatternPoint = { x: v.x - center.x, y: v.y - center.y };
      if (v.outC) pt.outHandle = { x: v.outC.x - v.x, y: v.outC.y - v.y };
      if (v.inC) pt.inHandle = { x: v.inC.x - v.x, y: v.inC.y - v.y };
      return pt;
    });
    points = ensureCCW(points);
    if (Math.abs(signedArea(points)) < 1e-4) continue;

    // Pick a human-friendly name from a matching TEXT label or blockName
    let label = '';
    if (raw.blockName) {
      const blockText = allTexts.find((t) => t.blockName === raw.blockName);
      label = blockText ? cleanLabel(blockText.text) : raw.blockName;
    } else {
      const insideText = allTexts.find(
        (t) =>
          !t.blockName &&
          t.x >= minX - 1 &&
          t.x <= maxX + 1 &&
          t.y >= minY - 1 &&
          t.y <= maxY + 1,
      );
      if (insideText) label = cleanLabel(insideText.text);
    }
    const name = label || `DXF Panel ${panels.length + 1}`;
    const baseId =
      name
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '') || `dxf-panel-${panels.length + 1}`;
    let id = baseId;
    let serial = 2;
    while (usedIds.has(id)) {
      id = `${baseId}-${serial++}`;
    }
    usedIds.add(id);

    panels.push({
      id,
      name,
      points,
      fabricId: defaultFabricId,
      canvasOffset: center,
      placement: {
        zone: 'flat',
        position: { x: 0, y: 0, z: 0 },
        rotationY: 0,
        curvature: 0,
      },
    });
  }

  return panels;
}

/* ------------------------------------------------------------------ */
/* DXF export                                                          */
/* ------------------------------------------------------------------ */

function fmt(n: number): string {
  if (!Number.isFinite(n)) return '0';
  const r = Math.abs(n) < 1e-6 ? 0 : Math.round(n * 1e4) / 1e4;
  return Object.is(r, -0) ? '0' : String(r);
}

function cubicPoint(p0: Vec2, c1: Vec2, c2: Vec2, p1: Vec2, t: number): Vec2 {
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

function samplePanelWorldLoop(panel: PatternPanel, curveSteps = 16): Vec2[] {
  const pts: Vec2[] = [];
  const n = panel.points.length;
  const ox = panel.canvasOffset.x;
  const oy = panel.canvasOffset.y;

  for (let i = 0; i < n; i += 1) {
    const a = panel.points[i]!;
    const b = panel.points[(i + 1) % n]!;
    const p0: Vec2 = { x: a.x + ox, y: a.y + oy };
    const p3: Vec2 = { x: b.x + ox, y: b.y + oy };

    if (a.outHandle || b.inHandle) {
      const p1: Vec2 = { x: p0.x + (a.outHandle?.x ?? 0), y: p0.y + (a.outHandle?.y ?? 0) };
      const p2: Vec2 = { x: p3.x + (b.inHandle?.x ?? 0), y: p3.y + (b.inHandle?.y ?? 0) };
      for (let s = 0; s < curveSteps; s += 1) {
        pts.push(cubicPoint(p0, p1, p2, p3, s / curveSteps));
      }
    } else {
      pts.push(p0);
    }
  }
  return pts;
}

function offsetPolylineCCW(poly: Vec2[], offsetCm: number): Vec2[] {
  const n = poly.length;
  if (n < 3 || offsetCm <= 0) return [];
  let area2 = 0;
  for (let i = 0; i < n; i += 1) {
    const a = poly[i]!;
    const b = poly[(i + 1) % n]!;
    area2 += a.x * b.y - b.x * a.y;
  }
  const sign = area2 >= 0 ? 1 : -1;

  const out: Vec2[] = [];
  for (let i = 0; i < n; i += 1) {
    const prev = poly[(i - 1 + n) % n]!;
    const curr = poly[i]!;
    const next = poly[(i + 1) % n]!;

    const e1x = curr.x - prev.x;
    const e1y = curr.y - prev.y;
    const l1 = Math.hypot(e1x, e1y) || 1;
    const n1x = (sign * e1y) / l1;
    const n1y = (-sign * e1x) / l1;

    const e2x = next.x - curr.x;
    const e2y = next.y - curr.y;
    const l2 = Math.hypot(e2x, e2y) || 1;
    const n2x = (sign * e2y) / l2;
    const n2y = (-sign * e2x) / l2;

    let bx = n1x + n2x;
    let by = n1y + n2y;
    const bl = Math.hypot(bx, by);
    if (bl < 1e-4) {
      out.push({ x: curr.x + n1x * offsetCm, y: curr.y + n1y * offsetCm });
    } else {
      bx /= bl;
      by /= bl;
      const denom = Math.max(0.35, bx * n1x + by * n1y);
      const miter = Math.min(offsetCm / denom, offsetCm * 2.5);
      out.push({ x: curr.x + bx * miter, y: curr.y + by * miter });
    }
  }
  return out;
}

function pushPair(lines: string[], code: number, value: string | number): void {
  lines.push(String(code), String(value));
}

function emitClosedPolyline(lines: string[], layer: string, pts: Vec2[]): void {
  if (pts.length < 3) return;
  pushPair(lines, 0, 'POLYLINE');
  pushPair(lines, 8, layer);
  pushPair(lines, 66, 1); // vertices follow
  pushPair(lines, 70, 1); // closed
  pushPair(lines, 10, 0);
  pushPair(lines, 20, 0);
  pushPair(lines, 30, 0);

  for (const p of pts) {
    pushPair(lines, 0, 'VERTEX');
    pushPair(lines, 8, layer);
    pushPair(lines, 10, fmt(p.x));
    pushPair(lines, 20, fmt(p.y));
    pushPair(lines, 30, 0);
  }

  pushPair(lines, 0, 'SEQEND');
  pushPair(lines, 8, layer);
}

function emitLine(lines: string[], layer: string, x1: number, y1: number, x2: number, y2: number): void {
  pushPair(lines, 0, 'LINE');
  pushPair(lines, 8, layer);
  pushPair(lines, 10, fmt(x1));
  pushPair(lines, 20, fmt(y1));
  pushPair(lines, 30, 0);
  pushPair(lines, 11, fmt(x2));
  pushPair(lines, 21, fmt(y2));
  pushPair(lines, 31, 0);
}

function emitText(lines: string[], layer: string, x: number, y: number, height: number, text: string): void {
  const safe = text.replace(/[\r\n]+/g, ' ').trim();
  if (!safe) return;
  pushPair(lines, 0, 'TEXT');
  pushPair(lines, 8, layer);
  pushPair(lines, 10, fmt(x));
  pushPair(lines, 20, fmt(y));
  pushPair(lines, 30, 0);
  pushPair(lines, 40, fmt(height));
  pushPair(lines, 1, safe);
}

/**
 * Serialise PatternPanels into a 1:1 centimetre ASCII DXF (AAMA/R12-compatible).
 *
 * - Layer `1`: closed cut-line boundary (`POLYLINE`)
 * - Layer `SEAM_ALLOWANCE`: optional outward offset (`POLYLINE`)
 * - Layer `7`: grainline (`LINE`)
 * - Layer `15`: panel name (`TEXT`)
 */
export function exportPanelsToDxf(panels: PatternPanel[], seamAllowanceCm = 0): string {
  const allowance = Number.isFinite(seamAllowanceCm) ? Math.max(0, seamAllowanceCm) : 0;
  const validPanels = panels.filter((p) => p.points.length >= 3);

  const sampledLoops = validPanels.map((panel) => {
    const loop = samplePanelWorldLoop(panel, 16);
    const offsetLoop = allowance > 0 ? offsetPolylineCCW(loop, allowance) : [];
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const p of loop) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    for (const p of offsetLoop) {
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
    }
    return { panel, loop, offsetLoop, minX, minY, maxX, maxY };
  });

  let extMinX = Infinity;
  let extMinY = Infinity;
  let extMaxX = -Infinity;
  let extMaxY = -Infinity;
  for (const item of sampledLoops) {
    if (item.minX < extMinX) extMinX = item.minX;
    if (item.minY < extMinY) extMinY = item.minY;
    if (item.maxX > extMaxX) extMaxX = item.maxX;
    if (item.maxY > extMaxY) extMaxY = item.maxY;
  }
  if (!Number.isFinite(extMinX)) {
    extMinX = 0;
    extMinY = 0;
    extMaxX = 10;
    extMaxY = 10;
  }

  const lines: string[] = [];

  // HEADER
  pushPair(lines, 0, 'SECTION');
  pushPair(lines, 2, 'HEADER');
  pushPair(lines, 9, '$ACADVER');
  pushPair(lines, 1, 'AC1009');
  pushPair(lines, 9, '$INSUNITS');
  pushPair(lines, 70, 5); // Centimeters
  pushPair(lines, 9, '$MEASUREMENT');
  pushPair(lines, 70, 1); // Metric
  pushPair(lines, 9, '$EXTMIN');
  pushPair(lines, 10, fmt(extMinX));
  pushPair(lines, 20, fmt(extMinY));
  pushPair(lines, 30, 0);
  pushPair(lines, 9, '$EXTMAX');
  pushPair(lines, 10, fmt(extMaxX));
  pushPair(lines, 20, fmt(extMaxY));
  pushPair(lines, 30, 0);
  pushPair(lines, 0, 'ENDSEC');

  // TABLES (LTYPE + LAYER)
  pushPair(lines, 0, 'SECTION');
  pushPair(lines, 2, 'TABLES');

  pushPair(lines, 0, 'TABLE');
  pushPair(lines, 2, 'LTYPE');
  pushPair(lines, 70, 2);
  pushPair(lines, 0, 'LTYPE');
  pushPair(lines, 2, 'CONTINUOUS');
  pushPair(lines, 70, 0);
  pushPair(lines, 3, 'Solid line');
  pushPair(lines, 72, 65);
  pushPair(lines, 73, 0);
  pushPair(lines, 40, 0);
  pushPair(lines, 0, 'LTYPE');
  pushPair(lines, 2, 'DASHED');
  pushPair(lines, 70, 0);
  pushPair(lines, 3, 'Dashed line');
  pushPair(lines, 72, 65);
  pushPair(lines, 73, 2);
  pushPair(lines, 40, 1.5);
  pushPair(lines, 49, 1.0);
  pushPair(lines, 49, -0.5);
  pushPair(lines, 0, 'ENDTAB');

  const layerDefs: Array<{ name: string; color: number; ltype: string }> = [
    { name: '0', color: 7, ltype: 'CONTINUOUS' },
    { name: '1', color: 7, ltype: 'CONTINUOUS' },
    { name: '7', color: 3, ltype: 'CONTINUOUS' },
    { name: '15', color: 5, ltype: 'CONTINUOUS' },
    { name: 'SEAM_ALLOWANCE', color: 1, ltype: 'DASHED' },
  ];
  pushPair(lines, 0, 'TABLE');
  pushPair(lines, 2, 'LAYER');
  pushPair(lines, 70, layerDefs.length);
  for (const l of layerDefs) {
    pushPair(lines, 0, 'LAYER');
    pushPair(lines, 2, l.name);
    pushPair(lines, 70, 0);
    pushPair(lines, 62, l.color);
    pushPair(lines, 6, l.ltype);
  }
  pushPair(lines, 0, 'ENDTAB');

  pushPair(lines, 0, 'ENDSEC');

  // ENTITIES
  pushPair(lines, 0, 'SECTION');
  pushPair(lines, 2, 'ENTITIES');

  for (const { panel, loop, offsetLoop, minX, minY, maxX, maxY } of sampledLoops) {
    // Cut boundary on AAMA layer 1
    emitClosedPolyline(lines, '1', loop);

    // Optional seam allowance
    if (offsetLoop.length >= 3) {
      emitClosedPolyline(lines, 'SEAM_ALLOWANCE', offsetLoop);
    }

    // Grainline on AAMA layer 7
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const halfGrain = Math.min(8.0, (maxY - minY) * 0.22);
    if (halfGrain >= 2.0) {
      emitLine(lines, '7', cx, cy - halfGrain, cx, cy + halfGrain);
    }

    // Panel label on AAMA layer 15
    emitText(lines, '15', cx, cy, 1.5, panel.name);
  }

  pushPair(lines, 0, 'ENDSEC');
  pushPair(lines, 0, 'EOF');

  return `${lines.join('\n')}\n`;
}
