// SVG <-> PatternPanel conversion.
//
// The importer is dependency-free (no DOM / DOMParser required).  It handles
// <path>, <polygon> and <rect> elements, including group transforms, which is
// enough for the flattened SVGs produced by pattern drafting tools.
//
// Units: internal pattern space is centimetres with +Y up.  SVG is +Y down, so
// the importer flips Y while scaling to centimetres.

import type { PatternPanel, PatternPoint, Vec2 } from '../types';

const CM_PER_PX = 1 / 37.79527559055118;
const EPS = 1e-3;
const KAPPA = 0.5522847498307936;

interface Matrix {
  a: number;
  b: number;
  c: number;
  d: number;
  e: number;
  f: number;
}

const IDENTITY: Matrix = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };

interface LengthInfo {
  num: number;
  unit: string;
  /** Centimetres represented by the length, or null for percentages. */
  cm: number | null;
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
}

interface StackEntry {
  tag: string;
  matrix: Matrix;
  hidden: boolean;
}

type Tok =
  | { kind: 'cmd'; value: string }
  | { kind: 'num'; value: number };

function multiply(m: Matrix, n: Matrix): Matrix {
  // Returns m * n: apply n first, then m.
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

function transformRawSubpath(raw: RawSubpath, m: Matrix): RawSubpath {
  const verts = raw.verts.map<RawVertex>((vertex) => {
    const p = applyMatrix(m, { x: vertex.x, y: vertex.y });
    const next: RawVertex = { x: p.x, y: p.y };
    if (vertex.inC) next.inC = applyMatrix(m, vertex.inC);
    if (vertex.outC) next.outC = applyMatrix(m, vertex.outC);
    return next;
  });
  return { verts, closed: raw.closed };
}

function parseAttributes(tagBody: string): Record<string, string> {
  const attrs: Record<string, string> = {};
  const re = /([A-Za-z_:][-\w:.]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(tagBody)) !== null) {
    const name = match[1];
    if (name === undefined) continue;
    attrs[name] = match[2] ?? match[3] ?? '';
  }
  return attrs;
}

function parseLength(value: string | undefined): LengthInfo | null {
  if (!value) return null;
  const match = /^\s*([+-]?(?:\d*\.?\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%]*)\s*$/.exec(value);
  if (!match) return null;
  const num = Number(match[1]);
  const unit = (match[2] ?? '').toLowerCase();
  if (!Number.isFinite(num)) return null;

  let cm: number | null;
  switch (unit) {
    case 'cm':
      cm = num;
      break;
    case 'mm':
      cm = num * 0.1;
      break;
    case 'in':
      cm = num * 2.54;
      break;
    case 'pt':
      cm = num * (2.54 / 72);
      break;
    case 'pc':
      cm = num * (2.54 / 6);
      break;
    case '%':
      cm = null;
      break;
    case '':
    case 'px':
    default:
      cm = num * CM_PER_PX;
      break;
  }
  return { num, unit, cm };
}

/** Centimetres per SVG user unit when there is no viewBox. */
function unitScale(unit: string): number {
  switch (unit) {
    case 'cm':
      return 1;
    case 'mm':
      return 0.1;
    case 'in':
      return 2.54;
    case 'pt':
      return 2.54 / 72;
    case 'pc':
      return 2.54 / 6;
    default:
      return CM_PER_PX;
  }
}

function parseNumberList(value: string | undefined): number[] {
  if (!value) return [];
  const re = /[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g;
  const out: number[] = [];
  let match: RegExpExecArray | null;
  while ((match = re.exec(value)) !== null) {
    const n = Number(match[0]);
    if (Number.isFinite(n)) out.push(n);
  }
  return out;
}

function parseViewBox(value: string | undefined): { x: number; y: number; w: number; h: number } | null {
  const nums = parseNumberList(value);
  if (nums.length < 4) return null;
  const x = nums[0] ?? 0;
  const y = nums[1] ?? 0;
  const w = nums[2] ?? 0;
  const h = nums[3] ?? 0;
  if (w <= 0 || h <= 0) return null;
  return { x, y, w, h };
}

function parseTransform(value: string | undefined): Matrix {
  if (!value) return IDENTITY;
  let matrix = IDENTITY;
  const re = /(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(value)) !== null) {
    const name = match[1];
    const nums = parseNumberList(match[2]);
    let t: Matrix = IDENTITY;
    switch (name) {
      case 'matrix': {
        const [a = 1, b = 0, c = 0, d = 1, e = 0, f = 0] = nums;
        t = { a, b, c, d, e, f };
        break;
      }
      case 'translate': {
        const tx = nums[0] ?? 0;
        const ty = nums[1] ?? 0;
        t = { a: 1, b: 0, c: 0, d: 1, e: tx, f: ty };
        break;
      }
      case 'scale': {
        const sx = nums[0] ?? 1;
        const sy = nums[1] ?? sx;
        t = { a: sx, b: 0, c: 0, d: sy, e: 0, f: 0 };
        break;
      }
      case 'rotate': {
        const deg = nums[0] ?? 0;
        const rad = (deg * Math.PI) / 180;
        const cos = Math.cos(rad);
        const sin = Math.sin(rad);
        const r: Matrix = { a: cos, b: sin, c: -sin, d: cos, e: 0, f: 0 };
        if (nums.length >= 3) {
          const cx = nums[1] ?? 0;
          const cy = nums[2] ?? 0;
          const toOrigin: Matrix = { a: 1, b: 0, c: 0, d: 1, e: -cx, f: -cy };
          const back: Matrix = { a: 1, b: 0, c: 0, d: 1, e: cx, f: cy };
          t = multiply(back, multiply(r, toOrigin));
        } else {
          t = r;
        }
        break;
      }
      case 'skewX': {
        const deg = nums[0] ?? 0;
        t = { a: 1, b: 0, c: Math.tan((deg * Math.PI) / 180), d: 1, e: 0, f: 0 };
        break;
      }
      case 'skewY': {
        const deg = nums[0] ?? 0;
        t = { a: 1, b: Math.tan((deg * Math.PI) / 180), c: 0, d: 1, e: 0, f: 0 };
        break;
      }
      default:
        break;
    }
    matrix = multiply(matrix, t);
  }
  return matrix;
}

function tokenizePath(d: string): Tok[] {
  const tokens: Tok[] = [];
  let i = 0;
  while (i < d.length) {
    const ch = d[i] ?? '';
    if (/\s|,/.test(ch)) {
      i += 1;
      continue;
    }
    if (/[MmZzLlHhVvCcSsQqTtAa]/.test(ch)) {
      tokens.push({ kind: 'cmd', value: ch });
      i += 1;
      continue;
    }
    const numRe = /^[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/;
    const numMatch = numRe.exec(d.slice(i));
    if (!numMatch) {
      i += 1;
      continue;
    }
    tokens.push({ kind: 'num', value: Number(numMatch[0]) });
    i += numMatch[0].length;
  }
  return tokens;
}

function dist(a: Vec2, b: Vec2): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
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

function arcToCubics(
  from: Vec2,
  rxIn: number,
  ryIn: number,
  xAxisRotation: number,
  largeArc: boolean,
  sweep: boolean,
  to: Vec2,
): Array<{ c1: Vec2; c2: Vec2; end: Vec2 }> {
  const out: Array<{ c1: Vec2; c2: Vec2; end: Vec2 }> = [];
  let rx = Math.abs(rxIn);
  let ry = Math.abs(ryIn);
  if (rx < 1e-9 || ry < 1e-9) {
    // Degenerate arc: straight segment.
    return [{ c1: from, c2: to, end: to }];
  }

  const phi = (xAxisRotation * Math.PI) / 180;
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);

  const dx = (from.x - to.x) / 2;
  const dy = (from.y - to.y) / 2;
  const x1p = cosPhi * dx + sinPhi * dy;
  const y1p = -sinPhi * dx + cosPhi * dy;

  const lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
  if (lambda > 1) {
    const s = Math.sqrt(lambda);
    rx *= s;
    ry *= s;
  }

  const rx2 = rx * rx;
  const ry2 = ry * ry;
  const x1p2 = x1p * x1p;
  const y1p2 = y1p * y1p;
  const numerator = rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2;
  const denom = rx2 * y1p2 + ry2 * x1p2;
  const sign = largeArc === sweep ? -1 : 1;
  const coef = denom > 1e-12 ? sign * Math.sqrt(Math.max(0, numerator / denom)) : 0;

  const cxp = (coef * rx * y1p) / ry;
  const cyp = (-coef * ry * x1p) / rx;
  const cx = cosPhi * cxp - sinPhi * cyp + (from.x + to.x) / 2;
  const cy = sinPhi * cxp + cosPhi * cyp + (from.y + to.y) / 2;

  const ux = (x1p - cxp) / rx;
  const uy = (y1p - cyp) / ry;
  const vx = (-x1p - cxp) / rx;
  const vy = (-y1p - cyp) / ry;
  const theta1 = Math.atan2(uy, ux);
  const delta = Math.atan2(ux * vy - uy * vx, ux * vx + uy * vy);
  let sweepAngle = delta;
  if (!sweep && sweepAngle > 0) sweepAngle -= Math.PI * 2;
  if (sweep && sweepAngle < 0) sweepAngle += Math.PI * 2;

  const segCount = Math.max(1, Math.ceil(Math.abs(sweepAngle) / (Math.PI / 2)));
  const segAngle = sweepAngle / segCount;
  const alpha = (4 / 3) * Math.tan(segAngle / 4);

  const pointAt = (theta: number): Vec2 => ({
    x: cx + cosPhi * rx * Math.cos(theta) - sinPhi * ry * Math.sin(theta),
    y: cy + sinPhi * rx * Math.cos(theta) + cosPhi * ry * Math.sin(theta),
  });
  const derivAt = (theta: number): Vec2 => ({
    x: -cosPhi * rx * Math.sin(theta) - sinPhi * ry * Math.cos(theta),
    y: -sinPhi * rx * Math.sin(theta) + cosPhi * ry * Math.cos(theta),
  });

  let theta = theta1;
  for (let s = 0; s < segCount; s += 1) {
    const nextTheta = theta + segAngle;
    const p0 = pointAt(theta);
    const p1 = s === segCount - 1 ? to : pointAt(nextTheta);
    const d0 = derivAt(theta);
    const d1 = derivAt(nextTheta);
    out.push({
      c1: { x: p0.x + alpha * d0.x, y: p0.y + alpha * d0.y },
      c2: { x: p1.x - alpha * d1.x, y: p1.y - alpha * d1.y },
      end: p1,
    });
    theta = nextTheta;
  }
  return out;
}

function pushLine(sub: RawSubpath, start: RawVertex, end: Vec2): RawVertex {
  if (sub.verts.length >= 2 && dist(end, start) < EPS) {
    start.inC = undefined;
    return start;
  }
  const last = sub.verts[sub.verts.length - 1];
  if (last && dist(end, last) < EPS) return last;
  const next: RawVertex = { x: end.x, y: end.y };
  sub.verts.push(next);
  return next;
}

function pushCubic(sub: RawSubpath, from: RawVertex, c1: Vec2, c2: Vec2, end: Vec2): RawVertex {
  const start = sub.verts[0];
  if (!start) return from;
  from.outC = c1;
  if (sub.verts.length >= 2 && dist(end, start) < EPS) {
    start.inC = c2;
    return start;
  }
  const last = sub.verts[sub.verts.length - 1];
  if (last && dist(end, last) < EPS) {
    // Zero-length segment; keep the arriving handle.
    last.inC = c2;
    return last;
  }
  const next: RawVertex = { x: end.x, y: end.y, inC: c2 };
  sub.verts.push(next);
  return next;
}

function finalizeSubpath(subpaths: RawSubpath[], sub: RawSubpath, closed: boolean): void {
  if (sub.verts.length < 2) return;
  const first = sub.verts[0];
  const last = sub.verts[sub.verts.length - 1];
  if (first && last && first !== last && dist(last, first) < EPS) {
    if (last.inC) first.inC = last.inC;
    sub.verts.pop();
  }
  if (sub.verts.length >= 2) {
    sub.closed = closed;
    subpaths.push(sub);
  }
}

function subpathsFromPath(d: string): RawSubpath[] {
  const tokens = tokenizePath(d);
  const subpaths: RawSubpath[] = [];
  let sub: RawSubpath | null = null;
  let cur: RawVertex | null = null;
  let start: RawVertex | null = null;
  let cmd = '';
  let prevCmd = '';
  let lastCubicCtrl: Vec2 | null = null;
  let lastQuadCtrl: Vec2 | null = null;
  let i = 0;

  while (i < tokens.length) {
    const tok = tokens[i];
    if (!tok) break;

    if (tok.kind === 'cmd') {
      cmd = tok.value;
      i += 1;
      if (cmd === 'Z' || cmd === 'z') {
        if (sub) finalizeSubpath(subpaths, sub, true);
        sub = null;
        cur = start;
        cmd = '';
        prevCmd = 'z';
        lastCubicCtrl = null;
        lastQuadCtrl = null;
      }
      continue;
    }

    if (!cmd) {
      i += 1;
      continue;
    }

    const lower = cmd.toLowerCase();
    const absolute = cmd === cmd.toUpperCase();
    const need = (n: number): number[] | null => {
      if (i + n > tokens.length) return null;
      const values: number[] = [];
      for (let k = 0; k < n; k += 1) {
        const t = tokens[i + k];
        if (!t || t.kind !== 'num') return null;
        values.push(t.value);
      }
      return values;
    };

    if (lower === 'm') {
      const values = need(2);
      if (!values) break;
      i += 2;
      let x = values[0] ?? 0;
      let y = values[1] ?? 0;
      if (!absolute && cur) {
        x += cur.x;
        y += cur.y;
      }
      if (sub) finalizeSubpath(subpaths, sub, sub.closed);
      const vertex: RawVertex = { x, y };
      sub = { verts: [vertex], closed: false };
      cur = vertex;
      start = vertex;
      cmd = absolute ? 'L' : 'l';
      prevCmd = 'm';
      lastCubicCtrl = null;
      lastQuadCtrl = null;
      continue;
    }

    if (!sub || !cur || !start) {
      i += 1;
      continue;
    }

    if (lower === 'l') {
      const values = need(2);
      if (!values) break;
      i += 2;
      let x = values[0] ?? 0;
      let y = values[1] ?? 0;
      if (!absolute) {
        x += cur.x;
        y += cur.y;
      }
      cur.outC = undefined;
      cur = pushLine(sub, start, { x, y });
      prevCmd = 'l';
      lastCubicCtrl = null;
      lastQuadCtrl = null;
      continue;
    }

    if (lower === 'h' || lower === 'v') {
      const values = need(1);
      if (!values) break;
      i += 1;
      const value = values[0] ?? 0;
      const x = lower === 'h' ? (absolute ? value : cur.x + value) : cur.x;
      const y = lower === 'v' ? (absolute ? value : cur.y + value) : cur.y;
      cur.outC = undefined;
      cur = pushLine(sub, start, { x, y });
      prevCmd = lower;
      lastCubicCtrl = null;
      lastQuadCtrl = null;
      continue;
    }

    if (lower === 'c' || lower === 's') {
      const count = lower === 'c' ? 6 : 4;
      const values = need(count);
      if (!values) break;
      i += count;

      let c1: Vec2;
      let c2: Vec2;
      let ex: number;
      let ey: number;
      if (lower === 'c') {
        c1 = { x: values[0] ?? 0, y: values[1] ?? 0 };
        c2 = { x: values[2] ?? 0, y: values[3] ?? 0 };
        ex = values[4] ?? 0;
        ey = values[5] ?? 0;
        if (!absolute) {
          c1.x += cur.x;
          c1.y += cur.y;
          c2.x += cur.x;
          c2.y += cur.y;
          ex += cur.x;
          ey += cur.y;
        }
      } else {
        const reflected =
          (prevCmd === 'c' || prevCmd === 's') && lastCubicCtrl
            ? { x: 2 * cur.x - lastCubicCtrl.x, y: 2 * cur.y - lastCubicCtrl.y }
            : { x: cur.x, y: cur.y };
        c1 = reflected;
        c2 = { x: values[0] ?? 0, y: values[1] ?? 0 };
        ex = values[2] ?? 0;
        ey = values[3] ?? 0;
        if (!absolute) {
          c2.x += cur.x;
          c2.y += cur.y;
          ex += cur.x;
          ey += cur.y;
        }
      }
      cur = pushCubic(sub, cur, c1, c2, { x: ex, y: ey });
      lastCubicCtrl = c2;
      lastQuadCtrl = null;
      prevCmd = lower;
      continue;
    }

    if (lower === 'q' || lower === 't') {
      const count = lower === 'q' ? 4 : 2;
      const values = need(count);
      if (!values) break;
      i += count;

      let q: Vec2;
      let ex: number;
      let ey: number;
      if (lower === 'q') {
        q = { x: values[0] ?? 0, y: values[1] ?? 0 };
        ex = values[2] ?? 0;
        ey = values[3] ?? 0;
        if (!absolute) {
          q.x += cur.x;
          q.y += cur.y;
          ex += cur.x;
          ey += cur.y;
        }
      } else {
        q =
          (prevCmd === 'q' || prevCmd === 't') && lastQuadCtrl
            ? { x: 2 * cur.x - lastQuadCtrl.x, y: 2 * cur.y - lastQuadCtrl.y }
            : { x: cur.x, y: cur.y };
        ex = values[0] ?? 0;
        ey = values[1] ?? 0;
        if (!absolute) {
          ex += cur.x;
          ey += cur.y;
        }
      }
      const from = { x: cur.x, y: cur.y };
      const end = { x: ex, y: ey };
      const c1 = { x: from.x + (2 / 3) * (q.x - from.x), y: from.y + (2 / 3) * (q.y - from.y) };
      const c2 = { x: end.x + (2 / 3) * (q.x - end.x), y: end.y + (2 / 3) * (q.y - end.y) };
      cur = pushCubic(sub, cur, c1, c2, end);
      lastQuadCtrl = q;
      lastCubicCtrl = null;
      prevCmd = lower;
      continue;
    }

    if (lower === 'a') {
      const values = need(7);
      if (!values) break;
      i += 7;
      let ex = values[5] ?? 0;
      let ey = values[6] ?? 0;
      if (!absolute) {
        ex += cur.x;
        ey += cur.y;
      }
      const segments = arcToCubics(
        { x: cur.x, y: cur.y },
        values[0] ?? 0,
        values[1] ?? 0,
        values[2] ?? 0,
        (values[3] ?? 0) !== 0,
        (values[4] ?? 0) !== 0,
        { x: ex, y: ey },
      );
      for (const segment of segments) {
        cur = pushCubic(sub, cur, segment.c1, segment.c2, segment.end);
      }
      prevCmd = 'a';
      lastCubicCtrl = null;
      lastQuadCtrl = null;
      continue;
    }

    // Unknown command: skip it.
    i += 1;
    cmd = '';
  }

  if (sub) finalizeSubpath(subpaths, sub, false);
  return subpaths;
}

function signedArea(points: PatternPoint[]): number {
  let area2 = 0;
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i];
    const q = points[(i + 1) % points.length];
    if (!p || !q) continue;
    area2 += p.x * q.y - q.x * p.y;
  }
  return area2 * 0.5;
}

function reversePoints(points: PatternPoint[]): PatternPoint[] {
  const out: PatternPoint[] = [];
  for (let i = points.length - 1; i >= 0; i -= 1) {
    const p = points[i];
    if (!p) continue;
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

function makePanel(
  raw: RawSubpath,
  matrix: Matrix,
  attrs: Record<string, string>,
  kindLabel: string,
  shapeIndex: number,
  subIndex: number,
  fabricId: string,
): PatternPanel | null {
  const transformed = transformRawSubpath(raw, matrix);
  // Drop consecutive duplicate vertices.
  const verts: RawVertex[] = [];
  for (const vertex of transformed.verts) {
    const prev = verts[verts.length - 1];
    if (prev && Math.hypot(prev.x - vertex.x, prev.y - vertex.y) < EPS) {
      if (vertex.inC) prev.inC = vertex.inC;
      if (vertex.outC) prev.outC = vertex.outC;
      continue;
    }
    verts.push(vertex);
  }
  if (verts.length >= 2) {
    const first = verts[0];
    const last = verts[verts.length - 1];
    if (first && last && first !== last && Math.hypot(first.x - last.x, first.y - last.y) < EPS) {
      if (last.inC) first.inC = last.inC;
      if (last.outC) first.outC = last.outC;
      verts.pop();
    }
  }
  if (verts.length < 3) return null;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const include = (p: Vec2): void => {
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  };
  for (const vertex of verts) {
    include(vertex);
    if (vertex.inC) include(vertex.inC);
    if (vertex.outC) include(vertex.outC);
  }
  const center: Vec2 = { x: (minX + maxX) / 2, y: (minY + maxY) / 2 };

  let points: PatternPoint[] = verts.map<PatternPoint>((vertex) => {
    const p: PatternPoint = {
      x: vertex.x - center.x,
      y: vertex.y - center.y,
    };
    if (vertex.outC) {
      p.outHandle = { x: vertex.outC.x - vertex.x, y: vertex.outC.y - vertex.y };
    }
    if (vertex.inC) {
      p.inHandle = { x: vertex.inC.x - vertex.x, y: vertex.inC.y - vertex.y };
    }
    return p;
  });
  points = ensureCCW(points);

  const rawId = (attrs.id ?? '').trim();
  const rawName =
    (attrs['data-name'] ?? attrs['inkscape:label'] ?? attrs.id ?? '').trim() ||
    `${kindLabel} ${shapeIndex + 1}`;
  const suffix = subIndex > 0 ? `-${subIndex + 1}` : '';
  const idBase = rawId ? rawId.replace(/[^A-Za-z0-9_.-]+/g, '-') : `${kindLabel.toLowerCase()}-${shapeIndex + 1}`;
  const id = `${idBase}${suffix}`;

  return {
    id,
    name: subIndex > 0 ? `${rawName} ${subIndex + 1}` : rawName,
    points,
    fabricId,
    canvasOffset: { x: center.x, y: center.y },
    placement: {
      zone: 'flat',
      position: { x: 0, y: 0, z: 0 },
      rotationY: 0,
      curvature: 0,
    },
  };
}

function polygonSubpath(value: string | undefined): RawSubpath | null {
  const nums = parseNumberList(value);
  if (nums.length < 6) return null;
  const verts: RawVertex[] = [];
  for (let i = 0; i + 1 < nums.length; i += 2) {
    verts.push({ x: nums[i] ?? 0, y: nums[i + 1] ?? 0 });
  }
  const first = verts[0];
  const last = verts[verts.length - 1];
  if (first && last && first !== last && Math.hypot(first.x - last.x, first.y - last.y) < EPS) {
    verts.pop();
  }
  if (verts.length < 3) return null;
  return { verts, closed: true };
}

function rectSubpath(attrs: Record<string, string>): RawSubpath | null {
  const x = Number(attrs.x ?? 0);
  const y = Number(attrs.y ?? 0);
  const w = Number(attrs.width ?? 0);
  const h = Number(attrs.height ?? 0);
  if (!Number.isFinite(x) || !Number.isFinite(y) || !(w > 0) || !(h > 0)) return null;

  const rxRaw = Number(attrs.rx ?? 0);
  const ryRaw = Number(attrs.ry ?? 0);
  const rx = Math.min(Math.max(Number.isFinite(rxRaw) ? rxRaw : 0, 0), w / 2);
  const ry = Math.min(Math.max(Number.isFinite(ryRaw) ? ryRaw : 0, 0), h / 2);

  if (rx <= 0 || ry <= 0) {
    return {
      verts: [
        { x, y },
        { x: x + w, y },
        { x: x + w, y: y + h },
        { x, y: y + h },
      ],
      closed: true,
    };
  }

  const verts: RawVertex[] = [];
  const push = (vx: number, vy: number, inC?: Vec2, outC?: Vec2): void => {
    const vertex: RawVertex = { x: vx, y: vy };
    if (inC) vertex.inC = inC;
    if (outC) vertex.outC = outC;
    verts.push(vertex);
  };

  // Start at top-left after the corner radius, travel clockwise in SVG space.
  push(x + rx, y);
  push(x + w - rx, y, { x: x + w - rx, y }, {
    x: x + w - rx + KAPPA * rx,
    y,
  });
  push(x + w, y + ry, {
    x: x + w,
    y: y + ry - KAPPA * ry,
  });
  push(x + w, y + h - ry, { x: x + w, y: y + h - ry }, {
    x: x + w,
    y: y + h - ry + KAPPA * ry,
  });
  push(x + w - rx, y + h, {
    x: x + w - rx + KAPPA * rx,
    y: y + h,
  });
  push(x + rx, y + h, { x: x + rx, y: y + h }, {
    x: x + rx - KAPPA * rx,
    y: y + h,
  });
  push(x, y + h - ry, {
    x,
    y: y + h - ry + KAPPA * ry,
  });
  push(x, y + ry, { x, y: y + ry }, {
    x,
    y: y + ry - KAPPA * ry,
  });

  // Closing cubic back to the first point.
  const first = verts[0];
  if (first) {
    first.inC = { x: x + rx - KAPPA * rx, y };
  }
  return { verts, closed: true };
}

/**
 * Parse an SVG document into closed CCW PatternPanels.
 *
 * One panel is created per closed sub-path / polygon / rect.  If no absolute
 * width/height unit is present, user units are treated as CSS pixels
 * (1cm = 37.795px).  `cm` / `mm` width/height attributes and viewBox mappings
 * are respected.
 */
export function importSvgToPanels(svgText: string, defaultFabricId: string): PatternPanel[] {
  const clean = svgText.replace(/<!--[\s\S]*?-->/g, '');
  const svgMatch = /<svg\b([^>]*)>/i.exec(clean);
  if (!svgMatch) return [];

  const rootAttrs = parseAttributes(svgMatch[1] ?? '');
  const viewBox = parseViewBox(rootAttrs.viewBox);
  const width = parseLength(rootAttrs.width);
  const height = parseLength(rootAttrs.height);

  let scale = CM_PER_PX;
  if (viewBox) {
    const widthCm = width?.cm ?? null;
    const heightCm = height?.cm ?? null;
    const sx = widthCm && widthCm > 0 ? widthCm / viewBox.w : null;
    const sy = heightCm && heightCm > 0 ? heightCm / viewBox.h : null;
    if (sx !== null && sy !== null) scale = Math.min(sx, sy);
    else if (sx !== null) scale = sx;
    else if (sy !== null) scale = sy;
    else scale = CM_PER_PX;
  } else if (width && width.unit !== '%' && width.num > 0) {
    scale = unitScale(width.unit);
  } else if (height && height.unit !== '%' && height.num > 0) {
    scale = unitScale(height.unit);
  }

  const vbX = viewBox?.x ?? 0;
  const vbY = viewBox?.y ?? 0;
  const rootMatrix: Matrix = {
    a: scale,
    b: 0,
    c: 0,
    d: -scale,
    e: -vbX * scale,
    f: vbY * scale,
  };

  const hiddenTags = new Set([
    'defs',
    'clippath',
    'mask',
    'pattern',
    'marker',
    'symbol',
    'lineargradient',
    'radialgradient',
    'filter',
    'metadata',
    'title',
    'desc',
    'style',
  ]);
  const voidTags = new Set([
    'path',
    'rect',
    'circle',
    'ellipse',
    'line',
    'polyline',
    'polygon',
    'image',
    'use',
    'stop',
  ]);

  const panels: PatternPanel[] = [];
  const stack: StackEntry[] = [{ tag: 'root', matrix: rootMatrix, hidden: false }];
  let shapeIndex = 0;

  const tagRe = /<(\/?)([A-Za-z_][\w:.-]*)((?:[^>"']|"[^"]*"|'[^']*')*?)(\/?)>/g;
  let match: RegExpExecArray | null;

  while ((match = tagRe.exec(clean)) !== null) {
    const closing = match[1] === '/';
    const rawName = match[2] ?? '';
    const tag = rawName.toLowerCase();
    const body = match[3] ?? '';
    const selfClosing = match[4] === '/';

    if (closing) {
      for (let idx = stack.length - 1; idx > 0; idx -= 1) {
        if (stack[idx]?.tag === tag) {
          stack.length = idx;
          break;
        }
      }
      continue;
    }

    const parent = stack[stack.length - 1] ?? {
      tag: 'root',
      matrix: rootMatrix,
      hidden: false,
    };
    const attrs = parseAttributes(body);
    const ownTransform = parseTransform(attrs.transform);
    const matrix = multiply(parent.matrix, ownTransform);
    const style = (attrs.style ?? '').toLowerCase();
    const hidden =
      parent.hidden ||
      hiddenTags.has(tag) ||
      attrs.display === 'none' ||
      style.includes('display:none');

    if (tag === 'path' || tag === 'polygon' || tag === 'rect') {
      // Ignore seam-allowance guide paths emitted by exportPanelsToSvg.
      const isAllowanceGuide = tag === 'path' && attrs['data-seam-allowance'] === 'true';
      if (!hidden && !isAllowanceGuide) {
        const subpaths: RawSubpath[] =
          tag === 'path'
            ? subpathsFromPath(attrs.d ?? '')
            : tag === 'polygon'
              ? [polygonSubpath(attrs.points)].filter((s): s is RawSubpath => s !== null)
              : [rectSubpath(attrs)].filter((s): s is RawSubpath => s !== null);

        const kindLabel = tag === 'path' ? 'Path' : tag === 'polygon' ? 'Polygon' : 'Rect';
        for (let sIdx = 0; sIdx < subpaths.length; sIdx += 1) {
          const raw = subpaths[sIdx];
          if (!raw) continue;
          const panel = makePanel(raw, matrix, attrs, kindLabel, shapeIndex, sIdx, defaultFabricId);
          if (panel) panels.push(panel);
        }
        shapeIndex += 1;
      }
    }

    if (!selfClosing && !voidTags.has(tag)) {
      stack.push({ tag, matrix, hidden });
    }
  }

  return panels;
}

/* ------------------------------------------------------------------ */
/* SVG export                                                          */
/* ------------------------------------------------------------------ */

interface OffsetSampled {
  pts: Vec2[];
}

function edgeSampleCount(p: PatternPoint, q: PatternPoint, step: number): number {
  const p0: Vec2 = { x: p.x, y: p.y };
  const p1: Vec2 = { x: q.x, y: q.y };
  const c1: Vec2 = {
    x: p.x + (p.outHandle?.x ?? 0),
    y: p.y + (p.outHandle?.y ?? 0),
  };
  const c2: Vec2 = {
    x: q.x + (q.inHandle?.x ?? 0),
    y: q.y + (q.inHandle?.y ?? 0),
  };
  let length = 0;
  let prev = p0;
  const subdivisions = 8;
  for (let i = 1; i <= subdivisions; i += 1) {
    const t = i / subdivisions;
    const current = cubicPoint(p0, c1, c2, p1, t);
    length += dist(prev, current);
    prev = current;
  }
  return Math.max(1, Math.ceil(length / Math.max(step, 0.05)));
}

function sampleOutlineForOffset(points: PatternPoint[], offset: Vec2, step: number): OffsetSampled {
  const pts: Vec2[] = [];
  const n = points.length;
  for (let i = 0; i < n; i += 1) {
    const p = points[i];
    const q = points[(i + 1) % n];
    if (!p || !q) continue;
    const p0: Vec2 = { x: p.x + offset.x, y: p.y + offset.y };
    const p1: Vec2 = { x: q.x + offset.x, y: q.y + offset.y };
    const c1: Vec2 = {
      x: p0.x + (p.outHandle?.x ?? 0),
      y: p0.y + (p.outHandle?.y ?? 0),
    };
    const c2: Vec2 = {
      x: p1.x + (q.inHandle?.x ?? 0),
      y: p1.y + (q.inHandle?.y ?? 0),
    };
    const segments = edgeSampleCount(p, q, step);
    for (let j = 0; j < segments; j += 1) {
      const t = j / segments;
      pts.push(cubicPoint(p0, c1, c2, p1, t));
    }
  }
  return { pts };
}

function offsetOutline(points: PatternPoint[], offset: Vec2, allowance: number): Vec2[] {
  const sampled = sampleOutlineForOffset(points, offset, Math.min(0.5, Math.max(0.15, allowance / 3)));
  const pts = sampled.pts;
  const n = pts.length;
  if (n < 3 || allowance <= 0) return [];

  let area2 = 0;
  for (let i = 0; i < n; i += 1) {
    const p = pts[i];
    const q = pts[(i + 1) % n];
    if (p && q) area2 += p.x * q.y - q.x * p.y;
  }
  const outwardSign = area2 >= 0 ? 1 : -1;

  const out: Vec2[] = [];
  for (let i = 0; i < n; i += 1) {
    const prev = pts[(i - 1 + n) % n];
    const cur = pts[i];
    const next = pts[(i + 1) % n];
    if (!prev || !cur || !next) continue;
    const tx = next.x - prev.x;
    const ty = next.y - prev.y;
    const len = Math.hypot(tx, ty);
    if (len < 1e-9) {
      out.push({ x: cur.x, y: cur.y });
      continue;
    }
    const nx = (outwardSign * ty) / len;
    const ny = (-outwardSign * tx) / len;
    out.push({ x: cur.x + nx * allowance, y: cur.y + ny * allowance });
  }
  return out;
}

function formatNumber(n: number): string {
  if (!Number.isFinite(n)) return '0';
  const rounded = Math.round(n * 1e4) / 1e4;
  return Object.is(rounded, -0) ? '0' : String(rounded);
}

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function svgPoint(p: PatternPoint, offset: Vec2): Vec2 {
  // Flip Y: pattern space is y-up, SVG is y-down.
  return { x: p.x + offset.x, y: -(p.y + offset.y) };
}

function panelOutlinePath(panel: PatternPanel): string {
  const pts = panel.points;
  if (pts.length === 0) return '';
  const offset = panel.canvasOffset;
  const first = svgPoint(pts[0] as PatternPoint, offset);
  let d = `M ${formatNumber(first.x)} ${formatNumber(first.y)}`;

  for (let i = 0; i < pts.length; i += 1) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    if (!p || !q) continue;
    const pSvg = svgPoint(p, offset);
    const qSvg = svgPoint(q, offset);
    const hasCurve = Boolean(p.outHandle || q.inHandle);
    if (hasCurve) {
      const c1 = p.outHandle
        ? { x: pSvg.x + p.outHandle.x, y: pSvg.y - p.outHandle.y }
        : pSvg;
      const c2 = q.inHandle
        ? { x: qSvg.x + q.inHandle.x, y: qSvg.y - q.inHandle.y }
        : qSvg;
      d += ` C ${formatNumber(c1.x)} ${formatNumber(c1.y)} ${formatNumber(c2.x)} ${formatNumber(
        c2.y,
      )} ${formatNumber(qSvg.x)} ${formatNumber(qSvg.y)}`;
    } else {
      d += ` L ${formatNumber(qSvg.x)} ${formatNumber(qSvg.y)}`;
    }
  }
  return `${d} Z`;
}

/**
 * Serialise panels into a valid 1:1 centimetre SVG.  Outlines are stroked,
 * optional seam allowance is drawn as a red dashed offset, and each panel gets
 * a name label.  Panels are laid out using `canvasOffset` so they do not
 * overlap on the drafting table.
 */
export function exportPanelsToSvg(panels: PatternPanel[], seamAllowanceCm = 0): string {
  const allowance = Number.isFinite(seamAllowanceCm) ? Math.max(0, seamAllowanceCm) : 0;
  const margin = 2 + allowance;

  let minX = 0;
  let minY = 0;
  let maxX = 10;
  let maxY = 10;
  let firstPanel = true;
  const panelBounds: Array<{ panel: PatternPanel; minX: number; minY: number; maxX: number; maxY: number }> = [];

  for (const panel of panels) {
    if (panel.points.length === 0) continue;
    let pMinX = Infinity;
    let pMinY = Infinity;
    let pMaxX = -Infinity;
    let pMaxY = -Infinity;
    const include = (p: Vec2): void => {
      if (p.x < pMinX) pMinX = p.x;
      if (p.y < pMinY) pMinY = p.y;
      if (p.x > pMaxX) pMaxX = p.x;
      if (p.y > pMaxY) pMaxY = p.y;
    };

    for (const point of panel.points) {
      const p = svgPoint(point, panel.canvasOffset);
      include(p);
      if (point.inHandle) {
        include({ x: p.x + point.inHandle.x, y: p.y - point.inHandle.y });
      }
      if (point.outHandle) {
        include({ x: p.x + point.outHandle.x, y: p.y - point.outHandle.y });
      }
    }
    if (!Number.isFinite(pMinX)) continue;
    panelBounds.push({ panel, minX: pMinX, minY: pMinY, maxX: pMaxX, maxY: pMaxY });

    if (firstPanel) {
      minX = pMinX;
      minY = pMinY;
      maxX = pMaxX;
      maxY = pMaxY;
      firstPanel = false;
    } else {
      if (pMinX < minX) minX = pMinX;
      if (pMinY < minY) minY = pMinY;
      if (pMaxX > maxX) maxX = pMaxX;
      if (pMaxY > maxY) maxY = pMaxY;
    }
  }

  if (firstPanel) {
    minX = 0;
    minY = 0;
    maxX = 10;
    maxY = 10;
  }

  const vbMinX = minX - margin;
  const vbMinY = minY - margin;
  const vbW = Math.max(1, maxX - minX + margin * 2);
  const vbH = Math.max(1, maxY - minY + margin * 2);

  const lines: string[] = [];
  lines.push('<svg xmlns="http://www.w3.org/2000/svg" version="1.1"');
  lines.push(`     width="${formatNumber(vbW)}cm" height="${formatNumber(vbH)}cm"`);
  lines.push(
    `     viewBox="${formatNumber(vbMinX)} ${formatNumber(vbMinY)} ${formatNumber(
      vbW,
    )} ${formatNumber(vbH)}"`,
  );
  lines.push('     preserveAspectRatio="xMinYMin meet">');
  lines.push('  <title>Atelier 3D pattern</title>');
  lines.push('  <desc>1:1 centimetre scale pattern with seam allowance.</desc>');

  for (const { panel } of panelBounds) {
    const d = panelOutlinePath(panel);
    if (!d) continue;
    const safeId = panel.id.replace(/[^A-Za-z0-9_.-]+/g, '-');
    lines.push(`  <g id="${escapeXml(safeId)}" data-fabric-id="${escapeXml(panel.fabricId)}">`);
    lines.push(
      `    <path d="${d}" data-name="${escapeXml(panel.name)}" fill="#f8fafc" fill-opacity="0.55" stroke="#1f2937" stroke-width="0.12" stroke-linejoin="round" stroke-linecap="round"/>`,
    );

    if (allowance > 0) {
      const offsetPts = offsetOutline(panel.points, panel.canvasOffset, allowance);
      if (offsetPts.length >= 3) {
        let offsetD = `M ${formatNumber(offsetPts[0]?.x ?? 0)} ${formatNumber(
          -(offsetPts[0]?.y ?? 0),
        )}`;
        for (let i = 1; i < offsetPts.length; i += 1) {
          const p = offsetPts[i];
          if (!p) continue;
          offsetD += ` L ${formatNumber(p.x)} ${formatNumber(-p.y)}`;
        }
        offsetD += ' Z';
        lines.push(
          `    <path d="${offsetD}" data-seam-allowance="true" fill="none" stroke="#e11d48" stroke-width="0.12" stroke-dasharray="0.8 0.55" stroke-linejoin="round"/>`,
        );
      }
    }

    // Label at the panel centre in SVG space.
    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;
    for (const point of panel.points) {
      const p = svgPoint(point, panel.canvasOffset);
      if (p.x < cMinX) cMinX = p.x;
      if (p.y < cMinY) cMinY = p.y;
      if (p.x > cMaxX) cMaxX = p.x;
      if (p.y > cMaxY) cMaxY = p.y;
    }
    const labelX = (cMinX + cMaxX) / 2;
    const labelY = (cMinY + cMaxY) / 2;
    lines.push(
      `    <text x="${formatNumber(labelX)}" y="${formatNumber(
        labelY,
      )}" font-family="system-ui, -apple-system, sans-serif" font-size="1.3" fill="#334155" text-anchor="middle" dominant-baseline="middle">${escapeXml(
        panel.name,
      )}</text>`,
    );
    lines.push('  </g>');
  }

  lines.push('</svg>');
  return lines.join('\n');
}
