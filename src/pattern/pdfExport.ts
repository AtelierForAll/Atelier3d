// 1:1 Physical Scale Pattern PDF Exporter (Tiled US Letter / A4 & Single-Sheet A0 Plotter)
// Pure TypeScript PDF 1.4 vector generator — zero external dependencies, exact 1 cm = 72/2.54 pt.

import type { PatternPanel, Vec2 } from '../types';

export type PaperFormat = 'letter' | 'a4' | 'a0';

export interface PaperSpec {
  id: PaperFormat;
  label: string;
  widthCm: number;
  heightCm: number;
  marginCm: number;
}

export const PAPER_SPECS: Record<PaperFormat, PaperSpec> = {
  letter: {
    id: 'letter',
    label: 'US Letter (8.5 × 11 in — Tiled)',
    widthCm: 21.59,
    heightCm: 27.94,
    marginCm: 1.2,
  },
  a4: {
    id: 'a4',
    label: 'A4 (210 × 297 mm — Tiled)',
    widthCm: 21.0,
    heightCm: 29.7,
    marginCm: 1.2,
  },
  a0: {
    id: 'a0',
    label: 'A0 Plotter (841 × 1189 mm)',
    widthCm: 84.1,
    heightCm: 118.9,
    marginCm: 1.5,
  },
};

export interface PdfExportOptions {
  projectName: string;
  paper: PaperFormat;
  seamAllowanceCm: number;
}

export interface PdfTilePlan {
  cols: number;
  rows: number;
  totalPages: number;
  nonEmptyTiles: Array<{ col: number; row: number; xMin: number; yMin: number; xMax: number; yMax: number }>;
  patternWidthCm: number;
  patternHeightCm: number;
}

const PT_PER_CM = 72 / 2.54;

function pt(cm: number): number {
  return cm * PT_PER_CM;
}

function fmt(n: number): string {
  const r = Math.abs(n) < 1e-6 ? 0 : n;
  return r.toFixed(2).replace(/\.?0+$/, '') || '0';
}

function escapePdfText(s: string): string {
  // Keep printable ASCII so standard Helvetica encodes cleanly without CID font tables
  const clean = s.replace(/[^\x20-\x7E]/g, ' ');
  return clean.replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
}

interface BBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

function panelWorldBBox(panel: PatternPanel, padCm: number): BBox {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  const ox = panel.canvasOffset.x;
  const oy = panel.canvasOffset.y;
  for (const p of panel.points) {
    const x = p.x + ox;
    const y = p.y + oy;
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
    if (p.inHandle) {
      const hx = x + p.inHandle.x;
      const hy = y + p.inHandle.y;
      if (hx < minX) minX = hx;
      if (hy < minY) minY = hy;
      if (hx > maxX) maxX = hx;
      if (hy > maxY) maxY = hy;
    }
    if (p.outHandle) {
      const hx = x + p.outHandle.x;
      const hy = y + p.outHandle.y;
      if (hx < minX) minX = hx;
      if (hy < minY) minY = hy;
      if (hx > maxX) maxX = hx;
      if (hy > maxY) maxY = hy;
    }
  }
  return {
    minX: minX - padCm,
    minY: minY - padCm,
    maxX: maxX + padCm,
    maxY: maxY + padCm,
  };
}

function samplePanelWorldPolyline(panel: PatternPanel): Vec2[] {
  const pts: Vec2[] = [];
  const n = panel.points.length;
  const ox = panel.canvasOffset.x;
  const oy = panel.canvasOffset.y;
  for (let i = 0; i < n; i++) {
    const a = panel.points[i]!;
    const b = panel.points[(i + 1) % n]!;
    const p0 = { x: a.x + ox, y: a.y + oy };
    const p3 = { x: b.x + ox, y: b.y + oy };
    if (a.outHandle || b.inHandle) {
      const p1 = { x: p0.x + (a.outHandle?.x ?? 0), y: p0.y + (a.outHandle?.y ?? 0) };
      const p2 = { x: p3.x + (b.inHandle?.x ?? 0), y: p3.y + (b.inHandle?.y ?? 0) };
      const steps = 12;
      for (let s = 0; s < steps; s++) {
        const t = s / steps;
        const u = 1 - t;
        pts.push({
          x: u * u * u * p0.x + 3 * u * u * t * p1.x + 3 * u * t * t * p2.x + t * t * t * p3.x,
          y: u * u * u * p0.y + 3 * u * u * t * p1.y + 3 * u * t * t * p2.y + t * t * t * p3.y,
        });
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
  // Ensure CCW orientation so outward normal of edge (dx, dy) is (dy, -dx)
  let area2 = 0;
  for (let i = 0; i < n; i++) {
    const a = poly[i]!;
    const b = poly[(i + 1) % n]!;
    area2 += a.x * b.y - b.x * a.y;
  }
  const sign = area2 >= 0 ? 1 : -1;

  const out: Vec2[] = [];
  for (let i = 0; i < n; i++) {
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

export function planPdfTiles(
  panels: PatternPanel[],
  paper: PaperFormat,
  seamAllowanceCm: number,
): PdfTilePlan {
  const spec = PAPER_SPECS[paper];
  const validPanels = panels.filter((p) => p.points.length >= 3);
  if (validPanels.length === 0) {
    return { cols: 1, rows: 1, totalPages: 0, nonEmptyTiles: [], patternWidthCm: 0, patternHeightCm: 0 };
  }

  const pad = Math.max(0, seamAllowanceCm) + 1.0;
  const boxes = validPanels.map((p) => panelWorldBBox(p, pad));
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const b of boxes) {
    if (b.minX < minX) minX = b.minX;
    if (b.minY < minY) minY = b.minY;
    if (b.maxX > maxX) maxX = b.maxX;
    if (b.maxY > maxY) maxY = b.maxY;
  }

  const patternWidthCm = Math.max(0.1, maxX - minX);
  const patternHeightCm = Math.max(0.1, maxY - minY);
  const tileW = spec.widthCm - 2 * spec.marginCm;
  const tileH = spec.heightCm - 2 * spec.marginCm;

  const cols = Math.max(1, Math.ceil(patternWidthCm / tileW));
  const rows = Math.max(1, Math.ceil(patternHeightCm / tileH));

  // Center the pattern within the full tile grid
  const gridW = cols * tileW;
  const gridH = rows * tileH;
  const originX = minX - (gridW - patternWidthCm) * 0.5;
  const originTopY = maxY + (gridH - patternHeightCm) * 0.5;

  const nonEmptyTiles: PdfTilePlan['nonEmptyTiles'] = [];
  for (let row = 0; row < rows; row++) {
    const yMax = originTopY - row * tileH;
    const yMin = yMax - tileH;
    for (let col = 0; col < cols; col++) {
      const xMin = originX + col * tileW;
      const xMax = xMin + tileW;
      const intersects = boxes.some(
        (b) => b.maxX >= xMin && b.minX <= xMax && b.maxY >= yMin && b.minY <= yMax,
      );
      if (intersects || (cols === 1 && rows === 1)) {
        nonEmptyTiles.push({ col, row, xMin, yMin, xMax, yMax });
      }
    }
  }

  return {
    cols,
    rows,
    totalPages: nonEmptyTiles.length,
    nonEmptyTiles,
    patternWidthCm,
    patternHeightCm,
  };
}

function buildPageStream(
  panels: PatternPanel[],
  panelBoxes: BBox[],
  tile: PdfTilePlan['nonEmptyTiles'][number],
  pageIndex: number,
  totalPages: number,
  spec: PaperSpec,
  opts: PdfExportOptions,
): string {
  const cmds: string[] = [];
  const pageW = pt(spec.widthCm);
  const pageH = pt(spec.heightCm);
  const m = pt(spec.marginCm);
  const innerW = pageW - 2 * m;
  const innerH = pageH - 2 * m;

  // Map world cm -> page PDF points (Y-up!)
  const toX = (wx: number) => m + pt(wx - tile.xMin);
  const toY = (wy: number) => m + pt(wy - tile.yMin);

  // 1. Printable tile border (subtle dashed light grey) + corner registration crosshairs
  cmds.push('q');
  cmds.push('0.72 0.72 0.72 RG 0.5 w [3 3] 0 d');
  cmds.push(`${fmt(m)} ${fmt(m)} ${fmt(innerW)} ${fmt(innerH)} re S`);
  cmds.push('[] 0 d 0.25 0.25 0.25 RG 0.6 w');
  const corners: Array<[number, number]> = [
    [m, m],
    [pageW - m, m],
    [m, pageH - m],
    [pageW - m, pageH - m],
  ];
  const tick = 8;
  for (const [cx, cy] of corners) {
    cmds.push(`${fmt(cx - tick)} ${fmt(cy)} m ${fmt(cx + tick)} ${fmt(cy)} l S`);
    cmds.push(`${fmt(cx)} ${fmt(cy - tick)} m ${fmt(cx)} ${fmt(cy + tick)} l S`);
  }
  cmds.push('Q');

  // 2. Page header (outside printable area, top margin)
  const headerText = `Atelier 3D  |  ${opts.projectName}  |  Page ${pageIndex + 1}/${totalPages} (Row ${tile.row + 1}, Col ${tile.col + 1})  |  1:1 Actual Size (Print at 100%)`;
  cmds.push('BT');
  cmds.push('/F1 8 Tf 0.35 0.35 0.35 rg');
  cmds.push(`${fmt(m)} ${fmt(pageH - m + 8)} Td`);
  cmds.push(`(${escapePdfText(headerText)}) Tj`);
  cmds.push('ET');

  // 3. Page 1 calibration square (exact 5.0 cm x 5.0 cm) in top-right of printable area
  if (pageIndex === 0) {
    const sqSize = pt(5.0);
    const sqX = pageW - m - sqSize - pt(0.5);
    const sqY = pageH - m - sqSize - pt(0.5);
    cmds.push('q');
    cmds.push('0.2 0.2 0.2 RG 0.75 w [] 0 d');
    cmds.push(`${fmt(sqX)} ${fmt(sqY)} ${fmt(sqSize)} ${fmt(sqSize)} re S`);
    // Inner 1cm cross ticks
    cmds.push('0.6 0.6 0.6 RG 0.4 w');
    cmds.push(`${fmt(sqX)} ${fmt(sqY + sqSize * 0.5)} m ${fmt(sqX + sqSize)} ${fmt(sqY + sqSize * 0.5)} l S`);
    cmds.push(`${fmt(sqX + sqSize * 0.5)} ${fmt(sqY)} m ${fmt(sqX + sqSize * 0.5)} ${fmt(sqY + sqSize)} l S`);
    cmds.push('BT /F1 7.5 Tf 0.2 0.2 0.2 rg');
    cmds.push(`${fmt(sqX + 6)} ${fmt(sqY + sqSize - 14)} Td (5.0 cm x 5.0 cm) Tj`);
    cmds.push(`0 -10 Td (100% Scale Check) Tj`);
    cmds.push('ET');
    cmds.push('Q');
  }

  // 4. Clipped 1:1 pattern vector geometry
  cmds.push('q');
  cmds.push(`${fmt(m)} ${fmt(m)} ${fmt(innerW)} ${fmt(innerH)} re W n`);

  for (let pi = 0; pi < panels.length; pi++) {
    const panel = panels[pi]!;
    const box = panelBoxes[pi]!;
    if (box.maxX < tile.xMin || box.minX > tile.xMax || box.maxY < tile.yMin || box.minY > tile.yMax) {
      continue;
    }

    const ox = panel.canvasOffset.x;
    const oy = panel.canvasOffset.y;
    const n = panel.points.length;

    // Seam allowance (dashed red)
    if (opts.seamAllowanceCm > 0) {
      const poly = samplePanelWorldPolyline(panel);
      const offsetPoly = offsetPolylineCCW(poly, opts.seamAllowanceCm);
      if (offsetPoly.length >= 3) {
        cmds.push('0.85 0.14 0.24 RG 0.65 w [5 3] 0 d 1 J 1 j');
        const p0 = offsetPoly[0]!;
        cmds.push(`${fmt(toX(p0.x))} ${fmt(toY(p0.y))} m`);
        for (let k = 1; k < offsetPoly.length; k++) {
          const pk = offsetPoly[k]!;
          cmds.push(`${fmt(toX(pk.x))} ${fmt(toY(pk.y))} l`);
        }
        cmds.push('h S');
      }
    }

    // Cut line (solid crisp black with true cubic Bezier curves)
    cmds.push('0.08 0.08 0.10 RG 1.0 w [] 0 d 1 J 1 j');
    const first = panel.points[0]!;
    cmds.push(`${fmt(toX(first.x + ox))} ${fmt(toY(first.y + oy))} m`);
    for (let i = 0; i < n; i++) {
      const a = panel.points[i]!;
      const b = panel.points[(i + 1) % n]!;
      const ax = a.x + ox;
      const ay = a.y + oy;
      const bx = b.x + ox;
      const by = b.y + oy;
      if (a.outHandle || b.inHandle) {
        const c1x = ax + (a.outHandle?.x ?? 0);
        const c1y = ay + (a.outHandle?.y ?? 0);
        const c2x = bx + (b.inHandle?.x ?? 0);
        const c2y = by + (b.inHandle?.y ?? 0);
        cmds.push(
          `${fmt(toX(c1x))} ${fmt(toY(c1y))} ${fmt(toX(c2x))} ${fmt(toY(c2y))} ${fmt(toX(bx))} ${fmt(toY(by))} c`,
        );
      } else {
        cmds.push(`${fmt(toX(bx))} ${fmt(toY(by))} l`);
      }
    }
    cmds.push('h S');

    // Grainline arrow + Panel Name centered in panel bbox
    const cx = (box.minX + box.maxX) * 0.5;
    const cy = (box.minY + box.maxY) * 0.5;
    const halfGrain = Math.min(8.0, (box.maxY - box.minY) * 0.22);
    if (halfGrain >= 2.0) {
      const gx = toX(cx);
      const gy0 = toY(cy - halfGrain);
      const gy1 = toY(cy + halfGrain);
      cmds.push('0.45 0.45 0.48 RG 0.55 w [] 0 d');
      cmds.push(`${fmt(gx)} ${fmt(gy0)} m ${fmt(gx)} ${fmt(gy1)} l S`);
      cmds.push(`${fmt(gx - 3)} ${fmt(gy1 - 5)} m ${fmt(gx)} ${fmt(gy1)} l ${fmt(gx + 3)} ${fmt(gy1 - 5)} l S`);
      cmds.push(`${fmt(gx - 3)} ${fmt(gy0 + 5)} m ${fmt(gx)} ${fmt(gy0)} l ${fmt(gx + 3)} ${fmt(gy0 + 5)} l S`);
    }

    const label = `${panel.name}${opts.seamAllowanceCm > 0 ? ` (+${opts.seamAllowanceCm.toFixed(1)}cm SA)` : ''}`;
    cmds.push('BT /F1 10 Tf 0.12 0.12 0.14 rg');
    cmds.push(`${fmt(toX(cx) - label.length * 2.6)} ${fmt(toY(cy) + 6)} Td`);
    cmds.push(`(${escapePdfText(label)}) Tj`);
    cmds.push('ET');
  }

  cmds.push('Q');
  return cmds.join('\n');
}

/**
 * Generate a real 1:1 physical-scale vector PDF 1.4 binary for home (Letter/A4 tiled)
 * or copy-shop (A0 plotter) printing.
 */
export function exportPanelsToPdf(panels: PatternPanel[], opts: PdfExportOptions): Uint8Array {
  const validPanels = panels.filter((p) => p.points.length >= 3);
  const spec = PAPER_SPECS[opts.paper];
  const plan = planPdfTiles(validPanels, opts.paper, opts.seamAllowanceCm);
  const pad = Math.max(0, opts.seamAllowanceCm) + 1.0;
  const panelBoxes = validPanels.map((p) => panelWorldBBox(p, pad));

  const pageW = pt(spec.widthCm);
  const pageH = pt(spec.heightCm);

  // Assemble PDF objects:
  // 1 = Catalog, 2 = Pages, 3 = Font (Helvetica), then pairs (Page, ContentStream)
  const objects: string[] = [];
  const pageObjNums: number[] = [];

  // Placeholder slots for 1, 2, 3
  objects.push(''); // obj 1
  objects.push(''); // obj 2
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'); // obj 3

  const tiles =
    plan.nonEmptyTiles.length > 0
      ? plan.nonEmptyTiles
      : [{ col: 0, row: 0, xMin: 0, yMin: 0, xMax: spec.widthCm - 2 * spec.marginCm, yMax: spec.heightCm - 2 * spec.marginCm }];

  for (let i = 0; i < tiles.length; i++) {
    const stream = buildPageStream(validPanels, panelBoxes, tiles[i]!, i, tiles.length, spec, opts);
    const contentObjNum = objects.length + 1;
    objects.push(`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`);

    const pageObjNum = objects.length + 1;
    pageObjNums.push(pageObjNum);
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${fmt(pageW)} ${fmt(pageH)}] /Resources << /Font << /F1 3 0 R >> >> /Contents ${contentObjNum} 0 R >>`,
    );
  }

  objects[0] = '<< /Type /Catalog /Pages 2 0 R >>';
  objects[1] = `<< /Type /Pages /Kids [${pageObjNums.map((n) => `${n} 0 R`).join(' ')}] /Count ${pageObjNums.length} >>`;

  // Serialize with exact byte offsets for xref table
  const encoder = new TextEncoder();
  const chunks: Uint8Array[] = [];
  const offsets: number[] = [];
  let byteOffset = 0;

  const pushStr = (s: string) => {
    const b = encoder.encode(s);
    chunks.push(b);
    byteOffset += b.byteLength;
  };

  pushStr('%PDF-1.4\n%\xE2\xE3\xCF\xD3\n');

  for (let i = 0; i < objects.length; i++) {
    offsets.push(byteOffset);
    pushStr(`${i + 1} 0 obj\n${objects[i]}\nendobj\n`);
  }

  const xrefOffset = byteOffset;
  pushStr(`xref\n0 ${objects.length + 1}\n`);
  pushStr('0000000000 65535 f \n');
  for (const off of offsets) {
    pushStr(`${String(off).padStart(10, '0')} 00000 n \n`);
  }
  pushStr(`trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`);

  const totalLen = chunks.reduce((acc, c) => acc + c.byteLength, 0);
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}
