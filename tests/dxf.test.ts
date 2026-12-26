import { describe, expect, it } from 'vitest';

import { DEFAULT_FABRICS } from '../src/fabric/presets';
import { exportPanelsToDxf, importDxfToPanels } from '../src/pattern/dxfIO';
import { createBodiceALineDress } from '../src/pattern/presets';
import { buildGarmentMesh } from '../src/pattern/triangulate';
import type { PatternPanel } from '../src/types';

const FABRIC_ID = 'cotton-poplin';

function signedAreaCm2(panel: PatternPanel): number {
  let area2 = 0;
  for (let i = 0; i < panel.points.length; i += 1) {
    const p = panel.points[i]!;
    const q = panel.points[(i + 1) % panel.points.length]!;
    area2 += p.x * q.y - q.x * p.y;
  }
  return area2 * 0.5;
}

function bboxCm(panel: PatternPanel): { width: number; height: number } {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const pt of panel.points) {
    if (pt.x < minX) minX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y > maxY) maxY = pt.y;
  }
  return { width: maxX - minX, height: maxY - minY };
}

describe('DXF export and import', () => {
  it('round-trips the A-line dress preset with seam allowance, preserving panels, names, and cm dimensions', () => {
    const { panels } = createBodiceALineDress();
    const dxf = exportPanelsToDxf(panels, 1.0);

    expect(dxf).toContain('$INSUNITS\n70\n5');
    expect(dxf).toContain('SEAM_ALLOWANCE');
    expect(dxf.trimEnd().endsWith('EOF')).toBe(true);

    const imported = importDxfToPanels(dxf, FABRIC_ID);
    expect(imported).toHaveLength(panels.length);

    panels.forEach((orig, idx) => {
      const rt = imported[idx]!;
      expect(rt.name).toBe(orig.name);
      expect(signedAreaCm2(rt)).toBeGreaterThan(0);

      const origBox = bboxCm(orig);
      const rtBox = bboxCm(rt);
      expect(rtBox.width).toBeCloseTo(origBox.width, 1);
      expect(rtBox.height).toBeCloseTo(origBox.height, 1);
    });

    // Ensure imported panels triangulate cleanly for the 3D solver
    const mesh = buildGarmentMesh(imported, [], DEFAULT_FABRICS, 3.0);
    expect(mesh.numVerts).toBeGreaterThan(0);
    expect(mesh.numFaces).toBeGreaterThan(0);
  });

  it('imports LWPOLYLINE in millimetres ($INSUNITS=4) and converts bulge arcs to cubic handles', () => {
    // 200mm x 100mm rectangle with a semicircular bulge (bulge=1) on the top edge
    const dxf = [
      '0', 'SECTION', '2', 'HEADER',
      '9', '$INSUNITS', '70', '4',
      '0', 'ENDSEC',
      '0', 'SECTION', '2', 'ENTITIES',
      '0', 'LWPOLYLINE', '8', '0', '90', '4', '70', '1',
      '10', '0', '20', '0',
      '10', '200', '20', '0',
      '10', '200', '20', '100', '42', '1',
      '10', '0', '20', '100',
      '0', 'ENDSEC',
      '0', 'EOF',
    ].join('\n');

    const imported = importDxfToPanels(dxf, FABRIC_ID);
    expect(imported).toHaveLength(1);
    const panel = imported[0]!;
    expect(signedAreaCm2(panel)).toBeGreaterThan(0);

    // 200mm = 20cm wide; 100mm + 100mm semicircle radius = 20cm tall
    const box = bboxCm(panel);
    expect(box.width).toBeCloseTo(20, 1);
    expect(box.height).toBeCloseTo(20, 1);
    expect(panel.points.some((p) => p.outHandle !== undefined || p.inHandle !== undefined)).toBe(true);
  });

  it('imports AAMA/ASTM BLOCK + INSERT pieces, deduplicates layer 14 sew lines, and reads TEXT labels', () => {
    const dxf = [
      '0', 'SECTION', '2', 'HEADER',
      '9', '$INSUNITS', '70', '1', // Inches -> 1 in = 2.54 cm
      '0', 'ENDSEC',
      '0', 'SECTION', '2', 'BLOCKS',
      '0', 'BLOCK', '2', 'SLEEVE_BLK', '10', '0', '20', '0',
      // Layer 1: 10 in x 20 in boundary
      '0', 'POLYLINE', '8', '1', '66', '1', '70', '1',
      '0', 'VERTEX', '8', '1', '10', '0', '20', '0',
      '0', 'VERTEX', '8', '1', '10', '10', '20', '0',
      '0', 'VERTEX', '8', '1', '10', '10', '20', '20',
      '0', 'VERTEX', '8', '1', '10', '0', '20', '20',
      '0', 'SEQEND',
      // Layer 14: inner sew line (should be ignored because layer 1 is present)
      '0', 'POLYLINE', '8', '14', '66', '1', '70', '1',
      '0', 'VERTEX', '8', '14', '10', '0.5', '20', '0.5',
      '0', 'VERTEX', '8', '14', '10', '9.5', '20', '0.5',
      '0', 'VERTEX', '8', '14', '10', '9.5', '20', '19.5',
      '0', 'VERTEX', '8', '14', '10', '0.5', '20', '19.5',
      '0', 'SEQEND',
      // Piece name text
      '0', 'TEXT', '8', '15', '10', '5', '20', '10', '40', '1', '1', 'Piece Name: Fitted Sleeve',
      '0', 'ENDBLK',
      '0', 'ENDSEC',
      '0', 'SECTION', '2', 'ENTITIES',
      '0', 'INSERT', '2', 'SLEEVE_BLK', '10', '5', '20', '2', '41', '1', '42', '1', '50', '90',
      '0', 'ENDSEC',
      '0', 'EOF',
    ].join('\n');

    const imported = importDxfToPanels(dxf, FABRIC_ID);
    expect(imported).toHaveLength(1);
    const panel = imported[0]!;
    expect(panel.name).toBe('Fitted Sleeve');
    expect(signedAreaCm2(panel)).toBeGreaterThan(0);

    // Rotated 90 degrees: 20in wide (50.8 cm) x 10in tall (25.4 cm)
    const box = bboxCm(panel);
    expect(box.width).toBeCloseTo(50.8, 1);
    expect(box.height).toBeCloseTo(25.4, 1);
  });

  it('stitches loose LINE and ARC entities into a closed panel', () => {
    // 30cm x 20cm panel with a semicircular top edge (radius 15cm, center (15, 20))
    const dxf = [
      '0', 'SECTION', '2', 'ENTITIES',
      '0', 'LINE', '8', '1', '10', '0', '20', '0', '11', '30', '21', '0',
      '0', 'LINE', '8', '1', '10', '30', '20', '0', '11', '30', '21', '20',
      '0', 'ARC', '8', '1', '10', '15', '20', '20', '40', '15', '50', '0', '51', '180',
      '0', 'LINE', '8', '1', '10', '0', '20', '20', '11', '0', '21', '0',
      '0', 'ENDSEC',
      '0', 'EOF',
    ].join('\n');

    const imported = importDxfToPanels(dxf, FABRIC_ID);
    expect(imported).toHaveLength(1);
    const panel = imported[0]!;
    expect(signedAreaCm2(panel)).toBeGreaterThan(0);

    const box = bboxCm(panel);
    expect(box.width).toBeCloseTo(30, 1);
    expect(box.height).toBeCloseTo(35, 1); // 20 + 15
  });

  it('imports CIRCLE and closed SPLINE entities', () => {
    const dxf = [
      '0', 'SECTION', '2', 'ENTITIES',
      '0', 'CIRCLE', '8', '1', '10', '0', '20', '0', '40', '12',
      '0', 'SPLINE', '8', '1', '70', '1', '71', '2',
      '10', '30', '20', '0',
      '10', '50', '20', '0',
      '10', '50', '20', '20',
      '10', '30', '20', '20',
      '10', '30', '20', '0',
      '0', 'ENDSEC',
      '0', 'EOF',
    ].join('\n');

    const imported = importDxfToPanels(dxf, FABRIC_ID);
    expect(imported).toHaveLength(2);
    const circleBox = bboxCm(imported[0]!);
    expect(circleBox.width).toBeCloseTo(24, 1);
    expect(circleBox.height).toBeCloseTo(24, 1);
    expect(signedAreaCm2(imported[1]!)).toBeGreaterThan(0);
  });
});
