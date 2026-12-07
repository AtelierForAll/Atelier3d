// Built-in 2D pattern presets for Atelier 3D.
//
// All pattern coordinates are centimetres in a y-up drafting space.  The
// bodice waist sits at y = 0, the shoulders around y = +38 and the A-line hem
// at y = -52.  Panels are authored counter-clockwise and placed around a dress
// form in 3D by triangulate.ts using PanelPlacement.

import type {
  PanelPlacement,
  PatternPanel,
  PatternPoint,
  Seam,
  Vec2,
} from '../types';

const DEFAULT_FABRIC_ID = 'cotton-poplin';
const DRESS_FORM_CURVATURE = 0.16;

function pt(x: number, y: number, outHandle?: Vec2, inHandle?: Vec2): PatternPoint {
  const point: PatternPoint = { x, y };
  if (outHandle) point.outHandle = outHandle;
  if (inHandle) point.inHandle = inHandle;
  return point;
}

function v(x: number, y: number): Vec2 {
  return { x, y };
}

function makePlacement(zone: 'front' | 'back', z: number, rotationY: number): PanelPlacement {
  return {
    zone,
    position: { x: 0, y: 0, z },
    rotationY,
    curvature: DRESS_FORM_CURVATURE,
  };
}

/** Front bodice outline for a women's size M (bust ~92cm, waist ~76cm). */
function frontBodicePoints(): PatternPoint[] {
  return [
    // 0/1: waist edge (left -> right)
    pt(-19, 0),
    pt(19, 0),
    // 2: right underarm
    pt(21.5, 17.5, v(0, 8.5)),
    // 3: right shoulder tip, armhole coming from the underarm
    pt(12, 37.5, undefined, v(5, -3.5)),
    // 4: right neck base on the shoulder line
    pt(6, 38, v(-1.5, -5)),
    // 5: centre-front neckline (scooped)
    pt(0, 29, v(-2.5, 0), v(2.5, 0)),
    // 6: left neck base
    pt(-6, 38, undefined, v(1.5, -5)),
    // 7: left shoulder tip, armhole going down to the left underarm
    pt(-12, 37.5, v(-5, -3.5)),
    // 8: left underarm
    pt(-21.5, 17.5, undefined, v(0, 8.5)),
  ];
}

/** Back bodice: higher, shallower neckline than the front. */
function backBodicePoints(): PatternPoint[] {
  return [
    pt(-19, 0),
    pt(19, 0),
    pt(21.5, 17.5, v(0, 8.5)),
    pt(12, 37.5, undefined, v(5, -3.5)),
    pt(6, 38, v(-1.5, -3.5)),
    pt(0, 33.5, v(-2.5, 0), v(2.5, 0)),
    pt(-6, 38, undefined, v(1.5, -3.5)),
    pt(-12, 37.5, v(-5, -3.5)),
    pt(-21.5, 17.5, undefined, v(0, 8.5)),
  ];
}

/** A-line skirt outline: waist half-width 19cm, hem half-width 32cm. */
function skirtPoints(hemHalfWidth: number): PatternPoint[] {
  return [
    // 0: hem left, 1: hem right
    pt(-hemHalfWidth, -52),
    pt(hemHalfWidth, -52),
    // 2: right waist, 3: left waist
    pt(19, 0),
    pt(-19, 0),
  ];
}

function frontBodice(): PatternPanel {
  return {
    id: 'front-bodice',
    name: 'Front Bodice',
    points: frontBodicePoints(),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 0, y: 0 },
    placement: makePlacement('front', 0.15, 0),
    // Pin both shoulder seam edges so the dress hangs from the form.
    pinnedEdges: [3, 6],
  };
}

function backBodice(): PatternPanel {
  return {
    id: 'back-bodice',
    name: 'Back Bodice',
    points: backBodicePoints(),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 60, y: 0 },
    placement: makePlacement('back', -0.15, Math.PI),
    pinnedEdges: [3, 6],
  };
}

function frontSkirt(): PatternPanel {
  return {
    id: 'front-skirt',
    name: 'Front A-Line Skirt',
    points: skirtPoints(32),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 0, y: 0 },
    placement: makePlacement('front', 0.15, 0),
  };
}

function backSkirt(): PatternPanel {
  return {
    id: 'back-skirt',
    name: 'Back A-Line Skirt',
    points: skirtPoints(33),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 60, y: 0 },
    placement: makePlacement('back', -0.15, Math.PI),
  };
}

/**
 * A four-panel A-line dress for a women's size-M dress form.
 *
 * Edges (indices into each panel's `points`):
 *   bodice: 0 waist, 1 right side, 2 right armhole, 3 right shoulder,
 *           4 right neckline, 5 left neckline, 6 left shoulder,
 *           7 left armhole, 8 left side
 *   skirt:  0 hem, 1 right side, 2 waist, 3 left side
 */
export function createBodiceALineDress(): { panels: PatternPanel[]; seams: Seam[] } {
  const panels = [frontBodice(), backBodice(), frontSkirt(), backSkirt()];

  const seams: Seam[] = [
    // Waist seams join bodice to skirt.  The skirt waist runs in the opposite
    // direction to the bodice waist, hence `reversed`.
    {
      id: 'seam-front-waist',
      panelA: 'front-bodice',
      edgeA: 0,
      panelB: 'front-skirt',
      edgeB: 2,
      reversed: true,
    },
    {
      id: 'seam-back-waist',
      panelA: 'back-bodice',
      edgeA: 0,
      panelB: 'back-skirt',
      edgeB: 2,
      reversed: true,
    },
    // Shoulder seams.  The back panel is rotated 180 degrees, so its local
    // left edge (6) meets the front's local right edge (3).
    {
      id: 'seam-shoulder-right',
      panelA: 'front-bodice',
      edgeA: 3,
      panelB: 'back-bodice',
      edgeB: 6,
      reversed: true,
    },
    {
      id: 'seam-shoulder-left',
      panelA: 'front-bodice',
      edgeA: 6,
      panelB: 'back-bodice',
      edgeB: 3,
      reversed: true,
    },
    // Bodice side seams (armhole to waist).
    {
      id: 'seam-bodice-side-right',
      panelA: 'front-bodice',
      edgeA: 1,
      panelB: 'back-bodice',
      edgeB: 8,
      reversed: true,
    },
    {
      id: 'seam-bodice-side-left',
      panelA: 'front-bodice',
      edgeA: 8,
      panelB: 'back-bodice',
      edgeB: 1,
      reversed: true,
    },
    // Skirt side seams (waist to hem).
    {
      id: 'seam-skirt-side-right',
      panelA: 'front-skirt',
      edgeA: 1,
      panelB: 'back-skirt',
      edgeB: 3,
      reversed: true,
    },
    {
      id: 'seam-skirt-side-left',
      panelA: 'front-skirt',
      edgeA: 3,
      panelB: 'back-skirt',
      edgeB: 1,
      reversed: true,
    },
  ];

  return { panels, seams };
}

/** A simple sleeveless top made from the bodice blocks (shoulder + side seams). */
export function createSimpleTop(): { panels: PatternPanel[]; seams: Seam[] } {
  const front: PatternPanel = {
    id: 'front-top',
    name: 'Front Top',
    points: frontBodicePoints(),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 0, y: 0 },
    placement: makePlacement('front', 0.15, 0),
    pinnedEdges: [3, 6],
  };

  const back: PatternPanel = {
    id: 'back-top',
    name: 'Back Top',
    points: backBodicePoints(),
    fabricId: DEFAULT_FABRIC_ID,
    canvasOffset: { x: 55, y: 0 },
    placement: makePlacement('back', -0.15, Math.PI),
    pinnedEdges: [3, 6],
  };

  const seams: Seam[] = [
    {
      id: 'seam-top-shoulder-right',
      panelA: front.id,
      edgeA: 3,
      panelB: back.id,
      edgeB: 6,
      reversed: true,
    },
    {
      id: 'seam-top-shoulder-left',
      panelA: front.id,
      edgeA: 6,
      panelB: back.id,
      edgeB: 3,
      reversed: true,
    },
    {
      id: 'seam-top-side-right',
      panelA: front.id,
      edgeA: 1,
      panelB: back.id,
      edgeB: 8,
      reversed: true,
    },
    {
      id: 'seam-top-side-left',
      panelA: front.id,
      edgeA: 8,
      panelB: back.id,
      edgeB: 1,
      reversed: true,
    },
  ];

  return { panels: [front, back], seams };
}
