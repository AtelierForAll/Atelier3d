import type { FabricPreset, PatternPanel, PatternPoint, Seam, Vec2 } from '../types';

export type EditorTool = 'select' | 'draw' | 'seam';

export interface PatternEditorCallbacks {
  onSelectPanel(panelId: string | null): void;
  onChange(panels: PatternPanel[], seams: Seam[], needsRemesh: boolean): void;
}

/* -------------------------------------------------------------------------- */
/*  Small math / geometry helpers                                             */
/* -------------------------------------------------------------------------- */

interface ScreenPoint {
  x: number;
  y: number;
}

interface Segment {
  p0: Vec2;
  p1: Vec2;
  p2: Vec2;
  p3: Vec2;
  curved: boolean;
}

interface EdgeHit {
  panelId: string;
  edgeIndex: number;
  t: number;
  distance: number;
}

interface EdgeLabelHit {
  panelId: string;
  edgeIndex: number;
  x: number;
  y: number;
  w: number;
  h: number;
  length: number;
}

interface PanelDrag {
  kind: 'panel';
  panelId: string;
  startWorld: Vec2;
  startOffset: Vec2;
  moved: boolean;
}

interface VertexDrag {
  kind: 'vertex';
  panelId: string;
  pointIndex: number;
  mirrorPointIndex: number | null;
  symmetryAxisX: number;
  grabDX: number;
  grabDY: number;
  moved: boolean;
}

interface HandleDrag {
  kind: 'handle';
  panelId: string;
  pointIndex: number;
  mirrorPointIndex: number | null;
  symmetryAxisX: number;
  which: 'in' | 'out';
  grabDX: number;
  grabDY: number;
  moved: boolean;
}

interface PanDrag {
  kind: 'pan';
  startX: number;
  startY: number;
  panX: number;
  panY: number;
  moved: boolean;
}

interface NoDrag {
  kind: 'none';
}

type DragState = NoDrag | PanDrag | VertexDrag | HandleDrag | PanelDrag;

const RULER_TOP = 24;
const RULER_LEFT = 40;
const HANDLE_HIT_RADIUS = 8;
const VERTEX_HIT_RADIUS = 8;
const EDGE_HIT_RADIUS = 10;

const SEAM_COLORS = [
  '#ff7b72',
  '#64d2ff',
  '#ffd166',
  '#b79cff',
  '#5fe3a1',
  '#ff91d4',
  '#f2a760',
  '#8fb4ff',
];

const FONT_STACK =
  'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';

const DEFAULT_FABRIC_COLOR: [number, number, number] = [0.55, 0.67, 0.82];

let editorIdCounter = 0;

function makeId(prefix: string): string {
  editorIdCounter += 1;
  return `${prefix}-${Date.now().toString(36)}-${editorIdCounter.toString(36)}`;
}

function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec(a: Vec2, b: Vec2, t: number): Vec2 {
  return { x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t) };
}

function distance(a: Vec2, b: Vec2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function cubicPoint(segment: Segment, t: number): Vec2 {
  const mt = 1 - t;
  const a = mt * mt * mt;
  const b = 3 * mt * mt * t;
  const c = 3 * mt * t * t;
  const d = t * t * t;
  return {
    x: a * segment.p0.x + b * segment.p1.x + c * segment.p2.x + d * segment.p3.x,
    y: a * segment.p0.y + b * segment.p1.y + c * segment.p2.y + d * segment.p3.y,
  };
}

function cubicTangent(segment: Segment, t: number): Vec2 {
  const mt = 1 - t;
  const a = 3 * mt * mt;
  const b = 6 * mt * t;
  const c = 3 * t * t;
  return {
    x:
      a * (segment.p1.x - segment.p0.x) +
      b * (segment.p2.x - segment.p1.x) +
      c * (segment.p3.x - segment.p2.x),
    y:
      a * (segment.p1.y - segment.p0.y) +
      b * (segment.p2.y - segment.p1.y) +
      c * (segment.p3.y - segment.p2.y),
  };
}

function distancePointToSegment(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): { dist: number; u: number } {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  let u = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
  u = clamp(u, 0, 1);
  const qx = ax + dx * u;
  const qy = ay + dy * u;
  return { dist: Math.hypot(px - qx, py - qy), u };
}

function pointInPolygon(point: Vec2, polygon: Vec2[]): boolean {
  if (polygon.length < 3) return false;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i, i += 1) {
    const pi = polygon[i];
    const pj = polygon[j];
    if (!pi || !pj) continue;
    const intersects =
      pi.y > point.y !== pj.y > point.y &&
      point.x < ((pj.x - pi.x) * (point.y - pi.y)) / (pj.y - pi.y) + pi.x;
    if (intersects) inside = !inside;
  }
  return inside;
}

function polygonCentroid(polygon: Vec2[]): Vec2 {
  if (polygon.length === 0) return { x: 0, y: 0 };
  let twiceArea = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < polygon.length; i += 1) {
    const a = polygon[i];
    const b = polygon[(i + 1) % polygon.length];
    if (!a || !b) continue;
    const cross = a.x * b.y - b.x * a.y;
    twiceArea += cross;
    cx += (a.x + b.x) * cross;
    cy += (a.y + b.y) * cross;
  }
  if (Math.abs(twiceArea) < 1e-8) {
    let sx = 0;
    let sy = 0;
    for (const p of polygon) {
      sx += p.x;
      sy += p.y;
    }
    return { x: sx / polygon.length, y: sy / polygon.length };
  }
  return {
    x: cx / (3 * twiceArea),
    y: cy / (3 * twiceArea),
  };
}

function polygonArea(polygon: Vec2[]): number {
  let area = 0;
  for (let i = 0; i < polygon.length; i += 1) {
    const a = polygon[i];
    const b = polygon[(i + 1) % polygon.length];
    if (!a || !b) continue;
    area += a.x * b.y - b.x * a.y;
  }
  return area / 2;
}

function modIndex(value: number, length: number): number {
  if (length <= 0) return 0;
  return ((value % length) + length) % length;
}

function roundCm(value: number): number {
  return Math.round(value * 10) / 10;
}

function rgba(rgb: [number, number, number], alpha: number): string {
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}

function tracePolyline(
  ctx: CanvasRenderingContext2D,
  points: ScreenPoint[],
  close: boolean,
): void {
  if (points.length === 0) return;
  const first = points[0];
  if (!first) return;
  ctx.beginPath();
  ctx.moveTo(first.x, first.y);
  for (let i = 1; i < points.length; i += 1) {
    const p = points[i];
    if (!p) continue;
    ctx.lineTo(p.x, p.y);
  }
  if (close) ctx.closePath();
}

function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.arcTo(x + width, y, x + width, y + r, r);
  ctx.lineTo(x + width, y + height - r);
  ctx.arcTo(x + width, y + height, x + width - r, y + height, r);
  ctx.lineTo(x + r, y + height);
  ctx.arcTo(x, y + height, x, y + height - r, r);
  ctx.lineTo(x, y + r);
  ctx.arcTo(x, y, x + r, y, r);
  ctx.closePath();
}

/* -------------------------------------------------------------------------- */
/*  Data cloning                                                              */
/* -------------------------------------------------------------------------- */

function clonePoint(point: PatternPoint): PatternPoint {
  const out: PatternPoint = { x: point.x, y: point.y };
  if (point.outHandle) {
    out.outHandle = { x: point.outHandle.x, y: point.outHandle.y };
  }
  if (point.inHandle) {
    out.inHandle = { x: point.inHandle.x, y: point.inHandle.y };
  }
  return out;
}

function clonePanel(panel: PatternPanel): PatternPanel {
  const out: PatternPanel = {
    id: panel.id,
    name: panel.name,
    points: panel.points.map(clonePoint),
    fabricId: panel.fabricId,
    canvasOffset: { x: panel.canvasOffset.x, y: panel.canvasOffset.y },
    placement: {
      zone: panel.placement.zone,
      position: {
        x: panel.placement.position.x,
        y: panel.placement.position.y,
        z: panel.placement.position.z,
      },
      rotationY: panel.placement.rotationY,
      curvature: panel.placement.curvature,
    },
  };
  if (panel.pinnedEdges) out.pinnedEdges = panel.pinnedEdges.slice();
  return out;
}

function cloneFabric(fabric: FabricPreset): FabricPreset {
  return {
    ...fabric,
    color: [fabric.color[0], fabric.color[1], fabric.color[2]],
  };
}

function cloneSeam(seam: Seam): Seam {
  return { ...seam };
}

function nextPanelNumberFor(panels: PatternPanel[]): number {
  let max = 0;
  for (const panel of panels) {
    const match = /(\d+)\s*$/.exec(panel.name);
    if (match && match[1]) {
      const value = Number.parseInt(match[1], 10);
      if (Number.isFinite(value)) max = Math.max(max, value);
    }
  }
  return max + 1;
}

/* -------------------------------------------------------------------------- */
/*  PatternEditor2D                                                           */
/* -------------------------------------------------------------------------- */

export class PatternEditor2D {
  private readonly container: HTMLElement;
  private readonly callbacks: PatternEditorCallbacks;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private readonly resizeObserver: ResizeObserver | null;
  private readonly adjustedContainerPosition: boolean;

  private panels: PatternPanel[] = [];
  private seams: Seam[] = [];
  private fabrics: FabricPreset[] = [];
  private fabricsById = new Map<string, FabricPreset>();
  private selectedPanelId: string | null = null;
  private tool: EditorTool = 'select';

  // View transform: world cm -> CSS pixels. Screen y is inverted (Y-up in cm).
  private scale = 8;
  private panX = 0;
  private panY = 0;
  private cssWidth = 0;
  private cssHeight = 0;
  private dpr = 0;

  private drag: DragState = { kind: 'none' };
  private activePointerId: number | null = null;
  private pointerScreen: ScreenPoint | null = null;
  private hoverEdge: EdgeHit | null = null;

  private draftPoints: Vec2[] = [];
  private pendingSeam: { panelId: string; edges: number[] } | null = null;
  private pendingSeamB: { panelId: string; edges: number[] } | null = null;

  private nextPanelNumber = 1;
  private hasData = false;
  private userAdjustedView = false;

  private rafId: number | null = null;
  private destroyed = false;
  private selectedPointIndex: number | null = null;
  private symmetryMode = false;
  private edgeLabelHits: EdgeLabelHit[] = [];
  private activeLengthInput: HTMLInputElement | null = null;

  constructor(container: HTMLElement, callbacks: PatternEditorCallbacks) {
    this.container = container;
    this.callbacks = callbacks;

    this.adjustedContainerPosition = window.getComputedStyle(container).position === 'static';
    if (this.adjustedContainerPosition) {
      container.style.position = 'relative';
    }

    const canvas = document.createElement('canvas');
    canvas.style.position = 'absolute';
    canvas.style.inset = '0';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.display = 'block';
    canvas.style.touchAction = 'none';
    canvas.style.userSelect = 'none';
    canvas.style.outline = 'none';
    canvas.style.cursor = 'default';
    canvas.tabIndex = 0;
    canvas.setAttribute('aria-label', 'Interactive 2D sewing pattern editor');
    this.canvas = canvas;

    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('PatternEditor2D requires a 2D canvas context.');
    }
    this.ctx = context;

    container.appendChild(canvas);

    this.resizeObserver =
      typeof ResizeObserver !== 'undefined'
        ? new ResizeObserver(() => {
            this.handleResize();
          })
        : null;
    if (this.resizeObserver) this.resizeObserver.observe(container);

    canvas.addEventListener('pointerdown', this.handlePointerDown);
    canvas.addEventListener('pointermove', this.handlePointerMove);
    canvas.addEventListener('pointerup', this.handlePointerUp);
    canvas.addEventListener('pointercancel', this.handlePointerCancel);
    canvas.addEventListener('pointerleave', this.handlePointerLeave);
    canvas.addEventListener('wheel', this.handleWheel, { passive: false });
    canvas.addEventListener('dblclick', this.handleDoubleClick);
    canvas.addEventListener('contextmenu', this.handleContextMenu);
    window.addEventListener('keydown', this.handleKeyDown);

    this.handleResize();
    if (this.cssWidth > 0 && this.cssHeight > 0) {
      this.panX = this.cssWidth / 2;
      this.panY = this.cssHeight / 2;
    }
    this.requestRender();
  }

  /* ------------------------------------------------------------------------ */
  /*  Public API                                                              */
  /* ------------------------------------------------------------------------ */

  public setData(
    panels: PatternPanel[],
    seams: Seam[],
    fabrics: FabricPreset[],
    selectedPanelId: string | null,
  ): void {
    if (this.destroyed) return;

    this.panels = panels.map(clonePanel);
    this.seams = seams.map(cloneSeam);
    this.fabrics = fabrics.map(cloneFabric);
    this.fabricsById = new Map(this.fabrics.map((fabric) => [fabric.id, fabric]));

    this.selectedPanelId =
      selectedPanelId && this.panels.some((panel) => panel.id === selectedPanelId)
        ? selectedPanelId
        : null;

    this.nextPanelNumber = nextPanelNumberFor(this.panels);
    this.draftPoints = [];
    this.pendingSeam = null;
    this.hoverEdge = null;
    this.drag = { kind: 'none' };

    if (this.panels.length > 0) {
      if (!this.hasData) {
        this.hasData = true;
        this.fitToView();
      }
    } else {
      this.hasData = false;
    }

    this.requestRender();
  }

  public setTool(tool: EditorTool): void {
    if (this.destroyed || this.tool === tool) return;
    this.tool = tool;
    this.draftPoints = [];
    this.pendingSeam = null;
    this.hoverEdge = null;
    this.drag = { kind: 'none' };
    this.canvas.style.cursor = tool === 'select' ? 'default' : 'crosshair';
    this.requestRender();
  }

  public fitToView(): void {
    if (this.destroyed) return;

    const bounds = this.contentBounds();
    const padding = 42;
    const left = RULER_LEFT + padding;
    const top = RULER_TOP + padding;
    const right = Math.max(left + 40, this.cssWidth - padding);
    const bottom = Math.max(top + 40, this.cssHeight - 66);
    const availableWidth = Math.max(1, right - left);
    const availableHeight = Math.max(1, bottom - top);

    const boundsWidth = Math.max(1e-3, bounds.maxX - bounds.minX);
    const boundsHeight = Math.max(1e-3, bounds.maxY - bounds.minY);
    const fitScale = Math.min(availableWidth / boundsWidth, availableHeight / boundsHeight);

    this.scale = clamp(fitScale, 0.35, 40);

    const centerX = (bounds.minX + bounds.maxX) / 2;
    const centerY = (bounds.minY + bounds.maxY) / 2;
    this.panX = left + availableWidth / 2 - centerX * this.scale;
    this.panY = top + availableHeight / 2 + centerY * this.scale;
    this.userAdjustedView = false;
    this.requestRender();
  }

  public mirrorSelectedPanel(): void {
    const panel = this.getSelectedPanel();
    if (!panel || panel.points.length < 2) return;

    const centroid = this.panelCentroidWorld(panel);
    const localCenterX = centroid.x - panel.canvasOffset.x;
    const count = panel.points.length;

    const mirrored: PatternPoint[] = [];
    for (let i = count - 1; i >= 0; i -= 1) {
      const source = panel.points[i];
      if (!source) continue;
      const point: PatternPoint = {
        x: 2 * localCenterX - source.x,
        y: source.y,
      };
      if (source.inHandle) {
        point.outHandle = { x: -source.inHandle.x, y: source.inHandle.y };
      }
      if (source.outHandle) {
        point.inHandle = { x: -source.outHandle.x, y: source.outHandle.y };
      }
      mirrored.push(point);
    }
    panel.points = mirrored;

    if (panel.pinnedEdges) {
      panel.pinnedEdges = panel.pinnedEdges.map((edge) => modIndex(count - 2 - edge, count));
    }

    // Mirroring reverses the point order, so edge indices and seam direction flip.
    for (const seam of this.seams) {
      if (seam.panelA === panel.id) {
        seam.edgeA = modIndex(count - 2 - seam.edgeA, count);
        seam.reversed = !seam.reversed;
      }
      if (seam.panelB === panel.id) {
        seam.edgeB = modIndex(count - 2 - seam.edgeB, count);
        seam.reversed = !seam.reversed;
      }
    }

    this.pendingSeam = null;
    this.emitChange(true);
    this.requestRender();
  }

  public setSymmetry(enabled: boolean): void {
    this.symmetryMode = enabled;
    this.requestRender();
  }

  public isSymmetryEnabled(): boolean {
    return this.symmetryMode;
  }

  public undoDraftPoint(): boolean {
    if (this.draftPoints.length === 0) return false;
    this.draftPoints.pop();
    this.requestRender();
    return true;
  }

  public deleteSelectedPanel(): void {
    const selectedId = this.selectedPanelId;
    if (!selectedId) return;

    const index = this.panels.findIndex((panel) => panel.id === selectedId);
    if (index < 0) return;

    this.panels.splice(index, 1);
    this.seams = this.seams.filter(
      (seam) => seam.panelA !== selectedId && seam.panelB !== selectedId,
    );
    this.selectedPanelId = null;
    this.pendingSeam = null;
    this.hoverEdge = null;
    this.draftPoints = [];
    if (this.panels.length === 0) this.hasData = false;

    this.emitChange(true);
    this.callbacks.onSelectPanel(null);
    this.requestRender();
  }

  public destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;

    if (this.rafId !== null) {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    this.resizeObserver?.disconnect();
    this.canvas.removeEventListener('pointerdown', this.handlePointerDown);
    this.canvas.removeEventListener('pointermove', this.handlePointerMove);
    this.canvas.removeEventListener('pointerup', this.handlePointerUp);
    this.canvas.removeEventListener('pointercancel', this.handlePointerCancel);
    this.canvas.removeEventListener('pointerleave', this.handlePointerLeave);
    this.canvas.removeEventListener('wheel', this.handleWheel);
    this.canvas.removeEventListener('dblclick', this.handleDoubleClick);
    this.canvas.removeEventListener('contextmenu', this.handleContextMenu);
    window.removeEventListener('keydown', this.handleKeyDown);

    this.closeEdgeLengthEditor();
    this.canvas.remove();
    if (this.adjustedContainerPosition) {
      this.container.style.position = '';
    }
  }

  /* ------------------------------------------------------------------------ */
  /*  Rendering                                                               */
  /* ------------------------------------------------------------------------ */

  private requestRender(): void {
    if (this.destroyed || this.rafId !== null) return;
    this.rafId = window.requestAnimationFrame(() => {
      this.rafId = null;
      this.render();
    });
  }

  private handleResize = (): void => {
    if (this.destroyed) return;
    const rect = this.container.getBoundingClientRect();
    const width = Math.max(
      1,
      Math.round(rect.width || this.container.clientWidth || this.cssWidth || 800),
    );
    const height = Math.max(
      1,
      Math.round(rect.height || this.container.clientHeight || this.cssHeight || 600),
    );
    const dpr = Math.max(1, window.devicePixelRatio || 1);

    if (width === this.cssWidth && height === this.cssHeight && dpr === this.dpr) {
      return;
    }

    const wasEmpty = this.cssWidth <= 0 || this.cssHeight <= 0;
    this.cssWidth = width;
    this.cssHeight = height;
    this.dpr = dpr;
    this.canvas.width = Math.max(1, Math.round(width * dpr));
    this.canvas.height = Math.max(1, Math.round(height * dpr));

    if (wasEmpty) {
      this.panX = width / 2;
      this.panY = height / 2;
    }

    if (this.panels.length > 0 && (wasEmpty || !this.userAdjustedView)) {
      this.fitToView();
    } else {
      this.requestRender();
    }
  };

  private render(): void {
    if (this.destroyed) return;
    const ctx = this.ctx;
    const width = this.cssWidth;
    const height = this.cssHeight;
    if (width <= 0 || height <= 0) return;
    this.edgeLabelHits = [];

    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.globalAlpha = 1;
    ctx.setLineDash([]);
    ctx.shadowBlur = 0;
    ctx.shadowColor = 'transparent';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.lineJoin = 'miter';
    ctx.lineCap = 'butt';

    // Dark drafting-table background with a soft vignette.
    const background = ctx.createRadialGradient(
      width * 0.48,
      height * 0.36,
      0,
      width * 0.48,
      height * 0.36,
      Math.max(width, height) * 0.8,
    );
    background.addColorStop(0, '#151b25');
    background.addColorStop(0.55, '#0e131b');
    background.addColorStop(1, '#080b10');
    ctx.fillStyle = background;
    ctx.fillRect(0, 0, width, height);

    this.drawGrid(ctx, width, height);

    for (const panel of this.panels) {
      this.drawPanelBase(ctx, panel);
    }

    this.drawSeams(ctx);
    this.drawPanelLabels(ctx);
    this.drawSelectedPanelOverlay(ctx);
    this.drawPendingAndHover(ctx);
    this.drawDraft(ctx);
    this.drawRulers(ctx, width, height);
    this.drawHud(ctx, width, height);
  }

  private gridSteps(): { major: number; minor: number } {
    let major = 5;
    while (major * this.scale < 32) major *= 2;
    return { major, minor: major / 5 };
  }

  private snapLine(value: number): number {
    return Math.round(value) + 0.5;
  }

  private drawGrid(ctx: CanvasRenderingContext2D, width: number, height: number): void {
    const { major, minor } = this.gridSteps();
    const left = this.screenToWorldX(0);
    const right = this.screenToWorldX(width);
    const top = this.screenToWorldY(0);
    const bottom = this.screenToWorldY(height);

    if (minor * this.scale >= 7) {
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(155, 185, 225, 0.042)';
      ctx.lineWidth = 1;

      const firstX = Math.floor(left / minor);
      const lastX = Math.ceil(right / minor);
      for (let i = firstX; i <= lastX; i += 1) {
        const sx = this.snapLine(this.worldToScreenX(i * minor));
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, height);
      }

      const firstY = Math.floor(bottom / minor);
      const lastY = Math.ceil(top / minor);
      for (let i = firstY; i <= lastY; i += 1) {
        const sy = this.snapLine(this.worldToScreenY(i * minor));
        ctx.moveTo(0, sy);
        ctx.lineTo(width, sy);
      }
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.strokeStyle = 'rgba(165, 198, 240, 0.105)';
    ctx.lineWidth = 1;

    const firstMajorX = Math.floor(left / major);
    const lastMajorX = Math.ceil(right / major);
    for (let i = firstMajorX; i <= lastMajorX; i += 1) {
      const sx = this.snapLine(this.worldToScreenX(i * major));
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, height);
    }

    const firstMajorY = Math.floor(bottom / major);
    const lastMajorY = Math.ceil(top / major);
    for (let i = firstMajorY; i <= lastMajorY; i += 1) {
      const sy = this.snapLine(this.worldToScreenY(i * major));
      ctx.moveTo(0, sy);
      ctx.lineTo(width, sy);
    }
    ctx.stroke();

    // Origin axes.
    ctx.beginPath();
    ctx.strokeStyle = 'rgba(112, 182, 255, 0.2)';
    ctx.lineWidth = 1;
    if (left <= 0 && right >= 0) {
      const sx = this.snapLine(this.worldToScreenX(0));
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, height);
    }
    if (bottom <= 0 && top >= 0) {
      const sy = this.snapLine(this.worldToScreenY(0));
      ctx.moveTo(0, sy);
      ctx.lineTo(width, sy);
    }
    ctx.stroke();
  }

  private drawRulers(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
  ): void {
    const { major, minor } = this.gridSteps();
    const left = this.screenToWorldX(0);
    const right = this.screenToWorldX(width);
    const top = this.screenToWorldY(0);
    const bottom = this.screenToWorldY(height);

    ctx.save();
    ctx.fillStyle = 'rgba(17, 22, 31, 0.97)';
    ctx.fillRect(0, 0, width, RULER_TOP);
    ctx.fillRect(0, 0, RULER_LEFT, height);
    ctx.fillStyle = 'rgba(29, 37, 50, 0.98)';
    ctx.fillRect(0, 0, RULER_LEFT, RULER_TOP);

    ctx.strokeStyle = 'rgba(140, 170, 215, 0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, this.snapLine(RULER_TOP));
    ctx.lineTo(width, this.snapLine(RULER_TOP));
    ctx.moveTo(this.snapLine(RULER_LEFT), 0);
    ctx.lineTo(this.snapLine(RULER_LEFT), height);
    ctx.stroke();

    ctx.font = this.uiFont(9, 500);
    ctx.textBaseline = 'top';
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(176, 198, 226, 0.68)';

    const firstMinorX = Math.floor(left / minor);
    const lastMinorX = Math.ceil(right / minor);
    ctx.strokeStyle = 'rgba(150, 180, 218, 0.26)';
    ctx.beginPath();
    for (let i = firstMinorX; i <= lastMinorX; i += 1) {
      const sx = this.snapLine(this.worldToScreenX(i * minor));
      if (sx < RULER_LEFT + 1 || sx > width) continue;
      ctx.moveTo(sx, RULER_TOP - 3);
      ctx.lineTo(sx, RULER_TOP);
    }
    ctx.stroke();

    const firstMajorX = Math.floor(left / major);
    const lastMajorX = Math.ceil(right / major);
    ctx.strokeStyle = 'rgba(180, 203, 232, 0.55)';
    ctx.beginPath();
    for (let i = firstMajorX; i <= lastMajorX; i += 1) {
      const value = i * major;
      const rawX = this.worldToScreenX(value);
      const sx = this.snapLine(rawX);
      if (sx < RULER_LEFT + 1 || rawX > width) continue;
      ctx.moveTo(sx, RULER_TOP - 8);
      ctx.lineTo(sx, RULER_TOP);
    }
    ctx.stroke();

    for (let i = firstMajorX; i <= lastMajorX; i += 1) {
      const value = i * major;
      const rawX = this.worldToScreenX(value);
      if (rawX < RULER_LEFT + 13 || rawX > width - 2) continue;
      ctx.fillText(this.formatRulerLabel(value, major), rawX, 3);
    }

    // Left ruler ticks and labels.
    const firstMinorY = Math.floor(bottom / minor);
    const lastMinorY = Math.ceil(top / minor);
    ctx.strokeStyle = 'rgba(150, 180, 218, 0.26)';
    ctx.beginPath();
    for (let i = firstMinorY; i <= lastMinorY; i += 1) {
      const sy = this.snapLine(this.worldToScreenY(i * minor));
      if (sy < RULER_TOP + 1 || sy > height) continue;
      ctx.moveTo(RULER_LEFT - 3, sy);
      ctx.lineTo(RULER_LEFT, sy);
    }
    ctx.stroke();

    const firstMajorY = Math.floor(bottom / major);
    const lastMajorY = Math.ceil(top / major);
    ctx.strokeStyle = 'rgba(180, 203, 232, 0.55)';
    ctx.beginPath();
    for (let i = firstMajorY; i <= lastMajorY; i += 1) {
      const value = i * major;
      const sy = this.snapLine(this.worldToScreenY(value));
      if (sy < RULER_TOP + 1 || sy > height) continue;
      ctx.moveTo(RULER_LEFT - 8, sy);
      ctx.lineTo(RULER_LEFT, sy);
    }
    ctx.stroke();

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(176, 198, 226, 0.68)';
    for (let i = firstMajorY; i <= lastMajorY; i += 1) {
      const value = i * major;
      const rawY = this.worldToScreenY(value);
      if (rawY < RULER_TOP + 11 || rawY > height - 4) continue;
      ctx.fillText(this.formatRulerLabel(value, major), RULER_LEFT - 11, rawY);
    }

    ctx.font = this.uiFont(8, 600);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(172, 195, 224, 0.62)';
    ctx.fillText('cm', RULER_LEFT / 2, RULER_TOP / 2 + 0.5);
    ctx.restore();
  }

  private drawHud(
    ctx: CanvasRenderingContext2D,
    width: number,
    height: number,
  ): void {
    let hint: string;
    if (this.tool === 'draw') {
      hint = this.symmetryMode
        ? `${this.draftPoints.length} pts · click fold axis or Enter to close · Esc`
        : `${this.draftPoints.length} pts · click start or Enter to close · Esc`;
    } else if (this.tool === 'seam') {
      if (this.pendingSeam && this.pendingSeamB) {
        const nA = this.pendingSeam.edges.length;
        const nB = this.pendingSeamB.edges.length;
        hint =
          nA === nB
            ? `${nA} ↔ ${nB} edges · Enter to sew · Esc`
            : `${nA} A vs ${nB} B edges (match counts) · Esc`;
      } else if (this.pendingSeam) {
        const nA = this.pendingSeam.edges.length;
        hint = `${nA} edge${nA > 1 ? 's' : ''} · click Panel B (Shift+Click multi) · Esc`;
      } else {
        hint = 'click Edge A (Shift+Click for multi-edge)';
      }
    } else {
      hint = 'drag points · drag panel to move · dbl-click edge to add point';
    }

    const toolLabel = this.tool.toUpperCase();
    ctx.save();
    ctx.font = this.uiFont(10.5, 600);
    const labelWidth = ctx.measureText(toolLabel).width;
    ctx.font = this.uiFont(10.5, 500);
    const hintWidth = ctx.measureText(`   ${hint}`).width;
    const pillX = RULER_LEFT + 14;
    const pillY = height - 36;
    const pillH = 25;
    const pillW = labelWidth + hintWidth + 22;

    if (pillY > RULER_TOP + 8) {
      roundedRectPath(ctx, pillX, pillY, pillW, pillH, 9);
      ctx.fillStyle = 'rgba(8, 12, 18, 0.82)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(154, 185, 224, 0.14)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.font = this.uiFont(10.5, 700);
      ctx.fillStyle =
        this.tool === 'draw'
          ? '#69e6c1'
          : this.tool === 'seam'
            ? '#ffd166'
            : '#8fcfff';
      ctx.fillText(toolLabel, pillX + 11, pillY + pillH / 2 + 0.5);

      ctx.font = this.uiFont(10.5, 500);
      ctx.fillStyle = 'rgba(202, 218, 238, 0.76)';
      ctx.fillText(`   ${hint}`, pillX + 11 + labelWidth, pillY + pillH / 2 + 0.5);
    }

    if (width > RULER_LEFT + 240 && height > 80) {
      ctx.textAlign = 'right';
      ctx.textBaseline = 'alphabetic';
      if (this.pointerScreen) {
        const world = this.screenToWorld(this.pointerScreen.x, this.pointerScreen.y);
        ctx.font = this.uiFont(9.5, 500);
        ctx.fillStyle = 'rgba(170, 198, 228, 0.52)';
        ctx.fillText(
          `x ${world.x.toFixed(1)}   y ${world.y.toFixed(1)} cm`,
          width - 14,
          height - 30,
        );
      }
      if (width > 660) {
        ctx.font = this.uiFont(9, 500);
        ctx.fillStyle = 'rgba(150, 175, 205, 0.3)';
        ctx.fillText('wheel: zoom · alt/middle-drag: pan', width - 14, height - 14);
      }
    }
    ctx.restore();
  }

  private drawPanelBase(ctx: CanvasRenderingContext2D, panel: PatternPanel): void {
    if (panel.points.length < 2) return;
    const selected = panel.id === this.selectedPanelId;
    const rgb = this.fabricRgb(panel);

    if (!this.buildPanelPath(ctx, panel)) return;

    ctx.fillStyle = rgba(rgb, selected ? 0.27 : 0.16);
    ctx.fill();

    ctx.save();
    ctx.lineJoin = 'round';
    ctx.strokeStyle = rgba(rgb, selected ? 0.38 : 0.2);
    ctx.lineWidth = selected ? 4.5 : 3.5;
    ctx.stroke();
    ctx.restore();

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = selected
      ? 'rgba(188, 228, 255, 0.98)'
      : 'rgba(205, 224, 246, 0.68)';
    ctx.lineWidth = selected ? 1.8 : 1.2;
    ctx.stroke();

    if (selected) {
      ctx.save();
      ctx.shadowColor = 'rgba(93, 188, 255, 0.55)';
      ctx.shadowBlur = 13;
      ctx.strokeStyle = 'rgba(218, 242, 255, 0.9)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    }
  }

  private drawPanelLabels(ctx: CanvasRenderingContext2D): void {
    ctx.save();
    for (const panel of this.panels) {
      if (panel.points.length < 3) continue;
      const center = this.screenOf(this.panelCentroidWorld(panel));
      if (
        center.x < RULER_LEFT + 4 ||
        center.y < RULER_TOP + 4 ||
        center.x > this.cssWidth - 4 ||
        center.y > this.cssHeight - 4
      ) {
        continue;
      }

      const selected = panel.id === this.selectedPanelId;
      const rgb = this.fabricRgb(panel);

      ctx.beginPath();
      ctx.arc(center.x, center.y - 13, selected ? 3 : 2.5, 0, Math.PI * 2);
      ctx.fillStyle = rgba(rgb, selected ? 1 : 0.78);
      ctx.fill();

      ctx.font = this.uiFont(selected ? 12 : 11, selected ? 650 : 500);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = selected
        ? 'rgba(235, 246, 255, 0.97)'
        : 'rgba(214, 228, 246, 0.7)';
      ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
      ctx.shadowBlur = 5;
      ctx.fillText(panel.name, center.x, center.y);
      ctx.shadowBlur = 0;
    }
    ctx.restore();
  }

  private drawSelectedPanelOverlay(ctx: CanvasRenderingContext2D): void {
    const panel = this.getSelectedPanel();
    if (!panel) return;
    if (this.symmetryMode && this.tool === 'select') {
      const axisWorldX = panel.canvasOffset.x + this.panelSymmetryAxisX(panel);
      const axisScreenX = this.worldToScreenX(axisWorldX);
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = 'rgba(180, 140, 255, 0.45)';
      ctx.lineWidth = 1.1;
      ctx.moveTo(axisScreenX, RULER_TOP);
      ctx.lineTo(axisScreenX, this.cssHeight);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }
    this.drawEdgeLengths(ctx, panel);
    this.drawVerticesAndHandles(ctx, panel);
  }

  private drawEdgeLengths(ctx: CanvasRenderingContext2D, panel: PatternPanel): void {
    const count = panel.points.length;
    if (count < 2) return;

    const centerScreen = this.screenOf(this.panelCentroidWorld(panel));
    ctx.save();
    for (let edgeIndex = 0; edgeIndex < count; edgeIndex += 1) {
      const segment = this.segment(panel, edgeIndex);
      const length = this.edgeLength(panel, edgeIndex);
      if (length * this.scale < 34) continue;

      const mid = this.screenOf(cubicPoint(segment, 0.5));
      const tangent = cubicTangent(segment, 0.5);
      // Use true perpendicular to the edge tangent, oriented outward from panel centroid
      let nx = tangent.y;
      let ny = tangent.x; // screen Y is flipped, so screen tangent is (tx, -ty) and perp is (ty, tx)
      let normalLength = Math.hypot(nx, ny);
      if (normalLength < 1e-4) {
        nx = mid.x - centerScreen.x;
        ny = mid.y - centerScreen.y;
        normalLength = Math.hypot(nx, ny);
      }
      if (normalLength < 1e-4) {
        nx = 0;
        ny = -1;
      } else {
        nx /= normalLength;
        ny /= normalLength;
        // Ensure it points outward away from the panel centroid
        const toOutX = mid.x - centerScreen.x;
        const toOutY = mid.y - centerScreen.y;
        if (nx * toOutX + ny * toOutY < 0) {
          nx = -nx;
          ny = -ny;
        }
      }

      const labelX = mid.x + nx * 32;
      const labelY = mid.y + ny * 32;
      const text = `${length.toFixed(1)} cm`;

      ctx.font = this.uiFont(9.5, 600);
      const textWidth = ctx.measureText(text).width;
      const boxWidth = textWidth + 12;
      const boxHeight = 16;
      const boxLeft = labelX - boxWidth / 2;
      const boxTop = labelY - boxHeight / 2;

      this.edgeLabelHits.push({
        panelId: panel.id,
        edgeIndex,
        x: boxLeft,
        y: boxTop,
        w: boxWidth,
        h: boxHeight,
        length,
      });

      const pointer = this.pointerScreen;
      const hovered =
        this.tool === 'select' &&
        pointer !== null &&
        pointer.x >= boxLeft &&
        pointer.x <= boxLeft + boxWidth &&
        pointer.y >= boxTop &&
        pointer.y <= boxTop + boxHeight;

      roundedRectPath(ctx, boxLeft, boxTop, boxWidth, boxHeight, 8);
      ctx.fillStyle = hovered ? 'rgba(18, 32, 48, 0.96)' : 'rgba(9, 14, 21, 0.88)';
      ctx.fill();
      ctx.strokeStyle = hovered ? '#6fd7ff' : 'rgba(122, 170, 220, 0.22)';
      ctx.lineWidth = hovered ? 1.4 : 1;
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = hovered ? '#ffffff' : 'rgba(202, 228, 255, 0.96)';
      ctx.fillText(text, labelX, labelY + 0.5);
    }
    ctx.restore();
  }

  private drawVerticesAndHandles(
    ctx: CanvasRenderingContext2D,
    panel: PatternPanel,
  ): void {
    const pointer = this.pointerScreen;
    ctx.save();

    for (let i = 0; i < panel.points.length; i += 1) {
      const point = panel.points[i];
      if (!point) continue;
      const vertex = this.screenOfPoint(panel, point);

      const drawHandle = (handle: Vec2, color: string): void => {
        const handleScreen = this.screenOfPoint(panel, {
          x: point.x + handle.x,
          y: point.y + handle.y,
        });
        ctx.beginPath();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = 'rgba(143, 200, 255, 0.48)';
        ctx.lineWidth = 1;
        ctx.moveTo(vertex.x, vertex.y);
        ctx.lineTo(handleScreen.x, handleScreen.y);
        ctx.stroke();
        ctx.setLineDash([]);

        const near =
          pointer !== null &&
          Math.hypot(pointer.x - handleScreen.x, pointer.y - handleScreen.y) <= 8;
        ctx.beginPath();
        ctx.arc(handleScreen.x, handleScreen.y, near ? 4.4 : 3.3, 0, Math.PI * 2);
        ctx.fillStyle = '#0c131d';
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = near ? 2 : 1.5;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(handleScreen.x, handleScreen.y, 1.25, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      };

      if (point.inHandle) drawHandle(point.inHandle, '#ffb066');
      if (point.outHandle) drawHandle(point.outHandle, '#6fd7ff');

      const nearVertex =
        pointer !== null &&
        Math.hypot(pointer.x - vertex.x, pointer.y - vertex.y) <= 8;
      const isSelectedPt = this.selectedPointIndex === i;
      ctx.beginPath();
      ctx.arc(vertex.x, vertex.y, nearVertex || isSelectedPt ? 5.2 : 3.7, 0, Math.PI * 2);
      ctx.fillStyle = isSelectedPt ? '#ffcc66' : nearVertex ? '#dff2ff' : '#0b121b';
      ctx.fill();
      ctx.strokeStyle = isSelectedPt ? '#ffffff' : nearVertex ? '#ffffff' : '#8fd3ff';
      ctx.lineWidth = isSelectedPt ? 2 : 1.5;
      ctx.stroke();
    }

    ctx.restore();
  }

  private drawSeams(ctx: CanvasRenderingContext2D): void {
    for (let index = 0; index < this.seams.length; index += 1) {
      const seam = this.seams[index];
      if (!seam) continue;
      const panelA = this.findPanel(seam.panelA);
      const panelB = this.findPanel(seam.panelB);
      if (!panelA || !panelB) continue;
      if (panelA.points.length < 2 || panelB.points.length < 2) continue;

      const color = SEAM_COLORS[index % SEAM_COLORS.length] ?? '#8fb4ff';
      const edgeA = modIndex(seam.edgeA, panelA.points.length);
      const edgeB = modIndex(seam.edgeB, panelB.points.length);

      // Faint dashed tie between the paired edges.
      const midA = this.screenOf(cubicPoint(this.segment(panelA, edgeA), 0.5));
      const midB = this.screenOf(cubicPoint(this.segment(panelB, edgeB), 0.5));
      ctx.save();
      ctx.setLineDash([2, 5]);
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.2;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(midA.x, midA.y);
      ctx.lineTo(midB.x, midB.y);
      ctx.stroke();
      ctx.restore();

      this.drawSeamEdge(ctx, panelA, edgeA, color, 1);
      this.drawSeamEdge(ctx, panelB, edgeB, color, seam.reversed ? -1 : 1);
    }
  }

  private drawSeamEdge(
    ctx: CanvasRenderingContext2D,
    panel: PatternPanel,
    edgeIndex: number,
    color: string,
    direction: 1 | -1,
  ): void {
    const segment = this.segment(panel, edgeIndex);
    const screenPoints = this.sampleEdgeScreen(panel, edgeIndex, 36);
    if (screenPoints.length < 2) return;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = color;

    tracePolyline(ctx, screenPoints, false);
    ctx.globalAlpha = 0.2;
    ctx.lineWidth = 8;
    ctx.stroke();

    ctx.globalAlpha = 0.92;
    ctx.lineWidth = 2.3;
    ctx.stroke();

    // Notch ticks along the seam edge.
    ctx.globalAlpha = 0.92;
    ctx.lineWidth = 1.35;
    ctx.beginPath();
    for (const t of [0.22, 0.47, 0.72]) {
      const point = cubicPoint(segment, t);
      const tangent = cubicTangent(segment, t);
      const tangentScreen = {
        x: tangent.x * this.scale,
        y: -tangent.y * this.scale,
      };
      const tangentLength = Math.hypot(tangentScreen.x, tangentScreen.y);
      if (tangentLength < 1e-4) continue;
      const nx = -tangentScreen.y / tangentLength;
      const ny = tangentScreen.x / tangentLength;
      const p = this.screenOf(point);
      ctx.moveTo(p.x - nx * 4.5, p.y - ny * 4.5);
      ctx.lineTo(p.x + nx * 4.5, p.y + ny * 4.5);
    }
    ctx.stroke();

    // A small arrow communicates the stitch direction along this edge.
    const tipT = direction > 0 ? 0.9 : 0.12;
    const baseT = direction > 0 ? 0.82 : 0.2;
    const tip = this.screenOf(cubicPoint(segment, tipT));
    const base = this.screenOf(cubicPoint(segment, baseT));
    const dx = tip.x - base.x;
    const dy = tip.y - base.y;
    const length = Math.hypot(dx, dy);
    if (length > 0.5) {
      const nx = (-dy / length) * 3.1;
      const ny = (dx / length) * 3.1;
      ctx.beginPath();
      ctx.moveTo(tip.x, tip.y);
      ctx.lineTo(base.x + nx, base.y + ny);
      ctx.lineTo(base.x - nx, base.y - ny);
      ctx.closePath();
      ctx.globalAlpha = 0.96;
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.restore();
  }

  private drawPendingAndHover(ctx: CanvasRenderingContext2D): void {
    if (this.hoverEdge) {
      const panel = this.findPanel(this.hoverEdge.panelId);
      if (panel) {
        const points = this.sampleEdgeScreen(panel, this.hoverEdge.edgeIndex, 30);
        ctx.save();
        ctx.strokeStyle = 'rgba(235, 246, 255, 0.72)';
        ctx.lineWidth = 2.4;
        ctx.lineCap = 'round';
        tracePolyline(ctx, points, false);
        ctx.stroke();
        ctx.restore();
      }
    }

    if (this.pendingSeam) {
      const panel = this.findPanel(this.pendingSeam.panelId);
      if (panel) {
        ctx.save();
        for (const rawIdx of this.pendingSeam.edges) {
          const edgeIndex = modIndex(rawIdx, panel.points.length);
          const points = this.sampleEdgeScreen(panel, edgeIndex, 36);
          if (points.length < 2) continue;
          ctx.strokeStyle = '#ffd166';
          ctx.lineCap = 'round';
          tracePolyline(ctx, points, false);
          ctx.globalAlpha = 0.24;
          ctx.lineWidth = 9;
          ctx.stroke();
          ctx.globalAlpha = 0.96;
          ctx.lineWidth = 2.5;
          ctx.setLineDash([7, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        if (this.pointerScreen && this.pendingSeam.edges.length > 0 && !this.pendingSeamB) {
          const lastIdx = modIndex(
            this.pendingSeam.edges[this.pendingSeam.edges.length - 1]!,
            panel.points.length,
          );
          const segment = this.segment(panel, lastIdx);
          const midpoint = this.screenOf(cubicPoint(segment, 0.5));
          ctx.globalAlpha = 0.38;
          ctx.strokeStyle = '#ffd166';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 5]);
          ctx.beginPath();
          ctx.moveTo(midpoint.x, midpoint.y);
          ctx.lineTo(this.pointerScreen.x, this.pointerScreen.y);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.restore();
      }
    }

    if (this.pendingSeamB) {
      const panelB = this.findPanel(this.pendingSeamB.panelId);
      if (panelB) {
        ctx.save();
        for (const rawIdx of this.pendingSeamB.edges) {
          const edgeIndex = modIndex(rawIdx, panelB.points.length);
          const points = this.sampleEdgeScreen(panelB, edgeIndex, 36);
          if (points.length < 2) continue;
          ctx.strokeStyle = '#69e6c1';
          ctx.lineCap = 'round';
          tracePolyline(ctx, points, false);
          ctx.globalAlpha = 0.24;
          ctx.lineWidth = 9;
          ctx.stroke();
          ctx.globalAlpha = 0.96;
          ctx.lineWidth = 2.5;
          ctx.setLineDash([7, 4]);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        ctx.restore();
      }
    }
  }

  private buildMirroredDraft(half: Vec2[]): Vec2[] {
    if (half.length < 2) return half.map((p) => ({ x: p.x, y: p.y }));
    const axisX = half[0]!.x;
    const out: Vec2[] = half.map((p) => ({ x: p.x, y: p.y }));
    for (let i = half.length - 1; i >= 0; i -= 1) {
      const p = half[i]!;
      if (Math.abs(p.x - axisX) < 0.15) continue;
      out.push({ x: roundCm(2 * axisX - p.x), y: p.y });
    }
    return out;
  }

  private panelSymmetryAxisX(panel: PatternPanel): number {
    if (panel.points.length === 0) return 0;
    let minX = Infinity;
    let maxX = -Infinity;
    for (const pt of panel.points) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
    }
    const mid = (minX + maxX) * 0.5;
    return Math.abs(mid) < 0.25 ? 0 : mid;
  }

  private findMirrorPointIndex(panel: PatternPanel, pointIndex: number): number | null {
    const pt = panel.points[pointIndex];
    const axisX = this.panelSymmetryAxisX(panel);
    if (!pt || Math.abs(pt.x - axisX) < 0.15) return null;
    const mirrorX = 2 * axisX - pt.x;
    let bestIdx: number | null = null;
    let bestDist = 1.2; // cm tolerance
    for (let i = 0; i < panel.points.length; i += 1) {
      if (i === pointIndex) continue;
      const other = panel.points[i];
      if (!other) continue;
      const d = Math.hypot(other.x - mirrorX, other.y - pt.y);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  }

  private findMirrorEdgeIndex(panel: PatternPanel, edgeIndex: number): number | null {
    const count = panel.points.length;
    if (count < 3) return null;
    const axisX = this.panelSymmetryAxisX(panel);
    const i0 = modIndex(edgeIndex, count);
    const i1 = modIndex(edgeIndex + 1, count);
    const a = panel.points[i0];
    const b = panel.points[i1];
    if (!a || !b) return null;
    const midX = (a.x + b.x) * 0.5;
    const midY = (a.y + b.y) * 0.5;
    if (Math.abs(midX - axisX) < 0.15) return null;
    const targetX = 2 * axisX - midX;

    let bestEdge: number | null = null;
    let bestDist = 1.5;
    for (let e = 0; e < count; e += 1) {
      if (e === i0) continue;
      const p = panel.points[e];
      const q = panel.points[modIndex(e + 1, count)];
      if (!p || !q) continue;
      const d = Math.hypot((p.x + q.x) * 0.5 - targetX, (p.y + q.y) * 0.5 - midY);
      if (d < bestDist) {
        bestDist = d;
        bestEdge = e;
      }
    }
    return bestEdge;
  }

  private drawDraft(ctx: CanvasRenderingContext2D): void {
    if (this.draftPoints.length === 0) return;

    const points = this.draftPoints.map((point) => this.screenOf(point));
    const pointer = this.pointerScreen;
    const first = points[0];
    const last = points[points.length - 1];
    const axisWorldX = this.draftPoints[0]!.x;
    const axisScreenX = this.worldToScreenX(axisWorldX);
    const nearAxisClose =
      this.symmetryMode &&
      pointer !== null &&
      this.draftPoints.length >= 2 &&
      Math.abs(pointer.x - axisScreenX) <= 10;
    const nearFirst =
      !this.symmetryMode &&
      pointer !== null &&
      first !== undefined &&
      this.draftPoints.length >= 3 &&
      Math.hypot(pointer.x - first.x, pointer.y - first.y) <= 10;

    ctx.save();

    // Draw vertical symmetry fold axis + live mirrored half when Symmetry is active
    if (this.symmetryMode) {
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = 'rgba(180, 140, 255, 0.75)';
      ctx.lineWidth = 1.25;
      ctx.moveTo(axisScreenX, RULER_TOP);
      ctx.lineTo(axisScreenX, this.cssHeight);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.font = this.uiFont(9.5, 600);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.fillStyle = 'rgba(200, 170, 255, 0.85)';
      ctx.fillText('SYMMETRY FOLD', axisScreenX + 6, RULER_TOP + 8);

      const previewHalf = [...this.draftPoints];
      if (pointer) {
        const w = this.screenToWorld(pointer.x, pointer.y);
        previewHalf.push({ x: nearAxisClose ? axisWorldX : roundCm(w.x), y: roundCm(w.y) });
      }
      const mirroredFull = this.buildMirroredDraft(previewHalf);
      if (mirroredFull.length >= 3) {
        const fullScreen = mirroredFull.map((p) => this.screenOf(p));
        tracePolyline(ctx, fullScreen, true);
        ctx.fillStyle = 'rgba(165, 130, 255, 0.08)';
        ctx.fill();
        ctx.strokeStyle = 'rgba(180, 140, 255, 0.65)';
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    } else if (points.length >= 3) {
      tracePolyline(ctx, points, true);
      ctx.fillStyle = 'rgba(105, 230, 193, 0.075)';
      ctx.fill();
    }

    ctx.strokeStyle = '#69e6c1';
    ctx.lineWidth = 1.7;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.setLineDash([5, 4]);
    tracePolyline(ctx, points, false);
    ctx.stroke();
    ctx.setLineDash([]);

    if (pointer && last) {
      ctx.beginPath();
      ctx.moveTo(last.x, last.y);
      if (nearFirst && first) {
        ctx.strokeStyle = '#a7ffdf';
        ctx.lineTo(first.x, first.y);
      } else if (nearAxisClose) {
        ctx.strokeStyle = '#d4b8ff';
        ctx.lineTo(axisScreenX, pointer.y);
      } else {
        ctx.strokeStyle = 'rgba(105, 230, 193, 0.48)';
        ctx.setLineDash([3, 5]);
        ctx.lineTo(pointer.x, pointer.y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      if (!p) continue;
      const isFirst = i === 0;
      if (isFirst) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, nearFirst ? 7 : 5.5, 0, Math.PI * 2);
        ctx.strokeStyle = nearFirst ? '#a7ffdf' : 'rgba(105, 230, 193, 0.75)';
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(p.x, p.y, isFirst ? 3 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = '#0a1418';
      ctx.fill();
      ctx.strokeStyle = '#69e6c1';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }

    if (nearAxisClose && pointer) {
      ctx.beginPath();
      ctx.arc(axisScreenX, pointer.y, 5.5, 0, Math.PI * 2);
      ctx.strokeStyle = '#d4b8ff';
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.font = this.uiFont(9.5, 600);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(212, 184, 255, 0.95)';
      ctx.fillText('click axis to close', axisScreenX + 10, pointer.y - 10);
    } else if (nearFirst && first) {
      ctx.font = this.uiFont(9.5, 600);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = 'rgba(167, 255, 223, 0.9)';
      ctx.fillText('click to close', first.x + 11, first.y - 12);
    }
    ctx.restore();
  }

  /* ------------------------------------------------------------------------ */
  /*  Path building / geometry                                                */
  /* ------------------------------------------------------------------------ */

  private worldToScreenX(x: number): number {
    return this.panX + x * this.scale;
  }

  private worldToScreenY(y: number): number {
    return this.panY - y * this.scale;
  }

  private screenToWorldX(x: number): number {
    return (x - this.panX) / this.scale;
  }

  private screenToWorldY(y: number): number {
    return (this.panY - y) / this.scale;
  }

  private screenToWorld(x: number, y: number): Vec2 {
    return { x: this.screenToWorldX(x), y: this.screenToWorldY(y) };
  }

  private screenOf(point: Vec2): ScreenPoint {
    return {
      x: this.worldToScreenX(point.x),
      y: this.worldToScreenY(point.y),
    };
  }

  private worldOfPoint(panel: PatternPanel, point: PatternPoint): Vec2 {
    return {
      x: point.x + panel.canvasOffset.x,
      y: point.y + panel.canvasOffset.y,
    };
  }

  private screenOfPoint(panel: PatternPanel, point: PatternPoint): ScreenPoint {
    return this.screenOf(this.worldOfPoint(panel, point));
  }

  private segment(panel: PatternPanel, edgeIndex: number): Segment {
    const count = panel.points.length;
    const a = panel.points[modIndex(edgeIndex, count)];
    const b = panel.points[modIndex(edgeIndex + 1, count)];
    if (!a || !b) {
      return {
        p0: { x: 0, y: 0 },
        p1: { x: 0, y: 0 },
        p2: { x: 0, y: 0 },
        p3: { x: 0, y: 0 },
        curved: false,
      };
    }

    const offset = panel.canvasOffset;
    const p0: Vec2 = { x: a.x + offset.x, y: a.y + offset.y };
    const p3: Vec2 = { x: b.x + offset.x, y: b.y + offset.y };
    const curved = Boolean(a.outHandle || b.inHandle);
    const p1: Vec2 = a.outHandle
      ? { x: p0.x + a.outHandle.x, y: p0.y + a.outHandle.y }
      : lerpVec(p0, p3, 1 / 3);
    const p2: Vec2 = b.inHandle
      ? { x: p3.x + b.inHandle.x, y: p3.y + b.inHandle.y }
      : lerpVec(p0, p3, 2 / 3);

    return { p0, p1, p2, p3, curved };
  }

  private buildPanelPath(
    ctx: CanvasRenderingContext2D,
    panel: PatternPanel,
  ): boolean {
    const count = panel.points.length;
    if (count < 2) return false;

    const first = this.segment(panel, 0);
    const firstScreen = this.screenOf(first.p0);
    ctx.beginPath();
    ctx.moveTo(firstScreen.x, firstScreen.y);

    for (let i = 0; i < count; i += 1) {
      const segment = this.segment(panel, i);
      const c1 = this.screenOf(segment.p1);
      const c2 = this.screenOf(segment.p2);
      const end = this.screenOf(segment.p3);
      ctx.bezierCurveTo(c1.x, c1.y, c2.x, c2.y, end.x, end.y);
    }
    ctx.closePath();
    return true;
  }

  private segmentSteps(segment: Segment): number {
    const controlLength =
      distance(segment.p0, segment.p1) +
      distance(segment.p1, segment.p2) +
      distance(segment.p2, segment.p3);
    return clamp(Math.ceil((controlLength * this.scale) / 7), 8, 64);
  }

  private flattenPanel(panel: PatternPanel): Vec2[] {
    const count = panel.points.length;
    if (count < 2) return [];
    const points: Vec2[] = [];
    for (let i = 0; i < count; i += 1) {
      const segment = this.segment(panel, i);
      const steps = this.segmentSteps(segment);
      for (let step = 0; step < steps; step += 1) {
        points.push(cubicPoint(segment, step / steps));
      }
    }
    return points;
  }

  private sampleEdgeScreen(
    panel: PatternPanel,
    edgeIndex: number,
    steps: number,
  ): ScreenPoint[] {
    const segment = this.segment(panel, edgeIndex);
    const points: ScreenPoint[] = [];
    for (let i = 0; i <= steps; i += 1) {
      points.push(this.screenOf(cubicPoint(segment, i / steps)));
    }
    return points;
  }

  private edgeLength(panel: PatternPanel, edgeIndex: number): number {
    const segment = this.segment(panel, edgeIndex);
    const steps = Math.max(16, this.segmentSteps(segment));
    let length = 0;
    let previous = segment.p0;
    for (let i = 1; i <= steps; i += 1) {
      const point = cubicPoint(segment, i / steps);
      length += distance(previous, point);
      previous = point;
    }
    return length;
  }

  private panelCentroidWorld(panel: PatternPanel): Vec2 {
    return polygonCentroid(this.flattenPanel(panel));
  }

  private contentBounds(): { minX: number; maxX: number; minY: number; maxY: number } {
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    const include = (x: number, y: number): void => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    };

    for (const panel of this.panels) {
      const offset = panel.canvasOffset;
      for (const point of panel.points) {
        const wx = point.x + offset.x;
        const wy = point.y + offset.y;
        include(wx, wy);
        if (point.outHandle) {
          include(wx + point.outHandle.x, wy + point.outHandle.y);
        }
        if (point.inHandle) {
          include(wx + point.inHandle.x, wy + point.inHandle.y);
        }
      }
    }

    if (!Number.isFinite(minX) || !Number.isFinite(maxX) || !Number.isFinite(minY) || !Number.isFinite(maxY)) {
      return { minX: -30, maxX: 30, minY: -30, maxY: 30 };
    }
    return { minX, maxX, minY, maxY };
  }

  /* ------------------------------------------------------------------------ */
  /*  Hit testing                                                             */
  /* ------------------------------------------------------------------------ */

  private findPanel(panelId: string): PatternPanel | undefined {
    return this.panels.find((panel) => panel.id === panelId);
  }

  private getSelectedPanel(): PatternPanel | undefined {
    if (!this.selectedPanelId) return undefined;
    return this.findPanel(this.selectedPanelId);
  }

  private hitVertex(panel: PatternPanel, sx: number, sy: number): number | null {
    let bestIndex: number | null = null;
    let bestDistance = VERTEX_HIT_RADIUS;
    for (let i = 0; i < panel.points.length; i += 1) {
      const point = panel.points[i];
      if (!point) continue;
      const screen = this.screenOfPoint(panel, point);
      const d = Math.hypot(sx - screen.x, sy - screen.y);
      if (d <= bestDistance) {
        bestDistance = d;
        bestIndex = i;
      }
    }
    return bestIndex;
  }

  private hitHandle(
    panel: PatternPanel,
    sx: number,
    sy: number,
  ): { pointIndex: number; which: 'in' | 'out' } | null {
    let best: { pointIndex: number; which: 'in' | 'out' } | null = null;
    let bestDistance = HANDLE_HIT_RADIUS;
    const handles: Array<'in' | 'out'> = ['in', 'out'];

    for (let i = 0; i < panel.points.length; i += 1) {
      const point = panel.points[i];
      if (!point) continue;
      for (const which of handles) {
        const handle = which === 'in' ? point.inHandle : point.outHandle;
        if (!handle) continue;
        const screen = this.screenOfPoint(panel, {
          x: point.x + handle.x,
          y: point.y + handle.y,
        });
        const d = Math.hypot(sx - screen.x, sy - screen.y);
        if (d <= bestDistance) {
          bestDistance = d;
          best = { pointIndex: i, which };
        }
      }
    }
    return best;
  }

  private nearestEdgeInPanel(
    panel: PatternPanel,
    sx: number,
    sy: number,
    maxDistance: number,
  ): EdgeHit | null {
    const count = panel.points.length;
    if (count < 2) return null;

    let best: EdgeHit | null = null;
    let bestDistance = maxDistance;

    for (let edgeIndex = 0; edgeIndex < count; edgeIndex += 1) {
      const segment = this.segment(panel, edgeIndex);
      const controlLength =
        distance(segment.p0, segment.p1) +
        distance(segment.p1, segment.p2) +
        distance(segment.p2, segment.p3);
      const steps = clamp(Math.ceil((controlLength * this.scale) / 8), 10, 64);

      let previous = this.screenOf(cubicPoint(segment, 0));
      for (let step = 1; step <= steps; step += 1) {
        const current = this.screenOf(cubicPoint(segment, step / steps));
        const result = distancePointToSegment(
          sx,
          sy,
          previous.x,
          previous.y,
          current.x,
          current.y,
        );
        if (result.dist < bestDistance) {
          bestDistance = result.dist;
          best = {
            panelId: panel.id,
            edgeIndex,
            t: (step - 1 + result.u) / steps,
            distance: result.dist,
          };
        }
        previous = current;
      }
    }

    return best;
  }

  private nearestEdgeAt(sx: number, sy: number, maxDistance: number): EdgeHit | null {
    let best: EdgeHit | null = null;
    let bestDistance = maxDistance;
    for (const panel of this.panels) {
      const hit = this.nearestEdgeInPanel(panel, sx, sy, bestDistance);
      if (hit && hit.distance < bestDistance) {
        bestDistance = hit.distance;
        best = hit;
      }
    }
    return best;
  }

  private hitPanelAt(sx: number, sy: number): PatternPanel | undefined {
    const world = this.screenToWorld(sx, sy);
    for (let i = this.panels.length - 1; i >= 0; i -= 1) {
      const panel = this.panels[i];
      if (!panel || panel.points.length < 2) continue;
      const flat = this.flattenPanel(panel);
      if (pointInPolygon(world, flat)) return panel;
      if (this.nearestEdgeInPanel(panel, sx, sy, 6)) return panel;
    }
    return undefined;
  }

  /* ------------------------------------------------------------------------ */
  /*  Pointer interaction                                                     */
  /* ------------------------------------------------------------------------ */

  private eventScreenPosition(event: MouseEvent): ScreenPoint {
    const rect = this.canvas.getBoundingClientRect();
    const width = rect.width > 0 ? rect.width : this.cssWidth;
    const height = rect.height > 0 ? rect.height : this.cssHeight;
    return {
      x: ((event.clientX - rect.left) / Math.max(1, width)) * this.cssWidth,
      y: ((event.clientY - rect.top) / Math.max(1, height)) * this.cssHeight,
    };
  }

  private capturePointer(event: PointerEvent): void {
    this.activePointerId = event.pointerId;
    try {
      this.canvas.setPointerCapture(event.pointerId);
    } catch {
      // Pointer capture can fail if the pointer is already gone.
    }
  }

  private handlePointerDown = (event: PointerEvent): void => {
    if (this.destroyed || this.activePointerId !== null) return;
    this.canvas.focus({ preventScroll: true });
    const position = this.eventScreenPosition(event);
    this.pointerScreen = position;

    if (event.button === 1 || (event.button === 0 && event.altKey)) {
      event.preventDefault();
      this.beginPan(event, position);
      return;
    }
    if (event.button !== 0) return;

    if (this.tool === 'draw') {
      this.handleDrawClick(position);
      return;
    }
    if (this.tool === 'seam') {
      this.handleSeamClick(position, event.shiftKey);
      return;
    }

    this.handleSelectPointerDown(event, position);
  };

  private beginPan(event: PointerEvent, position: ScreenPoint): void {
    this.capturePointer(event);
    this.drag = {
      kind: 'pan',
      startX: position.x,
      startY: position.y,
      panX: this.panX,
      panY: this.panY,
      moved: false,
    };
    this.canvas.style.cursor = 'grabbing';
    this.requestRender();
  }

  private hitEdgeLabel(screenX: number, screenY: number): EdgeLabelHit | null {
    for (let i = this.edgeLabelHits.length - 1; i >= 0; i -= 1) {
      const box = this.edgeLabelHits[i];
      if (
        box &&
        screenX >= box.x &&
        screenX <= box.x + box.w &&
        screenY >= box.y &&
        screenY <= box.y + box.h
      ) {
        return box;
      }
    }
    return null;
  }

  private closeEdgeLengthEditor(): void {
    if (this.activeLengthInput) {
      this.activeLengthInput.remove();
      this.activeLengthInput = null;
    }
  }

  private openEdgeLengthEditor(hit: EdgeLabelHit): void {
    this.closeEdgeLengthEditor();
    const input = document.createElement('input');
    input.type = 'text';
    input.value = hit.length.toFixed(1);
    input.setAttribute('aria-label', 'Edge length in cm');
    const w = Math.max(58, Math.round(hit.w + 14));
    const h = 22;
    const cx = hit.x + hit.w / 2;
    const cy = hit.y + hit.h / 2;
    Object.assign(input.style, {
      position: 'absolute',
      left: `${Math.round(clamp(cx - w / 2, 4, Math.max(4, this.cssWidth - w - 4)))}px`,
      top: `${Math.round(clamp(cy - h / 2, 4, Math.max(4, this.cssHeight - h - 4)))}px`,
      width: `${w}px`,
      height: `${h}px`,
      padding: '0 6px',
      borderRadius: '8px',
      border: '1.5px solid #6fd7ff',
      background: '#0c1622',
      color: '#ffffff',
      font: this.uiFont(11, 600),
      textAlign: 'center',
      outline: 'none',
      zIndex: '20',
      boxSizing: 'border-box',
      boxShadow: '0 4px 14px rgba(0, 0, 0, 0.55)',
    });

    let finished = false;
    const commit = () => {
      if (finished) return;
      finished = true;
      const raw = input.value.replace(/cm/gi, '').trim();
      const parsed = Number.parseFloat(raw);
      this.closeEdgeLengthEditor();
      if (Number.isFinite(parsed) && parsed >= 0.5 && parsed <= 500) {
        const panel = this.findPanel(hit.panelId);
        if (panel && this.setEdgeLength(panel, hit.edgeIndex, parsed)) {
          this.emitChange(true);
          this.requestRender();
        }
      }
      this.canvas.focus({ preventScroll: true });
    };
    const cancel = () => {
      if (finished) return;
      finished = true;
      this.closeEdgeLengthEditor();
      this.canvas.focus({ preventScroll: true });
    };

    input.addEventListener('keydown', (ev) => {
      ev.stopPropagation();
      if (ev.key === 'Enter') {
        ev.preventDefault();
        commit();
      } else if (ev.key === 'Escape') {
        ev.preventDefault();
        cancel();
      }
    });
    input.addEventListener('blur', commit);
    input.addEventListener('pointerdown', (ev) => ev.stopPropagation());

    this.container.appendChild(input);
    this.activeLengthInput = input;
    input.focus();
    input.select();
  }

  private setEdgeLength(panel: PatternPanel, edgeIndex: number, targetLen: number): boolean {
    const count = panel.points.length;
    if (count < 2) return false;
    const i0 = modIndex(edgeIndex, count);
    const i1 = modIndex(edgeIndex + 1, count);
    const a = panel.points[i0];
    const b = panel.points[i1];
    if (!a || !b) return false;

    const curLen = this.edgeLength(panel, edgeIndex);
    if (!(curLen > 1e-4)) return false;
    const ratio = targetLen / curLen;
    if (Math.abs(ratio - 1) < 1e-4) return false;

    const axisX = this.panelSymmetryAxisX(panel);
    const mirrorEdge = this.symmetryMode ? this.findMirrorEdgeIndex(panel, edgeIndex) : null;

    // If this edge is centered symmetrically across the axis (e.g. waist or hem), scale both ends around midpoint
    const symmetricHorizontal =
      Math.abs((a.x + b.x) * 0.5 - axisX) < 0.35 &&
      Math.abs(a.y - b.y) < 0.35 &&
      Math.abs(b.x - a.x) > 0.5;
    if (symmetricHorizontal) {
      const mx = (a.x + b.x) * 0.5;
      const my = (a.y + b.y) * 0.5;
      a.x = roundCm(mx + (a.x - mx) * ratio);
      a.y = roundCm(my + (a.y - my) * ratio);
      b.x = roundCm(mx + (b.x - mx) * ratio);
      b.y = roundCm(my + (b.y - my) * ratio);
    } else {
      const mirrorIdx = this.symmetryMode ? this.findMirrorPointIndex(panel, i1) : null;
      b.x = roundCm(a.x + (b.x - a.x) * ratio);
      b.y = roundCm(a.y + (b.y - a.y) * ratio);
      if (mirrorIdx !== null && mirrorIdx !== i0) {
        const m = panel.points[mirrorIdx];
        if (m) {
          m.x = roundCm(2 * axisX - b.x);
          m.y = b.y;
        }
      }
    }

    if (a.outHandle) {
      a.outHandle = { x: roundCm(a.outHandle.x * ratio), y: roundCm(a.outHandle.y * ratio) };
    }
    if (b.inHandle) {
      b.inHandle = { x: roundCm(b.inHandle.x * ratio), y: roundCm(b.inHandle.y * ratio) };
    }

    if (mirrorEdge !== null && mirrorEdge !== i0) {
      const ma = panel.points[modIndex(mirrorEdge, count)];
      const mb = panel.points[modIndex(mirrorEdge + 1, count)];
      if (ma && mb) {
        if (b.inHandle) ma.outHandle = { x: -b.inHandle.x, y: b.inHandle.y };
        if (a.outHandle) mb.inHandle = { x: -a.outHandle.x, y: a.outHandle.y };
      }
    }
    return true;
  }

  private handleSelectPointerDown(event: PointerEvent, position: ScreenPoint): void {
    const selected = this.getSelectedPanel();

    if (selected) {
      const handle = this.hitHandle(selected, position.x, position.y);
      if (handle) {
        const point = selected.points[handle.pointIndex];
        const source = handle.which === 'in' ? point?.inHandle : point?.outHandle;
        if (point && source) {
          const world = this.screenToWorld(position.x, position.y);
          const handleWorld = {
            x: point.x + selected.canvasOffset.x + source.x,
            y: point.y + selected.canvasOffset.y + source.y,
          };
          this.capturePointer(event);
          this.drag = {
            kind: 'handle',
            panelId: selected.id,
            pointIndex: handle.pointIndex,
            mirrorPointIndex: this.symmetryMode
              ? this.findMirrorPointIndex(selected, handle.pointIndex)
              : null,
            symmetryAxisX: this.panelSymmetryAxisX(selected),
            which: handle.which,
            grabDX: world.x - handleWorld.x,
            grabDY: world.y - handleWorld.y,
            moved: false,
          };
          this.canvas.style.cursor = 'grabbing';
          return;
        }
      }

      const vertexIndex = this.hitVertex(selected, position.x, position.y);
      if (vertexIndex !== null) {
        const point = selected.points[vertexIndex];
        if (point) {
          this.selectedPointIndex = vertexIndex;
          const world = this.screenToWorld(position.x, position.y);
          const pointWorld = this.worldOfPoint(selected, point);
          this.capturePointer(event);
          this.drag = {
            kind: 'vertex',
            panelId: selected.id,
            pointIndex: vertexIndex,
            mirrorPointIndex: this.symmetryMode
              ? this.findMirrorPointIndex(selected, vertexIndex)
              : null,
            symmetryAxisX: this.panelSymmetryAxisX(selected),
            grabDX: world.x - pointWorld.x,
            grabDY: world.y - pointWorld.y,
            moved: false,
          };
          this.canvas.style.cursor = 'grabbing';
          this.requestRender();
          return;
        }
      }
    }

    const labelHit = this.hitEdgeLabel(position.x, position.y);
    if (labelHit) {
      event.preventDefault();
      this.openEdgeLengthEditor(labelHit);
      return;
    }

    this.selectedPointIndex = null;
    const panel = this.hitPanelAt(position.x, position.y);
    if (panel) {
      if (panel.id !== this.selectedPanelId) {
        this.selectPanel(panel.id);
      }
      const world = this.screenToWorld(position.x, position.y);
      this.capturePointer(event);
      this.drag = {
        kind: 'panel',
        panelId: panel.id,
        startWorld: world,
        startOffset: { x: panel.canvasOffset.x, y: panel.canvasOffset.y },
        moved: false,
      };
      this.canvas.style.cursor = 'grabbing';
      return;
    }

    if (this.selectedPanelId !== null) {
      this.selectPanel(null);
    }
    this.beginPan(event, position);
  }

  private handleDrawClick(position: ScreenPoint): void {
    const world = this.screenToWorld(position.x, position.y);
    const rounded: Vec2 = { x: roundCm(world.x), y: roundCm(world.y) };
    const first = this.draftPoints[0];
    const firstScreen = first ? this.screenOf(first) : null;

    if (this.symmetryMode && first) {
      const axisScreenX = this.worldToScreenX(first.x);
      if (this.draftPoints.length >= 2 && Math.abs(position.x - axisScreenX) <= 10) {
        const endPt: Vec2 = { x: first.x, y: rounded.y };
        const last = this.draftPoints[this.draftPoints.length - 1];
        if (!last || distance(last, endPt) >= 0.05) {
          this.draftPoints.push(endPt);
        }
        this.closeDraftAsPanel();
        return;
      }
    }

    if (
      !this.symmetryMode &&
      firstScreen &&
      this.draftPoints.length >= 3 &&
      Math.hypot(position.x - firstScreen.x, position.y - firstScreen.y) <= 10
    ) {
      this.closeDraftAsPanel();
      return;
    }

    if (
      firstScreen &&
      this.draftPoints.length < 3 &&
      Math.hypot(position.x - firstScreen.x, position.y - firstScreen.y) <= 5
    ) {
      return;
    }

    const last = this.draftPoints[this.draftPoints.length - 1];
    if (last && distance(last, rounded) < 0.05) return;

    this.draftPoints.push(rounded);
    this.requestRender();
  }

  private closeDraftAsPanel(): void {
    const minPts = this.symmetryMode ? 2 : 3;
    if (this.draftPoints.length < minPts) return;

    const rawPoints = this.symmetryMode
      ? this.buildMirroredDraft(this.draftPoints)
      : this.draftPoints;

    const worldPoints = rawPoints
      .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y))
      .map((point) => ({ x: point.x, y: point.y }));
    if (worldPoints.length < 3) return;
    if (Math.abs(polygonArea(worldPoints)) < 0.05) return;

    if (polygonArea(worldPoints) < 0) worldPoints.reverse();

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const pt of worldPoints) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
    const cx = roundCm((minX + maxX) * 0.5);
    const cy = roundCm((minY + maxY) * 0.5);

    const halfHeightM = (maxY - minY) * 0.5 * 0.01;
    // Keep top edge cleanly below the avatar's neck/chin (<= 0.34 m)
    const placementY = Math.min(0.14, 0.34 - halfHeightM);
    const zLayer = 0.22 + (this.panels.length % 4) * 0.025;
    const panel: PatternPanel = {
      id: makeId('panel'),
      name: `Panel ${this.nextPanelNumber}`,
      points: worldPoints.map((point) => ({
        x: roundCm(point.x - cx),
        y: roundCm(point.y - cy),
      })),
      fabricId: this.fabrics[0]?.id ?? '',
      canvasOffset: { x: cx, y: cy },
      placement: {
        zone: 'front',
        position: { x: 0, y: placementY, z: zLayer },
        rotationY: 0,
        curvature: 0.18,
      },
    };

    const wasFirstPanel = this.panels.length === 0;
    this.nextPanelNumber += 1;
    this.panels.push(panel);
    this.hasData = true;
    this.selectedPanelId = panel.id;
    this.draftPoints = [];
    this.pendingSeam = null;
    this.pendingSeamB = null;
    this.hoverEdge = null;

    this.emitChange(true);
    this.callbacks.onSelectPanel(panel.id);
    if (wasFirstPanel) this.fitToView();
    this.requestRender();
  }

  private findSeamForEdgePair(
    panelAId: string,
    edgeA: number,
    panelBId: string,
    edgeB: number,
  ): number {
    return this.seams.findIndex(
      (seam) =>
        (seam.panelA === panelAId &&
          seam.edgeA === edgeA &&
          seam.panelB === panelBId &&
          seam.edgeB === edgeB) ||
        (seam.panelA === panelBId &&
          seam.edgeA === edgeB &&
          seam.panelB === panelAId &&
          seam.edgeB === edgeA),
    );
  }

  private mapPoint3D(panel: PatternPanel, pt: Vec2): { x: number; y: number; z: number } {
    const p = panel.placement;
    const xm = pt.x * 0.01;
    const ym = pt.y * 0.01;
    let x = xm;
    let z = 0;
    if (p.curvature > 0) {
      const r = Math.max(p.curvature, Math.abs(xm) / 1.2, 1e-4);
      const theta = xm / r;
      x = r * Math.sin(theta);
      z = -r * (1 - Math.cos(theta));
    }
    const cosR = Math.cos(p.rotationY);
    const sinR = Math.sin(p.rotationY);
    return {
      x: p.position.x + cosR * x - sinR * z,
      y: p.position.y + ym,
      z: p.position.z + sinR * x + cosR * z,
    };
  }

  private autoSeamReversed(
    panelA: PatternPanel,
    edgeA: number,
    panelB: PatternPanel,
    edgeB: number,
  ): boolean {
    const a0 = panelA.points[modIndex(edgeA, panelA.points.length)];
    const a1 = panelA.points[modIndex(edgeA + 1, panelA.points.length)];
    const b0 = panelB.points[modIndex(edgeB, panelB.points.length)];
    const b1 = panelB.points[modIndex(edgeB + 1, panelB.points.length)];
    if (!a0 || !a1 || !b0 || !b1) return true;
    const A0 = this.mapPoint3D(panelA, a0);
    const A1 = this.mapPoint3D(panelA, a1);
    const B0 = this.mapPoint3D(panelB, b0);
    const B1 = this.mapPoint3D(panelB, b1);
    const d3 = (u: { x: number; y: number; z: number }, v: { x: number; y: number; z: number }) =>
      Math.hypot(u.x - v.x, u.y - v.y, u.z - v.z);
    const dDirect = d3(A0, B0) + d3(A1, B1);
    const dReversed = d3(A0, B1) + d3(A1, B0);
    return dReversed <= dDirect;
  }

  private commitPendingSeams(
    panelAId: string,
    edgesA: number[],
    panelBId: string,
    edgesB: number[],
  ): void {
    const panelA = this.findPanel(panelAId);
    const panelB = this.findPanel(panelBId);
    if (!panelA || !panelB || edgesA.length === 0 || edgesB.length === 0) return;

    // Pair 1-to-1 up to the shorter list so mismatched counts never double-stitch a single edge
    const count = Math.min(edgesA.length, edgesB.length);
    for (let k = 0; k < count; k += 1) {
      const rawA = edgesA[k]!;
      const rawB = edgesB[k]!;
      const edgeA = modIndex(rawA, panelA.points.length);
      const edgeB = modIndex(rawB, panelB.points.length);
      const existingIndex = this.findSeamForEdgePair(panelAId, edgeA, panelBId, edgeB);
      if (existingIndex >= 0) {
        this.seams.splice(existingIndex, 1);
      } else {
        this.seams.push({
          id: makeId('seam'),
          panelA: panelAId,
          edgeA,
          panelB: panelBId,
          edgeB,
          reversed: this.autoSeamReversed(panelA, edgeA, panelB, edgeB),
        });
      }
    }

    this.pendingSeam = null;
    this.pendingSeamB = null;
    this.emitChange(true);
    this.requestRender();
  }

  private handleSeamClick(position: ScreenPoint, shiftKey: boolean): void {
    const hit = this.nearestEdgeAt(position.x, position.y, 12);

    if (!hit) {
      if (this.pendingSeam || this.pendingSeamB) {
        this.pendingSeam = null;
        this.pendingSeamB = null;
        this.requestRender();
      }
      return;
    }

    if (!this.pendingSeam) {
      this.pendingSeam = { panelId: hit.panelId, edges: [hit.edgeIndex] };
      this.pendingSeamB = null;
      this.requestRender();
      return;
    }

    // Clicking on Panel A
    if (this.pendingSeam.panelId === hit.panelId) {
      if (shiftKey) {
        const idx = this.pendingSeam.edges.indexOf(hit.edgeIndex);
        if (idx >= 0) {
          this.pendingSeam.edges.splice(idx, 1);
          if (this.pendingSeam.edges.length === 0) {
            this.pendingSeam = null;
            this.pendingSeamB = null;
          }
        } else {
          this.pendingSeam.edges.push(hit.edgeIndex);
        }
      } else if (
        this.pendingSeam.edges.length === 1 &&
        this.pendingSeam.edges[0] === hit.edgeIndex
      ) {
        this.pendingSeam = null;
        this.pendingSeamB = null;
      } else {
        this.pendingSeam = { panelId: hit.panelId, edges: [hit.edgeIndex] };
        this.pendingSeamB = null;
      }
      this.requestRender();
      return;
    }

    // Clicking on Panel B
    if (shiftKey) {
      if (!this.pendingSeamB || this.pendingSeamB.panelId !== hit.panelId) {
        this.pendingSeamB = { panelId: hit.panelId, edges: [hit.edgeIndex] };
      } else {
        const idx = this.pendingSeamB.edges.indexOf(hit.edgeIndex);
        if (idx >= 0) {
          this.pendingSeamB.edges.splice(idx, 1);
          if (this.pendingSeamB.edges.length === 0) this.pendingSeamB = null;
        } else {
          this.pendingSeamB.edges.push(hit.edgeIndex);
        }
      }
      this.requestRender();
      return;
    }

    // Non-shift click on Panel B commits all selected A edges to B edges (including any Shift-selected B edges)
    const edgesB =
      this.pendingSeamB && this.pendingSeamB.panelId === hit.panelId
        ? this.pendingSeamB.edges.includes(hit.edgeIndex)
          ? [...this.pendingSeamB.edges]
          : [...this.pendingSeamB.edges, hit.edgeIndex]
        : [hit.edgeIndex];

    this.commitPendingSeams(
      this.pendingSeam.panelId,
      this.pendingSeam.edges,
      hit.panelId,
      edgesB,
    );
  }

  private handlePointerMove = (event: PointerEvent): void => {
    if (this.destroyed) return;
    const position = this.eventScreenPosition(event);
    this.pointerScreen = position;

    if (this.drag.kind === 'pan') {
      const dx = position.x - this.drag.startX;
      const dy = position.y - this.drag.startY;
      if (Math.abs(dx) > 0.5 || Math.abs(dy) > 0.5) {
        this.drag.moved = true;
        this.userAdjustedView = true;
      }
      this.panX = this.drag.panX + dx;
      this.panY = this.drag.panY + dy;
      this.requestRender();
      return;
    }

    if (this.drag.kind === 'vertex') {
      const panel = this.findPanel(this.drag.panelId);
      const point = panel?.points[this.drag.pointIndex];
      if (panel && point) {
        const world = this.screenToWorld(position.x, position.y);
        point.x = world.x - this.drag.grabDX - panel.canvasOffset.x;
        point.y = world.y - this.drag.grabDY - panel.canvasOffset.y;
        if (this.drag.mirrorPointIndex !== null) {
          const mirror = panel.points[this.drag.mirrorPointIndex];
          if (mirror) {
            mirror.x = 2 * this.drag.symmetryAxisX - point.x;
            mirror.y = point.y;
          }
        }
        this.drag.moved = true;
        this.requestRender();
      }
      return;
    }

    if (this.drag.kind === 'handle') {
      const panel = this.findPanel(this.drag.panelId);
      const point = panel?.points[this.drag.pointIndex];
      if (panel && point) {
        const world = this.screenToWorld(position.x, position.y);
        const handleWorld = {
          x: world.x - this.drag.grabDX,
          y: world.y - this.drag.grabDY,
        };
        const pointWorld = this.worldOfPoint(panel, point);
        const handle = {
          x: handleWorld.x - pointWorld.x,
          y: handleWorld.y - pointWorld.y,
        };
        if (this.drag.which === 'in') {
          point.inHandle = handle;
        } else {
          point.outHandle = handle;
        }
        if (this.drag.mirrorPointIndex !== null) {
          const mirror = panel.points[this.drag.mirrorPointIndex];
          if (mirror) {
            const mirroredHandle = { x: -handle.x, y: handle.y };
            if (this.drag.which === 'in') {
              mirror.outHandle = mirroredHandle;
            } else {
              mirror.inHandle = mirroredHandle;
            }
          }
        }
        this.drag.moved = true;
        this.requestRender();
      }
      return;
    }

    if (this.drag.kind === 'panel') {
      const panel = this.findPanel(this.drag.panelId);
      if (panel) {
        const world = this.screenToWorld(position.x, position.y);
        panel.canvasOffset = {
          x: this.drag.startOffset.x + (world.x - this.drag.startWorld.x),
          y: this.drag.startOffset.y + (world.y - this.drag.startWorld.y),
        };
        this.drag.moved = true;
        this.requestRender();
      }
      return;
    }

    this.hoverEdge =
      this.tool === 'seam'
        ? this.nearestEdgeAt(position.x, position.y, EDGE_HIT_RADIUS + 1)
        : null;
    this.updateCursor(position);
    this.requestRender();
  };

  private updateCursor(position: ScreenPoint): void {
    if (this.tool !== 'select') {
      this.canvas.style.cursor = 'crosshair';
      return;
    }
    const selected = this.getSelectedPanel();
    if (selected) {
      if (this.hitHandle(selected, position.x, position.y)) {
        this.canvas.style.cursor = 'grab';
        return;
      }
      if (this.hitVertex(selected, position.x, position.y) !== null) {
        this.canvas.style.cursor = 'pointer';
        return;
      }
    }
    if (this.hitEdgeLabel(position.x, position.y)) {
      this.canvas.style.cursor = 'text';
      return;
    }
    const panel = this.hitPanelAt(position.x, position.y);
    if (panel) {
      this.canvas.style.cursor = panel.id === this.selectedPanelId ? 'move' : 'pointer';
      return;
    }
    this.canvas.style.cursor = 'default';
  }

  private handlePointerUp = (event: PointerEvent): void => {
    if (this.activePointerId !== null && event.pointerId !== this.activePointerId) {
      return;
    }
    const position = this.eventScreenPosition(event);
    this.pointerScreen = position;
    this.finishDrag();
    this.hoverEdge =
      this.tool === 'seam'
        ? this.nearestEdgeAt(position.x, position.y, EDGE_HIT_RADIUS + 1)
        : null;
    this.updateCursor(position);
    this.requestRender();
  };

  private handlePointerCancel = (event: PointerEvent): void => {
    if (this.activePointerId !== null && event.pointerId !== this.activePointerId) {
      return;
    }
    this.finishDrag();
    this.requestRender();
  };

  private finishDrag(): void {
    const drag = this.drag;
    this.drag = { kind: 'none' };

    if (this.activePointerId !== null) {
      try {
        this.canvas.releasePointerCapture(this.activePointerId);
      } catch {
        // The pointer may already be released.
      }
      this.activePointerId = null;
    }

    if (drag.kind === 'vertex' || drag.kind === 'handle') {
      if (drag.moved) this.emitChange(true);
    } else if (drag.kind === 'panel') {
      if (drag.moved) this.emitChange(false);
    }
  }

  private handlePointerLeave = (): void => {
    if (this.drag.kind !== 'none') return;
    this.pointerScreen = null;
    this.hoverEdge = null;
    this.canvas.style.cursor = this.tool === 'select' ? 'default' : 'crosshair';
    this.requestRender();
  };

  private handleWheel = (event: WheelEvent): void => {
    if (this.destroyed) return;
    event.preventDefault();
    const position = this.eventScreenPosition(event);
    const delta =
      event.deltaMode === 1
        ? event.deltaY * 16
        : event.deltaMode === 2
          ? event.deltaY * 400
          : event.deltaY;
    const factor = Math.exp(-delta * 0.0015);
    this.zoomAt(position.x, position.y, factor);
    this.pointerScreen = position;
    this.requestRender();
  };

  private zoomAt(screenX: number, screenY: number, factor: number): void {
    const worldX = this.screenToWorldX(screenX);
    const worldY = this.screenToWorldY(screenY);
    this.scale = clamp(this.scale * factor, 0.35, 120);
    this.panX = screenX - worldX * this.scale;
    this.panY = screenY + worldY * this.scale;
    this.userAdjustedView = true;
  }

  private handleDoubleClick = (event: MouseEvent): void => {
    if (this.destroyed || this.tool !== 'select') return;
    event.preventDefault();
    const position = this.eventScreenPosition(event);

    // Double-clicking a vertex toggles smooth Bezier curve handles <-> sharp corner
    const selected = this.getSelectedPanel();
    if (selected) {
      const vertexIndex = this.hitVertex(selected, position.x, position.y);
      if (vertexIndex !== null) {
        const mirrorIdx = this.symmetryMode
          ? this.findMirrorPointIndex(selected, vertexIndex)
          : null;
        this.togglePointCurve(selected, vertexIndex);
        if (mirrorIdx !== null) {
          this.togglePointCurve(selected, mirrorIdx);
        }
        this.selectedPointIndex = vertexIndex;
        this.emitChange(true);
        this.requestRender();
        return;
      }
    }

    const hit = this.nearestEdgeAt(position.x, position.y, 12);
    if (!hit) return;
    const panel = this.findPanel(hit.panelId);
    if (!panel) return;

    const mirrorEdge = this.symmetryMode
      ? this.findMirrorEdgeIndex(panel, hit.edgeIndex)
      : null;

    const inserted = this.insertPointOnEdge(panel, hit.edgeIndex, hit.t);
    if (!inserted) return;

    if (mirrorEdge !== null && mirrorEdge !== hit.edgeIndex) {
      const adjustedMirrorEdge = mirrorEdge > hit.edgeIndex ? mirrorEdge + 1 : mirrorEdge;
      this.insertPointOnEdge(panel, adjustedMirrorEdge, 1 - hit.t);
    }

    const needsSelect = panel.id !== this.selectedPanelId;
    if (needsSelect) {
      this.selectedPanelId = panel.id;
    }
    this.selectedPointIndex = hit.edgeIndex + 1;
    this.emitChange(true);
    if (needsSelect) {
      this.callbacks.onSelectPanel(panel.id);
    }
    this.requestRender();
  };

  private deletePointWithSymmetry(panel: PatternPanel, pointIndex: number): boolean {
    const mirrorIdx = this.symmetryMode
      ? this.findMirrorPointIndex(panel, pointIndex)
      : null;
    if (mirrorIdx !== null && mirrorIdx !== pointIndex && panel.points.length > 4) {
      const hi = Math.max(pointIndex, mirrorIdx);
      const lo = Math.min(pointIndex, mirrorIdx);
      const okHi = this.deletePoint(panel, hi);
      const okLo = this.deletePoint(panel, lo);
      return okHi || okLo;
    }
    return this.deletePoint(panel, pointIndex);
  }

  private handleContextMenu = (event: MouseEvent): void => {
    if (this.destroyed || this.tool !== 'select') return;
    event.preventDefault();
    const position = this.eventScreenPosition(event);

    // Right-click a vertex on the selected panel to delete it (if > 3 points)
    const selected = this.getSelectedPanel();
    if (selected) {
      const vertexIndex = this.hitVertex(selected, position.x, position.y);
      if (vertexIndex !== null) {
        if (this.deletePointWithSymmetry(selected, vertexIndex)) {
          this.selectedPointIndex = null;
          this.emitChange(true);
          this.requestRender();
        }
        return;
      }
    }

    // Right-click an edge to curve / straighten that edge
    const hit = this.nearestEdgeAt(position.x, position.y, 12);
    if (!hit) return;
    const panel = this.findPanel(hit.panelId);
    if (!panel) return;
    const mirrorEdge = this.symmetryMode
      ? this.findMirrorEdgeIndex(panel, hit.edgeIndex)
      : null;
    this.toggleEdgeCurve(panel, hit.edgeIndex);
    if (mirrorEdge !== null && mirrorEdge !== hit.edgeIndex) {
      this.toggleEdgeCurve(panel, mirrorEdge);
    }
    const needsSelect = panel.id !== this.selectedPanelId;
    if (needsSelect) this.selectedPanelId = panel.id;
    this.emitChange(true);
    if (needsSelect) this.callbacks.onSelectPanel(panel.id);
    this.requestRender();
  };

  private togglePointCurve(panel: PatternPanel, pointIndex: number): void {
    const count = panel.points.length;
    if (count < 3) return;
    const curr = panel.points[pointIndex];
    const prev = panel.points[modIndex(pointIndex - 1, count)];
    const next = panel.points[modIndex(pointIndex + 1, count)];
    if (!curr || !prev || !next) return;

    if (curr.inHandle || curr.outHandle) {
      delete curr.inHandle;
      delete curr.outHandle;
      return;
    }

    let tx = next.x - prev.x;
    let ty = next.y - prev.y;
    const tlen = Math.hypot(tx, ty);
    if (tlen < 1e-4) return;
    tx /= tlen;
    ty /= tlen;

    const dIn = Math.hypot(curr.x - prev.x, curr.y - prev.y) * 0.28;
    const dOut = Math.hypot(next.x - curr.x, next.y - curr.y) * 0.28;
    curr.inHandle = { x: roundCm(-tx * dIn), y: roundCm(-ty * dIn) };
    curr.outHandle = { x: roundCm(tx * dOut), y: roundCm(ty * dOut) };
  }

  private toggleEdgeCurve(panel: PatternPanel, edgeIndex: number): void {
    const count = panel.points.length;
    if (count < 3) return;
    const a = panel.points[modIndex(edgeIndex, count)];
    const b = panel.points[modIndex(edgeIndex + 1, count)];
    if (!a || !b) return;

    if (a.outHandle || b.inHandle) {
      delete a.outHandle;
      delete b.inHandle;
      return;
    }

    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const len = Math.hypot(dx, dy);
    if (len < 1e-4) return;
    // Outward normal for CCW polygon is (dy, -dx) / len
    const nx = dy / len;
    const ny = -dx / len;
    const bow = len * 0.16;
    a.outHandle = { x: roundCm(dx / 3 + nx * bow), y: roundCm(dy / 3 + ny * bow) };
    b.inHandle = { x: roundCm(-dx / 3 + nx * bow), y: roundCm(-dy / 3 + ny * bow) };
  }

  private deletePoint(panel: PatternPanel, pointIndex: number): boolean {
    if (panel.points.length <= 3) return false;
    if (pointIndex < 0 || pointIndex >= panel.points.length) return false;
    panel.points.splice(pointIndex, 1);

    // Update seams: remove seams attached to the removed edges, shift higher edge indices down
    this.seams = this.seams.filter((seam) => {
      if (seam.panelA === panel.id) {
        if (seam.edgeA === pointIndex) return false;
        if (seam.edgeA > pointIndex) seam.edgeA -= 1;
      }
      if (seam.panelB === panel.id) {
        if (seam.edgeB === pointIndex) return false;
        if (seam.edgeB > pointIndex) seam.edgeB -= 1;
      }
      return true;
    });
    if (this.pendingSeam && this.pendingSeam.panelId === panel.id) {
      this.pendingSeam = null;
    }
    return true;
  }

  private insertPointOnEdge(
    panel: PatternPanel,
    edgeIndex: number,
    t: number,
  ): boolean {
    const count = panel.points.length;
    if (count < 2) return false;
    const clampedT = clamp(t, 0.001, 0.999);
    const segment = this.segment(panel, edgeIndex);
    const a = panel.points[modIndex(edgeIndex, count)];
    const b = panel.points[modIndex(edgeIndex + 1, count)];
    if (!a || !b) return false;

    const split = cubicPoint(segment, clampedT);
    const newPoint: PatternPoint = {
      x: split.x - panel.canvasOffset.x,
      y: split.y - panel.canvasOffset.y,
    };

    if (segment.curved) {
      const q0 = lerpVec(segment.p0, segment.p1, clampedT);
      const q1 = lerpVec(segment.p1, segment.p2, clampedT);
      const q2 = lerpVec(segment.p2, segment.p3, clampedT);
      const r0 = lerpVec(q0, q1, clampedT);
      const r1 = lerpVec(q1, q2, clampedT);
      const middle = lerpVec(r0, r1, clampedT);

      newPoint.x = middle.x - panel.canvasOffset.x;
      newPoint.y = middle.y - panel.canvasOffset.y;
      a.outHandle = {
        x: q0.x - segment.p0.x,
        y: q0.y - segment.p0.y,
      };
      b.inHandle = {
        x: q2.x - segment.p3.x,
        y: q2.y - segment.p3.y,
      };
      newPoint.inHandle = {
        x: r0.x - middle.x,
        y: r0.y - middle.y,
      };
      newPoint.outHandle = {
        x: r1.x - middle.x,
        y: r1.y - middle.y,
      };
    }

    const insertAt = edgeIndex + 1;
    panel.points.splice(insertAt, 0, newPoint);

    for (const seam of this.seams) {
      if (seam.panelA === panel.id && seam.edgeA >= insertAt) seam.edgeA += 1;
      if (seam.panelB === panel.id && seam.edgeB >= insertAt) seam.edgeB += 1;
    }
    if (panel.pinnedEdges) {
      panel.pinnedEdges = panel.pinnedEdges.map((edge) =>
        edge >= insertAt ? edge + 1 : edge,
      );
    }
    if (this.pendingSeam && this.pendingSeam.panelId === panel.id) {
      this.pendingSeam = null;
    }
    return true;
  }

  private handleKeyDown = (event: KeyboardEvent): void => {
    if (this.destroyed || document.activeElement !== this.canvas) return;

    if (event.key === 'Escape') {
      if (this.draftPoints.length > 0) {
        this.draftPoints = [];
      } else if (this.pendingSeam || this.pendingSeamB) {
        this.pendingSeam = null;
        this.pendingSeamB = null;
      } else if (this.selectedPanelId !== null) {
        this.selectPanel(null);
      }
      this.hoverEdge = null;
      event.preventDefault();
      this.requestRender();
      return;
    }

    if (event.key === 'Backspace' || event.key === 'Delete') {
      if (this.tool === 'draw' && this.draftPoints.length > 0) {
        event.preventDefault();
        this.undoDraftPoint();
        return;
      }
      if (this.tool === 'select' && this.selectedPointIndex !== null) {
        const panel = this.getSelectedPanel();
        if (panel && this.deletePointWithSymmetry(panel, this.selectedPointIndex)) {
          event.preventDefault();
          this.selectedPointIndex = null;
          this.emitChange(true);
          this.requestRender();
          return;
        }
      }
    }

    if (event.key === 'Enter' && this.tool === 'seam' && this.pendingSeam && this.pendingSeamB) {
      event.preventDefault();
      this.commitPendingSeams(
        this.pendingSeam.panelId,
        this.pendingSeam.edges,
        this.pendingSeamB.panelId,
        this.pendingSeamB.edges,
      );
      return;
    }

    if (event.key === 'Enter' && this.tool === 'draw') {
      event.preventDefault();
      if (this.draftPoints.length >= (this.symmetryMode ? 2 : 3)) this.closeDraftAsPanel();
      return;
    }
  };

  /* ------------------------------------------------------------------------ */
  /*  Small rendering helpers                                                 */
  /* ------------------------------------------------------------------------ */

  private uiFont(size: number, weight: number | string = 400): string {
    return `${weight} ${size}px ${FONT_STACK}`;
  }

  private formatRulerLabel(value: number, step: number): string {
    const decimals = step < 1 ? 1 : 0;
    const rounded = Math.abs(value) < 1e-9 ? 0 : value;
    const text = rounded.toFixed(decimals);
    return decimals === 0 ? text : text.replace(/\.0$/, '');
  }

  private fabricRgb(panel: PatternPanel): [number, number, number] {
    const fabric = this.fabricsById.get(panel.fabricId);
    const color = fabric ? fabric.color : DEFAULT_FABRIC_COLOR;
    return [
      Math.round(clamp(color[0], 0, 1) * 255),
      Math.round(clamp(color[1], 0, 1) * 255),
      Math.round(clamp(color[2], 0, 1) * 255),
    ];
  }

  private selectPanel(panelId: string | null): void {
    if (this.selectedPanelId === panelId) return;
    this.selectedPanelId = panelId;
    this.selectedPointIndex = null;
    this.callbacks.onSelectPanel(panelId);
    this.requestRender();
  }

  private emitChange(needsRemesh: boolean): void {
    if (this.destroyed) return;
    this.callbacks.onChange(
      this.panels.map(clonePanel),
      this.seams.map(cloneSeam),
      needsRemesh,
    );
  }
}
