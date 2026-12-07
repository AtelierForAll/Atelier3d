// Local autosave persistence for Atelier 3D garment projects.
//
// The on-disk format is a plain GarmentProject with a top-level `version`
// marker. Parsing is intentionally defensive: autosave data can be corrupted
// by quota errors, older builds or manual edits, and a malformed document must
// never crash the editor.
import type {
  AvatarMeasurements,
  FabricPreset,
  GarmentProject,
  PanelPlacement,
  PatternPanel,
  PatternPoint,
  PlacementZone,
  Seam,
  Vec2,
  Vec3,
} from '../types';

export const STORAGE_KEY = 'atelier3d.autosave.v2';

const PROJECT_VERSION = 1;

const PLACEMENT_ZONES: readonly PlacementZone[] = ['front', 'back', 'left', 'right', 'flat'];

const FABRIC_CATEGORIES: readonly FabricPreset['category'][] = ['woven', 'knit', 'sheer', 'heavy'];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asFiniteNumber(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function asNonNegativeInteger(value: unknown): number | null {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null;
}

function parseVec2(value: unknown): Vec2 | null {
  if (!isRecord(value)) return null;
  const x = asFiniteNumber(value.x);
  const y = asFiniteNumber(value.y);
  if (x === null || y === null) return null;
  return { x, y };
}

function parseVec3(value: unknown): Vec3 | null {
  if (!isRecord(value)) return null;
  const x = asFiniteNumber(value.x);
  const y = asFiniteNumber(value.y);
  const z = asFiniteNumber(value.z);
  if (x === null || y === null || z === null) return null;
  return { x, y, z };
}

function isPlacementZone(value: unknown): value is PlacementZone {
  return typeof value === 'string' && (PLACEMENT_ZONES as readonly string[]).includes(value);
}

function isFabricCategory(value: unknown): value is FabricPreset['category'] {
  return typeof value === 'string' && (FABRIC_CATEGORIES as readonly string[]).includes(value);
}

function parsePatternPoint(value: unknown): PatternPoint | null {
  if (!isRecord(value)) return null;

  const x = asFiniteNumber(value.x);
  const y = asFiniteNumber(value.y);
  if (x === null || y === null) return null;

  const point: PatternPoint = { x, y };

  if (value.outHandle !== undefined) {
    const outHandle = parseVec2(value.outHandle);
    if (!outHandle) return null;
    point.outHandle = outHandle;
  }

  if (value.inHandle !== undefined) {
    const inHandle = parseVec2(value.inHandle);
    if (!inHandle) return null;
    point.inHandle = inHandle;
  }

  return point;
}

function parsePlacement(value: unknown): PanelPlacement | null {
  if (!isRecord(value)) return null;

  const position = parseVec3(value.position);
  const rotationY = asFiniteNumber(value.rotationY);
  const curvature = asFiniteNumber(value.curvature);

  if (!position || rotationY === null || curvature === null || !isPlacementZone(value.zone)) {
    return null;
  }

  return {
    zone: value.zone,
    position,
    rotationY,
    curvature,
  };
}

function parsePanel(value: unknown): PatternPanel | null {
  if (!isRecord(value)) return null;

  const { id, name, fabricId } = value;
  if (typeof id !== 'string' || typeof name !== 'string' || typeof fabricId !== 'string') {
    return null;
  }
  if (!Array.isArray(value.points)) return null;

  const points: PatternPoint[] = [];
  for (const rawPoint of value.points) {
    const point = parsePatternPoint(rawPoint);
    if (!point) return null;
    points.push(point);
  }

  const canvasOffset = parseVec2(value.canvasOffset);
  const placement = parsePlacement(value.placement);
  if (!canvasOffset || !placement) return null;

  const panel: PatternPanel = {
    id,
    name,
    points,
    fabricId,
    canvasOffset,
    placement,
  };

  if (value.pinnedEdges !== undefined) {
    if (!Array.isArray(value.pinnedEdges)) return null;
    const pinnedEdges: number[] = [];
    for (const rawEdge of value.pinnedEdges) {
      const edge = asNonNegativeInteger(rawEdge);
      if (edge === null) return null;
      pinnedEdges.push(edge);
    }
    panel.pinnedEdges = pinnedEdges;
  }

  return panel;
}

function parseSeam(value: unknown): Seam | null {
  if (!isRecord(value)) return null;

  const { id, panelA, panelB } = value;
  if (typeof id !== 'string' || typeof panelA !== 'string' || typeof panelB !== 'string') {
    return null;
  }
  if (typeof value.reversed !== 'boolean') return null;

  const edgeA = asNonNegativeInteger(value.edgeA);
  const edgeB = asNonNegativeInteger(value.edgeB);
  if (edgeA === null || edgeB === null) return null;

  return {
    id,
    panelA,
    edgeA,
    panelB,
    edgeB,
    reversed: value.reversed,
  };
}

function parseFabric(value: unknown): FabricPreset | null {
  if (!isRecord(value)) return null;

  const { id, name, description } = value;
  if (typeof id !== 'string' || typeof name !== 'string' || typeof description !== 'string') {
    return null;
  }
  if (!isFabricCategory(value.category)) return null;

  const density = asFiniteNumber(value.density);
  const triKe = asFiniteNumber(value.triKe);
  const triKa = asFiniteNumber(value.triKa);
  const edgeKe = asFiniteNumber(value.edgeKe);
  const friction = asFiniteNumber(value.friction);
  const sheen = asFiniteNumber(value.sheen);
  const roughness = asFiniteNumber(value.roughness);
  const weaveScale = asFiniteNumber(value.weaveScale);

  if (
    density === null ||
    triKe === null ||
    triKa === null ||
    edgeKe === null ||
    friction === null ||
    sheen === null ||
    roughness === null ||
    weaveScale === null
  ) {
    return null;
  }

  if (!Array.isArray(value.color) || value.color.length !== 3) return null;
  const [r, g, b] = value.color;
  const red = asFiniteNumber(r);
  const green = asFiniteNumber(g);
  const blue = asFiniteNumber(b);
  if (red === null || green === null || blue === null) return null;

  const fabric: FabricPreset = {
    id,
    name,
    category: value.category,
    description,
    density,
    triKe,
    triKa,
    edgeKe,
    friction,
    color: [red, green, blue],
    sheen,
    roughness,
    weaveScale,
  };

  if (value.textureUrl !== undefined) {
    if (typeof value.textureUrl !== 'string') return null;
    fabric.textureUrl = value.textureUrl;
  }

  return fabric;
}

function parseMeasurements(value: unknown): AvatarMeasurements | null {
  if (!isRecord(value)) return null;

  const bustCm = asFiniteNumber(value.bustCm);
  const waistCm = asFiniteNumber(value.waistCm);
  const hipCm = asFiniteNumber(value.hipCm);
  const heightCm = asFiniteNumber(value.heightCm);

  if (bustCm === null || waistCm === null || hipCm === null || heightCm === null) {
    return null;
  }

  return { bustCm, waistCm, hipCm, heightCm };
}

function parseProject(value: unknown): GarmentProject | null {
  if (!isRecord(value)) return null;

  // Reject documents written by a future/incompatible format. A missing
  // version is tolerated so hand-authored fixtures remain loadable.
  if (value.version !== undefined && value.version !== PROJECT_VERSION) return null;

  // Support both the flat format written by serializeProject and the nested
  // { version, project } envelope used by some early builds.
  const source = isRecord(value.project) ? value.project : value;

  if (typeof source.name !== 'string') return null;
  if (!Array.isArray(source.panels)) return null;
  if (!Array.isArray(source.seams)) return null;
  if (!Array.isArray(source.fabrics)) return null;

  const panels: PatternPanel[] = [];
  for (const rawPanel of source.panels) {
    const panel = parsePanel(rawPanel);
    if (!panel) return null;
    panels.push(panel);
  }

  const seams: Seam[] = [];
  for (const rawSeam of source.seams) {
    const seam = parseSeam(rawSeam);
    if (!seam) return null;
    seams.push(seam);
  }

  const fabrics: FabricPreset[] = [];
  for (const rawFabric of source.fabrics) {
    const fabric = parseFabric(rawFabric);
    if (!fabric) return null;
    fabrics.push(fabric);
  }

  let selectedPanelId: string | null = null;
  if (source.selectedPanelId !== undefined && source.selectedPanelId !== null) {
    if (typeof source.selectedPanelId !== 'string') return null;
    selectedPanelId = source.selectedPanelId;
  }

  const project: GarmentProject = {
    name: source.name,
    panels,
    seams,
    fabrics,
    selectedPanelId,
  };

  if (source.avatarGender !== undefined) {
    if (source.avatarGender !== 'female' && source.avatarGender !== 'male') return null;
    project.avatarGender = source.avatarGender;
  }

  if (source.measurements !== undefined) {
    const measurements = parseMeasurements(source.measurements);
    if (!measurements) return null;
    project.measurements = measurements;
  }

  return project;
}

/**
 * Serialize a project to the pretty-printed autosave format.
 * The document is a plain GarmentProject plus a top-level `version` marker.
 */
export function serializeProject(project: GarmentProject): string {
  return JSON.stringify({ ...project, version: PROJECT_VERSION }, null, 2);
}

/**
 * Parse and validate an autosave document.
 *
 * Returns `null` for invalid JSON, unknown versions or any schema mismatch so
 * callers can fall back to a fresh project without a try/catch of their own.
 */
export function parseProjectJson(jsonText: string): GarmentProject | null {
  if (typeof jsonText !== 'string' || jsonText.trim().length === 0) return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    return null;
  }

  try {
    return parseProject(parsed);
  } catch {
    return null;
  }
}

function getLocalStorage(): Storage | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    return localStorage;
  } catch {
    // Accessing localStorage can throw in sandboxed iframes / privacy modes.
    return null;
  }
}

/** Persist an autosave snapshot. Never throws (quota, private mode, SSR). */
export function saveAutosave(project: GarmentProject): void {
  try {
    const storage = getLocalStorage();
    if (!storage) return;
    storage.setItem(STORAGE_KEY, serializeProject(project));
  } catch {
    // Autosave is best-effort; the editor continues with in-memory state.
  }
}

/** Load the latest autosave snapshot, or `null` when absent/corrupt. */
export function loadAutosave(): GarmentProject | null {
  try {
    const storage = getLocalStorage();
    if (!storage) return null;
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return null;
    return parseProjectJson(raw);
  } catch {
    return null;
  }
}

/** Remove the autosave snapshot. Never throws. */
export function clearAutosave(): void {
  try {
    const storage = getLocalStorage();
    if (!storage) return;
    storage.removeItem(STORAGE_KEY);
  } catch {
    // Nothing useful to do if storage is unavailable.
  }
}
