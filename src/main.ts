// Atelier 3D — Multi-tab studio wiring 2D Pattern Editor, Avatar Measurements, Fabric Inspector,
// Dropdown Menus, Project Storage, and 3D WebGPU NeDO Solver
import type { AvatarMeasurements, FabricPreset, GarmentProject, PatternPanel, PlacementZone } from './types';
import { createBodiceALineDress, createSimpleTop } from './pattern/presets';
import { exportPanelsToSvg, importSvgToPanels } from './pattern/svgIO';
import { exportPanelsToDxf, importDxfToPanels } from './pattern/dxfIO';
import { exportPanelsToPdf, planPdfTiles, type PaperFormat } from './pattern/pdfExport';
import { buildGarmentMesh } from './pattern/triangulate';
import { DEFAULT_FABRICS } from './fabric/presets';
import { FabricPanel } from './ui/FabricPanel';
import { AvatarPanel } from './ui/AvatarPanel';
import { PatternEditor2D, type EditorTool } from './ui/PatternEditor2D';
import { getDefaultMeasurements, measurementScales, type AvatarGender } from './sim/avatar';
import { loadAvatar, type LoadedAvatar } from './sim/avatarLoader';
import { computeSkinMatrices, evaluateSkeletalClip } from './sim/skeleton';
import { NedoSolver, type NedoShaderBundle } from './sim/NedoSolver';
import { Viewport3D } from './sim/Viewport3D';
import type { FigureFinishId, StudioSceneId } from './sim/studioScenes';
import { loadAutosave, parseProjectJson, saveAutosave, serializeProject } from './project/storage';

interface GarmentTab {
  id: string;
  project: GarmentProject;
  undoStack: string[];
  redoStack: string[];
}

const MAX_UNDO_HISTORY = 60;

function snapshotPatternState(project: GarmentProject): string {
  return JSON.stringify({
    panels: project.panels,
    seams: project.seams,
    selectedPanelId: project.selectedPanelId,
  });
}

function applyPatternSnapshot(project: GarmentProject, snap: string): void {
  const parsed = JSON.parse(snap) as {
    panels: PatternPanel[];
    seams: GarmentProject['seams'];
    selectedPanelId: string | null;
  };
  project.panels = parsed.panels;
  project.seams = parsed.seams;
  project.selectedPanelId = parsed.selectedPanelId;
}

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url} (${res.status})`);
  return res.text();
}

function downloadText(filename: string, content: string, mime = 'image/svg+xml'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function cloneDefaultFabrics(): FabricPreset[] {
  return DEFAULT_FABRICS.map((f) => ({
    ...f,
    color: [...f.color] as [number, number, number],
  }));
}

function normalizePanelFabrics(panels: PatternPanel[], fabrics: FabricPreset[]): void {
  const valid = new Set(fabrics.map((f) => f.id));
  const fallback = fabrics[0]?.id ?? 'cotton-poplin';
  for (const p of panels) {
    if (!valid.has(p.fabricId)) p.fabricId = fallback;
  }
}

function createPresetProject(kind: 'dress' | 'top' | 'blank'): GarmentProject {
  const fabrics = cloneDefaultFabrics();
  if (kind === 'blank') {
    return {
      name: 'Untitled Pattern',
      panels: [],
      seams: [],
      fabrics,
      selectedPanelId: null,
      avatarGender: 'female',
      measurements: getDefaultMeasurements('female'),
    };
  }
  const preset = kind === 'top' ? createSimpleTop() : createBodiceALineDress();
  for (const p of preset.panels) p.fabricId = 'cotton-poplin';
  return {
    name: kind === 'top' ? 'Classic Top' : 'Bodice + A-Line Dress',
    panels: preset.panels,
    seams: preset.seams,
    fabrics,
    selectedPanelId: preset.panels[0]?.id ?? null,
    avatarGender: 'female',
    measurements: getDefaultMeasurements('female'),
  };
}

async function main(): Promise<void> {
  const statsEl = document.getElementById('stats-3d')!;
  const gpuErrEl = document.getElementById('gpu-error') as HTMLElement;
  const canvas3d = document.getElementById('viewport-3d') as HTMLCanvasElement;
  const editorHost = document.getElementById('pattern-editor-host')!;
  const avatarHost = document.getElementById('avatar-panel-host')!;
  const fabricHost = document.getElementById('fabric-panel-host')!;
  const tabsListEl = document.getElementById('tabs-list')!;
  const hint2d = document.getElementById('hint-2d')!;

  const showError = (msg: string) => {
    gpuErrEl.hidden = false;
    gpuErrEl.textContent = msg;
  };

  // Dropdown menu wiring (click trigger to toggle, click item or outside to close)
  const dropdowns = Array.from(document.querySelectorAll<HTMLElement>('.dropdown'));
  const closeMenus = () => dropdowns.forEach((d) => d.classList.remove('open'));
  for (const dd of dropdowns) {
    const trigger = dd.querySelector<HTMLButtonElement>('.menu-trigger');
    trigger?.addEventListener('click', (e) => {
      e.stopPropagation();
      const wasOpen = dd.classList.contains('open');
      closeMenus();
      if (!wasOpen) dd.classList.add('open');
    });
    dd.querySelector('.dropdown-menu')?.addEventListener('click', (e) => {
      e.stopPropagation();
    });
  }
  window.addEventListener('click', closeMenus);
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeMenus();
  });

  // Initialize first tab (restore autosave if present)
  let nextTabNum = 1;
  const makeTabId = () => `tab-${nextTabNum++}`;
  const saved = loadAutosave();
  let initialProject: GarmentProject;
  if (saved && saved.fabrics.length > 0) {
    normalizePanelFabrics(saved.panels, saved.fabrics);
    initialProject = saved;
  } else {
    initialProject = createPresetProject('dress');
  }

  const tabs: GarmentTab[] = [
    { id: makeTabId(), project: initialProject, undoStack: [], redoStack: [] },
  ];
  let activeTabId = tabs[0]!.id;

  const getActiveTab = (): GarmentTab => {
    return tabs.find((t) => t.id === activeTabId) ?? tabs[0]!;
  };

  const getProject = (): GarmentProject => getActiveTab().project;

  function pushUndoState(): void {
    const tab = getActiveTab();
    const snap = snapshotPatternState(tab.project);
    if (tab.undoStack[tab.undoStack.length - 1] === snap) return;
    tab.undoStack.push(snap);
    if (tab.undoStack.length > MAX_UNDO_HISTORY) tab.undoStack.shift();
    tab.redoStack.length = 0;
  }

  let avatarGender: AvatarGender = initialProject.avatarGender ?? 'female';
  const measurementsByGender: Record<AvatarGender, AvatarMeasurements> = {
    female: getDefaultMeasurements('female'),
    male: getDefaultMeasurements('male'),
  };
  if (initialProject.measurements) {
    measurementsByGender[avatarGender] = { ...initialProject.measurements };
  }
  let measurements: AvatarMeasurements = measurementsByGender[avatarGender];

  let device: GPUDevice | null = null;
  let shaders: NedoShaderBundle | null = null;
  let weightsF32: Float32Array | null = null;
  let avatars: Record<AvatarGender, LoadedAvatar> | null = null;
  let viewport: Viewport3D | null = null;
  let solver: NedoSolver | null = null;
  let simPaused = false;
  let simStepsSinceReset = 0;

  const qualityConfig = {
    fast: { edgeCm: 3.0, iters: 16 },
    studio: { edgeCm: 2.2, iters: 24 },
    high: { edgeCm: 1.8, iters: 28 },
  } as const;
  let meshEdgeCm = 2.2;
  let nedoIters = 24;

  const base = import.meta.env.BASE_URL;

  if (!navigator.gpu) {
    statsEl.textContent = 'WebGPU unavailable';
    showError('WebGPU is not supported in this browser. Open Atelier 3D in Chrome 113+, Edge, or Safari 18+.');
  } else {
    try {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('No WebGPU adapter available');
      device = await adapter.requestDevice();
      device.addEventListener('uncapturederror', (e) => {
        console.error('WebGPU error:', e.error);
        showError(`WebGPU error: ${e.error?.message ?? String(e.error)}`);
      });

      const q = '?v=0.3.2';
      const [weightsBuf, physics, common, reduce, encode, update, scale, apply, renderCode, femaleAv, maleAv] = await Promise.all([
        fetch(`${base}weights.bin${q}`).then((r) => r.arrayBuffer()),
        fetchText(`${base}shaders/physics.wgsl${q}`),
        fetchText(`${base}shaders/nedo_common.wgsl${q}`),
        fetchText(`${base}shaders/nedo_reduce.wgsl${q}`),
        fetchText(`${base}shaders/nedo_encode.wgsl${q}`),
        fetchText(`${base}shaders/nedo_update.wgsl${q}`),
        fetchText(`${base}shaders/nedo_scale.wgsl${q}`),
        fetchText(`${base}shaders/nedo_apply.wgsl${q}`),
        fetchText(`${base}shaders/render.wgsl${q}`),
        loadAvatar(base, 'female'),
        loadAvatar(base, 'male'),
      ]);

      weightsF32 = new Float32Array(weightsBuf);
      shaders = { physics, common, reduce, encode, update, scale, apply };
      avatars = { female: femaleAv, male: maleAv };
      viewport = new Viewport3D(device, canvas3d, renderCode);
      viewport.setLoadedAvatarMeshes({ female: femaleAv.mesh, male: maleAv.mesh });
      viewport.rebuildAvatarMesh(avatarGender, measurements);
      viewport.onPanelSelect = (panelIndex) => {
        const project = getProject();
        const panel = project.panels[panelIndex];
        if (panel && project.selectedPanelId !== panel.id) {
          project.selectedPanelId = panel.id;
          syncUI();
        }
      };
      viewport.onPanelArrangeCommit = (panelIndex, dx, dy, dz) => {
        const project = getProject();
        const panel = project.panels[panelIndex];
        if (!panel) return;
        pushUndoState();
        panel.placement = {
          ...panel.placement,
          position: {
            x: Math.round((panel.placement.position.x + dx) * 1000) / 1000,
            y: Math.round((panel.placement.position.y + dy) * 1000) / 1000,
            z: Math.round((panel.placement.position.z + dz) * 1000) / 1000,
          },
        };
        scheduleAutosave();
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      statsEl.textContent = 'WebGPU init failed';
      showError(msg);
    }
  }

  let remeshTimer: number | null = null;
  let autosaveTimer: number | null = null;

  function scheduleAutosave(): void {
    if (autosaveTimer !== null) window.clearTimeout(autosaveTimer);
    autosaveTimer = window.setTimeout(() => {
      autosaveTimer = null;
      const proj = getProject();
      proj.avatarGender = avatarGender;
      proj.measurements = measurements;
      saveAutosave(proj);
    }, 350);
  }

  function currentBodyScales(): [number, number, number, number] {
    const s = measurementScales(avatarGender, measurements);
    return [s.bust, s.waist, s.hip, s.height];
  }

  // Keep the studio floor aligned with the (scaled) avatar feet whenever the
  // avatar gender or body measurements change.
  function syncStudioFloor(): void {
    if (!viewport || !avatars) return;
    const av = avatars[avatarGender];
    viewport.floorY = av.mesh.floorY * currentBodyScales()[3];
  }

  const simToggleBtn = document.getElementById('btn-sim-toggle')!;
  const arrangeBtn = document.getElementById('btn-sim-arrange')!;
  function setSimPaused(paused: boolean): void {
    simPaused = paused;
    simToggleBtn.textContent = simPaused ? 'Simulate' : 'Pause';
    if (viewport) viewport.arrangeMode = simPaused;
    arrangeBtn.classList.toggle('active', simPaused);
  }

  function rebuildSimulation(opts: { startSim?: boolean; forcePause?: boolean } = {}): void {
    if (!device || !shaders || !weightsF32 || !viewport || !avatars) return;
    const project = getProject();
    if (project.panels.length === 0) {
      solver?.destroy();
      solver = null;
      statsEl.textContent = 'Empty pattern · Use Draw (P), Import SVG, or Import DXF';
      return;
    }
    try {
      const mesh = buildGarmentMesh(project.panels, project.seams, project.fabrics, meshEdgeCm);
      const av = avatars[avatarGender];
      solver?.destroy();
      solver = new NedoSolver(device, shaders, weightsF32, mesh, av.sdf);
      const sc = currentBodyScales();
      viewport.floorY = av.mesh.floorY * sc[3];
      const restSkin = computeSkinMatrices(av.rig, evaluateSkeletalClip('idle', 0));
      viewport.updateBoneMatrices(restSkin.skinMatrices);
      solver.updateLimbCapsules(restSkin.limbCapsules);
      solver.updateSimParams({
        dt: 1 / 140,
        animatedLimbs: false,
        bodyScales: sc,
        floorY: av.mesh.floorY * sc[3],
        invPelvis: restSkin.invPelvisMat,
      });
      viewport.bindSolver(solver);
      simStepsSinceReset = 0;
      gpuErrEl.hidden = true;

      if (opts.forcePause) {
        setSimPaused(true);
      } else if (opts.startSim) {
        setSimPaused(false);
      } else if (project.seams.length === 0) {
        // Hold unsewn / newly drawn panels floating in place until the user clicks Sew & Fit or Simulate
        setSimPaused(true);
      }
    } catch (err) {
      console.error('Mesh/Solver build failed:', err);
      showError(`Garment build error: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  function scheduleRemesh(delayMs = 120): void {
    if (remeshTimer !== null) window.clearTimeout(remeshTimer);
    remeshTimer = window.setTimeout(() => {
      remeshTimer = null;
      rebuildSimulation();
    }, delayMs);
  }

  function getActiveFabricId(): string {
    const project = getProject();
    const sel = project.panels.find((p) => p.id === project.selectedPanelId);
    return sel?.fabricId ?? project.fabrics[0]?.id ?? 'cotton-poplin';
  }

  const avatarSelect = document.getElementById('avatar-select') as HTMLSelectElement;
  const placementSelect = document.getElementById('placement-select') as HTMLSelectElement;

  function renderTabs(): void {
    tabsListEl.innerHTML = '';
    for (const tab of tabs) {
      const el = document.createElement('div');
      el.className = 'tab' + (tab.id === activeTabId ? ' active' : '');
      const label = document.createElement('span');
      label.textContent = tab.project.name;
      el.appendChild(label);

      if (tabs.length > 1) {
        const closeBtn = document.createElement('button');
        closeBtn.className = 'tab-close';
        closeBtn.textContent = '×';
        closeBtn.title = 'Close tab';
        closeBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          closeTab(tab.id);
        });
        el.appendChild(closeBtn);
      }

      el.addEventListener('click', () => {
        if (tab.id !== activeTabId) switchTab(tab.id);
      });
      tabsListEl.appendChild(el);
    }
  }

  function syncUI(): void {
    const project = getProject();
    const sel = project.panels.find((p) => p.id === project.selectedPanelId) ?? null;
    editor2d.setData(project.panels, project.seams, project.fabrics, project.selectedPanelId);
    avatarPanel.render(avatarGender, measurements);
    fabricPanel.render(project.fabrics, getActiveFabricId(), sel?.name ?? null);
    placementSelect.disabled = !sel;
    if (sel) {
      const z = sel.placement.zone;
      placementSelect.value = z === 'back' || z === 'left' || z === 'right' ? z : 'front';
    }
    renderTabs();
  }

  function switchTab(tabId: string): void {
    activeTabId = tabId;
    const proj = getProject();
    avatarGender = proj.avatarGender ?? 'female';
    measurements = proj.measurements
      ? { ...proj.measurements }
      : { ...measurementsByGender[avatarGender] };
    measurementsByGender[avatarGender] = { ...measurements };
    avatarSelect.value = viewport?.showDressForm === false ? 'hidden' : avatarGender;
    viewport?.rebuildAvatarMesh(avatarGender, measurements);
    syncStudioFloor();
    syncUI();
    scheduleAutosave();
    requestAnimationFrame(() => editor2d.fitToView());
    rebuildSimulation({ startSim: proj.seams.length > 0 });
  }

  function openNewTab(project: GarmentProject): void {
    normalizePanelFabrics(project.panels, project.fabrics);
    const tab: GarmentTab = { id: makeTabId(), project, undoStack: [], redoStack: [] };
    tabs.push(tab);
    switchTab(tab.id);
    scheduleAutosave();
  }

  function undo(): void {
    if (editor2d.undoDraftPoint()) return;
    const tab = getActiveTab();
    const prev = tab.undoStack.pop();
    if (!prev) return;
    tab.redoStack.push(snapshotPatternState(tab.project));
    applyPatternSnapshot(tab.project, prev);
    normalizePanelFabrics(tab.project.panels, tab.project.fabrics);
    syncUI();
    scheduleAutosave();
    scheduleRemesh(80);
  }

  function redo(): void {
    const tab = getActiveTab();
    const next = tab.redoStack.pop();
    if (!next) return;
    tab.undoStack.push(snapshotPatternState(tab.project));
    applyPatternSnapshot(tab.project, next);
    normalizePanelFabrics(tab.project.panels, tab.project.fabrics);
    syncUI();
    scheduleAutosave();
    scheduleRemesh(80);
  }

  function closeTab(tabId: string): void {
    if (tabs.length <= 1) return;
    const idx = tabs.findIndex((t) => t.id === tabId);
    if (idx < 0) return;
    tabs.splice(idx, 1);
    if (activeTabId === tabId) {
      const next = tabs[Math.max(0, idx - 1)]!;
      switchTab(next.id);
    } else {
      renderTabs();
      scheduleAutosave();
    }
  }

  // 2D Pattern Editor
  const editor2d = new PatternEditor2D(editorHost, {
    onSelectPanel(panelId) {
      getProject().selectedPanelId = panelId;
      syncUI();
    },
    onChange(panels, seams, needsRemesh) {
      pushUndoState();
      const project = getProject();
      project.panels = panels;
      project.seams = seams;
      normalizePanelFabrics(project.panels, project.fabrics);
      syncUI();
      scheduleAutosave();
      if (needsRemesh) scheduleRemesh(140);
    },
  });

  // Avatar Measurements Panel
  const avatarPanel = new AvatarPanel(avatarHost, {
    onChangeMeasurements(next) {
      measurements = next;
      measurementsByGender[avatarGender] = { ...next };
      getProject().measurements = next;
      viewport?.rebuildAvatarMesh(avatarGender, measurements);
      syncStudioFloor();
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
    },
    onResetMeasurements() {
      measurements = getDefaultMeasurements(avatarGender);
      measurementsByGender[avatarGender] = { ...measurements };
      getProject().measurements = measurements;
      viewport?.rebuildAvatarMesh(avatarGender, measurements);
      syncStudioFloor();
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
    },
  });

  // Fabric Inspector
  const fabricPanel = new FabricPanel(fabricHost, {
    onAssignFabric(fabricId) {
      pushUndoState();
      const project = getProject();
      const sel = project.panels.find((p) => p.id === project.selectedPanelId);
      if (sel) {
        sel.fabricId = fabricId;
      } else {
        for (const p of project.panels) p.fabricId = fabricId;
      }
      syncUI();
      scheduleAutosave();
      scheduleRemesh(60);
    },
    onUpdateFabric(updated) {
      const project = getProject();
      const idx = project.fabrics.findIndex((f) => f.id === updated.id);
      if (idx >= 0) project.fabrics[idx] = updated;
      syncUI();
      scheduleAutosave();
      scheduleRemesh(120);
    },
  });

  avatarSelect.value = avatarGender;
  syncUI();
  requestAnimationFrame(() => editor2d.fitToView());
  rebuildSimulation();

  // Tab "+" button
  document.getElementById('btn-add-tab')!.addEventListener('click', () => {
    openNewTab(createPresetProject('blank'));
  });

  // File Menu actions
  document.getElementById('mi-new-blank')!.addEventListener('click', () => {
    closeMenus();
    openNewTab(createPresetProject('blank'));
  });
  document.getElementById('mi-new-dress')!.addEventListener('click', () => {
    closeMenus();
    openNewTab(createPresetProject('dress'));
  });
  document.getElementById('mi-new-top')!.addEventListener('click', () => {
    closeMenus();
    openNewTab(createPresetProject('top'));
  });

  const svgInput = document.getElementById('svg-file-input') as HTMLInputElement;
  document.getElementById('mi-import-svg')!.addEventListener('click', () => {
    closeMenus();
    svgInput.click();
  });
  svgInput.addEventListener('change', async () => {
    const file = svgInput.files?.[0];
    if (!file) return;
    const text = await file.text();
    const imported = importSvgToPanels(text, 'cotton-poplin');
    if (imported.length > 0) {
      const cleanName = file.name.replace(/\.svg$/i, '') || 'Imported SVG';
      openNewTab({
        name: cleanName,
        panels: imported,
        seams: [],
        fabrics: cloneDefaultFabrics(),
        selectedPanelId: imported[0]!.id,
        avatarGender,
        measurements: { ...measurements },
      });
    } else {
      showError('No closed pattern shapes found in that SVG file.');
    }
    svgInput.value = '';
  });

  document.getElementById('mi-export-svg')!.addEventListener('click', () => {
    closeMenus();
    const project = getProject();
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadText(`${slug || 'pattern'}.svg`, exportPanelsToSvg(project.panels, 1.0));
  });

  const dxfInput = document.getElementById('dxf-file-input') as HTMLInputElement;
  document.getElementById('mi-import-dxf')!.addEventListener('click', () => {
    closeMenus();
    dxfInput.click();
  });
  dxfInput.addEventListener('change', async () => {
    const file = dxfInput.files?.[0];
    if (!file) return;
    const text = await file.text();
    const imported = importDxfToPanels(text, 'cotton-poplin');
    if (imported.length > 0) {
      const cleanName = file.name.replace(/\.dxf$/i, '') || 'Imported DXF';
      openNewTab({
        name: cleanName,
        panels: imported,
        seams: [],
        fabrics: cloneDefaultFabrics(),
        selectedPanelId: imported[0]!.id,
        avatarGender,
        measurements: { ...measurements },
      });
    } else {
      showError('No closed pattern shapes found in that DXF file.');
    }
    dxfInput.value = '';
  });

  document.getElementById('mi-export-dxf')!.addEventListener('click', () => {
    closeMenus();
    const project = getProject();
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadText(`${slug || 'pattern'}.dxf`, exportPanelsToDxf(project.panels, 1.0), 'application/dxf');
  });

  // 1:1 Print Export (PDF) modal
  const printModal = document.getElementById('print-modal') as HTMLElement;
  const printPaperSelect = document.getElementById('print-paper-select') as HTMLSelectElement;
  const printSaInput = document.getElementById('print-sa-input') as HTMLInputElement;
  const printSummaryEl = document.getElementById('print-summary') as HTMLElement;
  const printDownloadBtn = document.getElementById('btn-print-download') as HTMLButtonElement;

  const updatePrintSummary = () => {
    const project = getProject();
    const paper = printPaperSelect.value as PaperFormat;
    const sa = Math.max(0, Math.min(3, Number.parseFloat(printSaInput.value) || 0));
    const plan = planPdfTiles(project.panels, paper, sa);
    if (plan.totalPages === 0) {
      printSummaryEl.textContent = 'No pattern panels to print.';
      printDownloadBtn.disabled = true;
    } else {
      const grid = plan.cols === 1 && plan.rows === 1 ? 'single sheet' : `${plan.cols}×${plan.rows} tile grid`;
      printSummaryEl.textContent = `${plan.totalPages} page${plan.totalPages > 1 ? 's' : ''} (${grid}) · ${plan.patternWidthCm.toFixed(1)} × ${plan.patternHeightCm.toFixed(1)} cm`;
      printDownloadBtn.disabled = false;
    }
  };
  const closePrintModal = () => {
    printModal.hidden = true;
  };
  document.getElementById('mi-print-pdf')!.addEventListener('click', () => {
    closeMenus();
    updatePrintSummary();
    printModal.hidden = false;
  });
  printPaperSelect.addEventListener('change', updatePrintSummary);
  printSaInput.addEventListener('input', updatePrintSummary);
  document.getElementById('btn-print-close')!.addEventListener('click', closePrintModal);
  document.getElementById('btn-print-cancel')!.addEventListener('click', closePrintModal);
  printModal.addEventListener('click', (e) => {
    if (e.target === printModal) closePrintModal();
  });
  printDownloadBtn.addEventListener('click', () => {
    const project = getProject();
    const paper = printPaperSelect.value as PaperFormat;
    const sa = Math.max(0, Math.min(3, Number.parseFloat(printSaInput.value) || 0));
    const pdfBytes = exportPanelsToPdf(project.panels, {
      projectName: project.name,
      paper,
      seamAllowanceCm: sa,
    });
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    const blob = new Blob([pdfBytes.buffer as ArrayBuffer], { type: 'application/pdf' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${slug || 'pattern'}-1to1-${paper}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
    closePrintModal();
  });

  const projInput = document.getElementById('proj-file-input') as HTMLInputElement;
  document.getElementById('mi-open-proj')!.addEventListener('click', () => {
    closeMenus();
    projInput.click();
  });
  projInput.addEventListener('change', async () => {
    const file = projInput.files?.[0];
    if (!file) return;
    const parsed = parseProjectJson(await file.text());
    if (parsed) {
      openNewTab(parsed);
    } else {
      showError('Invalid .atelier.json project file.');
    }
    projInput.value = '';
  });

  document.getElementById('mi-save-proj')!.addEventListener('click', () => {
    closeMenus();
    const project = getProject();
    project.avatarGender = avatarGender;
    project.measurements = measurements;
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadText(`${slug || 'garment'}.atelier.json`, serializeProject(project), 'application/json');
  });

  document.getElementById('mi-snapshot')!.addEventListener('click', () => {
    closeMenus();
    viewport?.requestSnapshot('atelier-3d-lookbook.png');
  });

  // Pattern Menu actions
  placementSelect.addEventListener('change', () => {
    const project = getProject();
    const sel = project.panels.find((p) => p.id === project.selectedPanelId);
    if (!sel) return;
    pushUndoState();
    const zone = placementSelect.value as PlacementZone;
    const y = sel.placement.position.y;
    if (zone === 'back') {
      sel.placement = { zone: 'back', position: { x: 0, y, z: -0.22 }, rotationY: Math.PI, curvature: 0.18 };
    } else if (zone === 'left') {
      sel.placement = { zone: 'left', position: { x: 0.26, y, z: 0 }, rotationY: Math.PI / 2, curvature: 0.14 };
    } else if (zone === 'right') {
      sel.placement = { zone: 'right', position: { x: -0.26, y, z: 0 }, rotationY: -Math.PI / 2, curvature: 0.14 };
    } else {
      sel.placement = { zone: 'front', position: { x: 0, y, z: 0.22 }, rotationY: 0, curvature: 0.18 };
    }
    syncUI();
    scheduleAutosave();
    rebuildSimulation();
  });

  const symBtn = document.getElementById('btn-symmetry')!;
  const toggleSymmetry = () => {
    const next = !editor2d.isSymmetryEnabled();
    editor2d.setSymmetry(next);
    symBtn.classList.toggle('active', next);
    updateHint();
  };
  symBtn.addEventListener('click', toggleSymmetry);

  document.getElementById('mi-undo')!.addEventListener('click', () => {
    closeMenus();
    undo();
  });
  document.getElementById('mi-redo')!.addEventListener('click', () => {
    closeMenus();
    redo();
  });
  document.getElementById('mi-mirror')!.addEventListener('click', () => {
    closeMenus();
    editor2d.mirrorSelectedPanel();
  });
  document.getElementById('mi-delete-panel')!.addEventListener('click', () => {
    closeMenus();
    editor2d.deleteSelectedPanel();
  });
  document.getElementById('mi-fit2d')!.addEventListener('click', () => {
    closeMenus();
    editor2d.fitToView();
  });

  // 2D Tool segmented buttons
  let activeTool: EditorTool = 'select';
  const toolHints: Record<EditorTool, string> = {
    select: 'Drag points · Double-click point to curve · Double-click edge to add · Backspace/Right-click to delete',
    draw: 'Click to place points · Backspace to undo point · Click start or Enter to close · Esc to cancel',
    seam: 'Click Edge A then Edge B to sew · Hold Shift+Click to select multiple edges · Enter to sew',
  };
  const updateHint = () => {
    const symPrefix = editor2d.isSymmetryEnabled() ? 'Symmetry ON · ' : '';
    hint2d.textContent = symPrefix + toolHints[activeTool];
  };
  const toolGroup = document.getElementById('tool-group')!;
  const setTool = (tool: EditorTool) => {
    activeTool = tool;
    editor2d.setTool(tool);
    updateHint();
    toolGroup.querySelectorAll<HTMLButtonElement>('button[data-tool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.tool === tool);
    });
  };
  toolGroup.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-tool]');
    if (btn?.dataset.tool) setTool(btn.dataset.tool as EditorTool);
  });

  let copiedPanel: PatternPanel | null = null;
  let pasteSerial = 1;

  function copySelectedPanel(): void {
    const project = getProject();
    const sel = project.panels.find((p) => p.id === project.selectedPanelId);
    if (!sel) return;
    copiedPanel = JSON.parse(JSON.stringify(sel)) as PatternPanel;
  }

  function pastePanel(): void {
    if (!copiedPanel) return;
    const project = getProject();
    pushUndoState();
    const clone = JSON.parse(JSON.stringify(copiedPanel)) as PatternPanel;
    clone.id = `panel-copy-${Date.now()}-${pasteSerial++}`;
    clone.name = `${copiedPanel.name.replace(/\s+Copy(\s+\d+)?$/, '')} Copy`;

    let minX = Infinity;
    let maxX = -Infinity;
    for (const pt of clone.points) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
    }
    const widthCm = Number.isFinite(maxX - minX) ? Math.max(20, maxX - minX) : 40;
    clone.canvasOffset = {
      x: Math.round((clone.canvasOffset.x + widthCm + 12) * 10) / 10,
      y: clone.canvasOffset.y,
    };

    // Flip Front <-> Back automatically so duplicating a front bodice gives a ready-to-sew back panel
    if (clone.placement.zone === 'front') {
      clone.placement = {
        zone: 'back',
        position: { x: 0, y: clone.placement.position.y, z: -0.22 },
        rotationY: Math.PI,
        curvature: clone.placement.curvature || 0.18,
      };
    } else if (clone.placement.zone === 'back') {
      clone.placement = {
        zone: 'front',
        position: { x: 0, y: clone.placement.position.y, z: 0.22 },
        rotationY: 0,
        curvature: clone.placement.curvature || 0.18,
      };
    }

    // Advance clipboard offset so repeated Cmd+V pastes cleanly side-by-side
    copiedPanel = JSON.parse(JSON.stringify(clone)) as PatternPanel;

    project.panels.push(clone);
    project.selectedPanelId = clone.id;
    normalizePanelFabrics(project.panels, project.fabrics);
    syncUI();
    editor2d.fitToView();
    scheduleAutosave();
    scheduleRemesh(80);
  }

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const mod = e.metaKey || e.ctrlKey;
    if (mod && !e.altKey) {
      const k = e.key.toLowerCase();
      if (k === 'c' && !e.shiftKey) {
        if (getProject().selectedPanelId) {
          e.preventDefault();
          copySelectedPanel();
        }
        return;
      }
      if (k === 'v' && !e.shiftKey) {
        if (copiedPanel) {
          e.preventDefault();
          pastePanel();
        }
        return;
      }
      if (k === 'z' && !e.shiftKey) {
        e.preventDefault();
        undo();
        return;
      }
      if ((k === 'z' && e.shiftKey) || k === 'y') {
        e.preventDefault();
        redo();
        return;
      }
      return;
    }
    if (e.altKey) return;
    if (e.key === 'v' || e.key === 'V') setTool('select');
    else if (e.key === 'p' || e.key === 'P') setTool('draw');
    else if (e.key === 's' || e.key === 'S') setTool('seam');
    else if (e.key === 'm' || e.key === 'M') toggleSymmetry();
    else if (e.key === ' ') {
      e.preventDefault();
      setSimPaused(!simPaused);
    }
  });

  // Studio Menu controls
  avatarSelect.addEventListener('change', () => {
    closeMenus();
    if (!viewport) return;
    const val = avatarSelect.value;
    if (val === 'hidden') {
      viewport.showDressForm = false;
    } else {
      const nextGender: AvatarGender = val === 'male' ? 'male' : 'female';
      const changedGender = nextGender !== avatarGender;
      if (changedGender) {
        measurementsByGender[avatarGender] = { ...measurements };
        avatarGender = nextGender;
        measurements = { ...measurementsByGender[nextGender] };
        getProject().avatarGender = nextGender;
        getProject().measurements = measurements;
      } else {
        avatarGender = nextGender;
        getProject().avatarGender = nextGender;
      }
      viewport.rebuildAvatarMesh(avatarGender, measurements);
      viewport.showDressForm = true;
      syncStudioFloor();
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
      if (changedGender) rebuildSimulation();
    }
  });

  // Studio scene & figure finish selectors
  const sceneSelect = document.getElementById('scene-select') as HTMLSelectElement | null;
  const figureSelect = document.getElementById('figure-select') as HTMLSelectElement | null;
  sceneSelect?.addEventListener('change', () => {
    closeMenus();
    if (viewport) viewport.sceneId = sceneSelect.value as StudioSceneId;
  });
  figureSelect?.addEventListener('change', () => {
    closeMenus();
    if (viewport) viewport.figureFinish = figureSelect.value as FigureFinishId;
  });

  const meshCmInput = document.getElementById('inp-mesh-cm') as HTMLInputElement;
  const nedoItersInput = document.getElementById('inp-nedo-iters') as HTMLInputElement;

  const applyMeshCm = () => {
    const val = Number.parseFloat(meshCmInput.value);
    if (!Number.isFinite(val)) return;
    meshEdgeCm = Math.max(1.0, Math.min(5.0, Math.round(val * 10) / 10));
    meshCmInput.value = meshEdgeCm.toFixed(1);
    scheduleRemesh(180);
  };
  const applyNedoIters = () => {
    const val = Number.parseInt(nedoItersInput.value, 10);
    if (!Number.isFinite(val)) return;
    nedoIters = Math.max(2, Math.min(64, val));
    nedoItersInput.value = String(nedoIters);
  };
  meshCmInput.addEventListener('change', applyMeshCm);
  nedoItersInput.addEventListener('input', applyNedoIters);
  nedoItersInput.addEventListener('change', applyNedoIters);

  const qualitySelect = document.getElementById('quality-select') as HTMLSelectElement;
  qualitySelect.addEventListener('change', () => {
    closeMenus();
    const preset = qualityConfig[qualitySelect.value as 'fast' | 'studio' | 'high'];
    if (preset) {
      meshEdgeCm = preset.edgeCm;
      nedoIters = preset.iters;
      meshCmInput.value = meshEdgeCm.toFixed(1);
      nedoItersInput.value = String(nedoIters);
    }
    rebuildSimulation();
  });

  const grabBtn = document.getElementById('btn-grab3d')!;
  grabBtn.addEventListener('click', () => {
    if (!viewport) return;
    viewport.tool = viewport.tool === 'grab' ? 'orbit' : 'grab';
    grabBtn.classList.toggle('active', viewport.tool === 'grab');
    canvas3d.style.cursor = viewport.tool === 'grab' ? 'crosshair' : 'grab';
  });

  const heatBtn = document.getElementById('btn-heatmap')!;
  heatBtn.addEventListener('click', () => {
    if (!viewport) return;
    viewport.heatmapMode = !viewport.heatmapMode;
    heatBtn.classList.toggle('active', viewport.heatmapMode);
  });

  const turnBtn = document.getElementById('btn-turntable')!;
  turnBtn.addEventListener('click', () => {
    if (!viewport) return;
    viewport.turntable = !viewport.turntable;
    turnBtn.classList.toggle('active', viewport.turntable);
  });

  simToggleBtn.addEventListener('click', () => {
    setSimPaused(!simPaused);
  });

  document.getElementById('btn-sim-arrange')!.addEventListener('click', () => rebuildSimulation({ forcePause: true }));
  document.getElementById('btn-sim-reset')!.addEventListener('click', () => rebuildSimulation({ startSim: true }));

  // Main render & physics loop
  let lastNow = performance.now();
  let fpsFrames = 0;
  let fpsAccum = 0;

  function frame(now: number): void {
    const dtMs = now - lastNow;
    lastNow = now;
    fpsFrames++;
    fpsAccum += dtMs;

    if (device && viewport && avatars) {
      const av = avatars[avatarGender];
      const sc = currentBodyScales();
      viewport.floorY = av.mesh.floorY * sc[3];
      const skin = computeSkinMatrices(av.rig, evaluateSkeletalClip('idle', 0));
      viewport.updateBoneMatrices(skin.skinMatrices);

      const enc = device.createCommandEncoder({ label: 'atelier_frame' });
      if (solver && !simPaused) {
        const sewT = Math.min(1.0, (simStepsSinceReset + 1) / 35);
        const gravScale = 0.2 + 0.8 * Math.min(1.0, Math.max(0.0, (simStepsSinceReset - 12) / 30));
        const g = viewport.grab;
        solver.updateLimbCapsules(skin.limbCapsules);
        solver.updateSimParams({
          dt: 1 / 140,
          gravity: 9.81 * gravScale,
          dampingRate: sewT < 1.0 ? 1.8 : 0.7,
          bodyRadius: 0.011,
          bodyStiffness: 2200.0,
          stitchStiffness: 20.0 + 180.0 * sewT,
          friction: 0.65,
          enableDressForm: true,
          enableFloor: true,
          animatedLimbs: false,
          floorY: av.mesh.floorY * sc[3],
          bodyScales: sc,
          grabTarget: g.active ? [g.target[0], g.target[1], g.target[2], g.strength] : [0, 0, 0, 0],
          grabVertexIndex: g.active ? g.vertexIndex : -1,
          poseVel: [0, 0, 0, 0],
          invPelvis: skin.invPelvisMat,
        });
        solver.encodeSubstep(enc, nedoIters);
        simStepsSinceReset++;
      }

      if (solver) {
        solver.encodeNormals(enc);
      }
      viewport.render(enc, solver, dtMs / 1000);
      device.queue.submit([enc.finish()]);
      viewport.flushSnapshotIfPending();
    }

    if (fpsAccum >= 450 && solver) {
      const fps = (fpsFrames * 1000) / fpsAccum;
      statsEl.textContent = `${fps.toFixed(0)} FPS · ${solver.numVerts}v · ${solver.numFaces}t`;
      fpsFrames = 0;
      fpsAccum = 0;
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
}

main().catch((err) => console.error(err));
