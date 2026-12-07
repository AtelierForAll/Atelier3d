// Atelier 3D — Main application wiring 2D Pattern Editor, Avatar Measurements, Fabric Inspector,
// Project Storage, and 3D WebGPU NeDO Solver (with Fit Heatmap, 3D Grab/Pin, and PNG Snapshot)
import type { AvatarMeasurements, FabricPreset, GarmentProject, PatternPanel } from './types';
import { createBodiceALineDress, createSimpleTop } from './pattern/presets';
import { exportPanelsToSvg, importSvgToPanels } from './pattern/svgIO';
import { buildGarmentMesh } from './pattern/triangulate';
import { DEFAULT_FABRICS } from './fabric/presets';
import { FabricPanel } from './ui/FabricPanel';
import { AvatarPanel } from './ui/AvatarPanel';
import { PatternEditor2D, type EditorTool } from './ui/PatternEditor2D';
import { getDefaultMeasurements, measurementScales, type AvatarGender } from './sim/avatar';
import { loadAvatar, type LoadedAvatar } from './sim/avatarLoader';
import { evaluateAnimation, type AnimationMode } from './sim/animations';
import { NedoSolver, type NedoShaderBundle } from './sim/NedoSolver';
import { Viewport3D } from './sim/Viewport3D';
import { loadAutosave, parseProjectJson, saveAutosave, serializeProject } from './project/storage';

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

function normalizePanelFabrics(panels: PatternPanel[], fabrics: FabricPreset[]): void {
  const valid = new Set(fabrics.map((f) => f.id));
  const fallback = fabrics[0]?.id ?? 'cotton-poplin';
  for (const p of panels) {
    if (!valid.has(p.fabricId)) p.fabricId = fallback;
  }
}

async function main(): Promise<void> {
  const statsEl = document.getElementById('stats-3d')!;
  const gpuErrEl = document.getElementById('gpu-error') as HTMLElement;
  const canvas3d = document.getElementById('viewport-3d') as HTMLCanvasElement;
  const editorHost = document.getElementById('pattern-editor-host')!;
  const avatarHost = document.getElementById('avatar-panel-host')!;
  const fabricHost = document.getElementById('fabric-panel-host')!;
  const hint2d = document.getElementById('hint-2d')!;

  const showError = (msg: string) => {
    gpuErrEl.hidden = false;
    gpuErrEl.textContent = msg;
  };

  // Restore autosave if present, otherwise start with Bodice + A-Line Dress
  const saved = loadAutosave();
  let project: GarmentProject;
  if (saved && saved.panels.length > 0 && saved.fabrics.length > 0) {
    project = saved;
    normalizePanelFabrics(project.panels, project.fabrics);
  } else {
    const fabrics: FabricPreset[] = DEFAULT_FABRICS.map((f) => ({
      ...f,
      color: [...f.color] as [number, number, number],
    }));
    const initial = createBodiceALineDress();
    for (const p of initial.panels) p.fabricId = 'cotton-poplin';
    project = {
      name: 'Bodice + A-Line Dress',
      panels: initial.panels,
      seams: initial.seams,
      fabrics,
      selectedPanelId: initial.panels[0]?.id ?? null,
      avatarGender: 'female',
      measurements: getDefaultMeasurements('female'),
    };
  }

  let avatarGender: AvatarGender = project.avatarGender ?? 'female';
  let measurements: AvatarMeasurements = project.measurements ?? getDefaultMeasurements(avatarGender);
  project.avatarGender = avatarGender;
  project.measurements = measurements;

  let device: GPUDevice | null = null;
  let shaders: NedoShaderBundle | null = null;
  let weightsF32: Float32Array | null = null;
  let avatars: Record<AvatarGender, LoadedAvatar> | null = null;
  let viewport: Viewport3D | null = null;
  let solver: NedoSolver | null = null;
  let simPaused = false;
  let simStepsSinceReset = 0;
  let motionMode: AnimationMode = 'idle';
  let animTime = 0;

  let qualityMode: 'fast' | 'studio' | 'high' = 'studio';
  const qualityConfig = {
    fast: { edgeCm: 3.0, iters: 16 },
    studio: { edgeCm: 2.2, iters: 24 },
    high: { edgeCm: 1.8, iters: 28 },
  } as const;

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

      const [weightsBuf, physics, common, reduce, encode, update, scale, apply, renderCode, femaleAv, maleAv] = await Promise.all([
        fetch(`${base}weights.bin`).then((r) => r.arrayBuffer()),
        fetchText(`${base}shaders/physics.wgsl`),
        fetchText(`${base}shaders/nedo_common.wgsl`),
        fetchText(`${base}shaders/nedo_reduce.wgsl`),
        fetchText(`${base}shaders/nedo_encode.wgsl`),
        fetchText(`${base}shaders/nedo_update.wgsl`),
        fetchText(`${base}shaders/nedo_scale.wgsl`),
        fetchText(`${base}shaders/nedo_apply.wgsl`),
        fetchText(`${base}shaders/render.wgsl`),
        loadAvatar(base, 'female'),
        loadAvatar(base, 'male'),
      ]);

      weightsF32 = new Float32Array(weightsBuf);
      shaders = { physics, common, reduce, encode, update, scale, apply };
      avatars = { female: femaleAv, male: maleAv };
      viewport = new Viewport3D(device, canvas3d, renderCode);
      viewport.setLoadedAvatarMeshes({ female: femaleAv.mesh, male: maleAv.mesh });
      viewport.rebuildAvatarMesh(avatarGender, measurements);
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
      project.avatarGender = avatarGender;
      project.measurements = measurements;
      saveAutosave(project);
    }, 350);
  }

  function currentBodyScales(): [number, number, number, number] {
    const s = measurementScales(avatarGender, measurements);
    return [s.bust, s.waist, s.hip, s.height];
  }

  function rebuildSimulation(): void {
    if (!device || !shaders || !weightsF32 || !viewport || !avatars) return;
    if (project.panels.length === 0) return;
    try {
      const { edgeCm } = qualityConfig[qualityMode];
      const mesh = buildGarmentMesh(project.panels, project.seams, project.fabrics, edgeCm);
      const av = avatars[avatarGender];
      solver?.destroy();
      solver = new NedoSolver(device, shaders, weightsF32, mesh, av.sdf);
      const sc = currentBodyScales();
      solver.updateSimParams({
        dt: 1 / 140,
        avatarGender,
        bodyScales: sc,
        floorY: av.mesh.floorY * sc[3],
      });
      viewport.bindSolver(solver);
      simStepsSinceReset = 0;
      animTime = 0;
      viewport.pose0 = [0, 0, 0, 0];
      viewport.pose1 = [0, 0, 0, 0];
      gpuErrEl.hidden = true;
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
    const sel = project.panels.find((p) => p.id === project.selectedPanelId);
    return sel?.fabricId ?? project.fabrics[0]?.id ?? 'cotton-poplin';
  }

  function syncUI(): void {
    const sel = project.panels.find((p) => p.id === project.selectedPanelId) ?? null;
    editor2d.setData(project.panels, project.seams, project.fabrics, project.selectedPanelId);
    avatarPanel.render(avatarGender, measurements);
    fabricPanel.render(project.fabrics, getActiveFabricId(), sel?.name ?? null);
  }

  // 2D Pattern Editor
  const editor2d = new PatternEditor2D(editorHost, {
    onSelectPanel(panelId) {
      project.selectedPanelId = panelId;
      syncUI();
    },
    onChange(panels, seams, needsRemesh) {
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
      project.measurements = next;
      viewport?.rebuildAvatarMesh(avatarGender, measurements);
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
    },
    onResetMeasurements() {
      measurements = getDefaultMeasurements(avatarGender);
      project.measurements = measurements;
      viewport?.rebuildAvatarMesh(avatarGender, measurements);
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
    },
  });

  // Fabric Inspector
  const fabricPanel = new FabricPanel(fabricHost, {
    onAssignFabric(fabricId) {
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
      const idx = project.fabrics.findIndex((f) => f.id === updated.id);
      if (idx >= 0) project.fabrics[idx] = updated;
      syncUI();
      scheduleAutosave();
      scheduleRemesh(120);
    },
  });

  // Sync avatar dropdown with restored state
  const avatarSelect = document.getElementById('avatar-select') as HTMLSelectElement;
  avatarSelect.value = avatarGender;

  syncUI();
  requestAnimationFrame(() => editor2d.fitToView());
  rebuildSimulation();

  // Preset switcher
  const presetSelect = document.getElementById('preset-select') as HTMLSelectElement;
  presetSelect.addEventListener('change', () => {
    const preset = presetSelect.value === 'top' ? createSimpleTop() : createBodiceALineDress();
    const activeFab = getActiveFabricId();
    for (const p of preset.panels) p.fabricId = activeFab;
    project.name = presetSelect.value === 'top' ? 'Classic Top' : 'Bodice + A-Line Dress';
    project.panels = preset.panels;
    project.seams = preset.seams;
    project.selectedPanelId = preset.panels[0]?.id ?? null;
    syncUI();
    editor2d.fitToView();
    scheduleAutosave();
    rebuildSimulation();
  });

  // Save / Load .atelier.json
  document.getElementById('btn-save-proj')!.addEventListener('click', () => {
    project.avatarGender = avatarGender;
    project.measurements = measurements;
    const slug = project.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
    downloadText(`${slug || 'garment'}.atelier.json`, serializeProject(project), 'application/json');
  });

  const projInput = document.getElementById('proj-file-input') as HTMLInputElement;
  document.getElementById('btn-load-proj')!.addEventListener('click', () => projInput.click());
  projInput.addEventListener('change', async () => {
    const file = projInput.files?.[0];
    if (!file) return;
    const parsed = parseProjectJson(await file.text());
    if (parsed) {
      project = parsed;
      normalizePanelFabrics(project.panels, project.fabrics);
      avatarGender = project.avatarGender ?? 'female';
      measurements = project.measurements ?? getDefaultMeasurements(avatarGender);
      avatarSelect.value = avatarGender;
      viewport?.rebuildAvatarMesh(avatarGender, measurements);
      syncUI();
      editor2d.fitToView();
      scheduleAutosave();
      rebuildSimulation();
    } else {
      showError('Invalid .atelier.json project file.');
    }
    projInput.value = '';
  });

  // 2D Tool segmented buttons
  const toolHints: Record<EditorTool, string> = {
    select: 'Drag points to reshape · Double-click edge to add point · Scroll to zoom',
    draw: 'Click to place pattern points · Click start point or Enter to close · Esc to cancel',
    seam: 'Click Edge A on one panel, then Edge B on another panel to sew together',
  };
  const toolGroup = document.getElementById('tool-group')!;
  const setTool = (tool: EditorTool) => {
    editor2d.setTool(tool);
    hint2d.textContent = toolHints[tool];
    toolGroup.querySelectorAll<HTMLButtonElement>('button[data-tool]').forEach((b) => {
      b.classList.toggle('active', b.dataset.tool === tool);
    });
  };
  toolGroup.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-tool]');
    if (btn?.dataset.tool) setTool(btn.dataset.tool as EditorTool);
  });

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    if (e.key === 'v' || e.key === 'V') setTool('select');
    else if (e.key === 'p' || e.key === 'P') setTool('draw');
    else if (e.key === 's' || e.key === 'S') setTool('seam');
    else if (e.key === ' ') {
      e.preventDefault();
      simPaused = !simPaused;
      simToggleBtn.textContent = simPaused ? 'Simulate' : 'Pause';
    }
  });

  document.getElementById('btn-mirror')!.addEventListener('click', () => editor2d.mirrorSelectedPanel());
  document.getElementById('btn-fit2d')!.addEventListener('click', () => editor2d.fitToView());

  // SVG Import & Export
  const svgInput = document.getElementById('svg-file-input') as HTMLInputElement;
  document.getElementById('btn-import-svg')!.addEventListener('click', () => svgInput.click());
  svgInput.addEventListener('change', async () => {
    const file = svgInput.files?.[0];
    if (!file) return;
    const text = await file.text();
    const imported = importSvgToPanels(text, getActiveFabricId());
    if (imported.length > 0) {
      project.panels = [...project.panels, ...imported];
      project.selectedPanelId = imported[0]!.id;
      syncUI();
      editor2d.fitToView();
      scheduleAutosave();
      rebuildSimulation();
    }
    svgInput.value = '';
  });

  document.getElementById('btn-export-svg')!.addEventListener('click', () => {
    const svg = exportPanelsToSvg(project.panels, 1.0);
    downloadText('atelier-3d-pattern.svg', svg);
  });

  // 3D Controls
  avatarSelect.addEventListener('change', () => {
    if (!viewport) return;
    const val = avatarSelect.value;
    if (val === 'hidden') {
      viewport.showDressForm = false;
    } else {
      const nextGender: AvatarGender = val === 'male' ? 'male' : 'female';
      const changedGender = nextGender !== avatarGender;
      avatarGender = nextGender;
      if (changedGender) {
        measurements = getDefaultMeasurements(nextGender);
      }
      viewport.rebuildAvatarMesh(avatarGender, measurements);
      viewport.showDressForm = true;
      avatarPanel.render(avatarGender, measurements);
      scheduleAutosave();
      if (changedGender) rebuildSimulation();
    }
  });

  const motionSelect = document.getElementById('motion-select') as HTMLSelectElement;
  motionSelect.addEventListener('change', () => {
    motionMode = motionSelect.value as AnimationMode;
    animTime = 0;
  });

  const qualitySelect = document.getElementById('quality-select') as HTMLSelectElement;
  qualitySelect.addEventListener('change', () => {
    qualityMode = qualitySelect.value as 'fast' | 'studio' | 'high';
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

  document.getElementById('btn-snapshot')!.addEventListener('click', () => {
    viewport?.requestSnapshot('atelier-3d-lookbook.png');
  });

  const simToggleBtn = document.getElementById('btn-sim-toggle')!;
  simToggleBtn.addEventListener('click', () => {
    simPaused = !simPaused;
    simToggleBtn.textContent = simPaused ? 'Simulate' : 'Pause';
  });

  document.getElementById('btn-sim-reset')!.addEventListener('click', () => rebuildSimulation());

  const turnBtn = document.getElementById('btn-turntable')!;
  turnBtn.addEventListener('click', () => {
    if (!viewport) return;
    viewport.turntable = !viewport.turntable;
    turnBtn.classList.toggle('active', viewport.turntable);
  });

  // Main render & physics loop
  let lastNow = performance.now();
  let fpsFrames = 0;
  let fpsAccum = 0;

  function frame(now: number): void {
    const dtMs = now - lastNow;
    lastNow = now;
    fpsFrames++;
    fpsAccum += dtMs;

    if (device && viewport) {
      const enc = device.createCommandEncoder({ label: 'atelier_frame' });
      if (solver && !simPaused) {
        // Two-phase CLO-style Sew & Fit: first ~35 frames gently zip seams shut around the avatar
        // under reduced gravity so shoulder seams close over the shoulders before full drape!
        const sewT = Math.min(1.0, (simStepsSinceReset + 1) / 35);
        const gravScale = 0.2 + 0.8 * Math.min(1.0, Math.max(0.0, (simStepsSinceReset - 12) / 30));
        if (simStepsSinceReset >= 35 && motionMode !== 'idle') {
          animTime += Math.min(dtMs / 1000, 0.033);
        }
        const pose = evaluateAnimation(simStepsSinceReset >= 35 ? motionMode : 'idle', animTime);
        viewport.pose0 = pose.pose0;
        viewport.pose1 = pose.pose1;

        const sc = currentBodyScales();
        const g = viewport.grab;
        const floorBase = avatars ? avatars[avatarGender].mesh.floorY : (avatarGender === 'male' ? -1.02 : -0.96);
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
          avatarGender,
          floorY: floorBase * sc[3],
          bodyScales: sc,
          grabTarget: g.active ? [g.target[0], g.target[1], g.target[2], g.strength] : [0, 0, 0, 0],
          grabVertexIndex: g.active ? g.vertexIndex : -1,
          pose0: pose.pose0,
          pose1: pose.pose1,
          poseVel: pose.poseVel,
        });
        solver.encodeSubstep(enc, qualityConfig[qualityMode].iters);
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
