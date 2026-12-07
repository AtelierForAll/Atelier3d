import type { FabricPreset } from '../types';
import { hexToRgb, rgbToHex } from '../fabric/presets';

export interface FabricPanelCallbacks {
  onAssignFabric(fabricId: string): void;
  onUpdateFabric(fabric: FabricPreset): void;
}

type NumericFabricKey = 'density' | 'triKe' | 'edgeKe' | 'friction';

interface SliderSpec {
  key: NumericFabricKey;
  label: string;
  min: number;
  max: number;
  step: number;
  format: (value: number) => string;
}

const SLIDERS: readonly SliderSpec[] = [
  {
    key: 'density',
    label: 'Weight',
    min: 0.02,
    max: 0.6,
    step: 0.01,
    format: (value) => `${value.toFixed(2)} kg/m²`,
  },
  {
    key: 'triKe',
    label: 'Stretch',
    min: 1,
    max: 40,
    step: 0.1,
    format: (value) => `${value.toFixed(1)} N/m`,
  },
  {
    key: 'edgeKe',
    label: 'Drape / Stiffness',
    min: 0.00005,
    max: 0.012,
    step: 0.00005,
    format: (value) => (value < 0.001 ? value.toFixed(5) : value.toFixed(4)),
  },
  {
    key: 'friction',
    label: 'Friction',
    min: 0,
    max: 1,
    step: 0.01,
    format: (value) => value.toFixed(2),
  },
];

const STYLE_ID = 'a3d-fabric-panel-styles';

let panelInstance = 0;

const STYLES = `
.a3d-fabric-panel {
  --a3d-bg: #1b1b1e;
  --a3d-surface: #232326;
  --a3d-surface-2: #2b2b2f;
  --a3d-border: #34343a;
  --a3d-text: #ececef;
  --a3d-muted: #97979f;
  --a3d-accent: #7aa2ff;
  --a3d-accent-soft: rgba(122, 162, 255, 0.16);
  box-sizing: border-box;
  width: 100%;
  max-width: 360px;
  padding: 14px;
  border: 1px solid var(--a3d-border);
  border-radius: 12px;
  background: var(--a3d-bg);
  color: var(--a3d-text);
  font: 12px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, system-ui, sans-serif;
  letter-spacing: 0.01em;
  user-select: none;
}
.a3d-fabric-panel *,
.a3d-fabric-panel *::before,
.a3d-fabric-panel *::after { box-sizing: border-box; }
.a3d-fabric-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}
.a3d-fabric-eyebrow {
  color: var(--a3d-muted);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.a3d-fabric-target {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
  margin-top: 4px;
}
.a3d-fabric-target__label { color: var(--a3d-muted); font-size: 10px; }
.a3d-fabric-target__name {
  min-width: 0;
  overflow: hidden;
  color: #fff;
  font-weight: 600;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.a3d-fabric-target__name.is-empty { color: var(--a3d-muted); font-weight: 500; }
.a3d-fabric-count {
  flex: none;
  padding: 2px 7px;
  border: 1px solid var(--a3d-border);
  border-radius: 999px;
  color: var(--a3d-muted);
  font-size: 10px;
}
.a3d-fabric-hint {
  margin: 0 0 10px;
  color: #c9a96a;
  font-size: 11px;
}
.a3d-fabric-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.a3d-fabric-swatch {
  position: relative;
  display: flex;
  align-items: flex-end;
  min-height: 66px;
  padding: 0;
  overflow: hidden;
  border: 0;
  border-radius: 9px;
  background: #333;
  color: #fff;
  text-align: left;
  cursor: pointer;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
  transition: transform 0.14s ease, box-shadow 0.14s ease;
}
.a3d-fabric-swatch:hover {
  transform: translateY(-1px);
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.2), 0 6px 16px rgba(0, 0, 0, 0.35);
}
.a3d-fabric-swatch:focus-visible {
  outline: 2px solid var(--a3d-accent);
  outline-offset: 2px;
}
.a3d-fabric-swatch.is-active {
  box-shadow: 0 0 0 2px var(--a3d-accent), inset 0 0 0 1px rgba(255, 255, 255, 0.18);
}
.a3d-fabric-swatch__sheen {
  position: absolute;
  inset: 0;
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.85), rgba(255, 255, 255, 0) 48%);
  mix-blend-mode: screen;
  pointer-events: none;
}
.a3d-fabric-swatch__meta {
  position: relative;
  z-index: 1;
  display: block;
  width: 100%;
  padding: 16px 8px 6px;
  background: linear-gradient(to top, rgba(8, 8, 10, 0.78), rgba(8, 8, 10, 0.18) 65%, rgba(8, 8, 10, 0));
}
.a3d-fabric-swatch__name {
  display: block;
  overflow: hidden;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.2;
  text-overflow: ellipsis;
  text-shadow: 0 1px 2px rgba(0, 0, 0, 0.5);
  white-space: nowrap;
}
.a3d-fabric-swatch__sub {
  display: block;
  margin-top: 2px;
  overflow: hidden;
  color: rgba(255, 255, 255, 0.78);
  font-size: 9px;
  text-overflow: ellipsis;
  text-transform: capitalize;
  white-space: nowrap;
}
.a3d-fabric-swatch__badge {
  position: absolute;
  top: 5px;
  right: 5px;
  z-index: 2;
  padding: 1px 4px;
  border-radius: 3px;
  background: rgba(8, 8, 10, 0.65);
  color: #fff;
  font-size: 8px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  backdrop-filter: blur(4px);
}
.a3d-fabric-active {
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--a3d-border);
}
.a3d-fabric-active__header {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  margin-bottom: 10px;
}
.a3d-fabric-active__dot {
  flex: none;
  width: 10px;
  height: 10px;
  margin-top: 3px;
  border-radius: 50%;
  box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.2);
}
.a3d-fabric-active__titles { flex: 1; min-width: 0; }
.a3d-fabric-active__name { color: #fff; font-size: 12px; font-weight: 650; }
.a3d-fabric-active__desc {
  display: -webkit-box;
  margin-top: 2px;
  overflow: hidden;
  color: var(--a3d-muted);
  font-size: 10px;
  line-height: 1.35;
  -webkit-box-orient: vertical;
  -webkit-line-clamp: 2;
}
.a3d-fabric-chip {
  flex: none;
  padding: 2px 6px;
  border-radius: 4px;
  background: var(--a3d-accent-soft);
  color: #a9c1ff;
  font-size: 9px;
  font-weight: 600;
  text-transform: capitalize;
}
.a3d-fabric-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  min-height: 30px;
  margin-bottom: 8px;
}
.a3d-fabric-row__label {
  color: var(--a3d-muted);
  font-size: 10px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.a3d-fabric-color { display: inline-flex; align-items: center; gap: 8px; }
.a3d-fabric-color__input {
  width: 30px;
  height: 24px;
  padding: 0;
  border: 1px solid var(--a3d-border);
  border-radius: 6px;
  background: none;
  cursor: pointer;
}
.a3d-fabric-color__input::-webkit-color-swatch-wrapper { padding: 2px; }
.a3d-fabric-color__input::-webkit-color-swatch { border: 0; border-radius: 4px; }
.a3d-fabric-color__input::-moz-color-swatch { border: 0; border-radius: 4px; }
.a3d-fabric-color__value {
  color: var(--a3d-text);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10px;
}
.a3d-fabric-texture {
  display: flex;
  flex: 1;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: 6px;
}
.a3d-fabric-file {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  opacity: 0;
  pointer-events: none;
}
.a3d-fabric-button {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 26px;
  padding: 0 9px;
  border: 1px solid var(--a3d-border);
  border-radius: 6px;
  background: var(--a3d-surface-2);
  color: var(--a3d-text);
  font: inherit;
  font-size: 10px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease;
}
.a3d-fabric-button:hover { border-color: #47474f; background: #35353b; }
.a3d-fabric-button:focus-visible { outline: 2px solid var(--a3d-accent); outline-offset: 2px; }
.a3d-fabric-button--ghost { background: transparent; color: var(--a3d-muted); }
.a3d-fabric-button--ghost:hover {
  border-color: #5a3636;
  background: rgba(255, 90, 90, 0.08);
  color: #ff9b9b;
}
.a3d-fabric-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: var(--a3d-muted);
  font-size: 9px;
}
.a3d-fabric-badge.is-on { color: #8fd6a4; }
.a3d-fabric-badge.is-on::before {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: currentColor;
  content: "";
}
.a3d-fabric-section-label {
  margin: 12px 0 8px;
  color: var(--a3d-muted);
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}
.a3d-fabric-sliders { display: flex; flex-direction: column; gap: 10px; }
.a3d-fabric-slider__head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 4px;
}
.a3d-fabric-slider__label { color: #c9c9cf; font-size: 10px; font-weight: 500; }
.a3d-fabric-slider__value {
  color: var(--a3d-accent);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10px;
}
.a3d-fabric-slider__input {
  display: block;
  width: 100%;
  height: 4px;
  margin: 0;
  border-radius: 999px;
  background: #3a3a40;
  outline: none;
  cursor: pointer;
  appearance: none;
  -webkit-appearance: none;
}
.a3d-fabric-slider__input::-webkit-slider-thumb {
  width: 13px;
  height: 13px;
  border: 2px solid #1b1b1e;
  border-radius: 50%;
  background: #e8e8ee;
  box-shadow: 0 0 0 1px #55555e, 0 1px 4px rgba(0, 0, 0, 0.5);
  appearance: none;
  -webkit-appearance: none;
}
.a3d-fabric-slider__input::-moz-range-thumb {
  width: 11px;
  height: 11px;
  border: 2px solid #1b1b1e;
  border-radius: 50%;
  background: #e8e8ee;
  box-shadow: 0 0 0 1px #55555e;
}
.a3d-fabric-slider__input:focus-visible {
  outline: 2px solid var(--a3d-accent);
  outline-offset: 3px;
}
.a3d-fabric-empty {
  grid-column: 1 / -1;
  padding: 18px 8px;
  color: var(--a3d-muted);
  font-size: 11px;
  text-align: center;
}
`;

function injectStyles(): void {
  if (typeof document === 'undefined') return;
  if (document.getElementById(STYLE_ID)) return;

  const style = document.createElement('style');
  style.id = STYLE_ID;
  style.textContent = STYLES;
  document.head.appendChild(style);
}

const HTML_ESCAPES: Record<string, string> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character] ?? character);
}

function escapeCssUrl(value: string): string {
  return value.replace(/["\\\n\r]/g, (character) => {
    if (character === '"') return '%22';
    if (character === '\\') return '%5C';
    return '';
  });
}

function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function textureBackgroundStyle(textureUrl: string): string {
  return `background-image:linear-gradient(rgba(8,8,10,0.12),rgba(8,8,10,0.12)),url("${escapeCssUrl(textureUrl)}");background-size:cover;background-position:center;`;
}

export class FabricPanel {
  private readonly container: HTMLElement;
  private readonly callbacks: FabricPanelCallbacks;
  private readonly uid: number;

  private fabrics: FabricPreset[] = [];
  private activeFabricId = '';
  private selectedPanelName: string | null = null;
  private renderedKey = '';
  private renderedHasTexture = false;

  constructor(container: HTMLElement, callbacks: FabricPanelCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.uid = ++panelInstance;
    injectStyles();
  }

  render(
    fabrics: FabricPreset[],
    activeFabricId: string,
    selectedPanelName: string | null,
  ): void {
    this.fabrics = fabrics;
    this.activeFabricId = activeFabricId;
    this.selectedPanelName = selectedPanelName;

    const key = this.computeKey();
    if (key === this.renderedKey && this.container.querySelector('.a3d-fabric-panel')) {
      this.sync();
      return;
    }

    this.build();
  }

  private getActiveFabric(): FabricPreset | null {
    if (this.fabrics.length === 0) return null;
    return this.fabrics.find((fabric) => fabric.id === this.activeFabricId) ?? this.fabrics[0] ?? null;
  }

  private normalizedPanelName(): string | null {
    const name = this.selectedPanelName?.trim();
    return name ? name : null;
  }

  private computeKey(): string {
    const active = this.getActiveFabric();
    const texture = active?.textureUrl;
    const textureKey = texture
      ? `${texture.length}:${texture.slice(0, 16)}:${texture.slice(-24)}`
      : '';

    return [
      this.normalizedPanelName() ?? '',
      active?.id ?? '',
      this.fabrics.map((fabric) => fabric.id).join(','),
      textureKey,
    ].join('|');
  }

  private build(): void {
    const active = this.getActiveFabric();
    const panelName = this.normalizedPanelName();
    const swatches = this.fabrics
      .map((fabric) => this.swatchMarkup(fabric, active))
      .join('');
    const activeMarkup = active
      ? this.activeMarkup(active)
      : '<div class="a3d-fabric-empty">No fabrics available.</div>';

    this.container.innerHTML = `
      <div class="a3d-fabric-panel" role="region" aria-label="Fabric inspector">
        <div class="a3d-fabric-header">
          <div>
            <div class="a3d-fabric-eyebrow">Fabric Library</div>
            <div class="a3d-fabric-target">
              <span class="a3d-fabric-target__label">Panel</span>
              <span class="a3d-fabric-target__name${panelName ? '' : ' is-empty'}" data-role="selected-panel">${escapeHtml(panelName ?? 'None selected')}</span>
            </div>
          </div>
          <span class="a3d-fabric-count">${this.fabrics.length} ${this.fabrics.length === 1 ? 'preset' : 'presets'}</span>
        </div>
        <p class="a3d-fabric-hint" data-role="no-panel-hint"${panelName ? ' style="display:none;"' : ''}>Select a panel to assign fabrics.</p>
        <div class="a3d-fabric-grid" role="group" aria-label="Fabric presets">
          ${swatches || '<div class="a3d-fabric-empty">No fabrics available.</div>'}
        </div>
        ${activeMarkup}
      </div>
    `;

    this.renderedHasTexture = Boolean(active?.textureUrl);
    this.renderedKey = this.computeKey();

    this.bindEvents();
  }

  private swatchMarkup(fabric: FabricPreset, active: FabricPreset | null): string {
    const isActive = active?.id === fabric.id;
    const hex = rgbToHex(fabric.color);
    const sheen = (clampNumber(fabric.sheen, 0, 1) * 0.9).toFixed(2);
    const textureStyle = fabric.textureUrl ? textureBackgroundStyle(fabric.textureUrl) : '';
    const style = escapeHtml(`background-color:${hex};${textureStyle}`);

    return `<button type="button" class="a3d-fabric-swatch${isActive ? ' is-active' : ''}" data-fabric-id="${escapeHtml(fabric.id)}" style="${style}" aria-pressed="${isActive ? 'true' : 'false'}" aria-label="Assign ${escapeHtml(fabric.name)}">
      <span class="a3d-fabric-swatch__sheen" style="opacity:${sheen}"></span>
      ${fabric.textureUrl ? '<span class="a3d-fabric-swatch__badge">Print</span>' : ''}
      <span class="a3d-fabric-swatch__meta">
        <span class="a3d-fabric-swatch__name">${escapeHtml(fabric.name)}</span>
        <span class="a3d-fabric-swatch__sub">${escapeHtml(fabric.category)} · ${fabric.density.toFixed(2)} kg/m²</span>
      </span>
    </button>`;
  }

  private activeMarkup(fabric: FabricPreset): string {
    const hex = rgbToHex(fabric.color);
    const hasTexture = Boolean(fabric.textureUrl);
    const fileId = `a3d-fabric-file-${this.uid}`;

    const sliders = SLIDERS.map((spec) => {
      const value = fabric[spec.key];
      const inputValue = clampNumber(value, spec.min, spec.max);
      const inputId = `a3d-fabric-range-${this.uid}-${spec.key}`;

      return `<div class="a3d-fabric-slider">
        <div class="a3d-fabric-slider__head">
          <label class="a3d-fabric-slider__label" for="${inputId}">${escapeHtml(spec.label)}</label>
          <output class="a3d-fabric-slider__value" data-readout="${spec.key}" for="${inputId}">${escapeHtml(spec.format(value))}</output>
        </div>
        <input class="a3d-fabric-slider__input" id="${inputId}" type="range" min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${inputValue}" data-prop="${spec.key}" />
      </div>`;
    }).join('');

    return `<div class="a3d-fabric-active">
      <div class="a3d-fabric-active__header">
        <span class="a3d-fabric-active__dot" data-role="active-dot" style="background-color:${hex}"></span>
        <div class="a3d-fabric-active__titles">
          <div class="a3d-fabric-active__name" data-role="active-name">${escapeHtml(fabric.name)}</div>
          <div class="a3d-fabric-active__desc" data-role="active-desc">${escapeHtml(fabric.description)}</div>
        </div>
        <span class="a3d-fabric-chip" data-role="active-category">${escapeHtml(fabric.category)}</span>
      </div>

      <div class="a3d-fabric-row">
        <span class="a3d-fabric-row__label">Color</span>
        <label class="a3d-fabric-color">
          <input class="a3d-fabric-color__input" type="color" value="${hex}" data-role="color" aria-label="Active fabric color" />
          <span class="a3d-fabric-color__value" data-role="color-value">${hex.toUpperCase()}</span>
        </label>
      </div>

      <div class="a3d-fabric-row">
        <span class="a3d-fabric-row__label">Print</span>
        <div class="a3d-fabric-texture">
          <span class="a3d-fabric-badge${hasTexture ? ' is-on' : ''}" data-role="texture-badge">${hasTexture ? 'Print applied' : 'No print'}</span>
          <input class="a3d-fabric-file" id="${fileId}" type="file" accept="image/*" data-role="texture-input" />
          <label class="a3d-fabric-button" for="${fileId}">Upload Print Texture</label>
          ${hasTexture ? '<button type="button" class="a3d-fabric-button a3d-fabric-button--ghost" data-role="clear-texture">Clear</button>' : ''}
        </div>
      </div>

      <div class="a3d-fabric-section-label">Material Parameters</div>
      <div class="a3d-fabric-sliders">${sliders}</div>
    </div>`;
  }

  private bindEvents(): void {
    this.container.querySelectorAll<HTMLButtonElement>('[data-fabric-id]').forEach((button) => {
      button.addEventListener('click', () => {
        const fabricId = button.dataset.fabricId;
        if (fabricId) this.callbacks.onAssignFabric(fabricId);
      });
    });

    const colorInput = this.container.querySelector<HTMLInputElement>('[data-role="color"]');
    colorInput?.addEventListener('input', () => {
      const fabric = this.getActiveFabric();
      if (!fabric) return;

      fabric.color = hexToRgb(colorInput.value);
      const hex = rgbToHex(fabric.color);

      const colorValue = this.container.querySelector<HTMLElement>('[data-role="color-value"]');
      if (colorValue) colorValue.textContent = hex.toUpperCase();

      const dot = this.container.querySelector<HTMLElement>('[data-role="active-dot"]');
      if (dot) dot.style.backgroundColor = hex;

      this.container.querySelectorAll<HTMLElement>('[data-fabric-id]').forEach((swatch) => {
        if (swatch.dataset.fabricId === fabric.id) {
          swatch.style.backgroundColor = hex;
        }
      });

      this.callbacks.onUpdateFabric(fabric);
    });

    const fileInput = this.container.querySelector<HTMLInputElement>('[data-role="texture-input"]');
    fileInput?.addEventListener('change', () => this.handleTextureFile(fileInput));

    const clearButton = this.container.querySelector<HTMLButtonElement>('[data-role="clear-texture"]');
    clearButton?.addEventListener('click', () => {
      const fabric = this.getActiveFabric();
      if (!fabric) return;

      fabric.textureUrl = undefined;
      this.activeFabricId = fabric.id;
      this.build();
      this.callbacks.onUpdateFabric(fabric);
    });

    this.container.querySelectorAll<HTMLInputElement>('input[data-prop]').forEach((input) => {
      input.addEventListener('input', () => {
        const spec = SLIDERS.find((slider) => slider.key === input.dataset.prop);
        if (!spec) return;

        const fabric = this.getActiveFabric();
        if (!fabric) return;

        const value = Number(input.value);
        if (!Number.isFinite(value)) return;

        fabric[spec.key] = value;

        const readout = this.container.querySelector<HTMLElement>(`[data-readout="${spec.key}"]`);
        if (readout) readout.textContent = spec.format(value);

        this.callbacks.onUpdateFabric(fabric);
      });
    });
  }

  private handleTextureFile(input: HTMLInputElement): void {
    const file = input.files?.[0];
    if (!file) return;

    const fabric = this.getActiveFabric();
    if (!fabric) return;

    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== 'string') return;

      fabric.textureUrl = result;
      this.activeFabricId = fabric.id;
      this.build();
      this.callbacks.onUpdateFabric(fabric);
    };
    reader.onerror = () => {
      input.value = '';
    };
    reader.readAsDataURL(file);
  }

  private sync(): void {
    const active = this.getActiveFabric();
    if (!active) {
      this.build();
      return;
    }

    if (Boolean(active.textureUrl) !== this.renderedHasTexture) {
      this.build();
      return;
    }

    const panelName = this.normalizedPanelName();
    const panelNameEl = this.container.querySelector<HTMLElement>('[data-role="selected-panel"]');
    if (panelNameEl) {
      panelNameEl.textContent = panelName ?? 'None selected';
      panelNameEl.classList.toggle('is-empty', panelName === null);
    }

    const hint = this.container.querySelector<HTMLElement>('[data-role="no-panel-hint"]');
    if (hint) hint.style.display = panelName ? 'none' : '';

    this.container.querySelectorAll<HTMLButtonElement>('[data-fabric-id]').forEach((button) => {
      const fabric = this.fabrics.find((item) => item.id === button.dataset.fabricId);
      if (!fabric) return;

      const isActive = fabric.id === active.id;
      button.classList.toggle('is-active', isActive);
      button.setAttribute('aria-pressed', String(isActive));
      button.setAttribute('aria-label', `Assign ${fabric.name}`);
      button.style.backgroundColor = rgbToHex(fabric.color);

      const swatchName = button.querySelector<HTMLElement>('.a3d-fabric-swatch__name');
      if (swatchName) swatchName.textContent = fabric.name;

      const swatchSub = button.querySelector<HTMLElement>('.a3d-fabric-swatch__sub');
      if (swatchSub) swatchSub.textContent = `${fabric.category} · ${fabric.density.toFixed(2)} kg/m²`;

      if (fabric.textureUrl) {
        button.style.backgroundImage = `linear-gradient(rgba(8,8,10,0.12),rgba(8,8,10,0.12)),url("${escapeCssUrl(fabric.textureUrl)}")`;
        button.style.backgroundSize = 'cover';
        button.style.backgroundPosition = 'center';
      } else {
        button.style.backgroundImage = '';
      }

      const sheen = button.querySelector<HTMLElement>('.a3d-fabric-swatch__sheen');
      if (sheen) sheen.style.opacity = (clampNumber(fabric.sheen, 0, 1) * 0.9).toFixed(2);
    });

    const nameEl = this.container.querySelector<HTMLElement>('[data-role="active-name"]');
    if (nameEl) nameEl.textContent = active.name;

    const descEl = this.container.querySelector<HTMLElement>('[data-role="active-desc"]');
    if (descEl) descEl.textContent = active.description;

    const categoryEl = this.container.querySelector<HTMLElement>('[data-role="active-category"]');
    if (categoryEl) categoryEl.textContent = active.category;

    const hex = rgbToHex(active.color);

    const dot = this.container.querySelector<HTMLElement>('[data-role="active-dot"]');
    if (dot) dot.style.backgroundColor = hex;

    const colorInput = this.container.querySelector<HTMLInputElement>('[data-role="color"]');
    if (colorInput && document.activeElement !== colorInput) {
      colorInput.value = hex;
    }

    const colorValue = this.container.querySelector<HTMLElement>('[data-role="color-value"]');
    if (colorValue) colorValue.textContent = hex.toUpperCase();

    for (const spec of SLIDERS) {
      const value = active[spec.key];
      const input = this.container.querySelector<HTMLInputElement>(`input[data-prop="${spec.key}"]`);
      if (input && document.activeElement !== input) {
        input.value = String(clampNumber(value, spec.min, spec.max));
      }

      const readout = this.container.querySelector<HTMLElement>(`[data-readout="${spec.key}"]`);
      if (readout) readout.textContent = spec.format(value);
    }

    this.renderedKey = this.computeKey();
  }
}
