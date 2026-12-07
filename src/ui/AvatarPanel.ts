// Compact dark-mode body measurement inspector.
//
// The panel is built once and then synchronised in place, so dragging a range
// slider only touches the active input + readout instead of rebuilding DOM.
import type { AvatarMeasurements } from '../types';
import { getDefaultMeasurements } from '../sim/avatar';

export interface AvatarPanelCallbacks {
  onChangeMeasurements(m: AvatarMeasurements): void;
  onResetMeasurements(): void;
}

type AvatarGender = 'female' | 'male';
type MeasurementKey = keyof AvatarMeasurements;

interface SliderSpec {
  key: MeasurementKey;
  label: string;
  min: number;
  max: number;
}

const SLIDER_BY_KEY: Record<MeasurementKey, SliderSpec> = {
  bustCm: { key: 'bustCm', label: 'Bust / Chest', min: 72, max: 124 },
  waistCm: { key: 'waistCm', label: 'Waist', min: 54, max: 110 },
  hipCm: { key: 'hipCm', label: 'Hips', min: 80, max: 128 },
  heightCm: { key: 'heightCm', label: 'Height', min: 148, max: 198 },
};

const SLIDERS: readonly SliderSpec[] = [
  SLIDER_BY_KEY.bustCm,
  SLIDER_BY_KEY.waistCm,
  SLIDER_BY_KEY.hipCm,
  SLIDER_BY_KEY.heightCm,
];

const STYLE_ID = 'a3d-avatar-panel-styles';

let panelInstance = 0;

const STYLES = `
.a3d-avatar-panel {
  --a3d-bg: #1b1c21;
  --a3d-surface: #23252c;
  --a3d-border: #30323b;
  --a3d-text: #eceef4;
  --a3d-muted: #8d909c;
  --a3d-accent: #7aa2ff;
  --a3d-accent-2: #b18cff;
  --a3d-track: #353741;
  box-sizing: border-box;
  width: 100%;
  max-width: 360px;
  overflow: hidden;
  border: 1px solid var(--a3d-border);
  border-radius: 12px;
  background: linear-gradient(180deg, #1e1f25 0%, #191a1f 100%);
  color: var(--a3d-text);
  font: 12px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, system-ui, sans-serif;
  letter-spacing: 0.01em;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.045), 0 10px 28px rgba(0, 0, 0, 0.22);
  user-select: none;
}
.a3d-avatar-panel *,
.a3d-avatar-panel *::before,
.a3d-avatar-panel *::after { box-sizing: border-box; }
.a3d-avatar-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  width: 100%;
  padding: 11px 12px;
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
  transition: background 0.14s ease;
}
.a3d-avatar-header:hover { background: rgba(255, 255, 255, 0.028); }
.a3d-avatar-header:focus-visible {
  outline: 2px solid var(--a3d-accent);
  outline-offset: -2px;
  border-radius: 11px;
}
.a3d-avatar-heading {
  display: flex;
  align-items: center;
  gap: 9px;
  min-width: 0;
}
.a3d-avatar-dot {
  flex: none;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: linear-gradient(135deg, var(--a3d-accent), var(--a3d-accent-2));
  box-shadow: 0 0 0 3px rgba(122, 162, 255, 0.1);
  transition: background 0.18s ease, box-shadow 0.18s ease;
}
.a3d-avatar-panel[data-gender="male"] .a3d-avatar-dot {
  background: linear-gradient(135deg, #79c6ff, #6e8dff);
  box-shadow: 0 0 0 3px rgba(110, 141, 255, 0.1);
}
.a3d-avatar-titles {
  display: flex;
  flex-direction: column;
  gap: 1px;
  min-width: 0;
}
.a3d-avatar-title {
  color: #f4f5f9;
  font-size: 12px;
  font-weight: 650;
  letter-spacing: 0.005em;
  line-height: 1.2;
}
.a3d-avatar-subtitle {
  color: var(--a3d-muted);
  font-size: 9px;
  font-weight: 600;
  letter-spacing: 0.09em;
  line-height: 1.25;
  text-transform: uppercase;
}
.a3d-avatar-chevron {
  flex: none;
  width: 14px;
  height: 14px;
  color: #777a86;
  transition: transform 0.18s ease, color 0.14s ease;
}
.a3d-avatar-header:hover .a3d-avatar-chevron { color: #b7bac5; }
.a3d-avatar-panel.is-collapsed .a3d-avatar-chevron { transform: rotate(-90deg); }
.a3d-avatar-body {
  padding: 12px;
  border-top: 1px solid rgba(255, 255, 255, 0.055);
}
.a3d-avatar-body[hidden] { display: none; }
.a3d-avatar-sliders {
  display: flex;
  flex-direction: column;
  gap: 11px;
}
.a3d-avatar-slider__head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 5px;
}
.a3d-avatar-slider__label {
  color: #c7cad3;
  font-size: 10.5px;
  font-weight: 500;
  letter-spacing: 0.01em;
}
.a3d-avatar-slider__value {
  min-width: 48px;
  padding: 1px 5px;
  border: 1px solid rgba(122, 162, 255, 0.16);
  border-radius: 5px;
  background: rgba(122, 162, 255, 0.1);
  color: #b9ccff;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 9.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.a3d-avatar-slider__input {
  display: block;
  width: 100%;
  height: 4px;
  margin: 0;
  padding: 0;
  border-radius: 999px;
  background: linear-gradient(
    90deg,
    #6f8fe0 0%,
    #6f8fe0 var(--a3d-fill, 0%),
    var(--a3d-track) var(--a3d-fill, 0%),
    var(--a3d-track) 100%
  );
  outline: none;
  cursor: pointer;
  appearance: none;
  -webkit-appearance: none;
}
.a3d-avatar-slider__input::-webkit-slider-thumb {
  width: 13px;
  height: 13px;
  border: 2px solid #1a1b20;
  border-radius: 50%;
  background: #f1f3f8;
  box-shadow: 0 0 0 1px #555967, 0 2px 6px rgba(0, 0, 0, 0.5);
  cursor: grab;
  transition: transform 0.12s ease, box-shadow 0.12s ease;
  appearance: none;
  -webkit-appearance: none;
}
.a3d-avatar-slider__input::-moz-range-thumb {
  width: 10px;
  height: 10px;
  border: 2px solid #1a1b20;
  border-radius: 50%;
  background: #f1f3f8;
  box-shadow: 0 0 0 1px #555967, 0 2px 6px rgba(0, 0, 0, 0.5);
  cursor: grab;
  transition: transform 0.12s ease, box-shadow 0.12s ease;
}
.a3d-avatar-slider__input:hover::-webkit-slider-thumb {
  transform: scale(1.08);
  box-shadow: 0 0 0 1px #737887, 0 2px 8px rgba(0, 0, 0, 0.55);
}
.a3d-avatar-slider__input:hover::-moz-range-thumb {
  transform: scale(1.08);
  box-shadow: 0 0 0 1px #737887, 0 2px 8px rgba(0, 0, 0, 0.55);
}
.a3d-avatar-slider__input:active::-webkit-slider-thumb {
  transform: scale(1.16);
  cursor: grabbing;
}
.a3d-avatar-slider__input:active::-moz-range-thumb {
  transform: scale(1.16);
  cursor: grabbing;
}
.a3d-avatar-slider__input:focus-visible {
  outline: 2px solid var(--a3d-accent);
  outline-offset: 4px;
}
.a3d-avatar-footer {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-top: 12px;
  padding-top: 10px;
  border-top: 1px solid rgba(255, 255, 255, 0.055);
}
.a3d-avatar-hint {
  color: #717481;
  font-size: 9px;
  letter-spacing: 0.02em;
}
.a3d-avatar-reset {
  display: inline-flex;
  flex: none;
  align-items: center;
  justify-content: center;
  height: 24px;
  padding: 0 9px;
  border: 1px solid #353842;
  border-radius: 6px;
  background: var(--a3d-surface);
  color: #c8cbd4;
  font: inherit;
  font-size: 9.5px;
  font-weight: 600;
  cursor: pointer;
  transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
}
.a3d-avatar-reset:hover {
  border-color: #4b505f;
  background: #2b2e37;
  color: #fff;
}
.a3d-avatar-reset:active { transform: translateY(1px); }
.a3d-avatar-reset:focus-visible {
  outline: 2px solid var(--a3d-accent);
  outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
  .a3d-avatar-panel *,
  .a3d-avatar-panel *::before,
  .a3d-avatar-panel *::after {
    transition: none !important;
  }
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

function clampToSpec(spec: SliderSpec, value: number): number {
  if (!Number.isFinite(value)) return spec.min;
  return Math.round(Math.min(spec.max, Math.max(spec.min, value)));
}

function sanitizeMeasurements(m: AvatarMeasurements): AvatarMeasurements {
  return {
    bustCm: clampToSpec(SLIDER_BY_KEY.bustCm, m.bustCm),
    waistCm: clampToSpec(SLIDER_BY_KEY.waistCm, m.waistCm),
    hipCm: clampToSpec(SLIDER_BY_KEY.hipCm, m.hipCm),
    heightCm: clampToSpec(SLIDER_BY_KEY.heightCm, m.heightCm),
  };
}

function getSpec(key: string | undefined): SliderSpec | null {
  if (!key) return null;
  if (!Object.prototype.hasOwnProperty.call(SLIDER_BY_KEY, key)) return null;
  return SLIDER_BY_KEY[key as MeasurementKey];
}

function paintSlider(input: HTMLInputElement, spec: SliderSpec, value: number): void {
  const ratio = Math.max(0, Math.min(1, (value - spec.min) / (spec.max - spec.min)));
  input.style.setProperty('--a3d-fill', `${(ratio * 100).toFixed(2)}%`);
}

export class AvatarPanel {
  private readonly container: HTMLElement;
  private readonly callbacks: AvatarPanelCallbacks;
  private readonly uid: number;

  private gender: AvatarGender = 'female';
  private measurements: AvatarMeasurements = getDefaultMeasurements('female');
  private collapsed = false;

  constructor(container: HTMLElement, callbacks: AvatarPanelCallbacks) {
    this.container = container;
    this.callbacks = callbacks;
    this.uid = ++panelInstance;
    injectStyles();
  }

  render(gender: 'female' | 'male', m: AvatarMeasurements): void {
    const incoming = sanitizeMeasurements(m);

    // If the user is currently dragging, keep the local value for that slider
    // even when the parent echoes a slightly stale model back to us.
    const active = typeof document === 'undefined' ? null : document.activeElement;
    for (const spec of SLIDERS) {
      if (
        active instanceof HTMLInputElement &&
        active.dataset.measure === spec.key &&
        this.container.contains(active)
      ) {
        incoming[spec.key] = this.measurements[spec.key];
      }
    }

    this.gender = gender;
    this.measurements = incoming;

    if (!this.getRoot()) {
      this.build();
      return;
    }

    this.sync();
  }

  private getRoot(): HTMLElement | null {
    return this.container.querySelector<HTMLElement>('.a3d-avatar-panel');
  }

  private build(): void {
    const sliders = SLIDERS.map((spec) => {
      const inputId = `a3d-avatar-range-${this.uid}-${spec.key}`;
      return `<div class="a3d-avatar-slider">
        <div class="a3d-avatar-slider__head">
          <label class="a3d-avatar-slider__label" for="${inputId}">${spec.label}</label>
          <output class="a3d-avatar-slider__value" data-readout="${spec.key}" for="${inputId}">${this.measurements[spec.key]} cm</output>
        </div>
        <input class="a3d-avatar-slider__input" id="${inputId}" type="range" min="${spec.min}" max="${spec.max}" step="1" value="${this.measurements[spec.key]}" data-measure="${spec.key}" />
      </div>`;
    }).join('');

    this.container.innerHTML = `
      <div class="a3d-avatar-panel${this.collapsed ? ' is-collapsed' : ''}" role="region" aria-label="Body measurements" data-gender="${this.gender}">
        <button class="a3d-avatar-header" type="button" data-role="toggle" aria-expanded="${this.collapsed ? 'false' : 'true'}" aria-controls="a3d-avatar-body-${this.uid}">
          <span class="a3d-avatar-heading">
            <span class="a3d-avatar-dot" aria-hidden="true"></span>
            <span class="a3d-avatar-titles">
              <span class="a3d-avatar-title">Body Measurements</span>
              <span class="a3d-avatar-subtitle" data-role="gender">${this.gender === 'female' ? 'Female' : 'Male'} · cm</span>
            </span>
          </span>
          <svg class="a3d-avatar-chevron" viewBox="0 0 12 12" fill="none" aria-hidden="true" focusable="false">
            <path d="M3 4.5 6 7.5 9 4.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
        </button>
        <div class="a3d-avatar-body" id="a3d-avatar-body-${this.uid}" data-role="body"${this.collapsed ? ' hidden' : ''}>
          <div class="a3d-avatar-sliders">${sliders}</div>
          <div class="a3d-avatar-footer">
            <span class="a3d-avatar-hint">Drag to reshape</span>
            <button class="a3d-avatar-reset" type="button" data-role="reset">Reset Defaults</button>
          </div>
        </div>
      </div>
    `;

    this.bindEvents();
    this.sync();
  }

  private bindEvents(): void {
    const root = this.getRoot();
    if (!root) return;

    root.querySelector<HTMLButtonElement>('[data-role="toggle"]')?.addEventListener('click', () => {
      this.setCollapsed(!this.collapsed);
    });

    root.querySelector<HTMLButtonElement>('[data-role="reset"]')?.addEventListener('click', () => {
      this.resetToDefaults();
    });

    root.querySelectorAll<HTMLInputElement>('input[data-measure]').forEach((input) => {
      input.addEventListener('input', () => {
        const spec = getSpec(input.dataset.measure);
        if (!spec) return;

        const value = clampToSpec(spec, Number(input.value));
        if (input.value !== String(value)) input.value = String(value);

        this.measurements[spec.key] = value;
        this.writeReadout(spec.key, value);
        paintSlider(input, spec, value);
        this.callbacks.onChangeMeasurements({ ...this.measurements });
      });
    });
  }

  private setCollapsed(collapsed: boolean): void {
    this.collapsed = collapsed;

    const root = this.getRoot();
    if (!root) return;

    root.classList.toggle('is-collapsed', collapsed);

    const toggle = root.querySelector<HTMLButtonElement>('[data-role="toggle"]');
    toggle?.setAttribute('aria-expanded', String(!collapsed));

    const body = root.querySelector<HTMLElement>('[data-role="body"]');
    if (body) body.hidden = collapsed;
  }

  private resetToDefaults(): void {
    this.measurements = { ...getDefaultMeasurements(this.gender) };
    this.sync(true);
    this.callbacks.onResetMeasurements();
  }

  private writeReadout(key: MeasurementKey, value: number): void {
    const readout = this.container.querySelector<HTMLOutputElement>(`[data-readout="${key}"]`);
    if (readout) readout.textContent = `${value} cm`;
  }

  private sync(force = false): void {
    const root = this.getRoot();
    if (!root) return;

    root.dataset.gender = this.gender;
    const genderLabel = root.querySelector<HTMLElement>('[data-role="gender"]');
    if (genderLabel) {
      genderLabel.textContent = `${this.gender === 'female' ? 'Female' : 'Male'} · cm`;
    }

    const active = typeof document === 'undefined' ? null : document.activeElement;

    for (const spec of SLIDERS) {
      const input = root.querySelector<HTMLInputElement>(`input[data-measure="${spec.key}"]`);
      if (!input) continue;

      const value = this.measurements[spec.key];
      if (force || active !== input) {
        input.value = String(value);
      } else {
        // Keep the in-flight drag value authoritative while focused.
        this.measurements[spec.key] = clampToSpec(spec, Number(input.value));
      }

      const current = this.measurements[spec.key];
      this.writeReadout(spec.key, current);
      paintSlider(input, spec, current);
    }
  }
}
