import { describe, expect, it } from 'vitest';
import { createBodiceALineDress } from '../src/pattern/presets';
import { DEFAULT_FABRICS } from '../src/fabric/presets';
import { getDefaultMeasurements } from '../src/sim/avatar';
import { parseProjectJson, serializeProject } from '../src/project/storage';
import type { GarmentProject } from '../src/types';

describe('project storage', () => {
  it('round-trips a full GarmentProject through serializeProject / parseProjectJson', () => {
    const dress = createBodiceALineDress();
    const project: GarmentProject = {
      name: 'Christmas Dress',
      panels: dress.panels,
      seams: dress.seams,
      fabrics: DEFAULT_FABRICS,
      selectedPanelId: dress.panels[0]?.id ?? null,
      avatarGender: 'female',
      measurements: getDefaultMeasurements('female'),
    };
    const json = serializeProject(project);
    const restored = parseProjectJson(json);
    expect(restored).not.toBeNull();
    expect(restored!.name).toBe('Christmas Dress');
    expect(restored!.panels.length).toBe(4);
    expect(restored!.seams.length).toBe(dress.seams.length);
    expect(restored!.fabrics.length).toBe(DEFAULT_FABRICS.length);
    expect(restored!.measurements?.waistCm).toBe(68);
  });

  it('returns null gracefully on invalid JSON or bad schema', () => {
    expect(parseProjectJson('not json')).toBeNull();
    expect(parseProjectJson('{}')).toBeNull();
    expect(parseProjectJson('{"panels":"bad","seams":[],"fabrics":[]}')).toBeNull();
  });
});
