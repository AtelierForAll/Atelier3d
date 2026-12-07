// Parametric women's size-M dress-form mannequin mesh
// Matches dress_form_radii(y) in public/shaders/physics.wgsl to sub-millimeter precision.

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function mix(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function dressFormRadii(y: number): [number, number] {
  const yc = Math.max(-0.38, Math.min(0.44, y));
  let rx = 0.125;
  let rz = 0.095;
  if (yc < -0.20) {
    const t = smoothstep(-0.38, -0.20, yc);
    rx = mix(0.155, 0.185, t);
    rz = mix(0.105, 0.128, t);
  } else if (yc < 0.00) {
    const t = smoothstep(-0.20, 0.00, yc);
    rx = mix(0.185, 0.125, t);
    rz = mix(0.128, 0.095, t);
  } else if (yc < 0.19) {
    const t = smoothstep(0.00, 0.19, yc);
    rx = mix(0.125, 0.168, t);
    rz = mix(0.095, 0.132, t);
  } else if (yc < 0.34) {
    const t = smoothstep(0.19, 0.34, yc);
    rx = mix(0.168, 0.175, t);
    rz = mix(0.132, 0.092, t);
  } else {
    const t = smoothstep(0.34, 0.44, yc);
    rx = mix(0.175, 0.058, t);
    rz = mix(0.092, 0.054, t);
  }
  return [rx, rz];
}

export function buildDressFormMesh(rings = 48, segs = 48): {
  vertices: Float32Array;
  indices: Uint32Array;
} {
  const verts: number[] = [];
  const indices: number[] = [];
  const yMin = -0.38;
  const yMax = 0.44;
  // Shrink visually by 3mm so cloth sits flush on the mannequin
  const shrink = 0.003;

  const samplePos = (y: number, phi: number): [number, number, number] => {
    const [rx, rz] = dressFormRadii(y);
    const bustBump = 0.014 * Math.exp(-((y - 0.18) ** 2) / 0.012);
    return [
      (rx - shrink) * Math.cos(phi),
      y,
      (rz - shrink) * Math.sin(phi) + bustBump,
    ];
  };

  for (let r = 0; r <= rings; r++) {
    const v = r / rings;
    const y = yMin + v * (yMax - yMin);
    const dy = 0.004;
    for (let s = 0; s <= segs; s++) {
      const phi = (s / segs) * Math.PI * 2;
      const p = samplePos(y, phi);
      const pu = samplePos(y, phi + 0.01);
      const pv = samplePos(Math.min(yMax, y + dy), phi);
      const tu = [pu[0] - p[0], pu[1] - p[1], pu[2] - p[2]];
      const tv = [pv[0] - p[0], pv[1] - p[1], pv[2] - p[2]];
      // Outward normal: cross(tv, tu)
      let nx = tv[1] * tu[2] - tv[2] * tu[1];
      let ny = tv[2] * tu[0] - tv[0] * tu[2];
      let nz = tv[0] * tu[1] - tv[1] * tu[0];
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      verts.push(p[0], p[1], p[2], nx, ny, nz);
    }
  }

  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * (segs + 1) + s;
      const b = a + (segs + 1);
      indices.push(a, a + 1, b, b, a + 1, b + 1);
    }
  }

  // Add top neck cap & bottom cap
  const addCap = (y: number, up: boolean) => {
    const centerIdx = verts.length / 6;
    const bustBump = 0.014 * Math.exp(-((y - 0.18) ** 2) / 0.012);
    verts.push(0, y, bustBump, 0, up ? 1 : -1, 0);
    const ringStart = verts.length / 6;
    for (let s = 0; s <= segs; s++) {
      const phi = (s / segs) * Math.PI * 2;
      const p = samplePos(y, phi);
      verts.push(p[0], p[1], p[2], 0, up ? 1 : -1, 0);
    }
    for (let s = 0; s < segs; s++) {
      if (up) indices.push(centerIdx, ringStart + s + 1, ringStart + s);
      else indices.push(centerIdx, ringStart + s, ringStart + s + 1);
    }
  };
  addCap(yMax, true);
  addCap(yMin, false);

  // Add wooden dress-form stand pole down to floor (-0.75m)
  const poleStart = verts.length / 6;
  const poleR = 0.014;
  const poleSegs = 16;
  for (let r = 0; r <= 1; r++) {
    const y = r === 0 ? -0.75 : yMin;
    for (let s = 0; s <= poleSegs; s++) {
      const phi = (s / poleSegs) * Math.PI * 2;
      const c = Math.cos(phi);
      const sn = Math.sin(phi);
      verts.push(poleR * c, y, poleR * sn, c, 0, sn);
    }
  }
  for (let s = 0; s < poleSegs; s++) {
    const a = poleStart + s;
    const b = a + (poleSegs + 1);
    indices.push(a, a + 1, b, b, a + 1, b + 1);
  }

  return {
    vertices: new Float32Array(verts),
    indices: new Uint32Array(indices),
  };
}
