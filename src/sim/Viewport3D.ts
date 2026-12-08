// Atelier 3D — 3D WebGPU Studio Viewport (Orbit + 3D Grab/Pin, Skinned MakeHuman Avatars, Fit Heatmap, PNG Snapshot)
import type { AvatarMeasurements } from '../types';
import { type AvatarGender } from './avatar';
import { deformSkinnedVertices, SKINNED_VERTEX_STRIDE, type LoadedAvatarMesh } from './avatarLoader';
import type { NedoSolver } from './NedoSolver';
import {
  getFigureColor,
  packStudioUniforms,
  STUDIO_SCENES,
  STUDIO_UNIFORM_BYTES,
  type FigureFinishId,
  type StudioSceneId,
} from './studioScenes';

export type Viewport3DTool = 'orbit' | 'grab';

export interface GrabState {
  active: boolean;
  vertexIndex: number;
  target: [number, number, number];
  strength: number;
}

function mat4Perspective(fovy: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovy / 2);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function mat4LookAt(eye: number[], target: number[], up: number[]): Float32Array {
  let zx = eye[0]! - target[0]!, zy = eye[1]! - target[1]!, zz = eye[2]! - target[2]!;
  const zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1]! * zz - up[2]! * zy;
  let xy = up[2]! * zx - up[0]! * zz;
  let xz = up[0]! * zy - up[1]! * zx;
  const xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl; xy /= xl; xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  return new Float32Array([
    xx, yx, zx, 0,
    xy, yy, zy, 0,
    xz, yz, zz, 0,
    -(xx * eye[0]! + xy * eye[1]! + xz * eye[2]!),
    -(yx * eye[0]! + yy * eye[1]! + yz * eye[2]!),
    -(zx * eye[0]! + zy * eye[1]! + zz * eye[2]!),
    1,
  ]);
}

function mat4Mul(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r]! * b[c * 4 + 0]! +
        a[1 * 4 + r]! * b[c * 4 + 1]! +
        a[2 * 4 + r]! * b[c * 4 + 2]! +
        a[3 * 4 + r]! * b[c * 4 + 3]!;
    }
  }
  return out;
}

function mat4Invert(m: Float32Array): Float32Array {
  const out = new Float32Array(16);
  const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!, a03 = m[3]!;
  const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!, a13 = m[7]!;
  const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!, a23 = m[11]!;
  const a30 = m[12]!, a31 = m[13]!, a32 = m[14]!, a33 = m[15]!;
  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    out[0] = 1; out[5] = 1; out[10] = 1; out[15] = 1;
    return out;
  }
  det = 1.0 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

export class Viewport3D {
  readonly device: GPUDevice;
  readonly canvas: HTMLCanvasElement;
  private context: GPUCanvasContext;
  private camBuf: GPUBuffer;
  private studioBuf: GPUBuffer;
  private boneMatsBuf: GPUBuffer;
  private avatarVB: GPUBuffer | null = null;
  private avatarIB: GPUBuffer | null = null;
  private avatarIndexCount = 0;

  // Pipelines
  private clothPipeline: GPURenderPipeline;
  private staticPipeline: GPURenderPipeline;
  private backdropPipeline: GPURenderPipeline;
  private floorPipeline: GPURenderPipeline;
  private shadowClothPipeline: GPURenderPipeline;
  private shadowStaticPipeline: GPURenderPipeline;

  // Bind group layouts (explicit, so unused bindings never trigger validation errors)
  private bglCloth0: GPUBindGroupLayout;
  private bglShadowCloth0: GPUBindGroupLayout;
  private bglEnv2: GPUBindGroupLayout;

  // Bind groups
  private sceneBG: GPUBindGroup; // group 0 for backdrop, floor, static
  private formBG1: GPUBindGroup; // group 1 (bone matrices) for static
  private envBG: GPUBindGroup; // group 2 (360 env panorama)
  private envSampler: GPUSampler;
  private envFallbackTex: GPUTexture;
  private envCache = new Map<string, GPUTexture>();
  private shadowStaticBG: GPUBindGroup;
  private clothBG: GPUBindGroup | null = null;
  private shadowClothBG: GPUBindGroup | null = null;

  // Shadow map
  private shadowTex: GPUTexture;
  private shadowSampler: GPUSampler;

  private depthTex: GPUTexture | null = null;
  private boundSolver: NedoSolver | null = null;

  yaw = 0.36;
  pitch = 0.10;
  dist = 2.15;
  targetY = -0.14;
  avatarGender: AvatarGender = 'female';
  sceneId: StudioSceneId = 'daylight-loft';
  figureFinish: FigureFinishId = 'bisque';
  floorY = -0.97;
  showDressForm = true;
  turntable = false;
  heatmapMode = false;
  arrangeMode = false;
  tool: Viewport3DTool = 'orbit';
  onPanelSelect?: (panelIndex: number) => void;
  onPanelArrangeCommit?: (panelIndex: number, dx: number, dy: number, dz: number) => void;

  readonly grab: GrabState = {
    active: false,
    vertexIndex: -1,
    target: [0, 0, 0],
    strength: 12.0,
  };

  private pendingSnapshot: string | null = null;
  private grabDepth = 1.5;

  constructor(device: GPUDevice, canvas: HTMLCanvasElement, renderWgsl: string) {
    this.device = device;
    this.canvas = canvas;
    const ctx = canvas.getContext('webgpu');
    if (!ctx) throw new Error('Could not initialize WebGPU canvas context');
    this.context = ctx;
    const format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format, alphaMode: 'opaque' });

    const mod = device.createShaderModule({ label: 'atelier_render', code: renderWgsl });

    // ---------------------------------------------------------------------
    // Explicit bind group layouts.
    //
    // With `layout: 'auto'` a pipeline only exposes the bindings its shaders
    // statically reference, which makes it impossible to share bind groups
    // between the backdrop / floor / avatar pipelines. Explicit layouts are
    // allowed to declare bindings the shader does not use, so a single bind
    // group covers every pipeline that shares a slot.
    // ---------------------------------------------------------------------
    const visAll = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

    const sceneEntries = (): GPUBindGroupLayoutEntry[] => [
      { binding: 0, visibility: visAll, buffer: { type: 'uniform' } }, // cam
      { binding: 1, visibility: visAll, buffer: { type: 'uniform' } }, // studio
      { binding: 2, visibility: visAll, texture: { sampleType: 'depth' } }, // shadow_map
      { binding: 3, visibility: visAll, sampler: { type: 'comparison' } }, // shadow_sampler
    ];
    const clothStorageEntries = (): GPUBindGroupLayoutEntry[] => [
      { binding: 4, visibility: visAll, buffer: { type: 'read-only-storage' } }, // positions
      { binding: 5, visibility: visAll, buffer: { type: 'read-only-storage' } }, // uvs
      { binding: 6, visibility: visAll, buffer: { type: 'read-only-storage' } }, // vert_colors
      { binding: 7, visibility: visAll, buffer: { type: 'read-only-storage' } }, // vert_normals
    ];

    this.bglCloth0 = device.createBindGroupLayout({
      label: 'scene_bgl_cloth0',
      entries: [...sceneEntries(), ...clothStorageEntries()],
    });
    // Shadow passes cannot bind the shadow map they are rendering into, so
    // these layouts only include cam/studio (plus the cloth storage buffer).
    this.bglShadowCloth0 = device.createBindGroupLayout({
      label: 'scene_bgl_shadow_cloth0',
      entries: [
        { binding: 0, visibility: visAll, buffer: { type: 'uniform' } }, // cam
        { binding: 1, visibility: visAll, buffer: { type: 'uniform' } }, // studio (holds light matrix)
        { binding: 4, visibility: visAll, buffer: { type: 'read-only-storage' } }, // positions
      ],
    });
    const bglMain0 = device.createBindGroupLayout({
      label: 'scene_bgl_main0',
      entries: sceneEntries(),
    });
    const bglBones1 = device.createBindGroupLayout({
      label: 'scene_bgl_bones1',
      entries: [{ binding: 0, visibility: visAll, buffer: { type: 'read-only-storage' } }],
    });
    const bglShadowStatic0 = device.createBindGroupLayout({
      label: 'scene_bgl_shadow_static0',
      entries: [
        { binding: 0, visibility: visAll, buffer: { type: 'uniform' } }, // cam
        { binding: 1, visibility: visAll, buffer: { type: 'uniform' } }, // studio
      ],
    });
    this.bglEnv2 = device.createBindGroupLayout({
      label: 'scene_bgl_env2',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });

    const mainLayout = device.createPipelineLayout({ label: 'studio_main_layout', bindGroupLayouts: [bglMain0, bglBones1, this.bglEnv2] });
    const formLayout = device.createPipelineLayout({ label: 'studio_form_layout', bindGroupLayouts: [bglMain0, bglBones1, this.bglEnv2] });
    const clothLayout = device.createPipelineLayout({ label: 'studio_cloth_layout', bindGroupLayouts: [this.bglCloth0, bglBones1, this.bglEnv2] });
    const shadowClothLayout = device.createPipelineLayout({ label: 'studio_shadow_cloth_layout', bindGroupLayouts: [this.bglShadowCloth0] });
    const shadowStaticLayout = device.createPipelineLayout({ label: 'studio_shadow_static_layout', bindGroupLayouts: [bglShadowStatic0, bglBones1] });

    const skinnedBuffers: GPUVertexBufferLayout = {
      arrayStride: SKINNED_VERTEX_STRIDE,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'uint8x4' },
        { shaderLocation: 3, offset: 28, format: 'float32x4' },
      ],
    };

    // --- Studio backdrop (full-screen 3 verts, depth always / no depth write) ---
    this.backdropPipeline = device.createRenderPipeline({
      label: 'studio_backdrop',
      layout: mainLayout,
      vertex: { module: mod, entryPoint: 'backdrop_vs' },
      fragment: { module: mod, entryPoint: 'backdrop_fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
    });

    // --- Floor (6 verts, alpha blended, no depth write) ---
    this.floorPipeline = device.createRenderPipeline({
      label: 'studio_floor',
      layout: mainLayout,
      vertex: { module: mod, entryPoint: 'floor_vs' },
      fragment: {
        module: mod,
        entryPoint: 'floor_fs',
        targets: [{
          format,
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });

    // --- Avatar (skinned, depth-writing) ---
    this.staticPipeline = device.createRenderPipeline({
      label: 'form_render',
      layout: formLayout,
      vertex: {
        module: mod,
        entryPoint: 'static_vs',
        buffers: [skinnedBuffers],
      },
      fragment: { module: mod, entryPoint: 'static_fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // --- Cloth (storage-buffer driven, depth-writing) ---
    this.clothPipeline = device.createRenderPipeline({
      label: 'cloth_render',
      layout: clothLayout,
      vertex: { module: mod, entryPoint: 'cloth_vs' },
      fragment: { module: mod, entryPoint: 'cloth_fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    // --- Shadow passes (depth-only, no fragment stage) ---
    this.shadowClothPipeline = device.createRenderPipeline({
      label: 'shadow_cloth',
      layout: shadowClothLayout,
      vertex: { module: mod, entryPoint: 'shadow_cloth_vs' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2,
      },
    });

    this.shadowStaticPipeline = device.createRenderPipeline({
      label: 'shadow_static',
      layout: shadowStaticLayout,
      vertex: {
        module: mod,
        entryPoint: 'shadow_static_vs',
        buffers: [skinnedBuffers],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2,
      },
    });

    this.camBuf = device.createBuffer({
      size: 160, // view_proj (64) + inv_view_proj (64) + eye_pos (16) + color/heatmap (16)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.studioBuf = device.createBuffer({
      label: 'studio_uniforms',
      size: STUDIO_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // 24 column-major identity mat4x4 bone skinning matrices
    const initBones = new Float32Array(24 * 16);
    for (let b = 0; b < 24; b++) {
      initBones[b * 16 + 0] = 1;
      initBones[b * 16 + 5] = 1;
      initBones[b * 16 + 10] = 1;
      initBones[b * 16 + 15] = 1;
    }
    this.boneMatsBuf = device.createBuffer({
      size: initBones.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.boneMatsBuf, 0, initBones);

    // 1024x1024 depth-only shadow map + comparison sampler.
    this.shadowTex = device.createTexture({
      label: 'shadow_map',
      size: [1024, 1024],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowSampler = device.createSampler({
      label: 'shadow_sampler',
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
    });

    this.envSampler = device.createSampler({
      label: 'env_panorama_sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
    });
    this.envFallbackTex = device.createTexture({
      label: 'env_fallback_1x1',
      size: [1, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.envFallbackTex },
      new Uint8Array([128, 128, 128, 255]),
      { bytesPerRow: 4 },
      [1, 1],
    );
    this.envBG = device.createBindGroup({
      label: 'env_bg_fallback',
      layout: this.bglEnv2,
      entries: [
        { binding: 0, resource: this.envFallbackTex.createView() },
        { binding: 1, resource: this.envSampler },
      ],
    });

    const shadowView = this.shadowTex.createView();
    this.sceneBG = device.createBindGroup({
      label: 'scene_main_bg',
      layout: bglMain0,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.studioBuf } },
        { binding: 2, resource: shadowView },
        { binding: 3, resource: this.shadowSampler },
      ],
    });
    this.formBG1 = device.createBindGroup({
      label: 'form_bones_bg',
      layout: bglBones1,
      entries: [{ binding: 0, resource: { buffer: this.boneMatsBuf } }],
    });
    this.shadowStaticBG = device.createBindGroup({
      label: 'shadow_static_bg',
      layout: bglShadowStatic0,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.studioBuf } },
      ],
    });

    this._attachControls();
  }

  async setScene(sceneId: StudioSceneId, baseUrl: string): Promise<void> {
    this.sceneId = sceneId;
    const cfg = STUDIO_SCENES[sceneId];
    if (!cfg.envMapPath) {
      this.envBG = this.device.createBindGroup({
        label: 'env_bg_fallback',
        layout: this.bglEnv2,
        entries: [
          { binding: 0, resource: this.envFallbackTex.createView() },
          { binding: 1, resource: this.envSampler },
        ],
      });
      return;
    }

    const url = `${baseUrl}${cfg.envMapPath}`;
    let tex = this.envCache.get(url);
    if (!tex) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to fetch environment ${url} (${res.status})`);
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      tex = this.device.createTexture({
        label: `env_${sceneId}`,
        size: [bmp.width, bmp.height],
        format: 'rgba8unorm',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.device.queue.copyExternalImageToTexture(
        { source: bmp },
        { texture: tex },
        [bmp.width, bmp.height],
      );
      bmp.close();
      this.envCache.set(url, tex);
    }

    if (this.sceneId === sceneId) {
      this.envBG = this.device.createBindGroup({
        label: `env_bg_${sceneId}`,
        layout: this.bglEnv2,
        entries: [
          { binding: 0, resource: tex.createView() },
          { binding: 1, resource: this.envSampler },
        ],
      });
    }
  }

  private loadedMeshes: Partial<Record<AvatarGender, LoadedAvatarMesh>> = {};

  setLoadedAvatarMeshes(meshes: Partial<Record<AvatarGender, LoadedAvatarMesh>>): void {
    this.loadedMeshes = meshes;
  }

  updateBoneMatrices(skinMatrices: Float32Array): void {
    this.device.queue.writeBuffer(
      this.boneMatsBuf,
      0,
      skinMatrices.buffer,
      skinMatrices.byteOffset,
      Math.min(skinMatrices.byteLength, 24 * 16 * 4),
    );
  }

  rebuildAvatarMesh(gender: AvatarGender, measurements?: AvatarMeasurements): void {
    this.avatarGender = gender;
    const loaded = this.loadedMeshes[gender];
    if (!loaded) return;
    const vertBytes = deformSkinnedVertices(loaded, gender, measurements);
    const indices = loaded.indices;

    this.avatarVB?.destroy();
    this.avatarIB?.destroy();
    this.avatarVB = this.device.createBuffer({
      size: vertBytes.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.avatarVB, 0, vertBytes.buffer, vertBytes.byteOffset, vertBytes.byteLength);
    this.avatarIB = this.device.createBuffer({
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.avatarIB, 0, indices.buffer, indices.byteOffset, indices.byteLength);
    this.avatarIndexCount = indices.length;
  }

  private _cameraBasis(): {
    eye: [number, number, number];
    fwd: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
  } {
    const eye: [number, number, number] = [
      this.dist * Math.cos(this.pitch) * Math.sin(this.yaw),
      this.dist * Math.sin(this.pitch) + this.targetY,
      this.dist * Math.cos(this.pitch) * Math.cos(this.yaw),
    ];
    let fx = -eye[0], fy = this.targetY - eye[1], fz = -eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1;
    fx /= fl; fy /= fl; fz /= fl;
    let rx = -fz, ry = 0, rz = fx;
    const rl = Math.hypot(rx, ry, rz) || 1;
    rx /= rl; rz /= rl;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;
    return { eye, fwd: [fx, fy, fz], right: [rx, ry, rz], up: [ux, uy, uz] };
  }

  private _screenRay(clientX: number, clientY: number): {
    origin: [number, number, number];
    dir: [number, number, number];
  } {
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / Math.max(rect.height, 1)) * 2;
    const aspect = Math.max(rect.width, 1) / Math.max(rect.height, 1);
    const tanHalf = Math.tan(Math.PI / 8);
    const { eye, fwd, right, up } = this._cameraBasis();
    let dx = fwd[0] + right[0] * ndcX * aspect * tanHalf + up[0] * ndcY * tanHalf;
    let dy = fwd[1] + right[1] * ndcX * aspect * tanHalf + up[1] * ndcY * tanHalf;
    let dz = fwd[2] + right[2] * ndcX * aspect * tanHalf + up[2] * ndcY * tanHalf;
    const dl = Math.hypot(dx, dy, dz) || 1;
    return { origin: eye, dir: [dx / dl, dy / dl, dz / dl] };
  }

  private _attachControls(): void {
    let dragging = false;
    let panMode = false;
    let lastX = 0;
    let lastY = 0;
    let arrangeDrag: {
      panelIndex: number;
      planeNormal: [number, number, number];
      planePoint: [number, number, number];
      lastHit: [number, number, number];
      totalDelta: [number, number, number];
    } | null = null;

    const intersectPlane = (
      ray: { origin: [number, number, number]; dir: [number, number, number] },
      planePt: [number, number, number],
      planeN: [number, number, number],
    ): [number, number, number] | null => {
      const denom = ray.dir[0] * planeN[0] + ray.dir[1] * planeN[1] + ray.dir[2] * planeN[2];
      if (Math.abs(denom) < 1e-4) return null;
      const t =
        ((planePt[0] - ray.origin[0]) * planeN[0] +
          (planePt[1] - ray.origin[1]) * planeN[1] +
          (planePt[2] - ray.origin[2]) * planeN[2]) /
        denom;
      if (t <= 0.05) return null;
      return [
        ray.origin[0] + ray.dir[0] * t,
        ray.origin[1] + ray.dir[1] * t,
        ray.origin[2] + ray.dir[2] * t,
      ];
    };

    this.canvas.addEventListener('pointerdown', async (e) => {
      // In Arrange mode (simulation paused), left-dragging a floating panel moves it on its hanging plane
      if (
        this.arrangeMode &&
        this.tool !== 'grab' &&
        e.button === 0 &&
        !e.altKey &&
        !e.shiftKey &&
        this.boundSolver
      ) {
        const solver = this.boundSolver;
        const ray = this._screenRay(e.clientX, e.clientY);
        const positions = solver.getArrangePositions();
        let bestIdx = -1;
        let bestScore = Infinity;
        let bestPos: [number, number, number] = [0, 0, 0];

        for (let i = 0; i < solver.numVerts; i++) {
          const px = positions[i * 4 + 0]!;
          const py = positions[i * 4 + 1]!;
          const pz = positions[i * 4 + 2]!;
          const ox = px - ray.origin[0], oy = py - ray.origin[1], oz = pz - ray.origin[2];
          const t = ox * ray.dir[0] + oy * ray.dir[1] + oz * ray.dir[2];
          if (t <= 0.05) continue;
          const cx = ray.origin[0] + ray.dir[0] * t - px;
          const cy = ray.origin[1] + ray.dir[1] * t - py;
          const cz = ray.origin[2] + ray.dir[2] * t - pz;
          const perpDist = Math.hypot(cx, cy, cz);
          if (perpDist < 0.065 && perpDist + t * 0.015 < bestScore) {
            bestScore = perpDist + t * 0.015;
            bestIdx = i;
            bestPos = [px, py, pz];
          }
        }

        if (bestIdx >= 0) {
          const panelIndex = solver.panelIds[bestIdx]!;
          // Hanging plane aligns with the dominant horizontal viewing axis (XY from front/back, YZ from side)
          const planeNormal: [number, number, number] =
            Math.abs(Math.cos(this.yaw)) >= Math.abs(Math.sin(this.yaw)) ? [0, 0, 1] : [1, 0, 0];
          const hit = intersectPlane(ray, bestPos, planeNormal) ?? bestPos;
          arrangeDrag = {
            panelIndex,
            planeNormal,
            planePoint: [...bestPos],
            lastHit: [...hit],
            totalDelta: [0, 0, 0],
          };
          this.onPanelSelect?.(panelIndex);
          this.canvas.style.cursor = 'grabbing';
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
      }

      const wantGrab = (this.tool === 'grab' || e.altKey || e.shiftKey) && e.button === 0 && this.boundSolver;
      if (wantGrab && this.boundSolver) {
        const solver = this.boundSolver;
        const ray = this._screenRay(e.clientX, e.clientY);
        const positions = await solver.readPositions();
        let bestIdx = -1;
        let bestScore = Infinity;
        let bestT = 1.5;
        let bestPos: [number, number, number] = [0, 0, 0];

        for (let i = 0; i < solver.numVerts; i++) {
          const px = positions[i * 4 + 0]!;
          const py = positions[i * 4 + 1]!;
          const pz = positions[i * 4 + 2]!;
          const ox = px - ray.origin[0], oy = py - ray.origin[1], oz = pz - ray.origin[2];
          const t = ox * ray.dir[0] + oy * ray.dir[1] + oz * ray.dir[2];
          if (t <= 0.05) continue;
          const cx = ray.origin[0] + ray.dir[0] * t - px;
          const cy = ray.origin[1] + ray.dir[1] * t - py;
          const cz = ray.origin[2] + ray.dir[2] * t - pz;
          const perpDist = Math.hypot(cx, cy, cz);
          if (perpDist < 0.055 && perpDist + t * 0.015 < bestScore) {
            bestScore = perpDist + t * 0.015;
            bestIdx = i;
            bestT = t;
            bestPos = [px, py, pz];
          }
        }

        if (bestIdx >= 0) {
          if (e.shiftKey) {
            solver.togglePin(bestIdx, bestPos);
            return;
          }
          this.grabDepth = bestT;
          this.grab.vertexIndex = bestIdx;
          this.grab.target = [...bestPos];
          this.grab.active = true;
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
      }

      dragging = true;
      panMode = e.button === 1;
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (arrangeDrag && this.boundSolver) {
        const ray = this._screenRay(e.clientX, e.clientY);
        const hit = intersectPlane(ray, arrangeDrag.planePoint, arrangeDrag.planeNormal);
        if (hit) {
          const dx = hit[0] - arrangeDrag.lastHit[0];
          const dy = hit[1] - arrangeDrag.lastHit[1];
          const dz = hit[2] - arrangeDrag.lastHit[2];
          arrangeDrag.lastHit = hit;
          arrangeDrag.totalDelta[0] += dx;
          arrangeDrag.totalDelta[1] += dy;
          arrangeDrag.totalDelta[2] += dz;
          this.boundSolver.translatePanel(arrangeDrag.panelIndex, dx, dy, dz);
        }
        return;
      }
      if (this.grab.active) {
        const ray = this._screenRay(e.clientX, e.clientY);
        this.grab.target = [
          ray.origin[0] + ray.dir[0] * this.grabDepth,
          ray.origin[1] + ray.dir[1] * this.grabDepth,
          ray.origin[2] + ray.dir[2] * this.grabDepth,
        ];
        return;
      }
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (panMode) {
        this.targetY = Math.max(-0.8, Math.min(0.5, this.targetY + dy * 0.0025));
      } else {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.1, Math.min(1.1, this.pitch + dy * 0.008));
      }
    });

    const endDrag = () => {
      if (arrangeDrag) {
        const { panelIndex, totalDelta } = arrangeDrag;
        arrangeDrag = null;
        this.canvas.style.cursor = this.tool === 'grab' ? 'crosshair' : 'grab';
        if (Math.hypot(totalDelta[0], totalDelta[1], totalDelta[2]) > 1e-4) {
          this.onPanelArrangeCommit?.(panelIndex, totalDelta[0], totalDelta[1], totalDelta[2]);
        }
      }
      dragging = false;
      this.grab.active = false;
    };
    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);
    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.dist = Math.max(0.6, Math.min(3.8, this.dist * (1 + e.deltaY * 0.001)));
    }, { passive: false });
  }

  bindSolver(solver: NedoSolver): void {
    this.boundSolver = solver;
    const shadowView = this.shadowTex.createView();
    this.clothBG = this.device.createBindGroup({
      label: 'cloth_main_bg',
      layout: this.bglCloth0,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.studioBuf } },
        { binding: 2, resource: shadowView },
        { binding: 3, resource: this.shadowSampler },
        { binding: 4, resource: { buffer: solver.posBuf } },
        { binding: 5, resource: { buffer: solver.uvBuf } },
        { binding: 6, resource: { buffer: solver.colorBuf } },
        { binding: 7, resource: { buffer: solver.normalBuf } },
      ],
    });
    this.shadowClothBG = this.device.createBindGroup({
      label: 'cloth_shadow_bg',
      layout: this.bglShadowCloth0,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.studioBuf } },
        { binding: 4, resource: { buffer: solver.posBuf } },
      ],
    });
  }

  requestSnapshot(filename = 'atelier-3d-lookbook.png'): void {
    this.pendingSnapshot = filename;
  }

  private _ensureSize(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h || !this.depthTex) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.depthTex?.destroy();
      this.depthTex = this.device.createTexture({
        size: [w, h],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
  }

  render(encoder: GPUCommandEncoder, solver: NedoSolver | null, dtSec: number): void {
    this._ensureSize();
    if (this.turntable) {
      this.yaw += dtSec * 0.55;
    }

    const { eye } = this._cameraBasis();
    const proj = mat4Perspective(Math.PI / 4, this.canvas.width / this.canvas.height, 0.02, 20.0);
    const view = mat4LookAt(eye, [0, this.targetY, 0], [0, 1, 0]);
    const vp = mat4Mul(proj, view);
    const invVp = mat4Invert(vp);

    const figureColor = getFigureColor(this.figureFinish);
    const camData = new Float32Array(40);
    camData.set(vp, 0);
    camData.set(invVp, 16);
    camData.set([eye[0], eye[1], eye[2], 1.0], 32);
    camData.set(
      [figureColor[0], figureColor[1], figureColor[2], this.heatmapMode ? 1.0 : 0.0],
      36,
    );
    this.device.queue.writeBuffer(this.camBuf, 0, camData);

    const studioData = packStudioUniforms(this.sceneId, this.figureFinish, this.floorY);
    this.device.queue.writeBuffer(
      this.studioBuf,
      0,
      studioData.buffer as ArrayBuffer,
      studioData.byteOffset,
      studioData.byteLength,
    );

    // ------------------------------------------------------------------
    // 1) Shadow map pass (depth-only, 1024x1024 depth32float)
    // ------------------------------------------------------------------
    const shadowPass = encoder.beginRenderPass({
      label: 'shadow_pass',
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    if (this.showDressForm && this.avatarVB && this.avatarIB) {
      shadowPass.setPipeline(this.shadowStaticPipeline);
      shadowPass.setBindGroup(0, this.shadowStaticBG);
      shadowPass.setBindGroup(1, this.formBG1);
      shadowPass.setVertexBuffer(0, this.avatarVB);
      shadowPass.setIndexBuffer(this.avatarIB, 'uint32');
      shadowPass.drawIndexed(this.avatarIndexCount);
    }

    if (solver && this.shadowClothBG) {
      shadowPass.setPipeline(this.shadowClothPipeline);
      shadowPass.setBindGroup(0, this.shadowClothBG);
      shadowPass.setIndexBuffer(solver.indexBuf, 'uint32');
      shadowPass.drawIndexed(solver.numFaces * 3);
    }
    shadowPass.end();

    // ------------------------------------------------------------------
    // 2) Main studio pass: backdrop, floor, avatar, cloth
    // ------------------------------------------------------------------
    const rpass = encoder.beginRenderPass({
      label: 'studio_main_pass',
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.08, g: 0.085, b: 0.105, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthTex!.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    // Studio backdrop (full-screen triangle, 360 env or gradient)
    rpass.setPipeline(this.backdropPipeline);
    rpass.setBindGroup(0, this.sceneBG);
    rpass.setBindGroup(1, this.formBG1);
    rpass.setBindGroup(2, this.envBG);
    rpass.draw(3);

    // Floor plane (alpha blended or transparent shadow-catcher)
    rpass.setPipeline(this.floorPipeline);
    rpass.setBindGroup(0, this.sceneBG);
    rpass.setBindGroup(1, this.formBG1);
    rpass.setBindGroup(2, this.envBG);
    rpass.draw(6);

    if (this.showDressForm && this.avatarVB && this.avatarIB) {
      rpass.setPipeline(this.staticPipeline);
      rpass.setBindGroup(0, this.sceneBG);
      rpass.setBindGroup(1, this.formBG1);
      rpass.setBindGroup(2, this.envBG);
      rpass.setVertexBuffer(0, this.avatarVB);
      rpass.setIndexBuffer(this.avatarIB, 'uint32');
      rpass.drawIndexed(this.avatarIndexCount);
    }

    if (solver && this.clothBG) {
      rpass.setPipeline(this.clothPipeline);
      rpass.setBindGroup(0, this.clothBG);
      rpass.setBindGroup(1, this.formBG1);
      rpass.setBindGroup(2, this.envBG);
      rpass.setIndexBuffer(solver.indexBuf, 'uint32');
      rpass.drawIndexed(solver.numFaces * 3);
    }

    rpass.end();
  }

  flushSnapshotIfPending(): void {
    if (!this.pendingSnapshot) return;
    const filename = this.pendingSnapshot;
    this.pendingSnapshot = null;
    this.canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }, 'image/png');
  }
}
