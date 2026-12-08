// Atelier 3D — Multi-Panel Garment + Stitch + 3D SDF Texture WebGPU NeDO Solver
import type { GarmentMeshData } from '../types';
import type { LoadedAvatarSdf } from './avatarLoader';

const MAX_PARTS = 128;
const INITIAL_SCALE = 1e-4;

export interface NedoShaderBundle {
  physics: string;
  common: string;
  reduce: string;
  encode: string;
  update: string;
  scale: string;
  apply: string;
}

export class NedoSolver {
  readonly device: GPUDevice;
  readonly numVerts: number;
  readonly numFaces: number;
  readonly numHinges: number;
  readonly numStitches: number;
  readonly numParts: number;

  readonly posBuf: GPUBuffer;
  readonly uvBuf: GPUBuffer;
  readonly colorBuf: GPUBuffer;
  readonly normalBuf: GPUBuffer; // aliases inertialBuf (holds smooth normals post-step)
  readonly indexBuf: GPUBuffer;

  private simParamsBuf: GPUBuffer;
  private nnParamsBuf: GPUBuffer;
  private velBuf: GPUBuffer;
  private inertialBuf: GPUBuffer;
  private candidateBuf: GPUBuffer;
  private pinTargetsBuf: GPUBuffer;
  private massBuf: GPUBuffer;
  private facesBuf: GPUBuffer;
  private dmInvBuf: GPUBuffer;
  private faceAreaBuf: GPUBuffer;
  private faceMatBuf: GPUBuffer;
  private hingesBuf: GPUBuffer;
  private hingeWeightBuf: GPUBuffer;
  private stitchesBuf: GPUBuffer;
  private vertElemPtrBuf: GPUBuffer;
  private vertElemSlotsBuf: GPUBuffer;
  private elemGradBuf: GPUBuffer;
  private neighborsBuf: GPUBuffer;
  private rowPtrBuf: GPUBuffer;
  private weightsBuf: GPUBuffer;
  private gradBuf: GPUBuffer;
  private rawGradBuf: GPUBuffer;
  private lastGradBuf: GPUBuffer;
  private lastUpdateBuf: GPUBuffer;
  private h0Buf: GPUBuffer;
  private vBuf: GPUBuffer;
  private directionBuf: GPUBuffer;
  private poolBuf: GPUBuffer;
  private scalarsBuf: GPUBuffer;

  private pPrepare!: GPUComputePipeline;
  private pVertGrad!: GPUComputePipeline;
  private pStretchGrad!: GPUComputePipeline;
  private pBendGrad!: GPUComputePipeline;
  private pStitchGrad!: GPUComputePipeline;
  private pGatherGrad!: GPUComputePipeline;
  private pFinish!: GPUComputePipeline;
  private pFaceNormals!: GPUComputePipeline;
  private pSmoothNormals!: GPUComputePipeline;
  private pReduce1!: GPUComputePipeline;
  private pReduce2!: GPUComputePipeline;
  private pEncode!: GPUComputePipeline;
  private pUpdate!: GPUComputePipeline;
  private pScale!: GPUComputePipeline;
  private pApply!: GPUComputePipeline;

  private bgPrepare!: GPUBindGroup;
  private bgVertGrad!: GPUBindGroup;
  private bgVertGrad1!: GPUBindGroup;
  private bgFinish1!: GPUBindGroup;
  private sdfTex: GPUTexture | null = null;
  private sdfSampler: GPUSampler;
  private limbCapsulesBuf: GPUBuffer;
  private sdfMin: [number, number, number] = [-0.5, -1.0, -0.3];
  private sdfMax: [number, number, number] = [0.5, 0.7, 0.3];
  private bgStretch0!: GPUBindGroup;
  private bgStretch1!: GPUBindGroup;
  private bgBend0!: GPUBindGroup;
  private bgBend1!: GPUBindGroup;
  private bgBend2!: GPUBindGroup;
  private bgStitch0!: GPUBindGroup;
  private bgStitch1!: GPUBindGroup;
  private bgStitch2!: GPUBindGroup;
  private bgGather0!: GPUBindGroup;
  private bgGather1!: GPUBindGroup;
  private bgGather2!: GPUBindGroup;
  private bgFinish!: GPUBindGroup;
  private bgFaceNorm0!: GPUBindGroup;
  private bgFaceNorm1!: GPUBindGroup;
  private bgSmoothNorm0!: GPUBindGroup;
  private bgSmoothNorm1!: GPUBindGroup;
  private bgSmoothNorm2!: GPUBindGroup;
  private bgRed0!: GPUBindGroup;
  private bgRed1!: GPUBindGroup;
  private bgRed2_0!: GPUBindGroup;
  private bgRed2_1!: GPUBindGroup;
  private bgEnc0!: GPUBindGroup;
  private bgEnc1!: GPUBindGroup;
  private bgUpd0!: GPUBindGroup;
  private bgUpd1!: GPUBindGroup;
  private bgScale0!: GPUBindGroup;
  private bgScale1!: GPUBindGroup;
  private bgApply0!: GPUBindGroup;
  private bgApply1!: GPUBindGroup;

  readonly panelIds: Uint32Array;
  private arrangePositionsCPU: Float32Array;
  private pinTargetsCPU: Float32Array;
  private readbackBuf: GPUBuffer;
  private allBuffers: GPUBuffer[] = [];

  constructor(
    device: GPUDevice,
    shaders: NedoShaderBundle,
    weightsF32: Float32Array,
    mesh: GarmentMeshData,
    avatarSdf: LoadedAvatarSdf,
  ) {
    this.device = device;
    this.numVerts = mesh.numVerts;
    this.numFaces = mesh.numFaces;
    this.numHinges = mesh.numHinges;
    this.numStitches = mesh.numStitches;
    this.numParts = Math.min(MAX_PARTS, Math.max(1, Math.ceil(this.numVerts / 128)));

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this.simParamsBuf = this._emptyBuf(224, U); // 14 x vec4 (includes mat4x4 inv_pelvis)
    this.nnParamsBuf = this._buf(new Uint32Array([this.numVerts, this.numParts, 0, 0]), U);
    this.limbCapsulesBuf = this._emptyBuf(8 * 8 * 4, S); // 16 x vec4 (8 limb capsules)

    this.panelIds = new Uint32Array(mesh.panelIds);
    this.arrangePositionsCPU = new Float32Array(mesh.positions);
    this.posBuf = this._buf(mesh.positions, S);
    this.velBuf = this._buf(mesh.velocities, S);
    this.inertialBuf = this._buf(mesh.positions, S);
    this.normalBuf = this.inertialBuf;
    this.candidateBuf = this._buf(mesh.positions, S);
    this.pinTargetsCPU = new Float32Array(mesh.pinTargets);
    this.pinTargetsBuf = this._buf(mesh.pinTargets, S);
    this.readbackBuf = this._emptyBuf(this.numVerts * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    this.uvBuf = this._buf(mesh.uvs, GPUBufferUsage.STORAGE);
    this.colorBuf = this._buf(mesh.vertexColors, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.indexBuf = this._buf(mesh.indexBuffer, GPUBufferUsage.INDEX);

    this.massBuf = this._buf(mesh.vertexMass, S);
    this.facesBuf = this._buf(mesh.facesU32, S);
    this.dmInvBuf = this._buf(mesh.dmInv, S);
    this.faceAreaBuf = this._buf(mesh.faceArea, S);

    const faceMat = new Float32Array(Math.max(1, this.numFaces) * 4);
    for (let f = 0; f < this.numFaces; f++) {
      faceMat[f * 4 + 0] = mesh.faceMu[f];
      faceMat[f * 4 + 1] = mesh.faceBulk[f];
      faceMat[f * 4 + 2] = mesh.faceSlope[f];
      faceMat[f * 4 + 3] = 0;
    }
    this.faceMatBuf = this._buf(faceMat, S);

    this.hingesBuf = this._buf(mesh.hingesU32, S);
    this.hingeWeightBuf = this._buf(mesh.hingeWeightF32, S);
    this.stitchesBuf = this._buf(mesh.stitchesU32, S);
    this.vertElemPtrBuf = this._buf(mesh.vertElemPtr, S);
    this.vertElemSlotsBuf = this._buf(mesh.vertElemSlots, S);

    const totalElemSlots = Math.max(1, this.numFaces * 3 + this.numHinges * 4 + this.numStitches * 2);
    this.elemGradBuf = this._emptyBuf(totalElemSlots * 16, S);

    this.neighborsBuf = this._buf(mesh.neighbors, S);
    this.rowPtrBuf = this._buf(mesh.rowPtr, S);
    this.weightsBuf = this._buf(weightsF32, GPUBufferUsage.STORAGE);

    const N = this.numVerts;
    this.gradBuf = this._emptyBuf(N * 3 * 4, S);
    this.rawGradBuf = this._emptyBuf(N * 3 * 4, S);
    this.lastGradBuf = this._emptyBuf(N * 3 * 4, S);
    this.lastUpdateBuf = this._emptyBuf(N * 3 * 4, S);
    this.h0Buf = this._emptyBuf(N * 96 * 4, S);
    this.vBuf = this._emptyBuf(N * 96 * 4, S);
    this.directionBuf = this._emptyBuf(N * 3 * 4, S);
    this.poolBuf = this._emptyBuf(96 * 4, S);

    const initScalars = new Float32Array(4 + 3 * MAX_PARTS);
    const logInit = Math.log(INITIAL_SCALE);
    initScalars[0] = 1.0;
    initScalars[1] = logInit;
    initScalars[2] = logInit;
    initScalars[3] = logInit;
    this.scalarsBuf = this._buf(initScalars, S);

    this.sdfSampler = this.device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      addressModeW: 'clamp-to-edge',
    });

    this._createPipelines(shaders);
    this._createBindGroups();
    this.setAvatarSdf(avatarSdf);
  }

  setAvatarSdf(sdf: LoadedAvatarSdf): void {
    this.sdfTex?.destroy();
    this.sdfMin = [...sdf.min];
    this.sdfMax = [...sdf.max];
    this.sdfTex = this.device.createTexture({
      label: 'avatar_sdf_3d',
      size: [sdf.nx, sdf.ny, sdf.nz],
      dimension: '3d',
      format: 'r16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.sdfTex },
      sdf.dataF16.buffer,
      { offset: sdf.dataF16.byteOffset, bytesPerRow: sdf.nx * 2, rowsPerImage: sdf.ny },
      [sdf.nx, sdf.ny, sdf.nz],
    );
    this.bgVertGrad1 = this.device.createBindGroup({
      layout: this.pVertGrad.getBindGroupLayout(1),
      entries: [
        { binding: 5, resource: this.sdfTex.createView() },
        { binding: 6, resource: this.sdfSampler },
        { binding: 7, resource: { buffer: this.limbCapsulesBuf } },
      ],
    });
    this.bgFinish1 = this.device.createBindGroup({
      layout: this.pFinish.getBindGroupLayout(1),
      entries: [
        { binding: 5, resource: this.sdfTex.createView() },
        { binding: 6, resource: this.sdfSampler },
        { binding: 7, resource: { buffer: this.limbCapsulesBuf } },
      ],
    });
  }

  private _buf(data: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
    const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
    const buf = this.device.createBuffer({
      size: byteLen,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    this.allBuffers.push(buf);
    return buf;
  }

  private _emptyBuf(byteLen: number, usage: GPUBufferUsageFlags): GPUBuffer {
    const buf = this.device.createBuffer({
      size: Math.max(16, Math.ceil(byteLen / 4) * 4),
      usage,
    });
    this.allBuffers.push(buf);
    return buf;
  }

  private _createPipelines(shaders: NedoShaderBundle): void {
    const mk = (code: string, entryPoint: string, label: string) =>
      this.device.createComputePipeline({
        label,
        layout: 'auto',
        compute: {
          module: this.device.createShaderModule({ label, code }),
          entryPoint,
        },
      });

    const physMod = this.device.createShaderModule({ label: 'physics', code: shaders.physics });
    const mkPhys = (entryPoint: string) =>
      this.device.createComputePipeline({
        label: entryPoint,
        layout: 'auto',
        compute: { module: physMod, entryPoint },
      });

    this.pPrepare = mkPhys('prepare_step');
    this.pVertGrad = mkPhys('vertex_gradient');
    this.pStretchGrad = mkPhys('stretching_gradient');
    this.pBendGrad = mkPhys('bending_gradient');
    this.pStitchGrad = mkPhys('stitch_gradient');
    this.pGatherGrad = mkPhys('gather_elem_grad');
    this.pFinish = mkPhys('finish_step');
    this.pFaceNormals = mkPhys('compute_face_normals');
    this.pSmoothNormals = mkPhys('gather_smooth_normals');

    const redMod = this.device.createShaderModule({
      label: 'nedo_reduce',
      code: shaders.common + '\n' + shaders.reduce,
    });
    this.pReduce1 = this.device.createComputePipeline({
      label: 'nedo_reduce_pass1',
      layout: 'auto',
      compute: { module: redMod, entryPoint: 'nedo_reduce_pass1' },
    });
    this.pReduce2 = this.device.createComputePipeline({
      label: 'nedo_reduce_pass2',
      layout: 'auto',
      compute: { module: redMod, entryPoint: 'nedo_reduce_pass2' },
    });

    this.pEncode = mk(shaders.common + '\n' + shaders.encode, 'nedo_encode', 'nedo_encode');
    this.pUpdate = mk(shaders.common + '\n' + shaders.update, 'nedo_update', 'nedo_update');
    this.pScale = mk(shaders.common + '\n' + shaders.scale, 'nedo_scale_head', 'nedo_scale_head');
    this.pApply = mk(shaders.common + '\n' + shaders.apply, 'nedo_apply_update', 'nedo_apply_update');
  }

  private _bg(pipeline: GPUComputePipeline, group: number, entries: [number, GPUBuffer][]): GPUBindGroup {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(group),
      entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
  }

  private _createBindGroups(): void {
    this.bgPrepare = this._bg(this.pPrepare, 0, [
      [0, this.simParamsBuf],
      [1, this.posBuf],
      [2, this.velBuf],
      [3, this.inertialBuf],
      [4, this.candidateBuf],
      [5, this.pinTargetsBuf],
    ]);
    this.bgVertGrad = this._bg(this.pVertGrad, 0, [
      [0, this.simParamsBuf],
      [1, this.posBuf],
      [3, this.inertialBuf],
      [4, this.candidateBuf],
      [6, this.massBuf],
      [7, this.gradBuf],
    ]);
    this.bgStretch0 = this._bg(this.pStretchGrad, 0, [
      [0, this.simParamsBuf],
      [4, this.candidateBuf],
    ]);
    this.bgStretch1 = this._bg(this.pStretchGrad, 1, [
      [0, this.facesBuf],
      [1, this.dmInvBuf],
      [2, this.faceAreaBuf],
      [3, this.faceMatBuf],
      [4, this.elemGradBuf],
    ]);
    this.bgBend0 = this._bg(this.pBendGrad, 0, [
      [0, this.simParamsBuf],
      [4, this.candidateBuf],
    ]);
    this.bgBend1 = this._bg(this.pBendGrad, 1, [[4, this.elemGradBuf]]);
    this.bgBend2 = this._bg(this.pBendGrad, 2, [
      [0, this.hingesBuf],
      [1, this.hingeWeightBuf],
    ]);
    this.bgStitch0 = this._bg(this.pStitchGrad, 0, [
      [0, this.simParamsBuf],
      [4, this.candidateBuf],
    ]);
    this.bgStitch1 = this._bg(this.pStitchGrad, 1, [[4, this.elemGradBuf]]);
    this.bgStitch2 = this._bg(this.pStitchGrad, 2, [[2, this.stitchesBuf]]);
    this.bgGather0 = this._bg(this.pGatherGrad, 0, [
      [0, this.simParamsBuf],
      [7, this.gradBuf],
    ]);
    this.bgGather1 = this._bg(this.pGatherGrad, 1, [[4, this.elemGradBuf]]);
    this.bgGather2 = this._bg(this.pGatherGrad, 2, [
      [3, this.vertElemPtrBuf],
      [4, this.vertElemSlotsBuf],
    ]);
    this.bgFinish = this._bg(this.pFinish, 0, [
      [0, this.simParamsBuf],
      [1, this.posBuf],
      [2, this.velBuf],
      [4, this.candidateBuf],
    ]);
    this.bgFaceNorm0 = this._bg(this.pFaceNormals, 0, [
      [0, this.simParamsBuf],
      [1, this.posBuf],
    ]);
    this.bgFaceNorm1 = this._bg(this.pFaceNormals, 1, [
      [0, this.facesBuf],
      [1, this.dmInvBuf],
      [4, this.elemGradBuf],
    ]);
    this.bgSmoothNorm0 = this._bg(this.pSmoothNormals, 0, [
      [0, this.simParamsBuf],
      [3, this.inertialBuf],
    ]);
    this.bgSmoothNorm1 = this._bg(this.pSmoothNormals, 1, [[4, this.elemGradBuf]]);
    this.bgSmoothNorm2 = this._bg(this.pSmoothNormals, 2, [
      [3, this.vertElemPtrBuf],
      [4, this.vertElemSlotsBuf],
    ]);

    this.bgRed0 = this._bg(this.pReduce1, 0, [[0, this.nnParamsBuf]]);
    this.bgRed1 = this._bg(this.pReduce1, 1, [
      [0, this.gradBuf],
      [1, this.pinTargetsBuf],
      [2, this.rawGradBuf],
      [3, this.scalarsBuf],
      [4, this.poolBuf],
    ]);
    this.bgRed2_0 = this._bg(this.pReduce2, 0, [[0, this.nnParamsBuf]]);
    this.bgRed2_1 = this._bg(this.pReduce2, 1, [[3, this.scalarsBuf]]);

    this.bgEnc0 = this._bg(this.pEncode, 0, [[0, this.nnParamsBuf]]);
    this.bgEnc1 = this._bg(this.pEncode, 1, [
      [0, this.rawGradBuf],
      [1, this.lastGradBuf],
      [2, this.lastUpdateBuf],
      [3, this.pinTargetsBuf],
      [4, this.scalarsBuf],
      [5, this.weightsBuf],
      [6, this.h0Buf],
      [7, this.vBuf],
    ]);

    this.bgUpd0 = this._bg(this.pUpdate, 0, [[0, this.nnParamsBuf]]);
    this.bgUpd1 = this._bg(this.pUpdate, 1, [
      [0, this.vBuf],
      [1, this.neighborsBuf],
      [2, this.rowPtrBuf],
      [3, this.h0Buf],
      [4, this.weightsBuf],
      [5, this.poolBuf],
      [6, this.directionBuf],
    ]);

    this.bgScale0 = this._bg(this.pScale, 0, [[0, this.nnParamsBuf]]);
    this.bgScale1 = this._bg(this.pScale, 1, [
      [0, this.poolBuf],
      [1, this.weightsBuf],
      [2, this.scalarsBuf],
    ]);

    this.bgApply0 = this._bg(this.pApply, 0, [[0, this.nnParamsBuf]]);
    this.bgApply1 = this._bg(this.pApply, 1, [
      [0, this.directionBuf],
      [1, this.scalarsBuf],
      [2, this.candidateBuf],
      [3, this.pinTargetsBuf],
      [4, this.rawGradBuf],
      [5, this.lastGradBuf],
      [6, this.lastUpdateBuf],
    ]);
  }

  updateColors(vertexColors: Float32Array): void {
    this.device.queue.writeBuffer(this.colorBuf, 0, vertexColors.buffer, vertexColors.byteOffset, vertexColors.byteLength);
  }

  async readPositions(): Promise<Float32Array> {
    const enc = this.device.createCommandEncoder({ label: 'readback_pos' });
    enc.copyBufferToBuffer(this.posBuf, 0, this.readbackBuf, 0, this.numVerts * 16);
    this.device.queue.submit([enc.finish()]);
    await this.readbackBuf.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(this.readbackBuf.getMappedRange()).slice();
    this.readbackBuf.unmap();
    return copy;
  }

  togglePin(vertexIndex: number, worldPos: [number, number, number]): boolean {
    if (vertexIndex < 0 || vertexIndex >= this.numVerts) return false;
    const off = vertexIndex * 4;
    const wasPinned = this.pinTargetsCPU[off + 3]! > 0.5;
    this.pinTargetsCPU[off + 0] = worldPos[0];
    this.pinTargetsCPU[off + 1] = worldPos[1];
    this.pinTargetsCPU[off + 2] = worldPos[2];
    this.pinTargetsCPU[off + 3] = wasPinned ? 0.0 : 1.0;
    this.device.queue.writeBuffer(this.pinTargetsBuf, off * 4, this.pinTargetsCPU.buffer, off * 4, 16);
    return !wasPinned;
  }

  getArrangePositions(): Float32Array {
    return this.arrangePositionsCPU;
  }

  /** Shift all vertices of a panel in-place on the GPU (for 60 FPS 3D Arrange dragging). */
  translatePanel(panelIndex: number, dx: number, dy: number, dz: number): void {
    const pos = this.arrangePositionsCPU;
    const ids = this.panelIds;
    for (let i = 0; i < this.numVerts; i++) {
      if (ids[i] === panelIndex) {
        pos[i * 4 + 0] = pos[i * 4 + 0]! + dx;
        pos[i * 4 + 1] = pos[i * 4 + 1]! + dy;
        pos[i * 4 + 2] = pos[i * 4 + 2]! + dz;
      }
    }
    this.device.queue.writeBuffer(this.posBuf, 0, pos.buffer, pos.byteOffset, pos.byteLength);
    this.device.queue.writeBuffer(this.candidateBuf, 0, pos.buffer, pos.byteOffset, pos.byteLength);
    this.device.queue.writeBuffer(this.inertialBuf, 0, pos.buffer, pos.byteOffset, pos.byteLength);
  }

  updateLimbCapsules(limbCapsules: Float32Array): void {
    this.device.queue.writeBuffer(this.limbCapsulesBuf, 0, limbCapsules.buffer, limbCapsules.byteOffset, limbCapsules.byteLength);
  }

  updateSimParams({
    dt = 1 / 120,
    gravity = 9.81,
    dampingRate = 0.4,
    bodyRadius = 0.005,
    bodyStiffness = 1200.0,
    stitchStiffness = 18.0,
    friction = 0.55,
    frictionEps = 0.01,
    enableDressForm = true,
    enableFloor = true,
    animatedLimbs = false,
    floorY = -0.96,
    bodyScales = [1, 1, 1, 1] as [number, number, number, number],
    grabTarget = [0, 0, 0, 0] as [number, number, number, number],
    grabVertexIndex = -1,
    poseVel = [0, 0, 0, 0] as [number, number, number, number],
    invPelvis = null as Float32Array | null,
  } = {}): void {
    const buf = new ArrayBuffer(224);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);

    u32[0] = this.numVerts;
    u32[1] = this.numFaces;
    u32[2] = this.numHinges;
    u32[3] = this.numStitches;

    f32[4] = dt;
    f32[5] = gravity;
    f32[6] = dampingRate > 0 ? Math.exp(-dampingRate * dt) : 1.0;
    f32[7] = frictionEps * dt;

    f32[8] = bodyRadius;
    f32[9] = bodyStiffness;
    f32[10] = stitchStiffness;
    f32[11] = friction;

    u32[12] = (enableDressForm ? 1 : 0) | (enableFloor ? 2 : 0) | (animatedLimbs ? 4 : 0);
    f32[13] = floorY;
    f32[14] = 0.0001;
    f32[15] = 0.0;

    f32[16] = bodyScales[0];
    f32[17] = bodyScales[1];
    f32[18] = bodyScales[2];
    f32[19] = bodyScales[3];

    f32[20] = grabTarget[0];
    f32[21] = grabTarget[1];
    f32[22] = grabTarget[2];
    f32[23] = grabTarget[3];

    u32[24] = grabVertexIndex >= 0 ? grabVertexIndex : 0xffffffff;
    f32[25] = 0.0;
    f32[26] = 0.0;
    f32[27] = 0.0;

    f32[28] = this.sdfMin[0];
    f32[29] = this.sdfMin[1];
    f32[30] = this.sdfMin[2];
    f32[31] = 0.0;

    f32[32] = this.sdfMax[0];
    f32[33] = this.sdfMax[1];
    f32[34] = this.sdfMax[2];
    f32[35] = 0.0;

    f32[36] = poseVel[0];
    f32[37] = poseVel[1];
    f32[38] = poseVel[2];
    f32[39] = poseVel[3];

    if (invPelvis && invPelvis.length === 16) {
      f32.set(invPelvis, 40);
    } else {
      // Identity mat4x4
      f32[40] = 1; f32[45] = 1; f32[50] = 1; f32[55] = 1;
    }

    this.device.queue.writeBuffer(this.simParamsBuf, 0, buf);
  }

  encodeNormals(encoder: GPUCommandEncoder): void {
    const wgVerts = Math.ceil(this.numVerts / 64);
    const wgFaces = Math.ceil(this.numFaces / 64);
    const pass = encoder.beginComputePass({ label: 'smooth_normals' });
    pass.setPipeline(this.pFaceNormals);
    pass.setBindGroup(0, this.bgFaceNorm0);
    pass.setBindGroup(1, this.bgFaceNorm1);
    pass.dispatchWorkgroups(wgFaces);

    pass.setPipeline(this.pSmoothNormals);
    pass.setBindGroup(0, this.bgSmoothNorm0);
    pass.setBindGroup(1, this.bgSmoothNorm1);
    pass.setBindGroup(2, this.bgSmoothNorm2);
    pass.dispatchWorkgroups(wgVerts);
    pass.end();
  }

  encodeSubstep(encoder: GPUCommandEncoder, iterations = 14): void {
    const wgVerts = Math.ceil(this.numVerts / 64);
    const wgFaces = Math.ceil(this.numFaces / 64);
    const wgHinges = Math.ceil(this.numHinges / 64);
    const wgStitches = Math.ceil(this.numStitches / 64);
    const wgBlocks = Math.ceil(this.numVerts / 8);

    const pass = encoder.beginComputePass({ label: 'nedo_garment_substep' });

    pass.setPipeline(this.pPrepare);
    pass.setBindGroup(0, this.bgPrepare);
    pass.dispatchWorkgroups(wgVerts);

    for (let it = 0; it < iterations; it++) {
      pass.setPipeline(this.pVertGrad);
      pass.setBindGroup(0, this.bgVertGrad);
      pass.setBindGroup(1, this.bgVertGrad1);
      pass.dispatchWorkgroups(wgVerts);

      pass.setPipeline(this.pStretchGrad);
      pass.setBindGroup(0, this.bgStretch0);
      pass.setBindGroup(1, this.bgStretch1);
      pass.dispatchWorkgroups(wgFaces);

      if (this.numHinges > 0) {
        pass.setPipeline(this.pBendGrad);
        pass.setBindGroup(0, this.bgBend0);
        pass.setBindGroup(1, this.bgBend1);
        pass.setBindGroup(2, this.bgBend2);
        pass.dispatchWorkgroups(wgHinges);
      }

      if (this.numStitches > 0) {
        pass.setPipeline(this.pStitchGrad);
        pass.setBindGroup(0, this.bgStitch0);
        pass.setBindGroup(1, this.bgStitch1);
        pass.setBindGroup(2, this.bgStitch2);
        pass.dispatchWorkgroups(wgStitches);
      }

      pass.setPipeline(this.pGatherGrad);
      pass.setBindGroup(0, this.bgGather0);
      pass.setBindGroup(1, this.bgGather1);
      pass.setBindGroup(2, this.bgGather2);
      pass.dispatchWorkgroups(wgVerts);

      pass.setPipeline(this.pReduce1);
      pass.setBindGroup(0, this.bgRed0);
      pass.setBindGroup(1, this.bgRed1);
      pass.dispatchWorkgroups(this.numParts);

      pass.setPipeline(this.pReduce2);
      pass.setBindGroup(0, this.bgRed2_0);
      pass.setBindGroup(1, this.bgRed2_1);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEncode);
      pass.setBindGroup(0, this.bgEnc0);
      pass.setBindGroup(1, this.bgEnc1);
      pass.dispatchWorkgroups(wgBlocks);

      pass.setPipeline(this.pUpdate);
      pass.setBindGroup(0, this.bgUpd0);
      pass.setBindGroup(1, this.bgUpd1);
      pass.dispatchWorkgroups(wgBlocks);

      pass.setPipeline(this.pScale);
      pass.setBindGroup(0, this.bgScale0);
      pass.setBindGroup(1, this.bgScale1);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pApply);
      pass.setBindGroup(0, this.bgApply0);
      pass.setBindGroup(1, this.bgApply1);
      pass.dispatchWorkgroups(wgVerts);
    }

    pass.setPipeline(this.pFinish);
    pass.setBindGroup(0, this.bgFinish);
    pass.setBindGroup(1, this.bgFinish1);
    pass.dispatchWorkgroups(wgVerts);
    pass.end();
  }

  destroy(): void {
    this.sdfTex?.destroy();
    this.sdfTex = null;
    for (const b of this.allBuffers) b.destroy();
    this.allBuffers = [];
  }
}
