// Zero-dependency BVH (Biovision Hierarchy) mocap loader and retargeting
// helpers. Hierarchy channels are flattened into one Float32Array per clip so
// per-frame sampling is allocation-free and cheap enough for the render loop.

export interface BvhJoint {
  name: string;
  parent: number;
  offset: [number, number, number];
  channels: string[];
  channelStart: number;
}

export interface BvhClip {
  name: string;
  joints: BvhJoint[];
  frameCount: number;
  frameTime: number;
  frames: Float32Array;
  totalChannels: number;
}

export interface RetargetedBonePose {
  rootTranslation: [number, number, number];
  rotations: Record<string, [number, number, number]>;
}

const BVH_CHANNELS = [
  'Xposition',
  'Yposition',
  'Zposition',
  'Xrotation',
  'Yrotation',
  'Zrotation',
] as const;

const NUMBER_PATTERN = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const INTEGER_PATTERN = /^[+-]?\d+$/;

function fail(message: string): never {
  throw new Error(`BVH parse error: ${message}`);
}

function tokenize(text: string): string[] {
  const prepared = text
    .replace(/\r\n?/g, '\n')
    .replace(/#[^\n]*/g, ' ')
    .replace(/\/\/[^\n]*/g, ' ')
    // Accept both "Frame Time:" and the two-token "Frame Time:" spelling.
    .replace(/\bFrame\s+Time\s*:/gi, 'FrameTime:')
    .replace(/\bFrames\s*:/gi, 'Frames:');

  return prepared.match(/\{|\}|[^\s{}]+/g) ?? [];
}

function canonicalChannel(raw: string): string | null {
  const lower = raw.toLowerCase();
  for (const channel of BVH_CHANNELS) {
    if (channel.toLowerCase() === lower) return channel;
  }
  return null;
}

/**
 * Parse an ASCII BVH file into a flat, sampled clip.
 *
 * Frame values are stored in hierarchy channel order, so a joint's values for
 * a frame live at `frame * totalChannels + joint.channelStart`.
 */
export function parseBvh(text: string, name?: string): BvhClip {
  const tokens = tokenize(text);
  if (tokens.length === 0) fail('file is empty');

  const joints: BvhJoint[] = [];
  let totalChannels = 0;
  let cursor = 0;

  const next = (): string => {
    if (cursor >= tokens.length) fail('unexpected end of file');
    return tokens[cursor++]!;
  };

  const expect = (expected: string): void => {
    const actual = next();
    if (actual !== expected) fail(`expected "${expected}", got "${actual}"`);
  };

  const readNumber = (label: string): number => {
    const raw = next();
    if (!NUMBER_PATTERN.test(raw)) fail(`expected a number for ${label}, got "${raw}"`);
    const value = Number(raw);
    if (!Number.isFinite(value)) fail(`invalid number for ${label}: "${raw}"`);
    return value;
  };

  const readInteger = (label: string): number => {
    const raw = next();
    if (!INTEGER_PATTERN.test(raw)) fail(`expected an integer for ${label}, got "${raw}"`);
    const value = Number(raw);
    if (!Number.isSafeInteger(value)) fail(`integer out of range for ${label}: "${raw}"`);
    return value;
  };

  const skipEndSite = (): void => {
    expect('{');
    let depth = 1;
    while (depth > 0) {
      const token = next();
      if (token === '{') depth++;
      else if (token === '}') depth--;
    }
  };

  const parseJoint = (keyword: 'ROOT' | 'JOINT', parent: number): number => {
    const jointName = next();
    if (jointName === '{' || jointName === '}') {
      fail(`expected a ${keyword} name, got "${jointName}"`);
    }

    const joint: BvhJoint = {
      name: jointName,
      parent,
      offset: [0, 0, 0],
      channels: [],
      channelStart: 0,
    };
    const index = joints.length;
    joints.push(joint);

    expect('{');

    let sawOffset = false;
    let sawChannels = false;
    while (true) {
      const token = next();
      if (token === '}') break;

      if (token === 'OFFSET') {
        if (sawOffset) fail(`joint "${jointName}" has more than one OFFSET`);
        joint.offset = [
          readNumber('OFFSET x'),
          readNumber('OFFSET y'),
          readNumber('OFFSET z'),
        ];
        sawOffset = true;
      } else if (token === 'CHANNELS') {
        if (sawChannels) fail(`joint "${jointName}" has more than one CHANNELS block`);
        const count = readInteger('channel count');
        if (count <= 0) fail(`joint "${jointName}" declares ${count} channels`);

        const channels: string[] = [];
        for (let i = 0; i < count; i++) {
          const raw = next();
          const channel = canonicalChannel(raw);
          if (!channel) fail(`joint "${jointName}" has unknown channel "${raw}"`);
          channels.push(channel);
        }
        joint.channels = channels;
        joint.channelStart = totalChannels;
        totalChannels += count;
        sawChannels = true;
      } else if (token === 'JOINT') {
        parseJoint('JOINT', index);
      } else if (token.toLowerCase() === 'end') {
        const site = next();
        if (site.toLowerCase() !== 'site') {
          fail(`expected "End Site" in joint "${jointName}", got "End ${site}"`);
        }
        skipEndSite();
      } else {
        fail(`unexpected token "${token}" in joint "${jointName}"`);
      }
    }

    if (!sawOffset) fail(`joint "${jointName}" is missing OFFSET`);
    if (!sawChannels) fail(`joint "${jointName}" is missing CHANNELS`);
    return index;
  };

  expect('HIERARCHY');
  const rootKeyword = next();
  if (rootKeyword !== 'ROOT') fail(`expected ROOT, got "${rootKeyword}"`);
  parseJoint('ROOT', -1);

  expect('MOTION');

  const framesLabel = next();
  if (framesLabel !== 'Frames:') fail(`expected "Frames:", got "${framesLabel}"`);
  const frameCount = readInteger('frame count');

  const frameTimeLabel = next();
  if (frameTimeLabel !== 'FrameTime:') {
    fail(`expected "Frame Time:", got "${frameTimeLabel}"`);
  }
  const frameTime = readNumber('frame time');

  if (frameCount <= 0) fail('frame count must be greater than zero');
  if (!(frameTime > 0)) fail('frame time must be greater than zero');
  if (totalChannels <= 0) fail('hierarchy declares no animation channels');

  const expectedValues = frameCount * totalChannels;
  const remainingValues = tokens.length - cursor;
  if (remainingValues !== expectedValues) {
    fail(`expected ${expectedValues} motion values, found ${remainingValues}`);
  }

  const frames = new Float32Array(expectedValues);
  for (let i = 0; i < expectedValues; i++) {
    const raw = next();
    if (!NUMBER_PATTERN.test(raw)) fail(`invalid motion value "${raw}" at index ${i}`);
    frames[i] = Number(raw);
  }

  const clipName = name?.trim() || 'BVH Clip';
  return { name: clipName, joints, frameCount, frameTime, frames, totalChannels };
}

const RIG_BONE_NAMES = [
  'pelvis',
  'spine_01',
  'spine_02',
  'spine_03',
  'neck_01',
  'head',
  'clavicle_l',
  'upperarm_l',
  'lowerarm_l',
  'hand_l',
  'clavicle_r',
  'upperarm_r',
  'lowerarm_r',
  'hand_r',
  'thigh_l',
  'calf_l',
  'foot_l',
  'ball_l',
  'thigh_r',
  'calf_r',
  'foot_r',
  'ball_r',
] as const;

const BONE_ALIASES: Record<string, string> = {};

function normalizeBoneName(raw: string): string {
  let value = raw.trim();
  if (!value) return '';

  // Strip namespace separators such as "mixamorig:LeftUpLeg" or
  // "Armature|mixamorig1:Hips". Bone names themselves never contain these.
  const separator = Math.max(value.lastIndexOf(':'), value.lastIndexOf('|'));
  if (separator >= 0) value = value.slice(separator + 1);

  value = value.toLowerCase();
  // Handle prefix spellings that omit the separator ("mixamorigHips").
  value = value.replace(/^mixamorig\d*/, '');
  value = value.replace(/^bip\d*\s*_?/, '');
  return value.replace(/[^a-z0-9]/g, '');
}

function registerBone(
  rigName: (typeof RIG_BONE_NAMES)[number],
  aliases: readonly string[],
): void {
  BONE_ALIASES[normalizeBoneName(rigName)] = rigName;
  for (const alias of aliases) {
    const key = normalizeBoneName(alias);
    if (key) BONE_ALIASES[key] = rigName;
  }
}

registerBone('pelvis', [
  'Hips',
  'Hip',
  'Pelvis',
  'PelvisRoot',
  'BaseHips',
  'bip01 pelvis',
]);

registerBone('spine_01', [
  'Spine',
  'Spine0',
  'Spine_01',
  'Spine01',
  'LowerBack',
  'LowerSpine',
  'Abdomen',
]);
registerBone('spine_02', [
  'Spine1',
  'Spine_02',
  'Spine02',
  'UpperBack',
  'UpperSpine',
  'Chest',
]);
registerBone('spine_03', [
  'Spine2',
  'Spine3',
  'Spine4',
  'Spine_03',
  'Spine03',
  'Spine_04',
  'Spine04',
  'UpperChest',
]);

registerBone('neck_01', ['Neck', 'Neck1', 'Neck01', 'Neck_01', 'Neck_1']);
registerBone('head', ['Head']);

registerBone('clavicle_l', [
  'LeftShoulder',
  'LeftClavicle',
  'LeftCollar',
  'LClavicle',
  'LShoulder',
  'LeftShoulderJoint',
  'bip01 l clavicle',
]);
registerBone('upperarm_l', [
  'LeftArm',
  'LeftUpperArm',
  'LeftUpArm',
  'UpperArm_L',
  'LUpperArm',
  'UpperArmL',
  'bip01 l upperarm',
]);
registerBone('lowerarm_l', [
  'LeftForeArm',
  'LeftForearm',
  'LeftLowerArm',
  'LeftLowArm',
  'LowerArm_L',
  'LLowerArm',
  'LowerArmL',
  'LeftElbow',
]);
registerBone('hand_l', ['LeftHand', 'LeftWrist', 'Hand_L', 'LHand', 'HandL']);

registerBone('clavicle_r', [
  'RightShoulder',
  'RightClavicle',
  'RightCollar',
  'RClavicle',
  'RShoulder',
  'RightShoulderJoint',
  'bip01 r clavicle',
]);
registerBone('upperarm_r', [
  'RightArm',
  'RightUpperArm',
  'RightUpArm',
  'UpperArm_R',
  'RUpperArm',
  'UpperArmR',
  'bip01 r upperarm',
]);
registerBone('lowerarm_r', [
  'RightForeArm',
  'RightForearm',
  'RightLowerArm',
  'RightLowArm',
  'LowerArm_R',
  'RLowerArm',
  'LowerArmR',
  'RightElbow',
]);
registerBone('hand_r', ['RightHand', 'RightWrist', 'Hand_R', 'RHand', 'HandR']);

registerBone('thigh_l', [
  'LeftUpLeg',
  'LeftThigh',
  'LeftUpperLeg',
  'LeftUpLegJoint',
  'Thigh_L',
  'LThigh',
  'ThighL',
]);
registerBone('calf_l', [
  'LeftLeg',
  'LeftCalf',
  'LeftShin',
  'LeftLowerLeg',
  'LeftKnee',
  'Calf_L',
  'LCalf',
  'CalfL',
  'LeftLegJoint',
]);
registerBone('foot_l', ['LeftFoot', 'LeftAnkle', 'Foot_L', 'LFoot', 'FootL']);
registerBone('ball_l', [
  'LeftToeBase',
  'LeftToe',
  'LeftToeEnd',
  'LeftToe_End',
  'LeftToeJoint',
  'LeftBall',
  'LeftFootBall',
  'LeftToes',
  'LToe',
  'Toe_L',
  'ToeL',
  'Toe1_L',
  'Toe1L',
]);

registerBone('thigh_r', [
  'RightUpLeg',
  'RightThigh',
  'RightUpperLeg',
  'RightUpLegJoint',
  'Thigh_R',
  'RThigh',
  'ThighR',
]);
registerBone('calf_r', [
  'RightLeg',
  'RightCalf',
  'RightShin',
  'RightLowerLeg',
  'RightKnee',
  'Calf_R',
  'RCalf',
  'CalfR',
  'RightLegJoint',
]);
registerBone('foot_r', ['RightFoot', 'RightAnkle', 'Foot_R', 'RFoot', 'FootR']);
registerBone('ball_r', [
  'RightToeBase',
  'RightToe',
  'RightToeEnd',
  'RightToe_End',
  'RightToeJoint',
  'RightBall',
  'RightFootBall',
  'RightToes',
  'RToe',
  'Toe_R',
  'ToeR',
  'Toe1_R',
  'Toe1R',
]);

/**
 * Map a source skeleton bone name to one of our 23-bone rig names.
 * Namespace prefixes, case, spaces, and underscores are ignored. Returns
 * `null` for helper bones and anything the rig cannot meaningfully drive.
 */
export function mapJointNameToRig(bvhName: string): string | null {
  const key = normalizeBoneName(bvhName);
  if (!key) return null;
  return BONE_ALIASES[key] ?? null;
}

function wrapDegrees(delta: number): number {
  return (((delta + 180) % 360) + 360) % 360 - 180;
}

function rootTranslationScale(clip: BvhClip, root: BvhJoint): number {
  const positionChannels = root.channels
    .map((channel, index) => (/position$/i.test(channel) ? index : -1))
    .filter((index) => index >= 0);

  let maxMagnitude = 0;
  for (let frame = 0; frame < clip.frameCount; frame++) {
    for (const channelIndex of positionChannels) {
      const value =
        clip.frames[frame * clip.totalChannels + root.channelStart + channelIndex] ?? 0;
      maxMagnitude = Math.max(maxMagnitude, Math.abs(value));
    }
  }

  // BVH is authored in centimetres far more often than not. A human-scale
  // root translated more than 10 units is a reliable centimetre signal.
  return maxMagnitude > 10 ? 0.01 : 1;
}

/**
 * Sample a BVH clip at `timeSec`, looping cleanly over the clip duration and
 * linearly interpolating between adjacent frames. Euler deltas are wrapped to
 * [-180, 180] degrees before conversion to radians.
 *
 * The returned root translation is centred on frame zero, so clips whose hips
 * start at e.g. (0, 100, 0) still place the avatar at the origin.
 */
export function sampleBvhToBonePose(clip: BvhClip, timeSec: number): RetargetedBonePose {
  const rotations: Record<string, [number, number, number]> = {};

  if (
    clip.joints.length === 0 ||
    clip.frameCount <= 0 ||
    clip.frameTime <= 0 ||
    clip.totalChannels <= 0 ||
    clip.frames.length === 0
  ) {
    return { rootTranslation: [0, 0, 0], rotations };
  }

  const duration = clip.frameCount * clip.frameTime;
  const safeTime = Number.isFinite(timeSec) ? timeSec : 0;
  const wrappedTime = ((safeTime % duration) + duration) % duration;
  const framePosition = wrappedTime / clip.frameTime;
  const frame0 = Math.min(clip.frameCount - 1, Math.floor(framePosition));
  const frame1 = (frame0 + 1) % clip.frameCount;
  const alpha = framePosition - Math.floor(framePosition);

  const readChannel = (joint: BvhJoint, channelIndex: number, frame: number): number => {
    if (channelIndex < 0) return 0;
    const index = frame * clip.totalChannels + joint.channelStart + channelIndex;
    return clip.frames[index] ?? 0;
  };

  const sampleLinear = (joint: BvhJoint, channelIndex: number): number => {
    const value0 = readChannel(joint, channelIndex, frame0);
    if (clip.frameCount === 1 || alpha === 0) return value0;
    const value1 = readChannel(joint, channelIndex, frame1);
    return value0 + (value1 - value0) * alpha;
  };

  const sampleAngle = (joint: BvhJoint, channelIndex: number): number => {
    const value0 = readChannel(joint, channelIndex, frame0);
    if (clip.frameCount === 1 || alpha === 0) return value0;
    const value1 = readChannel(joint, channelIndex, frame1);
    return value0 + wrapDegrees(value1 - value0) * alpha;
  };

  // Retarget rotations first (first source joint wins for duplicate rig bones).
  const assigned = new Map<number, string>();
  const usedBones = new Set<string>();
  for (let jointIndex = 0; jointIndex < clip.joints.length; jointIndex++) {
    const joint = clip.joints[jointIndex]!;
    const rigName = mapJointNameToRig(joint.name);
    if (!rigName || usedBones.has(rigName)) continue;
    usedBones.add(rigName);
    assigned.set(jointIndex, rigName);
  }

  const degreesToRadians = Math.PI / 180;
  assigned.forEach((rigName, jointIndex) => {
    const joint = clip.joints[jointIndex]!;
    const xIndex = joint.channels.indexOf('Xrotation');
    const yIndex = joint.channels.indexOf('Yrotation');
    const zIndex = joint.channels.indexOf('Zrotation');
    rotations[rigName] = [
      sampleAngle(joint, xIndex) * degreesToRadians,
      sampleAngle(joint, yIndex) * degreesToRadians,
      sampleAngle(joint, zIndex) * degreesToRadians,
    ];
  });

  // Root translation: subtract frame zero and apply the unit heuristic.
  let rootTranslation: [number, number, number] = [0, 0, 0];
  const rootIndex = clip.joints.findIndex((joint) => joint.parent === -1);
  const root = rootIndex >= 0 ? clip.joints[rootIndex] : undefined;
  if (root) {
    const xIndex = root.channels.indexOf('Xposition');
    const yIndex = root.channels.indexOf('Yposition');
    const zIndex = root.channels.indexOf('Zposition');
    const scale = rootTranslationScale(clip, root);

    const x0 = readChannel(root, xIndex, 0);
    const y0 = readChannel(root, yIndex, 0);
    const z0 = readChannel(root, zIndex, 0);
    const x = sampleLinear(root, xIndex);
    const y = sampleLinear(root, yIndex);
    const z = sampleLinear(root, zIndex);

    rootTranslation = [(x - x0) * scale, (y - y0) * scale, (z - z0) * scale];
  }

  return { rootTranslation, rotations };
}
