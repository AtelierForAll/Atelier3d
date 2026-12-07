import { describe, expect, it } from 'vitest';

import {
  mapJointNameToRig,
  parseBvh,
  sampleBvhToBonePose,
  type BvhClip,
} from '../src/sim/bvhLoader';

const MIXAMO_FIXTURE = `HIERARCHY
ROOT Hips
{
  OFFSET 0 0 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT Spine
  {
    OFFSET 0 10 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftArm
    {
      OFFSET 10 5 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 -10 0
      }
    }
    End Site
    {
      OFFSET 0 10 0
    }
  }
  JOINT LeftUpLeg
  {
    OFFSET 5 -5 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT LeftLeg
    {
      OFFSET 0 -10 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 -10 0
      }
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -5 -5 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT RightLeg
    {
      OFFSET 0 -10 0
      CHANNELS 3 Zrotation Xrotation Yrotation
      End Site
      {
        OFFSET 0 -10 0
      }
    }
  }
}
MOTION
Frames: 3
Frame Time: 0.1
0 100 0 0 0 0  0 0 0  170 0 0  0 0 0  0 0 0  0 0 0  0 0 0
10 110 0 5 0 0  0 0 0  -170 0 0  0 0 0  0 0 0  0 0 0  0 0 0
20 100 0 0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0
`;

const EXPECTED_JOINT_NAMES = [
  'Hips',
  'Spine',
  'LeftArm',
  'LeftUpLeg',
  'LeftLeg',
  'RightUpLeg',
  'RightLeg',
];

const EXPECTED_RIG_KEYS = [
  'calf_l',
  'calf_r',
  'pelvis',
  'spine_01',
  'thigh_l',
  'thigh_r',
  'upperarm_l',
];

const DEG = Math.PI / 180;

describe('parseBvh', () => {
  it('parses a multi-joint Mixamo-style hierarchy and motion block', () => {
    const clip = parseBvh(MIXAMO_FIXTURE, 'mixamo-test');

    expect(clip.name).toBe('mixamo-test');
    expect(clip.joints).toHaveLength(7);
    expect(clip.joints.map((joint) => joint.name)).toEqual(EXPECTED_JOINT_NAMES);

    // End Sites are skipped, raw hierarchy parents are preserved.
    expect(clip.joints[0]!.parent).toBe(-1);
    expect(clip.joints[1]!.parent).toBe(0);
    expect(clip.joints[2]!.parent).toBe(1);
    expect(clip.joints[3]!.parent).toBe(0);
    expect(clip.joints[4]!.parent).toBe(3);
    expect(clip.joints[5]!.parent).toBe(0);
    expect(clip.joints[6]!.parent).toBe(5);

    expect(clip.joints[0]!.offset).toEqual([0, 0, 0]);
    expect(clip.joints[1]!.offset).toEqual([0, 10, 0]);
    expect(clip.joints[0]!.channels).toEqual([
      'Xposition',
      'Yposition',
      'Zposition',
      'Zrotation',
      'Xrotation',
      'Yrotation',
    ]);
    expect(clip.joints[1]!.channels).toEqual(['Zrotation', 'Xrotation', 'Yrotation']);

    expect(clip.joints[0]!.channelStart).toBe(0);
    expect(clip.joints[1]!.channelStart).toBe(6);
    expect(clip.joints[2]!.channelStart).toBe(9);
    expect(clip.joints[6]!.channelStart).toBe(21);

    expect(clip.frameCount).toBe(3);
    expect(clip.frameTime).toBeCloseTo(0.1, 6);
    expect(clip.totalChannels).toBe(24);
    expect(clip.frames).toBeInstanceOf(Float32Array);
    expect(clip.frames.length).toBe(3 * 24);

    expect(clip.frames[0]).toBe(0);
    expect(clip.frames[1]).toBe(100);
    expect(clip.frames[9]).toBe(170);
    expect(clip.frames[24 + 0]).toBe(10);
    expect(clip.frames[24 + 1]).toBe(110);
  });

  it('throws clean errors for malformed documents', () => {
    expect(() => parseBvh('')).toThrow(/BVH parse error/);
    expect(() => parseBvh('HIERARCHY\nMOTION\nFrames: 1\nFrame Time: 1\n0')).toThrow(
      /BVH parse error/,
    );
    expect(() =>
      parseBvh(
        'HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n}\nMOTION\nFrames: 2\nFrame Time: 0.1\n0 0 0 0 0 0',
      ),
    ).toThrow(/expected 12 motion values, found 6/);
    expect(() =>
      parseBvh(
        'HIERARCHY\nROOT Hips\n{\n OFFSET 0 0 0\n CHANNELS 3 Xrotation Yrotation Wrotation\n}\nMOTION\nFrames: 1\nFrame Time: 0.1\n0 0 0',
      ),
    ).toThrow(/unknown channel/);
  });
});

describe('mapJointNameToRig', () => {
  it('maps Mixamo names, with and without namespaces', () => {
    expect(mapJointNameToRig('mixamorig:Hips')).toBe('pelvis');
    expect(mapJointNameToRig('mixamorig1:Spine')).toBe('spine_01');
    expect(mapJointNameToRig('mixamorig1:Spine1')).toBe('spine_02');
    expect(mapJointNameToRig('mixamorig:Spine2')).toBe('spine_03');
    expect(mapJointNameToRig('mixamorig:Neck')).toBe('neck_01');
    expect(mapJointNameToRig('mixamorig:Head')).toBe('head');
    expect(mapJointNameToRig('mixamorig:LeftShoulder')).toBe('clavicle_l');
    expect(mapJointNameToRig('mixamorig:LeftArm')).toBe('upperarm_l');
    expect(mapJointNameToRig('mixamorig:LeftForeArm')).toBe('lowerarm_l');
    expect(mapJointNameToRig('mixamorig:LeftHand')).toBe('hand_l');
    expect(mapJointNameToRig('mixamorig:LeftUpLeg')).toBe('thigh_l');
    expect(mapJointNameToRig('mixamorig:LeftLeg')).toBe('calf_l');
    expect(mapJointNameToRig('mixamorig:LeftFoot')).toBe('foot_l');
    expect(mapJointNameToRig('mixamorig:LeftToeBase')).toBe('ball_l');
    expect(mapJointNameToRig('mixamorig:RightShoulder')).toBe('clavicle_r');
    expect(mapJointNameToRig('mixamorig:RightArm')).toBe('upperarm_r');
    expect(mapJointNameToRig('mixamorig:RightForeArm')).toBe('lowerarm_r');
    expect(mapJointNameToRig('mixamorig:RightHand')).toBe('hand_r');
    expect(mapJointNameToRig('mixamorig:RightUpLeg')).toBe('thigh_r');
    expect(mapJointNameToRig('mixamorig:RightLeg')).toBe('calf_r');
    expect(mapJointNameToRig('mixamorig:RightFoot')).toBe('foot_r');
    expect(mapJointNameToRig('mixamorig:RightToeBase')).toBe('ball_r');
    expect(mapJointNameToRig('MIXAMORIG3:LEFT_UPPER_ARM')).toBe('upperarm_l');
  });

  it('maps CMU skeleton names and ignores helper joints', () => {
    expect(mapJointNameToRig('Hips')).toBe('pelvis');
    expect(mapJointNameToRig('LowerBack')).toBe('spine_01');
    expect(mapJointNameToRig('UpperBack')).toBe('spine_02');
    expect(mapJointNameToRig('LeftUpLeg')).toBe('thigh_l');
    expect(mapJointNameToRig('LeftLeg')).toBe('calf_l');
    expect(mapJointNameToRig('LeftFoot')).toBe('foot_l');
    expect(mapJointNameToRig('LeftToeBase')).toBe('ball_l');
    expect(mapJointNameToRig('RightArm')).toBe('upperarm_r');
    expect(mapJointNameToRig('LHipJoint')).toBeNull();
    expect(mapJointNameToRig('RHipJoint')).toBeNull();
  });

  it('maps MakeHuman and UE4 bone names', () => {
    expect(mapJointNameToRig('pelvis')).toBe('pelvis');
    expect(mapJointNameToRig('spine_02')).toBe('spine_02');
    expect(mapJointNameToRig('spine_04')).toBe('spine_03');
    expect(mapJointNameToRig('neck_01')).toBe('neck_01');
    expect(mapJointNameToRig('clavicle_l')).toBe('clavicle_l');
    expect(mapJointNameToRig('upperarm_l')).toBe('upperarm_l');
    expect(mapJointNameToRig('lowerarm_l')).toBe('lowerarm_l');
    expect(mapJointNameToRig('hand_l')).toBe('hand_l');
    expect(mapJointNameToRig('thigh_r')).toBe('thigh_r');
    expect(mapJointNameToRig('calf_r')).toBe('calf_r');
    expect(mapJointNameToRig('foot_l')).toBe('foot_l');
    expect(mapJointNameToRig('toe1_l')).toBe('ball_l');
    expect(mapJointNameToRig('toe1_r')).toBe('ball_r');

    for (const bone of [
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
    ]) {
      expect(mapJointNameToRig(bone)).toBe(bone);
    }
  });

  it('returns null for unknown and empty names', () => {
    expect(mapJointNameToRig('')).toBeNull();
    expect(mapJointNameToRig('Root')).toBeNull();
    expect(mapJointNameToRig('weapon_r')).toBeNull();
    expect(mapJointNameToRig('mixamorig:RightHandIndex1')).toBeNull();
  });
});

describe('sampleBvhToBonePose', () => {
  const clip = parseBvh(MIXAMO_FIXTURE, 'sample');

  function expectFinitePose(pose: ReturnType<typeof sampleBvhToBonePose>): void {
    for (const value of pose.rootTranslation) {
      expect(Number.isFinite(value)).toBe(true);
    }
    for (const rotation of Object.values(pose.rotations)) {
      expect(rotation).toHaveLength(3);
      for (const value of rotation) expect(Number.isFinite(value)).toBe(true);
    }
  }

  it('returns mapped rotations in radians and centres the root at frame zero', () => {
    const pose = sampleBvhToBonePose(clip, 0);

    expect(Object.keys(pose.rotations).sort()).toEqual(EXPECTED_RIG_KEYS);
    expect(pose.rootTranslation).toEqual([0, 0, 0]);
    expect(pose.rotations['upperarm_l']![0]).toBeCloseTo(0, 6);
    expect(pose.rotations['upperarm_l']![1]).toBeCloseTo(0, 6);
    expect(pose.rotations['upperarm_l']![2]).toBeCloseTo(170 * DEG, 6);
    expectFinitePose(pose);
  });

  it('linearly interpolates root translation and wrapped Euler angles', () => {
    const pose = sampleBvhToBonePose(clip, 0.05);

    // (110 - 100) cm -> 0.1 m across the frame, halfway -> 0.05 m.
    expect(pose.rootTranslation[0]).toBeCloseTo(0.05, 6);
    expect(pose.rootTranslation[1]).toBeCloseTo(0.05, 6);
    expect(pose.rootTranslation[2]).toBeCloseTo(0, 6);

    // Hips Z rotation goes 0 -> 5 degrees.
    expect(pose.rotations['pelvis']![2]).toBeCloseTo(2.5 * DEG, 6);

    // LeftArm wraps 170 -> -170, so halfway is 180 degrees (not -170/2).
    expect(pose.rotations['upperarm_l']![2]).toBeCloseTo(180 * DEG, 5);
    expectFinitePose(pose);
  });

  it('loops at the clip duration and accepts negative/oversized times', () => {
    const start = sampleBvhToBonePose(clip, 0);
    const duration = clip.frameCount * clip.frameTime;
    const looped = sampleBvhToBonePose(clip, duration);
    const wrapped = sampleBvhToBonePose(clip, duration + 0.05);
    const mid = sampleBvhToBonePose(clip, 0.05);
    const negative = sampleBvhToBonePose(clip, -0.1);

    expect(looped.rootTranslation).toEqual(start.rootTranslation);
    for (const bone of EXPECTED_RIG_KEYS) {
      expect(looped.rotations[bone]![0]).toBeCloseTo(start.rotations[bone]![0], 6);
      expect(looped.rotations[bone]![1]).toBeCloseTo(start.rotations[bone]![1], 6);
      expect(looped.rotations[bone]![2]).toBeCloseTo(start.rotations[bone]![2], 6);
    }

    for (let axis = 0; axis < 3; axis++) {
      expect(wrapped.rootTranslation[axis]).toBeCloseTo(mid.rootTranslation[axis]!, 6);
    }
    expect(wrapped.rotations['upperarm_l']![2]).toBeCloseTo(
      mid.rotations['upperarm_l']![2]!,
      5,
    );

    // -0.1 s wraps to 0.2 s, exactly the third keyframe.
    expect(negative.rootTranslation[0]).toBeCloseTo(0.2, 6);
    expect(negative.rootTranslation[1]).toBeCloseTo(0, 6);
    expectFinitePose(negative);
  });

  it('produces finite output at arbitrary sample times', () => {
    for (const time of [0, 0.0123, 0.07, 0.099, 0.299, 0.3, 1.234, -0.33]) {
      expectFinitePose(sampleBvhToBonePose(clip, time));
    }
  });

  it('returns a safe zero pose for an empty clip', () => {
    const empty: BvhClip = {
      name: 'empty',
      joints: [],
      frameCount: 0,
      frameTime: 0,
      frames: new Float32Array(0),
      totalChannels: 0,
    };
    expect(sampleBvhToBonePose(empty, 1.5)).toEqual({
      rootTranslation: [0, 0, 0],
      rotations: {},
    });
  });
});
