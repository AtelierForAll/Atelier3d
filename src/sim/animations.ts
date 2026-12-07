// Clean, tasteful procedural fashion animations (Idle, Runway Walk, Jump, Runway Twirl / Dance)
// Evaluated into two vec4 uniforms shared identically by render.wgsl (forward) and physics.wgsl (inverse).

export type AnimationMode = 'idle' | 'walk' | 'jump' | 'dance';

export interface PoseUniforms {
  /** (rootX, rootY, rootZ, rootYawRad) */
  pose0: [number, number, number, number];
  /** (legSwingRad, armSwingRad, armLiftRad, torsoTwistRad) */
  pose1: [number, number, number, number];
  /** Root linear/angular velocity (vx, vy, vz, yawRate) for moving-body friction */
  poseVel: [number, number, number, number];
}

export function evaluateAnimation(mode: AnimationMode, t: number): PoseUniforms {
  if (mode === 'idle') {
    return {
      pose0: [0, 0, 0, 0],
      pose1: [0, 0, 0, 0],
      poseVel: [0, 0, 0, 0],
    };
  }

  if (mode === 'walk') {
    // Subtle, natural runway walk (~0.95 Hz)
    const w = Math.PI * 2 * 0.95;
    const phase = w * t;
    const s = Math.sin(phase);
    const c = Math.cos(phase);
    const bob = 0.018 * (0.5 - 0.5 * Math.cos(2 * phase));
    const swayX = 0.018 * s;
    const legSwing = 0.22 * s;    // clean ~12.5 deg alternating stride
    const armSwing = 0.14 * s;    // subtle counter-arm swing
    const torsoTwist = 0.07 * s;
    const vx = 0.018 * w * c;
    const vy = 0.018 * w * Math.sin(2 * phase);
    return {
      pose0: [swayX, bob, 0, 0.03 * s],
      pose1: [legSwing, armSwing, 0.0, torsoTwist],
      poseVel: [vx, vy, 0, 0.03 * w * c],
    };
  }

  if (mode === 'jump') {
    // Crisp, clean vertical hop with soft landing (~0.75 Hz)
    const period = 1.35;
    const u = (t % period) / period;
    let y = 0;
    let vy = 0;
    let armLift = 0;
    if (u < 0.20) {
      const p = u / 0.20;
      y = -0.05 * Math.sin(p * Math.PI);
      vy = (-0.05 * Math.PI / (0.20 * period)) * Math.cos(p * Math.PI);
      armLift = -0.06 * Math.sin(p * Math.PI);
    } else if (u < 0.78) {
      const p = (u - 0.20) / 0.58;
      const arc = 4 * p * (1 - p);
      const peak = 0.24;
      y = peak * arc;
      vy = (peak * 4 * (1 - 2 * p)) / (0.58 * period);
      armLift = 0.18 * arc;
    } else {
      const p = (u - 0.78) / 0.22;
      y = -0.04 * Math.sin(p * Math.PI);
      vy = (-0.04 * Math.PI / (0.22 * period)) * Math.cos(p * Math.PI);
    }
    return {
      pose0: [0, y, 0, 0],
      pose1: [0, 0, armLift, 0],
      poseVel: [0, vy, 0, 0],
    };
  }

  // 'dance': Graceful runway twirl + gentle hip sway (flares skirt cleanly without distorting limbs)
  const w = Math.PI * 2 * 0.55;
  const phase = w * t;
  const swayX = 0.038 * Math.sin(phase);
  const swayZ = 0.022 * Math.sin(2 * phase);
  const bounceY = 0.016 * (0.5 - 0.5 * Math.cos(2 * phase));
  const yawRate = 1.45; // smooth runway spin
  const yaw = yawRate * t;
  const legSwing = 0.10 * Math.sin(phase);
  const armLift = 0.14 + 0.06 * Math.sin(phase);
  const torsoTwist = 0.09 * Math.sin(phase);

  const vx = 0.038 * w * Math.cos(phase);
  const vz = 0.022 * 2 * w * Math.cos(2 * phase);
  const vy = 0.016 * w * Math.sin(2 * phase);
  return {
    pose0: [swayX, bounceY, swayZ, yaw],
    pose1: [legSwing, 0, armLift, torsoTwist],
    poseVel: [vx, vy, vz, yawRate],
  };
}
