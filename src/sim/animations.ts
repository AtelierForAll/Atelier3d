// Procedural full-body fashion animations (Idle, Runway Walk, Jump, Rumba Dance)
// Evaluated into two vec4 uniforms shared identically by render.wgsl (forward) and physics.wgsl (inverse).

export type AnimationMode = 'idle' | 'walk' | 'jump' | 'dance';

export interface PoseUniforms {
  /** (rootX, rootY, rootZ, rootYawRad) */
  pose0: [number, number, number, number];
  /** (legSwingRad, armSwingRad, armLiftRad, torsoTwistRad) */
  pose1: [number, number, number, number];
  /** Estimated root linear velocity (vx, vy, vz, yawRate) for moving-body friction */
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
    // Smooth runway walk cycle (~1.05 Hz)
    const w = Math.PI * 2 * 1.05;
    const phase = w * t;
    const s = Math.sin(phase);
    const c = Math.cos(phase);
    const bob = 0.022 * Math.abs(s);
    const swayX = 0.026 * s;
    const legSwing = 0.38 * s;    // ~22 deg alternating hip stride
    const armSwing = 0.28 * s;    // counter-swinging arms
    const torsoTwist = 0.14 * s;
    const vx = 0.026 * w * c;
    const vy = 0.022 * w * c * Math.sign(s || 1);
    return {
      pose0: [swayX, bob, 0, 0.06 * s],
      pose1: [legSwing, armSwing, 0.0, torsoTwist],
      poseVel: [vx, vy, 0, 0.06 * w * c],
    };
  }

  if (mode === 'jump') {
    // Rhythmic vertical jump with crouch anticipation (~0.75 Hz)
    const period = 1.35;
    const u = (t % period) / period; // 0..1
    let y = 0;
    let vy = 0;
    let legSwing = 0;
    let armLift = 0;
    if (u < 0.22) {
      // Crouch anticipation
      const p = u / 0.22;
      y = -0.08 * Math.sin(p * Math.PI);
      vy = (-0.08 * Math.PI / (0.22 * period)) * Math.cos(p * Math.PI);
      armLift = -0.15 * Math.sin(p * Math.PI);
    } else if (u < 0.78) {
      // Airborne parabolic arc
      const p = (u - 0.22) / 0.56;
      const arc = 4 * p * (1 - p); // 0 -> 1 -> 0
      const peak = 0.28;
      y = peak * arc;
      vy = (peak * 4 * (1 - 2 * p)) / (0.56 * period);
      armLift = 0.55 * arc;
      legSwing = 0.14 * Math.sin(p * Math.PI);
    } else {
      // Soft landing absorb
      const p = (u - 0.78) / 0.22;
      y = -0.05 * Math.sin(p * Math.PI);
      vy = (-0.05 * Math.PI / (0.22 * period)) * Math.cos(p * Math.PI);
    }
    return {
      pose0: [0, y, 0, 0],
      pose1: [legSwing, 0, armLift, 0],
      poseVel: [0, vy, 0, 0],
    };
  }

  // 'dance': Rumba / Ballet sway + twirl (flares A-line skirt beautifully!)
  const w = Math.PI * 2 * 0.65;
  const phase = w * t;
  const swayX = 0.065 * Math.sin(phase);
  const swayZ = 0.035 * Math.sin(2 * phase);
  const bounceY = 0.03 * Math.abs(Math.sin(phase));
  const yawRate = 1.35; // smooth continuous spin (~1 rev / 4.6s)
  const yaw = yawRate * t + 0.25 * Math.sin(phase);
  const legSwing = 0.24 * Math.sin(phase);
  const armSwing = 0.30 * Math.cos(phase);
  const armLift = 0.35 + 0.18 * Math.sin(phase * 0.5);
  const torsoTwist = 0.28 * Math.sin(phase);

  const vx = 0.065 * w * Math.cos(phase);
  const vz = 0.035 * 2 * w * Math.cos(2 * phase);
  const vy = 0.03 * w * Math.cos(phase) * Math.sign(Math.sin(phase) || 1);
  return {
    pose0: [swayX, bounceY, swayZ, yaw],
    pose1: [legSwing, armSwing, armLift, torsoTwist],
    poseVel: [vx, vy, vz, yawRate + 0.25 * w * Math.cos(phase)],
  };
}
