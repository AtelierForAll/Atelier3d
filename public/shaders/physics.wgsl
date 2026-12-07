// Atelier 3D — Analytical cloth incremental potential + stitch energy + Parametric Full-Body Female/Male SDF
// + 3D Grab spring + Smooth vertex normals + Per-vertex Fit/Tension strain

struct SimParams {
    // vec4 0: counts
    num_verts: u32,
    num_faces: u32,
    num_hinges: u32,
    num_stitches: u32,
    // vec4 1: time & gravity
    dt: f32,
    gravity: f32,
    damping: f32,
    friction_eps: f32,
    // vec4 2: contact & stitches
    body_radius: f32,
    body_k: f32,
    stitch_k: f32,
    friction: f32,
    // vec4 3: flags & floor
    flags: u32,        // bit 0: body collider, bit 1: floor collider, bit 2: 0=female 1=male
    floor_y: f32,
    gd_lr: f32,
    _pad: f32,
    // vec4 4: parametric body measurement scales (bust, waist, hip, height)
    body_scales: vec4<f32>,
    // vec4 5: 3D grab target (xyz = world target, w = spring stiffness; 0 = inactive)
    grab_target: vec4<f32>,
    // vec4 6: 3D grab vertex index (x = bitcast<f32>(vertexIdx), yzw = unused)
    grab_anchor: vec4<f32>,
    // vec4 7: 3D SDF AABB min (xyz, 0)
    sdf_min: vec4<f32>,
    // vec4 8: 3D SDF AABB max (xyz, 0)
    sdf_max: vec4<f32>,
    // vec4 9: animation pose0 (rootX, rootY, rootZ, rootYaw)
    pose0: vec4<f32>,
    // vec4 10: animation pose1 (legSwing, armSwing, armLift, torsoTwist)
    pose1: vec4<f32>,
    // vec4 11: animation root velocity (vx, vy, vz, yawRate) for moving-body friction
    pose_vel: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read_write> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> inertial: array<vec4<f32>>; // post-step: (nx, ny, nz, strain)
@group(0) @binding(4) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> pin_targets: array<vec4<f32>>; // .w > 0.5 means pinned
@group(0) @binding(6) var<storage, read> vertex_mass: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad: array<f32>;

@group(1) @binding(0) var<storage, read> faces: array<vec4<u32>>;
@group(1) @binding(1) var<storage, read> dm_inv: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> face_area: array<f32>;
@group(1) @binding(3) var<storage, read> face_mat: array<vec4<f32>>; // (mu, bulk, slope, 0)
@group(1) @binding(4) var<storage, read_write> elem_grad: array<vec4<f32>>;
@group(1) @binding(5) var sdf_tex: texture_3d<f32>;
@group(1) @binding(6) var sdf_sampler: sampler;

@group(2) @binding(0) var<storage, read> hinges: array<vec4<u32>>;
@group(2) @binding(1) var<storage, read> hinge_weight: array<f32>;
@group(2) @binding(2) var<storage, read> stitches: array<vec2<u32>>;
@group(2) @binding(3) var<storage, read> vert_elem_ptr: array<u32>;
@group(2) @binding(4) var<storage, read> vert_elem_slots: array<u32>;

fn regional_scale(y_unscaled: f32) -> f32 {
    let w_hip = exp(-((y_unscaled + 0.18) * (y_unscaled + 0.18)) / 0.018);
    let w_waist = exp(-(y_unscaled * y_unscaled) / 0.012);
    let w_bust = exp(-((y_unscaled - 0.20) * (y_unscaled - 0.20)) / 0.018);
    let sum = w_hip + w_waist + w_bust + 0.15;
    return (w_hip * params.body_scales.z + w_waist * params.body_scales.y + w_bust * params.body_scales.x + 0.15) / sum;
}

fn rot_x(v: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}

fn rot_y(v: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn rot_z(v: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

fn inverse_pose(p_world: vec3<f32>) -> vec3<f32> {
    // 1. Undo root translation + yaw
    var q = rot_y(p_world - params.pose0.xyz, -params.pose0.w);
    // 2. Undo torso twist
    let w_tw = smoothstep(-0.08, 0.32, q.y);
    q = rot_y(q, -params.pose1.w * w_tw);
    // 3. Undo alternating leg swing (strictly on legs, zero crotch tear, zero hand overlap)
    let ax = abs(q.x);
    let w_leg = (1.0 - smoothstep(-0.28, -0.18, q.y)) * smoothstep(0.015, 0.055, ax) * (1.0 - smoothstep(0.20, 0.26, ax));
    if (w_leg > 0.001 && abs(params.pose1.x) > 0.001) {
        let s = select(-1.0, 1.0, q.x >= 0.0);
        let hip = vec3<f32>(s * 0.095, -0.16, 0.0);
        q = hip + rot_x(q - hip, -s * params.pose1.x * w_leg);
    }
    // 4. Undo arm swing & lift
    let w_arm = smoothstep(0.17, 0.23, ax) * smoothstep(-0.28, -0.15, q.y);
    if (w_arm > 0.001 && (abs(params.pose1.y) > 0.001 || abs(params.pose1.z) > 0.001)) {
        let s = select(-1.0, 1.0, q.x >= 0.0);
        let sh = vec3<f32>(s * 0.17, 0.34, 0.0);
        var rel = q - sh;
        rel = rot_z(rel, -s * params.pose1.z * w_arm);
        rel = rot_x(rel, s * params.pose1.y * w_arm);
        q = sh + rel;
    }
    return q;
}

// Hardware trilinear 3D SDF lookup on baked CC0 MakeHuman anatomy with live animation + measurement warp
fn avatar_sdf(p_world: vec3<f32>) -> f32 {
    let p = inverse_pose(p_world);
    let h_scale = params.body_scales.w;
    let y_u = p.y / h_scale;
    let rs = regional_scale(y_u);
    let q = vec3<f32>(p.x / rs, y_u, p.z / rs);
    let extent = max(params.sdf_max.xyz - params.sdf_min.xyz, vec3<f32>(1e-4));
    let uvw = (q - params.sdf_min.xyz) / extent;
    let clamped = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
    let box_d = length((uvw - clamped) * extent);
    let sampled = textureSampleLevel(sdf_tex, sdf_sampler, clamped, 0.0).r;
    return (sampled + box_d) * min(rs, h_scale);
}

fn avatar_normal(p: vec3<f32>) -> vec3<f32> {
    let e = 0.004;
    let gx = avatar_sdf(p + vec3<f32>(e, 0.0, 0.0)) - avatar_sdf(p - vec3<f32>(e, 0.0, 0.0));
    let gy = avatar_sdf(p + vec3<f32>(0.0, e, 0.0)) - avatar_sdf(p - vec3<f32>(0.0, e, 0.0));
    let gz = avatar_sdf(p + vec3<f32>(0.0, 0.0, e)) - avatar_sdf(p - vec3<f32>(0.0, 0.0, e));
    let g = vec3<f32>(gx, gy, gz);
    let len = length(g);
    return select(vec3<f32>(0.0, 1.0, 0.0), g / len, len > 1e-8);
}

fn contact_load(gap: f32, radius: f32, stiffness: f32) -> f32 {
    let pen = min(max(radius - gap, 0.0), 0.022);
    return stiffness * (pen / radius) * pen;
}

fn friction_grad(relative: vec3<f32>, normal: vec3<f32>, load: f32, eps: f32) -> vec3<f32> {
    let tangent = relative - dot(relative, normal) * normal;
    let dist = length(tangent);
    if (dist <= 1e-12) {
        return vec3<f32>(0.0);
    }
    let ratio = min(dist / eps, 1.0);
    var deriv = load;
    if (dist < eps) {
        deriv = load * ratio * (2.0 - ratio);
    }
    var g = deriv * (tangent / dist);
    g = g - dot(g, normal) * normal;
    return g;
}

@compute @workgroup_size(64)
fn prepare_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_verts) { return; }
    let pt = pin_targets[i];
    var x_in: vec3<f32>;
    if (pt.w > 0.5) {
        x_in = pt.xyz;
        pos[i] = vec4<f32>(x_in, 1.0);
    } else {
        x_in = pos[i].xyz + params.dt * params.damping * vel[i].xyz;
    }
    inertial[i] = vec4<f32>(x_in, 0.0);
    candidate[i] = vec4<f32>(x_in, 0.0);
}

@compute @workgroup_size(64)
fn vertex_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_verts) { return; }
    let x_i = candidate[i].xyz;
    let x_in = inertial[i].xyz;
    let x_prev = pos[i].xyz;
    let m = vertex_mass[i];
    let inv_dt2 = 1.0 / (params.dt * params.dt);

    var g = m * (x_i - x_in) * inv_dt2;
    g.y += params.gravity * m;

    // Interactive 3D Grab: pull ONLY the single grabbed vertex with a bounded spring
    // so surrounding cloth follows naturally via elasticity instead of collapsing into a point!
    if (params.grab_target.w > 0.0) {
        let grab_idx = bitcast<u32>(params.grab_anchor.x);
        if (i == grab_idx) {
            let diff = x_i - params.grab_target.xyz;
            let dist = length(diff);
            let max_step = 0.06;
            let clamped = select(diff, diff * (max_step / dist), dist > max_step);
            g += params.grab_target.w * clamped;
        }
    }

    if ((params.flags & 1u) != 0u) {
        let gap = avatar_sdf(x_i);
        let load = contact_load(gap, params.body_radius, params.body_k);
        if (load > 0.0) {
            let n = avatar_normal(x_i);
            g -= load * n;
            let body_disp = vec3<f32>(
                params.pose_vel.x + params.pose_vel.w * (x_i.z - params.pose0.z),
                params.pose_vel.y,
                params.pose_vel.z - params.pose_vel.w * (x_i.x - params.pose0.x),
            ) * params.dt;
            let rel = (x_i - x_prev) - body_disp;
            g += friction_grad(rel, n, params.friction * load, params.friction_eps);
        }
    }

    if ((params.flags & 2u) != 0u) {
        let gap = x_i.y - params.floor_y;
        let load = contact_load(gap, params.body_radius, params.body_k);
        if (load > 0.0) {
            let n = vec3<f32>(0.0, 1.0, 0.0);
            g -= load * n;
            let rel = x_i - x_prev;
            g += friction_grad(rel, n, params.friction * load, params.friction_eps);
        }
    }

    let base = i * 3u;
    grad[base + 0u] = g.x;
    grad[base + 1u] = g.y;
    grad[base + 2u] = g.z;
}

@compute @workgroup_size(64)
fn stretching_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.num_faces) { return; }
    let tri = faces[f];
    let xi = candidate[tri.x].xyz;
    let xj = candidate[tri.y].xyz;
    let xk = candidate[tri.z].xyz;
    let a = xj - xi;
    let b = xk - xi;

    let d = dm_inv[f];
    let mat = face_mat[f];
    let mu = mat.x;
    let bulk = mat.y;
    let slope = mat.z;

    let f0 = a * d.x + b * d.y;
    let f1 = a * d.z + b * d.w;
    let cr = cross(f0, f1);
    let det = dot(cr, cr);
    let ratio = sqrt(max(det, 1e-20));
    var deriv = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio);
    if (det < 1e-20) {
        deriv = slope;
    }
    let area = face_area[f];
    let p0 = area * (mu * f0 + 2.0 * deriv * cross(f1, cr));
    let p1 = area * (mu * f1 + 2.0 * deriv * cross(cr, f0));
    let g1 = p0 * d.x + p1 * d.z;
    let g2 = p0 * d.y + p1 * d.w;

    let slot = f * 3u;
    elem_grad[slot + 0u] = vec4<f32>(-g1 - g2, 0.0);
    elem_grad[slot + 1u] = vec4<f32>(g1, 0.0);
    elem_grad[slot + 2u] = vec4<f32>(g2, 0.0);
}

fn normal_derivative(n: vec3<f32>, len: f32, g: vec3<f32>) -> vec3<f32> {
    return (g - n * dot(n, g)) / len;
}

@compute @workgroup_size(64)
fn bending_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if (h >= params.num_hinges) { return; }
    let idx = hinges[h];
    let x0 = candidate[idx.x].xyz;
    let x1 = candidate[idx.y].xyz;
    let x2 = candidate[idx.z].xyz;
    let x3 = candidate[idx.w].xyz;

    let a = x2 - x0;
    let b = x3 - x0;
    let c = x3 - x1;
    let d = x2 - x1;
    let first = cross(a, b);
    let second = cross(c, d);
    let edge = x3 - x2;
    let al = length(first);
    let bl = length(second);
    let el = length(edge);

    var gi = vec3<f32>(0.0);
    var gj = vec3<f32>(0.0);
    var gk = vec3<f32>(0.0);
    var gl = vec3<f32>(0.0);

    if (al >= 1e-6 && bl >= 1e-6 && el >= 1e-6) {
        let n1 = first / al;
        let n2 = second / bl;
        let tangent = edge / el;
        let cr = cross(n1, n2);
        let cosine = dot(n1, n2);
        let sine = dot(tangent, cr);
        let angle = atan2(sine, cosine);
        let denom = max(cosine * cosine + sine * sine, 1e-12);
        let scale = hinge_weight[h] * angle / denom;
        let dc = -sine * scale;
        let ds = cosine * scale;

        let g1 = normal_derivative(n1, al, dc * n2 + ds * cross(n2, tangent));
        let g2 = normal_derivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
        let ge = normal_derivative(tangent, el, ds * cr);

        let ga = cross(b, g1);
        let gb = cross(g1, a);
        let gc = cross(d, g2);
        let gd = cross(g2, c);

        gi = -ga - gb;
        gj = -gc - gd;
        gk = ga + gd - ge;
        gl = gb + gc + ge;
    }

    let slot = params.num_faces * 3u + h * 4u;
    elem_grad[slot + 0u] = vec4<f32>(gi, 0.0);
    elem_grad[slot + 1u] = vec4<f32>(gj, 0.0);
    elem_grad[slot + 2u] = vec4<f32>(gk, 0.0);
    elem_grad[slot + 3u] = vec4<f32>(gl, 0.0);
}

@compute @workgroup_size(64)
fn stitch_gradient(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.num_stitches) { return; }
    let pair = stitches[s];
    let diff = candidate[pair.x].xyz - candidate[pair.y].xyz;
    let f = params.stitch_k * diff;
    let slot = params.num_faces * 3u + params.num_hinges * 4u + s * 2u;
    elem_grad[slot + 0u] = vec4<f32>(f, 0.0);
    elem_grad[slot + 1u] = vec4<f32>(-f, 0.0);
}

@compute @workgroup_size(64)
fn gather_elem_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_verts) { return; }
    let start = vert_elem_ptr[i];
    let end = vert_elem_ptr[i + 1u];
    var acc = vec3<f32>(0.0);
    for (var e = start; e < end; e++) {
        acc += elem_grad[vert_elem_slots[e]].xyz;
    }
    let base = i * 3u;
    grad[base + 0u] += acc.x;
    grad[base + 1u] += acc.y;
    grad[base + 2u] += acc.z;
}

@compute @workgroup_size(64)
fn finish_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_verts) { return; }
    var c = candidate[i].xyz;
    let p = pos[i].xyz;
    var v = (c - p) / params.dt;

    // Hard SDF projection guarantees zero skin poke-through on tight seams & curved anatomy
    if ((params.flags & 1u) != 0u) {
        let gap = avatar_sdf(c);
        let min_clear = params.body_radius * 0.85;
        if (gap < min_clear) {
            let n = avatar_normal(c);
            c += (min_clear - gap) * n;
            let vn = dot(v, n);
            if (vn < 0.0) {
                v -= vn * n;
            }
        }
    }
    if ((params.flags & 2u) != 0u && c.y < params.floor_y + 0.003) {
        c.y = params.floor_y + 0.003;
        if (v.y < 0.0) { v.y = 0.0; }
    }

    vel[i] = vec4<f32>(v, 0.0);
    pos[i] = vec4<f32>(c, 1.0);
}

// Post-step silky smooth vertex normals + per-triangle RMS stretch strain for Fit/Tension Heatmap
@compute @workgroup_size(64)
fn compute_face_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.num_faces) { return; }
    let tri = faces[f];
    let a = pos[tri.x].xyz;
    let b = pos[tri.y].xyz;
    let c = pos[tri.z].xyz;
    let ab = b - a;
    let ac = c - a;
    let fnrm = cross(ab, ac);

    // Deformation gradient F = [ab ac] * Dm^-1 -> RMS stretch ratio (1.0 = unstretched)
    let d = dm_inv[f];
    let f0 = ab * d.x + ac * d.y;
    let f1 = ab * d.z + ac * d.w;
    let strain = sqrt(0.5 * (dot(f0, f0) + dot(f1, f1)));

    let slot = f * 3u;
    elem_grad[slot + 0u] = vec4<f32>(fnrm, strain);
    elem_grad[slot + 1u] = vec4<f32>(fnrm, strain);
    elem_grad[slot + 2u] = vec4<f32>(fnrm, strain);
}

@compute @workgroup_size(64)
fn gather_smooth_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.num_verts) { return; }
    let face_limit = params.num_faces * 3u;
    let start = vert_elem_ptr[i];
    let end = vert_elem_ptr[i + 1u];
    var acc = vec3<f32>(0.0);
    var strain_sum: f32 = 0.0;
    var face_cnt: f32 = 0.0;
    for (var e = start; e < end; e++) {
        let slot = vert_elem_slots[e];
        if (slot < face_limit) {
            let eg = elem_grad[slot];
            acc += eg.xyz;
            strain_sum += eg.w;
            face_cnt += 1.0;
        }
    }
    let len = length(acc);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), acc / len, len > 1e-10);
    let avg_strain = select(1.0, strain_sum / face_cnt, face_cnt > 0.0);
    inertial[i] = vec4<f32>(n, avg_strain);
}
