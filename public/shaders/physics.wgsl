// Atelier 3D — Analytical cloth incremental potential + stitch energy
// + Parametric Full-Body Female/Male Mannequin SDF
// + Bounded 3D Grab + Hard SDF Projection + Velocity Clamp + Smooth Normals & Fit Strain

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
    // vec4 6: 3D grab vertex index (x = bitcast<f32>(vertexIdx))
    grab_anchor: vec4<f32>,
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

@group(2) @binding(0) var<storage, read> hinges: array<vec4<u32>>;
@group(2) @binding(1) var<storage, read> hinge_weight: array<f32>;
@group(2) @binding(2) var<storage, read> stitches: array<vec2<u32>>;
@group(2) @binding(3) var<storage, read> vert_elem_ptr: array<u32>;
@group(2) @binding(4) var<storage, read> vert_elem_slots: array<u32>;

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sd_tapered_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, ra: f32, rb: f32) -> f32 {
    let ba = b - a;
    let pa = p - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}

fn regional_scale(y_unscaled: f32) -> f32 {
    let w_hip = exp(-((y_unscaled + 0.18) * (y_unscaled + 0.18)) / 0.018);
    let w_waist = exp(-(y_unscaled * y_unscaled) / 0.012);
    let w_bust = exp(-((y_unscaled - 0.20) * (y_unscaled - 0.20)) / 0.018);
    let sum = w_hip + w_waist + w_bust + 0.15;
    return (w_hip * params.body_scales.z + w_waist * params.body_scales.y + w_bust * params.body_scales.x + 0.15) / sum;
}

fn torso_radii(y: f32, is_male: bool) -> vec3<f32> {
    if (is_male) {
        let yc = clamp(y, -0.24, 0.48);
        var rx: f32 = 0.150;
        var rz: f32 = 0.108;
        if (yc < -0.14) {
            let t = smoothstep(-0.24, -0.14, yc);
            rx = mix(0.168, 0.175, t);
            rz = mix(0.112, 0.118, t);
        } else if (yc < 0.02) {
            let t = smoothstep(-0.14, 0.02, yc);
            rx = mix(0.175, 0.152, t);
            rz = mix(0.118, 0.108, t);
        } else if (yc < 0.24) {
            let t = smoothstep(0.02, 0.24, yc);
            rx = mix(0.152, 0.195, t);
            rz = mix(0.108, 0.128, t);
        } else if (yc < 0.37) {
            let t = smoothstep(0.24, 0.37, yc);
            rx = mix(0.195, 0.212, t);
            rz = mix(0.128, 0.096, t);
        } else {
            let t = smoothstep(0.37, 0.48, yc);
            rx = mix(0.212, 0.062, t);
            rz = mix(0.096, 0.058, t);
        }
        let cz = 0.008 * exp(-((y - 0.22) * (y - 0.22)) / 0.016);
        return vec3<f32>(rx, rz, cz);
    }

    let yc = clamp(y, -0.24, 0.45);
    var rx: f32 = 0.125;
    var rz: f32 = 0.095;
    if (yc < -0.15) {
        let t = smoothstep(-0.24, -0.15, yc);
        rx = mix(0.175, 0.186, t);
        rz = mix(0.118, 0.128, t);
    } else if (yc < 0.0) {
        let t = smoothstep(-0.15, 0.0, yc);
        rx = mix(0.186, 0.125, t);
        rz = mix(0.128, 0.095, t);
    } else if (yc < 0.19) {
        let t = smoothstep(0.0, 0.19, yc);
        rx = mix(0.125, 0.168, t);
        rz = mix(0.095, 0.132, t);
    } else if (yc < 0.34) {
        let t = smoothstep(0.19, 0.34, yc);
        rx = mix(0.168, 0.176, t);
        rz = mix(0.132, 0.090, t);
    } else {
        let t = smoothstep(0.34, 0.45, yc);
        rx = mix(0.176, 0.054, t);
        rz = mix(0.090, 0.052, t);
    }
    let bz = 0.014 * exp(-((y - 0.18) * (y - 0.18)) / 0.012);
    return vec3<f32>(rx, rz, bz);
}

fn avatar_sdf(p: vec3<f32>, is_male: bool) -> f32 {
    let h_scale = params.body_scales.w;
    let y_u = p.y / h_scale;
    let rs = regional_scale(y_u);
    let tr = torso_radii(y_u, is_male) * rs;
    let qz = p.z - tr.z;
    let ex = p.x / tr.x;
    let ez = qz / tr.y;
    let k0 = length(vec2<f32>(ex, ez));
    let k1 = length(vec2<f32>(ex / tr.x, ez / tr.y));
    let radial = select(-min(tr.x, tr.y), k0 * (k0 - 1.0) / max(k1, 1e-6), k0 > 1e-6);
    let top_y = select(0.45, 0.48, is_male) * h_scale;
    let bot_y = -0.24 * h_scale;
    let dy = max(bot_y - p.y, p.y - top_y);
    var d = length(max(vec2<f32>(radial, dy), vec2<f32>(0.0))) + min(max(radial, dy), 0.0);

    let pm = vec3<f32>(abs(p.x), p.y, p.z);
    let arm_x = max(0.95, (params.body_scales.x + 1.0) * 0.5);
    let leg_x = max(0.92, (params.body_scales.z + 1.0) * 0.5);
    let arm_r = sqrt(params.body_scales.x);
    let leg_r = sqrt(params.body_scales.z);

    if (is_male) {
        let d_uarm = sd_tapered_capsule(pm, vec3<f32>(0.205 * arm_x, 0.36 * h_scale, -0.005), vec3<f32>(0.285 * arm_x, 0.09 * h_scale, -0.015), 0.056 * arm_r, 0.046 * arm_r);
        let d_farm = sd_tapered_capsule(pm, vec3<f32>(0.285 * arm_x, 0.09 * h_scale, -0.015), vec3<f32>(0.345 * arm_x, -0.17 * h_scale, 0.02), 0.044 * arm_r, 0.030 * arm_r);
        let d_thigh = sd_tapered_capsule(pm, vec3<f32>(0.095 * leg_x, -0.19 * h_scale, 0.0), vec3<f32>(0.105 * leg_x, -0.58 * h_scale, 0.008), 0.088 * leg_r, 0.058 * leg_r);
        let d_calf = sd_tapered_capsule(pm, vec3<f32>(0.105 * leg_x, -0.58 * h_scale, 0.008), vec3<f32>(0.108 * leg_x, -0.98 * h_scale, -0.012), 0.056 * leg_r, 0.037 * leg_r);
        d = smin(d, d_uarm, 0.025);
        d = min(d, d_farm);
        d = smin(d, d_thigh, 0.025);
        d = min(d, d_calf);
    } else {
        let d_uarm = sd_tapered_capsule(pm, vec3<f32>(0.178 * arm_x, 0.34 * h_scale, -0.005), vec3<f32>(0.255 * arm_x, 0.08 * h_scale, -0.012), 0.046 * arm_r, 0.038 * arm_r);
        let d_farm = sd_tapered_capsule(pm, vec3<f32>(0.255 * arm_x, 0.08 * h_scale, -0.012), vec3<f32>(0.310 * arm_x, -0.16 * h_scale, 0.02), 0.037 * arm_r, 0.025 * arm_r);
        let d_thigh = sd_tapered_capsule(pm, vec3<f32>(0.094 * leg_x, -0.19 * h_scale, 0.0), vec3<f32>(0.098 * leg_x, -0.55 * h_scale, 0.008), 0.084 * leg_r, 0.052 * leg_r);
        let d_calf = sd_tapered_capsule(pm, vec3<f32>(0.098 * leg_x, -0.55 * h_scale, 0.008), vec3<f32>(0.100 * leg_x, -0.92 * h_scale, -0.010), 0.050 * leg_r, 0.032 * leg_r);
        d = smin(d, d_uarm, 0.022);
        d = min(d, d_farm);
        d = smin(d, d_thigh, 0.022);
        d = min(d, d_calf);
    }
    return d;
}

fn avatar_normal(p: vec3<f32>, is_male: bool) -> vec3<f32> {
    let e = 0.002;
    let gx = avatar_sdf(p + vec3<f32>(e, 0.0, 0.0), is_male) - avatar_sdf(p - vec3<f32>(e, 0.0, 0.0), is_male);
    let gy = avatar_sdf(p + vec3<f32>(0.0, e, 0.0), is_male) - avatar_sdf(p - vec3<f32>(0.0, e, 0.0), is_male);
    let gz = avatar_sdf(p + vec3<f32>(0.0, 0.0, e), is_male) - avatar_sdf(p - vec3<f32>(0.0, 0.0, e), is_male);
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
        let is_male = (params.flags & 4u) != 0u;
        let gap = avatar_sdf(x_i, is_male);
        let load = contact_load(gap, params.body_radius, params.body_k);
        if (load > 0.0) {
            let n = avatar_normal(x_i, is_male);
            g -= load * n;
            let rel = x_i - x_prev;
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

    // Velocity cap prevents any blow-up when opening new tabs or importing arbitrary SVGs
    let vlen = length(v);
    if (vlen > 2.5) {
        v *= 2.5 / vlen;
        c = p + v * params.dt;
    }

    if ((params.flags & 1u) != 0u) {
        let is_male = (params.flags & 4u) != 0u;
        let gap = avatar_sdf(c, is_male);
        let min_clear = params.body_radius * 0.85;
        if (gap < min_clear) {
            let n = avatar_normal(c, is_male);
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
