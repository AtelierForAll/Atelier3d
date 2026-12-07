// Atelier 3D — Smooth-Shaded Studio Cloth + Fit/Tension Heatmap + GPU Linear-Blend-Skinned MakeHuman Avatar

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    color: vec4<f32>,       // rgb = avatar color, w = heatmap_blend (0 = fabric, 1 = fit heatmap)
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> uvs: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> vert_colors: array<vec4<f32>>; // (r, g, b, sheen)
@group(0) @binding(4) var<storage, read> vert_normals: array<vec4<f32>>; // (nx, ny, nz, strain)

// Skeletal skinning matrices (24 bones, column-major mat4x4) for the avatar pipeline
@group(1) @binding(0) var<storage, read> bone_mats: array<mat4x4<f32>>;

struct ClothVSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color_sheen: vec4<f32>,
    @location(3) world_norm: vec3<f32>,
    @location(4) strain: f32,
};

@vertex
fn cloth_vs(@builtin(vertex_index) vid: u32) -> ClothVSOut {
    var out: ClothVSOut;
    let p = positions[vid].xyz;
    let ns = vert_normals[vid];
    out.world_pos = p;
    out.uv = uvs[vid];
    out.color_sheen = vert_colors[vid];
    out.world_norm = ns.xyz;
    out.strain = ns.w;
    out.clip_pos = cam.view_proj * vec4<f32>(p, 1.0);
    return out;
}

fn strain_heatmap(strain: f32) -> vec3<f32> {
    let t = clamp((strain - 0.96) / 0.14, 0.0, 1.0);
    let c0 = vec3<f32>(0.16, 0.44, 0.92);
    let c1 = vec3<f32>(0.18, 0.78, 0.56);
    let c2 = vec3<f32>(0.96, 0.76, 0.18);
    let c3 = vec3<f32>(0.92, 0.22, 0.20);
    if (t < 0.33) {
        return mix(c0, c1, t / 0.33);
    } else if (t < 0.67) {
        return mix(c1, c2, (t - 0.33) / 0.34);
    }
    return mix(c2, c3, (t - 0.67) / 0.33);
}

@fragment
fn cloth_fs(in: ClothVSOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let nl = length(in.world_norm);
    var n = select(vec3<f32>(0.0, 0.0, 1.0), in.world_norm / nl, nl > 1e-6);
    if (!is_front) {
        n = -n;
    }

    let key = normalize(vec3<f32>(0.48, 0.72, 0.62));
    let fill = normalize(vec3<f32>(-0.72, 0.25, 0.45));
    let back = normalize(vec3<f32>(0.10, 0.55, -0.82));
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let h = normalize(key + v);

    let d_key = max((dot(n, key) + 0.18) / 1.18, 0.0);
    let d_fill = max((dot(n, fill) + 0.20) / 1.20, 0.0) * 0.36;
    let d_back = max(dot(n, back), 0.0) * 0.26;

    let sheen = in.color_sheen.w;
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    let spec = pow(max(dot(n, h), 0.0), mix(16.0, 56.0, sheen)) * mix(0.04, 0.28, sheen);
    let rim = fresnel * mix(0.10, 0.38, sheen);

    let gx = abs(fract(in.uv.x * 32.0) - 0.5);
    let gy = abs(fract(in.uv.y * 32.0) - 0.5);
    let weave = 0.96 + 0.04 * step(0.42, max(gx, gy));

    let fabric_base = in.color_sheen.rgb * select(0.76, 1.0, is_front) * weave;
    let heat_base = strain_heatmap(in.strain);
    let base = mix(fabric_base, heat_base, cam.color.w);

    let lit = base * (0.20 + 0.76 * d_key + d_fill + d_back) + vec3<f32>(1.0, 0.98, 0.96) * (spec + rim) * (1.0 - 0.6 * cam.color.w);
    return vec4<f32>(pow(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}

struct StaticVSIn {
    @location(0) pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
    @location(2) joints: vec4<u32>,
    @location(3) weights: vec4<f32>,
};

struct StaticVSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) norm: vec3<f32>,
};

@vertex
fn static_vs(in: StaticVSIn) -> StaticVSOut {
    var out: StaticVSOut;
    // 3mm inward normal bias prevents curved cloth triangle midpoints from clipping through skin
    let p_rest = vec4<f32>(in.pos - normalize(in.norm) * 0.003, 1.0);
    let n_rest = vec4<f32>(normalize(in.norm), 0.0);

    // True 4-bone Linear Blend Skinning (LBS)
    let m0 = bone_mats[min(in.joints.x, 23u)];
    let m1 = bone_mats[min(in.joints.y, 23u)];
    let m2 = bone_mats[min(in.joints.z, 23u)];
    let m3 = bone_mats[min(in.joints.w, 23u)];
    let w = in.weights;

    let wp = (m0 * p_rest) * w.x + (m1 * p_rest) * w.y + (m2 * p_rest) * w.z + (m3 * p_rest) * w.w;
    let wn = (m0 * n_rest) * w.x + (m1 * n_rest) * w.y + (m2 * n_rest) * w.z + (m3 * n_rest) * w.w;

    out.world_pos = wp.xyz;
    out.norm = normalize(wn.xyz);
    out.clip_pos = cam.view_proj * vec4<f32>(wp.xyz, 1.0);
    return out;
}

@fragment
fn static_fs(in: StaticVSOut) -> @location(0) vec4<f32> {
    let n = normalize(in.norm);
    let key = normalize(vec3<f32>(0.48, 0.72, 0.62));
    let fill = normalize(vec3<f32>(-0.72, 0.25, 0.45));
    let back = normalize(vec3<f32>(0.10, 0.55, -0.82));
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let h = normalize(key + v);

    let d1 = max((dot(n, key) + 0.15) / 1.15, 0.0);
    let d2 = max(dot(n, fill), 0.0) * 0.35;
    let d3 = max(dot(n, back), 0.0) * 0.20;
    let spec = pow(max(dot(n, h), 0.0), 32.0) * 0.07;

    let col = cam.color.rgb * (0.24 + 0.68 * d1 + d2 + d3) + vec3<f32>(spec);
    return vec4<f32>(pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
