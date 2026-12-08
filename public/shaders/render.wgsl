// Atelier 3D — Studio PBR: Smooth-Shaded Cloth + Fit/Tension Heatmap
// + GPU Linear-Blend-Skinned MakeHuman Avatar (soft shadowed studio lighting)

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye_pos: vec4<f32>,
    color: vec4<f32>,       // rgb = figure baseColor, w = heatmap_blend (0 = PBR fabric, 1 = fit heatmap)
};

struct StudioUniforms {
    light_view_proj: mat4x4<f32>,
    bg_top: vec4<f32>,       // rgb, w = exposure
    bg_bottom: vec4<f32>,    // rgb, w = floor_y
    key_dir: vec4<f32>,      // xyz unit toward light, w = shadow_strength
    key_color: vec4<f32>,    // rgb
    fill_dir: vec4<f32>,     // xyz unit toward light
    fill_color: vec4<f32>,   // rgb
    rim_dir: vec4<f32>,      // xyz unit toward light
    rim_color: vec4<f32>,    // rgb
    hemi_sky: vec4<f32>,     // rgb
    hemi_ground: vec4<f32>,  // rgb
    floor_color: vec4<f32>,  // rgb, w = floor_roughness
    figure_mat: vec4<f32>,   // x = roughness, y = subsurface, z = clearcoat, w = 0
};

@group(0) @binding(0) var<uniform> cam: CameraUniforms;
@group(0) @binding(1) var<uniform> studio: StudioUniforms;
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> uvs: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> vert_colors: array<vec4<f32>>; // (r, g, b, sheen)
@group(0) @binding(7) var<storage, read> vert_normals: array<vec4<f32>>; // (nx, ny, nz, strain)

// Skeletal skinning matrices (24 bones, column-major mat4x4) for the avatar pipeline
@group(1) @binding(0) var<storage, read> bone_mats: array<mat4x4<f32>>;

// Optional 360-degree equirectangular environment panorama (group 2)
@group(2) @binding(0) var env_tex: texture_2d<f32>;
@group(2) @binding(1) var env_sampler: sampler;

const PI: f32 = 3.14159265359;

fn sample_env_linear(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let u = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    let srgb = textureSampleLevel(env_tex, env_sampler, vec2<f32>(u, v), 0.0).rgb;
    return pow(max(srgb, vec3<f32>(0.0)), vec3<f32>(2.2));
}

// ---------------------------------------------------------------------------
// Shared shading helpers
// ---------------------------------------------------------------------------

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    // Narkowicz ACES fit.
    let a: f32 = 2.51;
    let b: f32 = 0.03;
    let c: f32 = 2.43;
    let d: f32 = 0.59;
    let e: f32 = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_gamma(x: vec3<f32>, exposure: f32) -> vec3<f32> {
    let mapped = aces_filmic(max(x, vec3<f32>(0.0)) * max(exposure, 0.0));
    return pow(mapped, vec3<f32>(1.0 / 2.2));
}

fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn distribution_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

fn visibility_smith(n_dot_l: f32, n_dot_v: f32, alpha: f32) -> f32 {
    let k = alpha * 0.5;
    let gl = n_dot_l / max(n_dot_l * (1.0 - k) + k, 1e-6);
    let gv = n_dot_v / max(n_dot_v * (1.0 - k) + k, 1e-6);
    return (gl * gv) / max(4.0 * n_dot_l * n_dot_v, 1e-5);
}

// Charlie distribution: the classic velvety cloth sheen lobe.
fn distribution_charlie(n_dot_h: f32, roughness: f32) -> f32 {
    let inv_r = 1.0 / max(roughness * roughness, 0.005);
    let cos2 = n_dot_h * n_dot_h;
    return (2.0 + inv_r) * pow(max(1.0 - cos2, 0.0), inv_r * 0.5) / (2.0 * PI);
}

fn visibility_charlie(n_dot_l: f32, n_dot_v: f32, n_dot_lv: f32) -> f32 {
    return 1.0 / max(4.0 * (n_dot_l + n_dot_v - n_dot_l * n_dot_v), 1e-4);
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

// 3x3 PCF soft shadow lookup. textureSampleCompare is always issued (never
// inside a divergent branch) so WebGPU validation passes on Dawn and WebKit.
fn sample_shadow(world_pos: vec3<f32>, world_norm: vec3<f32>) -> f32 {
    let biased_pos = world_pos + world_norm * 0.004;
    let lp = studio.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = lp.xyz / lp.w;
    let uv = ndc.xy * vec2<f32>(0.5, -0.5) + 0.5;
    let ref_depth = ndc.z - 0.0018;

    let dims = max(vec2<f32>(textureDimensions(shadow_map)), vec2<f32>(1.0));
    let texel = vec2<f32>(1.0) / dims;

    var sum: f32 = 0.0;
    for (var y: i32 = -1; y <= 1; y = y + 1) {
        for (var x: i32 = -1; x <= 1; x = x + 1) {
            let offset = vec2<f32>(f32(x), f32(y)) * texel;
            sum = sum + textureSampleCompare(shadow_map, shadow_sampler, uv + offset, ref_depth);
        }
    }
    let pcf = sum * (1.0 / 9.0);

    let inside = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return select(1.0, pcf, inside);
}

// ---------------------------------------------------------------------------
// Backdrop: full-screen gradient + soft radial studio spotlight
// ---------------------------------------------------------------------------

struct BackdropOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn backdrop_vs(@builtin(vertex_index) vid: u32) -> BackdropOut {
    var out: BackdropOut;
    var p = vec2<f32>(-1.0, -1.0);
    if (vid == 1u) {
        p = vec2<f32>(3.0, -1.0);
    } else if (vid == 2u) {
        p = vec2<f32>(-1.0, 3.0);
    }
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + 0.5;
    return out;
}

@fragment
fn backdrop_fs(in: BackdropOut) -> @location(0) vec4<f32> {
    // Reconstruct exact world ray for 360-degree equirectangular panorama
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, in.uv.y * 2.0 - 1.0);
    let far_h = cam.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let ray_dir = normalize(far_h.xyz / max(abs(far_h.w), 1e-5) - cam.eye_pos.xyz);
    let env_lin = sample_env_linear(ray_dir);

    if (studio.figure_mat.w > 0.5) {
        let d = length((in.uv - vec2<f32>(0.5, 0.5)) * vec2<f32>(1.0, 1.1));
        let vig = 1.0 - 0.18 * smoothstep(0.45, 1.15, d);
        let col = pow(clamp(env_lin * vig, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
        return vec4<f32>(col, 1.0);
    }

    let t = smoothstep(0.0, 1.0, in.uv.y);
    var col = mix(studio.bg_bottom.rgb, studio.bg_top.rgb, t);

    // Soft radial key-light pool high in the frame.
    let center = vec2<f32>(0.5, 0.62);
    let d = length((in.uv - center) * vec2<f32>(1.0, 1.25));
    let spot = 1.0 - smoothstep(0.0, 0.85, d);
    let vignette = 1.0 - 0.45 * smoothstep(0.55, 1.30, d);

    col = col * vignette + col * spot * 0.35;
    col = tonemap_gamma(col, studio.bg_top.w);
    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------------------
// Studio floor: shadowed, contact-AO grounded, alpha-faded into backdrop
// ---------------------------------------------------------------------------

struct FloorOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn floor_vs(@builtin(vertex_index) vid: u32) -> FloorOut {
    var out: FloorOut;
    // Two triangles winding CCW when viewed from above (+Y, camera side).
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-4.5, -4.5),
        vec2<f32>(-4.5,  4.5),
        vec2<f32>( 4.5, -4.5),
        vec2<f32>(-4.5,  4.5),
        vec2<f32>( 4.5,  4.5),
        vec2<f32>( 4.5, -4.5),
    );
    let xz = corners[vid];
    let wp = vec3<f32>(xz.x, studio.bg_bottom.w, xz.y);
    out.world_pos = wp;
    out.clip_pos = cam.view_proj * vec4<f32>(wp, 1.0);
    return out;
}

@fragment
fn floor_fs(in: FloorOut) -> @location(0) vec4<f32> {
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let key = normalize(studio.key_dir.xyz);
    let fill = normalize(studio.fill_dir.xyz);
    let r = length(in.world_pos.xz);

    let shadow = sample_shadow(in.world_pos, n);
    let sh = mix(1.0, shadow, clamp(studio.key_dir.w, 0.0, 1.0));

    let hemi = mix(studio.hemi_ground.rgb, studio.hemi_sky.rgb, 0.5);
    let ndl = max(dot(n, key), 0.0);
    let fill_ndl = max(dot(n, fill), 0.0);

    // Soft contact occlusion beneath the avatar's feet.
    let contact = smoothstep(0.18, 1.15, r);
    let ao = mix(0.28, 1.0, contact);
    let radial_fade = 1.0 - smoothstep(1.2, 4.2, r);

    // In 360-degree photo environments, act as a transparent shadow-catcher on the real ground!
    if (studio.figure_mat.w > 0.5) {
        let shadow_alpha = clamp((1.0 - sh) * 0.62 + (1.0 - contact) * 0.32, 0.0, 0.72) * radial_fade;
        return vec4<f32>(0.02, 0.02, 0.03, shadow_alpha);
    }

    let albedo = studio.floor_color.rgb;
    let rough = clamp(studio.floor_color.w, 0.04, 1.0);
    let h = normalize(key + v);
    let gloss = pow(max(dot(n, h), 0.0), mix(96.0, 8.0, rough)) * (1.0 - rough) * 0.30 * sh;

    var col = albedo * (hemi + studio.key_color.rgb * ndl * sh + studio.fill_color.rgb * fill_ndl * 0.35) * ao;
    col = col + studio.key_color.rgb * gloss * mix(0.4, 1.0, contact);
    col = tonemap_gamma(col, studio.bg_top.w);

    return vec4<f32>(col, radial_fade);
}

// ---------------------------------------------------------------------------
// Shadow-map vertex passes
// ---------------------------------------------------------------------------

@vertex
fn shadow_cloth_vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return studio.light_view_proj * vec4<f32>(positions[vid].xyz, 1.0);
}

// ---------------------------------------------------------------------------
// Cloth main pass
// ---------------------------------------------------------------------------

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

@fragment
fn cloth_fs(in: ClothVSOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let nl = length(in.world_norm);
    let safe_n = select(vec3<f32>(0.0, 0.0, 1.0), in.world_norm / max(nl, 1e-6), nl > 1e-6);

    // Sample shadows before any non-uniform control flow (front_facing branch).
    let shadow = sample_shadow(in.world_pos, safe_n);
    let sh = mix(1.0, shadow, clamp(studio.key_dir.w, 0.0, 1.0));

    var n = safe_n;
    if (!is_front) {
        n = -n;
    }

    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let key = normalize(studio.key_dir.xyz);
    let fill = normalize(studio.fill_dir.xyz);
    let rim = normalize(studio.rim_dir.xyz);

    // Subtle procedural micro-weave: albedo cells + normal bump.
    let cell = abs(fract(in.uv * 128.0) - 0.5);
    let weave = 0.93 + 0.07 * smoothstep(0.30, 0.50, max(cell.x, cell.y));
    let thread = vec2<f32>(sin(in.uv.x * 640.0), sin(in.uv.y * 640.0)) * 0.006;

    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) > 0.9) {
        up = vec3<f32>(1.0, 0.0, 0.0);
    }
    let tan_x = normalize(cross(up, n));
    let tan_y = cross(n, tan_x);
    let n_bump = normalize(n + tan_x * thread.x + tan_y * thread.y);

    let sheen_amt = clamp(in.color_sheen.w, 0.0, 1.0);
    let heat_on = select(0.0, 1.0, cam.color.w > 0.5);

    let fabric_albedo = pow(max(in.color_sheen.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)) * weave * select(0.80, 1.0, is_front);
    let heat_albedo = pow(max(strain_heatmap(in.strain), vec3<f32>(0.0)), vec3<f32>(2.2));
    let base = mix(fabric_albedo, heat_albedo, heat_on);

    let env_bounce = sample_env_linear(n_bump);
    let hemi_base = mix(studio.hemi_ground.rgb, studio.hemi_sky.rgb, n_bump.y * 0.5 + 0.5);
    let hemi = select(hemi_base, mix(hemi_base, env_bounce, 0.52), studio.figure_mat.w > 0.5);

    // GGX key specular.
    let n_dot_v = max(dot(n_bump, v), 1e-4);
    let h = normalize(key + v);
    let n_dot_h = max(dot(n_bump, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let ndl = max(dot(n_bump, key), 0.0);
    let cloth_rough = mix(0.62, 0.34, sheen_amt);
    let alpha_g = max(cloth_rough * cloth_rough, 0.002);
    let d_ggx = distribution_ggx(n_dot_h, alpha_g);
    let vis = visibility_smith(ndl, n_dot_v, alpha_g);
    let f = fresnel_schlick(v_dot_h, 0.04);
    let spec = d_ggx * vis * f * ndl * sh;
    let kd = 1.0 - f;

    // Charlie velvet sheen, strongest at grazing angles.
    let sheen_amt_eff = sheen_amt * (1.0 - 0.65 * heat_on);
    let charlie = distribution_charlie(n_dot_h, mix(0.55, 0.30, sheen_amt));
    let charlie_vis = visibility_charlie(ndl, n_dot_v, v_dot_h);
    let sheen_lobe = charlie * charlie_vis * ndl * sheen_amt_eff;
    let sheen_color = mix(vec3<f32>(1.0), base, 0.55);
    let sheen_grazing = pow(1.0 - n_dot_v, 4.0) * sheen_amt_eff * 0.35;

    let fill_ndl = max(dot(n_bump, fill), 0.0);
    let rim_ndl = max(dot(n_bump, rim), 0.0);

    // Subtle translucent backlight (thin fabric glow when backlit).
    let back_ndl = max(dot(-n_bump, key), 0.0);
    let trans = back_ndl * pow(max(dot(v, -key), 0.0), 2.0) * 0.30;

    var col = base * 0.55 * (
        hemi * 0.85 * kd
        + studio.key_color.rgb * ndl * kd * sh
        + studio.fill_color.rgb * fill_ndl * kd * 0.38
        + studio.rim_color.rgb * rim_ndl * 0.22
    );
    col = col + sheen_color * studio.key_color.rgb * sheen_lobe * 0.9;
    col = col + sheen_color * hemi * sheen_grazing;
    col = col + base * studio.key_color.rgb * trans;
    col = col + studio.key_color.rgb * spec;
    col = col + studio.rim_color.rgb * f * sheen_amt_eff * 0.25;

    col = tonemap_gamma(col, studio.bg_top.w);
    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------------------
// Skinned avatar (MakeHuman) + PBR skin
// ---------------------------------------------------------------------------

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

// True 4-bone Linear Blend Skinning (LBS).
fn lbs_transform(p_rest: vec4<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec4<f32> {
    let m0 = bone_mats[min(joints.x, 23u)];
    let m1 = bone_mats[min(joints.y, 23u)];
    let m2 = bone_mats[min(joints.z, 23u)];
    let m3 = bone_mats[min(joints.w, 23u)];
    let w = weights;
    return (m0 * p_rest) * w.x + (m1 * p_rest) * w.y + (m2 * p_rest) * w.z + (m3 * p_rest) * w.w;
}

fn lbs_transform_normal(n_rest: vec4<f32>, joints: vec4<u32>, weights: vec4<f32>) -> vec3<f32> {
    let m0 = bone_mats[min(joints.x, 23u)];
    let m1 = bone_mats[min(joints.y, 23u)];
    let m2 = bone_mats[min(joints.z, 23u)];
    let m3 = bone_mats[min(joints.w, 23u)];
    let w = weights;
    return ((m0 * n_rest) * w.x + (m1 * n_rest) * w.y + (m2 * n_rest) * w.z + (m3 * n_rest) * w.w).xyz;
}

@vertex
fn static_vs(in: StaticVSIn) -> StaticVSOut {
    var out: StaticVSOut;
    let l0 = length(in.norm);
    let src_n = select(vec3<f32>(0.0, 1.0, 0.0), in.norm / max(l0, 1e-6), l0 > 1e-6);

    // 3mm inward normal bias prevents curved cloth triangle midpoints from clipping through skin
    let p_rest = vec4<f32>(in.pos - src_n * 0.003, 1.0);
    let n_rest = vec4<f32>(src_n, 0.0);

    let wp = lbs_transform(p_rest, in.joints, in.weights);
    let wn = lbs_transform_normal(n_rest, in.joints, in.weights);
    let ln = length(wn);

    out.world_pos = wp.xyz;
    out.norm = select(vec3<f32>(0.0, 1.0, 0.0), wn / max(ln, 1e-6), ln > 1e-6);
    out.clip_pos = cam.view_proj * vec4<f32>(wp.xyz, 1.0);
    return out;
}

@vertex
fn shadow_static_vs(in: StaticVSIn) -> @builtin(position) vec4<f32> {
    let l0 = length(in.norm);
    let src_n = select(vec3<f32>(0.0, 1.0, 0.0), in.norm / max(l0, 1e-6), l0 > 1e-6);
    let p_rest = vec4<f32>(in.pos - src_n * 0.003, 1.0);
    let wp = lbs_transform(p_rest, in.joints, in.weights);
    return studio.light_view_proj * vec4<f32>(wp.xyz, 1.0);
}

@fragment
fn static_fs(in: StaticVSOut) -> @location(0) vec4<f32> {
    let n = normalize(in.norm);
    let v = normalize(cam.eye_pos.xyz - in.world_pos);
    let key = normalize(studio.key_dir.xyz);
    let fill = normalize(studio.fill_dir.xyz);
    let rim = normalize(studio.rim_dir.xyz);

    let shadow = sample_shadow(in.world_pos, n);
    let sh = mix(1.0, shadow, clamp(studio.key_dir.w, 0.0, 1.0));

    let albedo = pow(max(cam.color.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
    let roughness = clamp(studio.figure_mat.x, 0.05, 1.0);
    let subsurface = clamp(studio.figure_mat.y, 0.0, 1.0);
    let coat_amt = clamp(studio.figure_mat.z, 0.0, 1.0);

    let n_dot_v = max(dot(n, v), 1e-4);
    let ndl = max(dot(n, key), 0.0);
    let ndl_wrap = max((dot(n, key) + subsurface) / (1.0 + subsurface), 0.0);
    let env_bounce = sample_env_linear(n);
    let hemi_base = mix(studio.hemi_ground.rgb, studio.hemi_sky.rgb, n.y * 0.5 + 0.5);
    let hemi = select(hemi_base, mix(hemi_base, env_bounce, 0.52), studio.figure_mat.w > 0.5);

    let h = normalize(key + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let alpha_g = max(roughness * roughness, 0.002);
    let d_spec = distribution_ggx(n_dot_h, alpha_g);
    let vis = visibility_smith(ndl, n_dot_v, alpha_g);
    let f = fresnel_schlick(v_dot_h, 0.04);

    // Subtle clearcoat: tight secondary GGX lobe on top of the skin.
    let cc_alpha = 0.06;
    let d_cc = distribution_ggx(n_dot_h, cc_alpha);
    let vis_cc = visibility_smith(ndl, n_dot_v, cc_alpha);
    let f_cc = fresnel_schlick(v_dot_h, 0.04) * coat_amt;
    let coat = d_cc * vis_cc * f_cc * ndl * sh;

    let kd = (1.0 - f) * (1.0 - 0.45 * coat_amt);
    let fill_ndl = max(dot(n, fill), 0.0);
    let rim_ndl = max(dot(n, rim), 0.0);
    let rim_fres = pow(1.0 - n_dot_v, 3.0) * 0.35;

    var col = albedo * 0.52 * (
        hemi * 0.9
        + studio.key_color.rgb * ndl_wrap * kd * sh
        + studio.fill_color.rgb * fill_ndl * 0.32
        + studio.rim_color.rgb * rim_ndl * 0.18
    );
    col = col + studio.key_color.rgb * (d_spec * vis * f * ndl * sh + coat);
    col = col + studio.rim_color.rgb * rim_fres;

    col = tonemap_gamma(col, studio.bg_top.w);
    return vec4<f32>(col, 1.0);
}
