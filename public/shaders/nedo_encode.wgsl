// Stage 2: Register-blocked (8 vertices per workgroup) input_encoder (9->96->96) + norm1
// Loads each weight ONCE and reuses it across 8 vertices (2 x vec4<f32>) -> 8x less weight bandwidth!

@group(1) @binding(0) var<storage, read> e_raw_grad: array<f32>;
@group(1) @binding(1) var<storage, read> e_last_grad: array<f32>;
@group(1) @binding(2) var<storage, read> e_last_update: array<f32>;
@group(1) @binding(3) var<storage, read> e_pin_targets: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> e_scalars: array<f32>;
@group(1) @binding(5) var<storage, read> e_weights: array<f32>;
@group(1) @binding(6) var<storage, read_write> e_h0: array<f32>;
@group(1) @binding(7) var<storage, read_write> e_v: array<f32>;

var<workgroup> sh_f0: array<vec4<f32>, 9>;
var<workgroup> sh_f1: array<vec4<f32>, 9>;
var<workgroup> sh_a0: array<vec4<f32>, 96>;
var<workgroup> sh_a1: array<vec4<f32>, 96>;
var<workgroup> sh_b0: array<vec4<f32>, 96>;
var<workgroup> sh_b1: array<vec4<f32>, 96>;

fn load_feat(v: u32, ch: u32, rms: f32) -> f32 {
    if (v >= nn.num_verts) { return 0.0; }
    let base = v * 3u;
    let is_pinned = e_pin_targets[v].w > 0.5;
    var val: f32 = 0.0;
    if (ch < 3u) {
        val = e_raw_grad[base + ch] / rms;
    } else if (ch < 6u) {
        let lg = select(e_last_grad[base + (ch - 3u)], 0.0, is_pinned);
        val = lg / rms;
    } else {
        let axis = ch - 6u;
        let lu = select(e_last_update[base + axis], 0.0, is_pinned);
        let step = max(exp(e_scalars[SCALAR_LOG_SCALE + axis]), TINY);
        val = lu / step;
    }
    return soft_clip(val);
}

fn layernorm_96_x8(v0: vec4<f32>, v1: vec4<f32>, c: u32) -> array<vec4<f32>, 2> {
    sh_b0[c] = v0;
    sh_b1[c] = v1;
    workgroupBarrier();
    if (c < 32u) { sh_b0[c] += sh_b0[c + 64u]; sh_b1[c] += sh_b1[c + 64u]; }
    workgroupBarrier();
    if (c < 32u) { sh_b0[c] += sh_b0[c + 32u]; sh_b1[c] += sh_b1[c + 32u]; }
    workgroupBarrier();
    if (c < 16u) { sh_b0[c] += sh_b0[c + 16u]; sh_b1[c] += sh_b1[c + 16u]; }
    workgroupBarrier();
    if (c < 8u)  { sh_b0[c] += sh_b0[c + 8u];  sh_b1[c] += sh_b1[c + 8u]; }
    workgroupBarrier();
    if (c < 4u)  { sh_b0[c] += sh_b0[c + 4u];  sh_b1[c] += sh_b1[c + 4u]; }
    workgroupBarrier();
    if (c < 2u)  { sh_b0[c] += sh_b0[c + 2u];  sh_b1[c] += sh_b1[c + 2u]; }
    workgroupBarrier();
    if (c == 0u) {
        sh_b0[0] = (sh_b0[0] + sh_b0[1]) * (1.0 / 96.0);
        sh_b1[0] = (sh_b1[0] + sh_b1[1]) * (1.0 / 96.0);
    }
    workgroupBarrier();

    let c0 = v0 - sh_b0[0];
    let c1 = v1 - sh_b1[0];
    workgroupBarrier();
    sh_b0[c] = c0 * c0;
    sh_b1[c] = c1 * c1;
    workgroupBarrier();
    if (c < 32u) { sh_b0[c] += sh_b0[c + 64u]; sh_b1[c] += sh_b1[c + 64u]; }
    workgroupBarrier();
    if (c < 32u) { sh_b0[c] += sh_b0[c + 32u]; sh_b1[c] += sh_b1[c + 32u]; }
    workgroupBarrier();
    if (c < 16u) { sh_b0[c] += sh_b0[c + 16u]; sh_b1[c] += sh_b1[c + 16u]; }
    workgroupBarrier();
    if (c < 8u)  { sh_b0[c] += sh_b0[c + 8u];  sh_b1[c] += sh_b1[c + 8u]; }
    workgroupBarrier();
    if (c < 4u)  { sh_b0[c] += sh_b0[c + 4u];  sh_b1[c] += sh_b1[c + 4u]; }
    workgroupBarrier();
    if (c < 2u)  { sh_b0[c] += sh_b0[c + 2u];  sh_b1[c] += sh_b1[c + 2u]; }
    workgroupBarrier();
    if (c == 0u) {
        sh_b0[0] = inverseSqrt((sh_b0[0] + sh_b0[1]) * (1.0 / 96.0) + vec4<f32>(EPS));
        sh_b1[0] = inverseSqrt((sh_b1[0] + sh_b1[1]) * (1.0 / 96.0) + vec4<f32>(EPS));
    }
    workgroupBarrier();

    return array<vec4<f32>, 2>(c0 * sh_b0[0], c1 * sh_b1[0]);
}

@compute @workgroup_size(96)
fn nedo_encode(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v_base = wgid.x * 8u;
    let c = lid.x;

    // Threads 0..8 build the 9-channel features for all 8 vertices
    if (c < 9u) {
        let rms = e_scalars[SCALAR_RMS];
        sh_f0[c] = vec4<f32>(
            load_feat(v_base + 0u, c, rms),
            load_feat(v_base + 1u, c, rms),
            load_feat(v_base + 2u, c, rms),
            load_feat(v_base + 3u, c, rms),
        );
        sh_f1[c] = vec4<f32>(
            load_feat(v_base + 4u, c, rms),
            load_feat(v_base + 5u, c, rms),
            load_feat(v_base + 6u, c, rms),
            load_feat(v_base + 7u, c, rms),
        );
    }
    workgroupBarrier();

    // Layer 1: Linear(9 -> 96) + SiLU
    var a0 = vec4<f32>(e_weights[OFF_B1 + c]);
    var a1 = a0;
    for (var k = 0u; k < 9u; k++) {
        let w = e_weights[OFF_W1 + k * 96u + c];
        a0 += sh_f0[k] * w;
        a1 += sh_f1[k] * w;
    }
    sh_a0[c] = silu4(a0);
    sh_a1[c] = silu4(a1);
    workgroupBarrier();

    // Layer 2: Linear(96 -> 96) -> H0
    a0 = vec4<f32>(e_weights[OFF_B2 + c]);
    a1 = a0;
    for (var k = 0u; k < 96u; k++) {
        let w = e_weights[OFF_W2 + k * 96u + c];
        a0 += sh_a0[k] * w;
        a1 += sh_a1[k] * w;
    }

    let n = layernorm_96_x8(a0, a1, c);
    let gamma = e_weights[OFF_NORM1_GAMMA + c];
    let beta = e_weights[OFF_NORM1_BETA + c];
    let v0 = n[0] * gamma + beta;
    let v1 = n[1] * gamma + beta;

    if (v_base + 0u < nn.num_verts) { let idx = (v_base + 0u) * 96u + c; e_h0[idx] = a0.x; e_v[idx] = v0.x; }
    if (v_base + 1u < nn.num_verts) { let idx = (v_base + 1u) * 96u + c; e_h0[idx] = a0.y; e_v[idx] = v0.y; }
    if (v_base + 2u < nn.num_verts) { let idx = (v_base + 2u) * 96u + c; e_h0[idx] = a0.z; e_v[idx] = v0.z; }
    if (v_base + 3u < nn.num_verts) { let idx = (v_base + 3u) * 96u + c; e_h0[idx] = a0.w; e_v[idx] = v0.w; }
    if (v_base + 4u < nn.num_verts) { let idx = (v_base + 4u) * 96u + c; e_h0[idx] = a1.x; e_v[idx] = v1.x; }
    if (v_base + 5u < nn.num_verts) { let idx = (v_base + 5u) * 96u + c; e_h0[idx] = a1.y; e_v[idx] = v1.y; }
    if (v_base + 6u < nn.num_verts) { let idx = (v_base + 6u) * 96u + c; e_h0[idx] = a1.z; e_v[idx] = v1.z; }
    if (v_base + 7u < nn.num_verts) { let idx = (v_base + 7u) * 96u + c; e_h0[idx] = a1.w; e_v[idx] = v1.w; }
}
