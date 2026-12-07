// Stage 3: Register-blocked (8 vertices per workgroup) MeanGraphBlock(96) + output_norm + pool + direction_head
// Loads every weight ONCE per 8 vertices (8x reduction in L2/VRAM weight traffic & atomic pool contention!)

@group(1) @binding(0) var<storage, read> u_v: array<f32>;
@group(1) @binding(1) var<storage, read> u_neighbors: array<u32>;
@group(1) @binding(2) var<storage, read> u_row_ptr: array<u32>;
@group(1) @binding(3) var<storage, read> u_h0: array<f32>;
@group(1) @binding(4) var<storage, read> u_weights: array<f32>;
@group(1) @binding(5) var<storage, read_write> u_pool: array<atomic<i32>>;
@group(1) @binding(6) var<storage, read_write> u_direction: array<f32>;

var<workgroup> sh_a0: array<vec4<f32>, 96>;
var<workgroup> sh_a1: array<vec4<f32>, 96>;
var<workgroup> sh_b0: array<vec4<f32>, 96>;
var<workgroup> sh_b1: array<vec4<f32>, 96>;

fn neighbor_mean_ch(v: u32, c: u32) -> f32 {
    if (v >= nn.num_verts) { return 0.0; }
    let start = u_row_ptr[v];
    let end = u_row_ptr[v + 1u];
    var m: f32 = 0.0;
    for (var e = start; e < end; e++) {
        m += u_v[u_neighbors[e] * 96u + c];
    }
    return m / max(f32(end - start), 1.0);
}

fn load_h0(v: u32, c: u32) -> f32 {
    if (v >= nn.num_verts) { return 0.0; }
    return u_h0[v * 96u + c];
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
fn nedo_update(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let v_base = wgid.x * 8u;
    let c = lid.x;

    // 1. Gather neighbor mean for 8 vertices (coalesced across c=0..95)
    sh_a0[c] = vec4<f32>(
        neighbor_mean_ch(v_base + 0u, c),
        neighbor_mean_ch(v_base + 1u, c),
        neighbor_mean_ch(v_base + 2u, c),
        neighbor_mean_ch(v_base + 3u, c),
    );
    sh_a1[c] = vec4<f32>(
        neighbor_mean_ch(v_base + 4u, c),
        neighbor_mean_ch(v_base + 5u, c),
        neighbor_mean_ch(v_base + 6u, c),
        neighbor_mean_ch(v_base + 7u, c),
    );
    workgroupBarrier();

    // 2. r = H0 + projection(mean)
    let bp = u_weights[OFF_BP + c];
    var r0 = vec4<f32>(
        load_h0(v_base + 0u, c),
        load_h0(v_base + 1u, c),
        load_h0(v_base + 2u, c),
        load_h0(v_base + 3u, c),
    ) + bp;
    var r1 = vec4<f32>(
        load_h0(v_base + 4u, c),
        load_h0(v_base + 5u, c),
        load_h0(v_base + 6u, c),
        load_h0(v_base + 7u, c),
    ) + bp;

    for (var k = 0u; k < 96u; k++) {
        let w = u_weights[OFF_P + k * 96u + c];
        r0 += sh_a0[k] * w;
        r1 += sh_a1[k] * w;
    }

    // 3. norm2 (gamma/beta folded into W3/B3)
    let rn = layernorm_96_x8(r0, r1, c);
    sh_a0[c] = rn[0];
    sh_a1[c] = rn[1];
    workgroupBarrier();

    // 4. MLP: Linear(96 -> 384) + GELU + Linear(384 -> 96) in 4 chunks of 96
    let b4 = u_weights[OFF_B4 + c];
    var m0 = r0 + b4;
    var m1 = r1 + b4;
    for (var chunk = 0u; chunk < 4u; chunk++) {
        let col = chunk * 96u + c;
        var t0 = vec4<f32>(u_weights[OFF_B3 + col]);
        var t1 = t0;
        for (var k = 0u; k < 96u; k++) {
            let w = u_weights[OFF_W3 + k * 384u + col];
            t0 += sh_a0[k] * w;
            t1 += sh_a1[k] * w;
        }
        sh_b0[c] = gelu4(t0);
        sh_b1[c] = gelu4(t1);
        workgroupBarrier();

        let row_base = chunk * 96u;
        for (var j = 0u; j < 96u; j++) {
            let w = u_weights[OFF_W4 + (row_base + j) * 96u + c];
            m0 += sh_b0[j] * w;
            m1 += sh_b1[j] * w;
        }
        workgroupBarrier();
    }

    // 5. output_norm (gamma/beta folded into D1/BD1 and S1/BS1)
    let hn = layernorm_96_x8(m0, m1, c);
    let h0 = hn[0];
    let h1 = hn[1];

    // 6. Sum valid vertices in registers -> 1 atomicAdd per 8 vertices!
    var psum: f32 = 0.0;
    if (v_base + 0u < nn.num_verts) { psum += clamp(h0.x, -16.0, 16.0); }
    if (v_base + 1u < nn.num_verts) { psum += clamp(h0.y, -16.0, 16.0); }
    if (v_base + 2u < nn.num_verts) { psum += clamp(h0.z, -16.0, 16.0); }
    if (v_base + 3u < nn.num_verts) { psum += clamp(h0.w, -16.0, 16.0); }
    if (v_base + 4u < nn.num_verts) { psum += clamp(h1.x, -16.0, 16.0); }
    if (v_base + 5u < nn.num_verts) { psum += clamp(h1.y, -16.0, 16.0); }
    if (v_base + 6u < nn.num_verts) { psum += clamp(h1.z, -16.0, 16.0); }
    if (v_base + 7u < nn.num_verts) { psum += clamp(h1.w, -16.0, 16.0); }
    atomicAdd(&u_pool[c], i32(round(psum * POOL_SCALE)));

    // 7. Direction head: Linear(96 -> 96) + SiLU -> Linear(96 -> 3) + tanh
    sh_a0[c] = h0;
    sh_a1[c] = h1;
    workgroupBarrier();

    var d0 = vec4<f32>(u_weights[OFF_BD1 + c]);
    var d1 = d0;
    for (var k = 0u; k < 96u; k++) {
        let w = u_weights[OFF_D1 + k * 96u + c];
        d0 += sh_a0[k] * w;
        d1 += sh_a1[k] * w;
    }
    sh_b0[c] = silu4(d0);
    sh_b1[c] = silu4(d1);
    workgroupBarrier();

    if (c < 3u) {
        var o0 = vec4<f32>(u_weights[OFF_BD2 + c]);
        var o1 = o0;
        for (var k = 0u; k < 96u; k++) {
            let w = u_weights[OFF_D2 + k * 3u + c];
            o0 += sh_b0[k] * w;
            o1 += sh_b1[k] * w;
        }
        let dir0 = tanh(clamp(o0, vec4<f32>(-20.0), vec4<f32>(20.0)));
        let dir1 = tanh(clamp(o1, vec4<f32>(-20.0), vec4<f32>(20.0)));
        if (v_base + 0u < nn.num_verts) { u_direction[(v_base + 0u) * 3u + c] = dir0.x; }
        if (v_base + 1u < nn.num_verts) { u_direction[(v_base + 1u) * 3u + c] = dir0.y; }
        if (v_base + 2u < nn.num_verts) { u_direction[(v_base + 2u) * 3u + c] = dir0.z; }
        if (v_base + 3u < nn.num_verts) { u_direction[(v_base + 3u) * 3u + c] = dir0.w; }
        if (v_base + 4u < nn.num_verts) { u_direction[(v_base + 4u) * 3u + c] = dir1.x; }
        if (v_base + 5u < nn.num_verts) { u_direction[(v_base + 5u) * 3u + c] = dir1.y; }
        if (v_base + 6u < nn.num_verts) { u_direction[(v_base + 6u) * 3u + c] = dir1.z; }
        if (v_base + 7u < nn.num_verts) { u_direction[(v_base + 7u) * 3u + c] = dir1.w; }
    }
}
