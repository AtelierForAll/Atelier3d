// Stage 4a: Global scale_head -> updates log_scale in scalars[1..3]

@group(1) @binding(0) var<storage, read> s_pool: array<i32>;
@group(1) @binding(1) var<storage, read> s_weights: array<f32>;
@group(1) @binding(2) var<storage, read_write> s_scalars: array<f32>;

var<workgroup> sh_a: array<f32, 96>;
var<workgroup> sh_b: array<f32, 96>;

@compute @workgroup_size(96)
fn nedo_scale_head(@builtin(local_invocation_id) lid: vec3<u32>) {
    let c = lid.x;
    sh_a[c] = f32(s_pool[c]) / (POOL_SCALE * f32(nn.num_verts));
    workgroupBarrier();

    var y = s_weights[OFF_BS1 + c];
    for (var k = 0u; k < 96u; k++) {
        y += sh_a[k] * s_weights[OFF_S1 + k * 96u + c];
    }
    sh_b[c] = silu(y);
    workgroupBarrier();

    if (c < 3u) {
        var z = s_weights[OFF_BS2 + c];
        for (var k = 0u; k < 96u; k++) {
            z += sh_b[k] * s_weights[OFF_S2 + k * 3u + c];
        }
        let ctrl = 2.0 * tanh(clamp(z * 0.5, -20.0, 20.0)) - 1.0;
        let next_ls = max(s_scalars[SCALAR_LOG_SCALE + c] + ctrl, MIN_LOG_SCALE);
        s_scalars[SCALAR_LOG_SCALE + c] = next_ls;
    }
}
