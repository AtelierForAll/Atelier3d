// Stage 1: Free-vertex RMS reduction + pinned gradient masking + pool zeroing

@group(1) @binding(0) var<storage, read> r_grad: array<f32>;
@group(1) @binding(1) var<storage, read> r_pin_targets: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> r_raw_grad: array<f32>;
@group(1) @binding(3) var<storage, read_write> r_scalars: array<f32>;
@group(1) @binding(4) var<storage, read_write> r_pool: array<atomic<i32>>;

var<workgroup> sh_peak: array<f32, 128>;
var<workgroup> sh_sumsq: array<f32, 128>;
var<workgroup> sh_free: array<f32, 128>;

@compute @workgroup_size(128)
fn nedo_reduce_pass1(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let pid = wgid.x;
    let stride = nn.num_parts * 128u;

    if (pid == 0u && tid < WIDTH) {
        atomicStore(&r_pool[tid], 0);
    }

    var local_peak: f32 = 0.0;
    var local_free: f32 = 0.0;

    var v = pid * 128u + tid;
    while (v < nn.num_verts) {
        let is_free = r_pin_targets[v].w <= 0.5;
        let base = v * 3u;
        var gx = 0.0;
        var gy = 0.0;
        var gz = 0.0;
        if (is_free) {
            gx = r_grad[base + 0u];
            gy = r_grad[base + 1u];
            gz = r_grad[base + 2u];
            local_peak = max(local_peak, max(abs(gx), max(abs(gy), abs(gz))));
            local_free += 1.0;
        }
        r_raw_grad[base + 0u] = gx;
        r_raw_grad[base + 1u] = gy;
        r_raw_grad[base + 2u] = gz;
        v += stride;
    }

    sh_peak[tid] = local_peak;
    sh_free[tid] = local_free;
    workgroupBarrier();

    for (var s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh_peak[tid] = max(sh_peak[tid], sh_peak[tid + s]);
            sh_free[tid] += sh_free[tid + s];
        }
        workgroupBarrier();
    }

    let wg_peak = sh_peak[0];
    let inv_peak = select(1.0, 1.0 / wg_peak, wg_peak > 0.0);

    var local_sq: f32 = 0.0;
    v = pid * 128u + tid;
    while (v < nn.num_verts) {
        let base = v * 3u;
        let gx = r_raw_grad[base + 0u] * inv_peak;
        let gy = r_raw_grad[base + 1u] * inv_peak;
        let gz = r_raw_grad[base + 2u] * inv_peak;
        local_sq += gx * gx + gy * gy + gz * gz;
        v += stride;
    }

    sh_sumsq[tid] = local_sq;
    workgroupBarrier();

    for (var s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh_sumsq[tid] += sh_sumsq[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        r_scalars[SCALAR_PEAKS + pid] = wg_peak;
        r_scalars[SCALAR_SUMSQ + pid] = sh_sumsq[0];
        r_scalars[SCALAR_FREE + pid] = sh_free[0];
    }
}

@compute @workgroup_size(128)
fn nedo_reduce_pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var p = 0.0;
    var f = 0.0;
    if (tid < nn.num_parts) {
        p = r_scalars[SCALAR_PEAKS + tid];
        f = r_scalars[SCALAR_FREE + tid];
    }
    sh_peak[tid] = p;
    sh_free[tid] = f;
    workgroupBarrier();

    for (var s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh_peak[tid] = max(sh_peak[tid], sh_peak[tid + s]);
            sh_free[tid] += sh_free[tid + s];
        }
        workgroupBarrier();
    }

    let global_peak = sh_peak[0];
    let inv_gpeak = select(1.0, 1.0 / global_peak, global_peak > 0.0);
    var sq = 0.0;
    if (tid < nn.num_parts) {
        let ratio = p * inv_gpeak;
        sq = r_scalars[SCALAR_SUMSQ + tid] * ratio * ratio;
    }
    sh_sumsq[tid] = sq;
    workgroupBarrier();

    for (var s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sh_sumsq[tid] += sh_sumsq[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let denom = max(3.0 * sh_free[0], 1.0);
        let mean_sq = sh_sumsq[0] / denom;
        let rms = max(global_peak * sqrt(max(mean_sq, TINY)), TINY);
        r_scalars[SCALAR_RMS] = rms;
    }
}
