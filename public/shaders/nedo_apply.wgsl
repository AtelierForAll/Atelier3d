// Stage 4b: Apply exp(log_scale) * direction to candidate, enforce pins, update history

@group(1) @binding(0) var<storage, read> a_direction: array<f32>;
@group(1) @binding(1) var<storage, read> a_scalars: array<f32>;
@group(1) @binding(2) var<storage, read_write> a_candidate: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> a_pin_targets: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> a_raw_grad: array<f32>;
@group(1) @binding(5) var<storage, read_write> a_last_grad: array<f32>;
@group(1) @binding(6) var<storage, read_write> a_last_update: array<f32>;

@compute @workgroup_size(64)
fn nedo_apply_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= nn.num_verts) { return; }
    let base = v * 3u;
    let pt = a_pin_targets[v];
    let cur = a_candidate[v].xyz;

    let sx = exp(a_scalars[SCALAR_LOG_SCALE + 0u]);
    let sy = exp(a_scalars[SCALAR_LOG_SCALE + 1u]);
    let sz = exp(a_scalars[SCALAR_LOG_SCALE + 2u]);

    var prop = cur + vec3<f32>(
        sx * a_direction[base + 0u],
        sy * a_direction[base + 1u],
        sz * a_direction[base + 2u],
    );
    if (pt.w > 0.5) {
        prop = pt.xyz;
    }
    let actual_upd = prop - cur;
    a_candidate[v] = vec4<f32>(prop, 0.0);

    a_last_grad[base + 0u] = a_raw_grad[base + 0u];
    a_last_grad[base + 1u] = a_raw_grad[base + 1u];
    a_last_grad[base + 2u] = a_raw_grad[base + 2u];
    a_last_update[base + 0u] = actual_upd.x;
    a_last_update[base + 1u] = actual_upd.y;
    a_last_update[base + 2u] = actual_upd.z;
}
