// Shared constants, uniforms, and activations for NeDO LearnedOptimizer(width=96, depth=1)

const WIDTH: u32 = 96u;
const EPS: f32 = 1e-5;
const TINY: f32 = 1.17549435e-38;
const MIN_LOG_SCALE: f32 = -20.0;
const INV_SQRT2: f32 = 0.7071067811865476;
const POOL_SCALE: f32 = 4096.0;

// Weight offsets in flat float32 weights[] buffer (from extract_weights.py)
const OFF_W1: u32 = 0u;              // [9, 96]
const OFF_B1: u32 = 864u;            // [96]
const OFF_W2: u32 = 960u;            // [96, 96]
const OFF_B2: u32 = 10176u;          // [96]
const OFF_NORM1_GAMMA: u32 = 10272u; // [96]
const OFF_NORM1_BETA: u32 = 10368u;  // [96]
const OFF_P: u32 = 10464u;           // [96, 96]
const OFF_BP: u32 = 19680u;          // [96]
const OFF_W3: u32 = 19776u;          // [96, 384]  (norm2 folded)
const OFF_B3: u32 = 56640u;          // [384]
const OFF_W4: u32 = 57024u;          // [384, 96]
const OFF_B4: u32 = 93888u;          // [96]
const OFF_D1: u32 = 93984u;          // [96, 96]   (output_norm folded)
const OFF_BD1: u32 = 103200u;        // [96]
const OFF_D2: u32 = 103296u;         // [96, 3]
const OFF_BD2: u32 = 103584u;        // [3]
const OFF_S1: u32 = 103587u;         // [96, 96]   (output_norm folded)
const OFF_BS1: u32 = 112803u;        // [96]
const OFF_S2: u32 = 112899u;         // [96, 3]
const OFF_BS2: u32 = 113187u;        // [3]

const MAX_PARTS: u32 = 128u;
const SCALAR_RMS: u32 = 0u;
const SCALAR_LOG_SCALE: u32 = 1u;
const SCALAR_PEAKS: u32 = 4u;
const SCALAR_SUMSQ: u32 = 4u + MAX_PARTS;
const SCALAR_FREE: u32 = 4u + 2u * MAX_PARTS;

struct NNParams {
    num_verts: u32,
    num_parts: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> nn: NNParams;

fn soft_clip(x: f32) -> f32 {
    return 10.0 * tanh(clamp(x * 0.1, -20.0, 20.0));
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

fn silu4(x: vec4<f32>) -> vec4<f32> {
    return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-40.0), vec4<f32>(40.0))));
}

// Abramowitz & Stegun 7.1.26 erf(x), max error 1.5e-7
fn erf_approx(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_approx(x * INV_SQRT2));
}

fn erf_approx4(x: vec4<f32>) -> vec4<f32> {
    let s = select(vec4<f32>(-1.0), vec4<f32>(1.0), x >= vec4<f32>(0.0));
    let ax = abs(x);
    let t = vec4<f32>(1.0) / (vec4<f32>(1.0) + 0.3275911 * ax);
    let y = vec4<f32>(1.0) - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

fn gelu4(x: vec4<f32>) -> vec4<f32> {
    return 0.5 * x * (vec4<f32>(1.0) + erf_approx4(x * INV_SQRT2));
}
