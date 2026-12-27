//! Device smoke tests against plain CPU references. They skip without a CUDA
//! device, each with a line in the log (`omnimd_gpu::testing`); set
//! OMNIMD_REQUIRE_GPU=1 (GPU CI, local 4090 runs) to make a missing device a
//! failure instead.
use omnimd_gpu::{
    testing, Activation, Cell, DenseLayer, DenseNetwork, Device, MatmulShape, NeighborList,
    NeighborSearch, COINCIDENT, TRUNCATED,
};
use std::sync::OnceLock;

fn device() -> Option<&'static Device> {
    static DEVICE: OnceLock<Device> = OnceLock::new();
    testing::device_or_skip().then(|| DEVICE.get_or_init(|| Device::new(0).unwrap()))
}

/// Deterministic values in (-1, 1) (64-bit LCG), so failures reproduce.
fn values(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        })
        .collect()
}

fn matmul_cpu(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                c[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    c
}

/// Max |gpu - cpu| / (1 + |cpu|) over all entries.
fn max_error(gpu: impl IntoIterator<Item = f64>, cpu: &[f64]) -> f64 {
    let gpu: Vec<f64> = gpu.into_iter().collect();
    assert_eq!(gpu.len(), cpu.len());
    gpu.iter()
        .zip(cpu)
        .map(|(g, c)| (g - c).abs() / (1.0 + c.abs()))
        .fold(0.0, f64::max)
}

#[test]
fn roundtrip_is_bit_exact() {
    let Some(device) = device() else { return };
    let host: Vec<f64> = values(1001, 1)
        .into_iter()
        .chain([f64::MIN_POSITIVE, f64::from_bits(1), -0.0, f64::MAX])
        .collect();
    let back = device.download(&device.upload(&host).unwrap()).unwrap();
    assert!(host
        .iter()
        .zip(&back)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    let zeros = device.download(&device.zeros::<f32>(17).unwrap()).unwrap();
    assert_eq!(zeros, vec![0.0f32; 17]);
}

/// The copy back into page-locked memory: the elements as they were, the
/// buffer grown only for a longer copy, a copy from a thread that has no
/// context current, and a buffer taken to another handle of the same GPU,
/// which shares its context and so the buffer, and back.
#[test]
fn results_come_back_through_page_locked_memory() {
    let Some(device) = device() else { return };
    let host_values = values(1000, 7);
    let same = |got: &[f64], expected: &[f64]| {
        got.len() == expected.len()
            && got
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    };
    let on_device = device.upload(&host_values).unwrap();
    let mut host = device.host_buffer::<f64>();
    assert_eq!(host.capacity(), 0);
    let back = device.download_into(&on_device, &mut host).unwrap();
    assert!(same(back, &host_values));
    assert_eq!(host.capacity(), 1000);
    let back = device
        .download_into(&on_device.slice(..10), &mut host)
        .unwrap();
    assert!(same(back, &host_values[..10]));
    assert_eq!(host.capacity(), 1000, "a shorter copy keeps the buffer");
    assert!(device
        .download_into(&on_device.slice(..0), &mut host)
        .unwrap()
        .is_empty());
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let back = device.download_into(&on_device, &mut host).unwrap();
                assert!(same(back, &host_values), "from a thread of its own");
            })
            .join()
            .unwrap();
    });
    let other = Device::new(0).unwrap();
    let reversed: Vec<f64> = host_values.iter().rev().copied().collect();
    let on_other = other.upload(&reversed).unwrap();
    let back = other.download_into(&on_other, &mut host).unwrap();
    assert!(same(back, &reversed), "another handle");
    assert_eq!(host.capacity(), 1000, "the same context, the same buffer");
    drop(on_other);
    drop(other);
    let back = device.download_into(&on_device, &mut host).unwrap();
    assert!(same(back, &host_values), "the first handle again");
}

/// The multiprocessors of the device as the driver counts them and the
/// shared memory of each, the same for a sibling handle; the desktop RTX
/// 4090 has 128 of 100 KB (its laptop and D models, named otherwise, have
/// fewer multiprocessors).
#[test]
fn the_multiprocessors_are_counted() {
    let Some(device) = device() else { return };
    let count = device.multiprocessors();
    let shared = device.shared_memory_per_multiprocessor();
    assert!(
        count >= 1 && shared >= 48 * 1024,
        "{count} of {shared} bytes"
    );
    let sibling = device.sibling().unwrap();
    assert_eq!(sibling.multiprocessors(), count);
    assert_eq!(sibling.shared_memory_per_multiprocessor(), shared);
    if device.name() == "NVIDIA GeForce RTX 4090" {
        assert_eq!((count, shared), (128, 100 * 1024));
    }
}

/// Two marks tell how long the device took over what was issued between
/// them: a batch of products takes it some time, and no longer than the
/// host took from the first mark to the last; marks with nothing between
/// them are close together. The other tests keep the device and the
/// processor busy meanwhile, so nothing here is held against a time measured
/// at another moment.
#[test]
fn marks_time_the_device_work_between_them() {
    let Some(device) = device() else { return };
    // A stream of its own: nothing of the tests beside this one is in it.
    let device = device.sibling().unwrap();
    let n = 384;
    let a = device.upload(&values(n * n, 30)).unwrap();
    let b = device.upload(&values(n * n, 31)).unwrap();
    let mut c = device.zeros::<f64>(n * n).unwrap();
    let shape = MatmulShape { m: n, k: n, n };
    let mut products = |count: usize| {
        for _ in 0..count {
            device.matmul(&a, &b, &mut c, shape, false).unwrap();
        }
    };
    products(4);
    device.synchronize().unwrap();

    let start = std::time::Instant::now();
    let marks = [device.mark().unwrap(), device.mark().unwrap()];
    products(64);
    let after = [device.mark().unwrap(), device.mark().unwrap()];
    // Waits for the device to get to the marks.
    let work = marks[1].ms_until(&after[0]).unwrap();
    let wall = start.elapsed().as_secs_f64() * 1e3;
    assert!(
        work > 0.0 && work <= wall + 0.05,
        "{work} ms by the marks in {wall} ms of the host"
    );
    for (place, pair) in [("before", &marks), ("after", &after)] {
        let nothing = pair[0].ms_until(&pair[1]).unwrap();
        assert!(
            (0.0..0.5 * work).contains(&nothing),
            "{nothing} ms between two marks {place} the work, {work} ms for the work"
        );
    }
    // Marks further apart are as far apart as the marks between them say.
    let whole = marks[0].ms_until(&after[1]).unwrap();
    let parts =
        marks[0].ms_until(&marks[1]).unwrap() + work + after[0].ms_until(&after[1]).unwrap();
    assert!(
        (whole - parts).abs() < 0.01 + 1e-3 * whole,
        "{whole} ms against {parts} in three parts"
    );
}

#[test]
fn kernel_cache_hits_memory_then_disk() {
    let Some(device) = device() else { return };
    let dir = std::env::temp_dir().join(format!("omnimd-gpu-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let source = r#"extern "C" __global__ void axpy(double* y, const double* x, double a, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) y[i] += a * x[i];
    }"#;
    let first = device.kernels().sibling(Some(dir.clone()));
    let axpy = first.function(source, "axpy").unwrap();
    first.function(source, "axpy").unwrap();
    assert!(first.function(source, "missing").is_err());
    let stats = first.stats();
    assert_eq!(
        (stats.compiled, stats.memory_hits, stats.disk_hits),
        (1, 2, 0)
    );
    let second = device.kernels().sibling(Some(dir.clone()));
    second.function(source, "axpy").unwrap();
    assert_eq!((second.stats().compiled, second.stats().disk_hits), (0, 1));

    use omnimd_gpu::{LaunchConfig, PushKernelArg};
    let x = values(300, 2);
    let mut y_host = values(300, 3);
    let xd = device.upload(&x).unwrap();
    let mut yd = device.upload(&y_host).unwrap();
    let (a, n) = (0.75f64, 300i32);
    let mut launch = device.stream().launch_builder(&axpy);
    launch.arg(&mut yd).arg(&xd).arg(&a).arg(&n);
    unsafe { launch.launch(LaunchConfig::for_num_elems(300)) }.unwrap();
    for (y, x) in y_host.iter_mut().zip(&x) {
        *y += a * x;
    }
    assert!(max_error(device.download(&yd).unwrap(), &y_host) < 1e-15);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn matmul_matches_cpu_in_f64_and_f32() {
    let Some(device) = device() else { return };
    let (m, k, n) = (37, 53, 29);
    let (a, b) = (values(m * k, 4), values(k * n, 5));
    let expected = matmul_cpu(&a, &b, m, k, n);
    let shape = MatmulShape { m, k, n };

    let mut c = device.zeros::<f64>(m * n).unwrap();
    let (ad, bd) = (device.upload(&a).unwrap(), device.upload(&b).unwrap());
    device.matmul(&ad, &bd, &mut c, shape, false).unwrap();
    assert!(max_error(device.download(&c).unwrap(), &expected) < 1e-13);
    // Accumulate: c += a·b doubles it.
    device.matmul(&ad, &bd, &mut c, shape, true).unwrap();
    let doubled: Vec<f64> = expected.iter().map(|v| 2.0 * v).collect();
    assert!(max_error(device.download(&c).unwrap(), &doubled) < 1e-13);

    let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
    let mut c32 = device.zeros::<f32>(m * n).unwrap();
    let (ad, bd) = (device.upload(&a32).unwrap(), device.upload(&b32).unwrap());
    device.matmul(&ad, &bd, &mut c32, shape, false).unwrap();
    let got = device.download(&c32).unwrap().into_iter().map(f64::from);
    assert!(max_error(got, &expected) < 1e-5);

    let mut small = device.zeros::<f64>(m * n - 1).unwrap();
    let (ad, bd) = (device.upload(&a).unwrap(), device.upload(&b).unwrap());
    assert!(device.matmul(&ad, &bd, &mut small, shape, false).is_err());
}

#[test]
fn batched_matmul_matches_each_product() {
    let Some(device) = device() else { return };
    let (m, k, n, batch) = (11, 7, 5, 4);
    let (a, b) = (values(m * k * batch, 6), values(k * n * batch, 7));
    let expected: Vec<f64> = (0..batch)
        .flat_map(|i| matmul_cpu(&a[i * m * k..][..m * k], &b[i * k * n..][..k * n], m, k, n))
        .collect();
    let mut c = device.zeros::<f64>(m * n * batch).unwrap();
    let (ad, bd) = (device.upload(&a).unwrap(), device.upload(&b).unwrap());
    device
        .matmul_batched(&ad, &bd, &mut c, MatmulShape { m, k, n }, batch)
        .unwrap();
    assert!(max_error(device.download(&c).unwrap(), &expected) < 1e-13);
}

/// CPU twin of `Layer::forward` in `native/src/network.rs`, applied per row.
struct CpuLayer {
    input: usize,
    output: usize,
    weights: Vec<f64>,
    bias: Vec<f64>,
    timestep: Option<Vec<f64>>,
    activation: Activation,
    residual: bool,
}

impl CpuLayer {
    fn random(
        input: usize,
        output: usize,
        activation: Activation,
        residual: bool,
        timestep: bool,
        seed: u64,
    ) -> Self {
        Self {
            input,
            output,
            weights: values(input * output, seed),
            bias: values(output, seed + 1),
            timestep: timestep.then(|| {
                values(output, seed + 2)
                    .iter()
                    .map(|v| 0.1 + 0.05 * v)
                    .collect()
            }),
            activation,
            residual,
        }
    }

    fn forward(&self, x: &[f64], rows: usize) -> (Vec<f64>, Vec<f64>) {
        let (mut y, mut slopes) = (vec![0.0; rows * self.output], vec![0.0; rows * self.output]);
        for r in 0..rows {
            let row = &x[r * self.input..][..self.input];
            for j in 0..self.output {
                let z = self.bias[j]
                    + (0..self.input)
                        .map(|i| row[i] * self.weights[i * self.output + j])
                        .sum::<f64>();
                let sigmoid = if z >= 0.0 {
                    1.0 / (1.0 + (-z).exp())
                } else {
                    z.exp() / (1.0 + z.exp())
                };
                let (v, s) = match self.activation {
                    Activation::Linear => (z, 1.0),
                    Activation::Tanh => (z.tanh(), 1.0 - z.tanh() * z.tanh()),
                    Activation::Sigmoid => (sigmoid, sigmoid * (1.0 - sigmoid)),
                    Activation::Softplus => (z.max(0.0) + (-z.abs()).exp().ln_1p(), sigmoid),
                };
                let scale = self.timestep.as_ref().map_or(1.0, |t| t[j]);
                y[r * self.output + j] = v * scale
                    + if self.residual {
                        row[j % self.input]
                    } else {
                        0.0
                    };
                slopes[r * self.output + j] = s * scale;
            }
        }
        (y, slopes)
    }

    fn to_device<T: omnimd_gpu::Scalar>(
        &self,
        device: &Device,
        cast: fn(f64) -> T,
    ) -> DenseLayer<T> {
        let convert = |v: &[f64]| v.iter().map(|&x| cast(x)).collect::<Vec<T>>();
        let timestep = self.timestep.as_deref().map(convert);
        DenseLayer::new(
            device,
            self.input,
            self.output,
            &convert(&self.weights),
            &convert(&self.bias),
            timestep.as_deref(),
            self.activation,
            self.residual,
        )
        .unwrap()
    }
}

#[test]
fn dense_layer_matches_native_semantics() {
    let Some(device) = device() else { return };
    let rows = 333;
    let cases = [
        (8, 8, Activation::Tanh, true, true),
        (8, 16, Activation::Tanh, true, false),
        (8, 5, Activation::Sigmoid, false, false),
        (8, 5, Activation::Softplus, false, true),
        (8, 1, Activation::Linear, false, false),
    ];
    for (seed, &(input, output, activation, residual, timestep)) in cases.iter().enumerate() {
        let layer = CpuLayer::random(
            input,
            output,
            activation,
            residual,
            timestep,
            10 * seed as u64 + 20,
        );
        // Spread pre-activations over both signs and saturation.
        let x: Vec<f64> = values(rows * input, seed as u64 + 90)
            .iter()
            .map(|v| 3.0 * v)
            .collect();
        let (y_cpu, slope_cpu) = layer.forward(&x, rows);
        let label = format!("{input}->{output} {activation:?} residual={residual} dt={timestep}");

        let gpu = layer.to_device(device, |v| v);
        let xd = device.upload(&x).unwrap();
        let mut y = device.zeros::<f64>(rows * output).unwrap();
        let mut slopes = device.zeros::<f64>(rows * output).unwrap();
        gpu.forward(device, &xd, rows, &mut y, Some(&mut slopes))
            .unwrap();
        assert!(
            max_error(device.download(&y).unwrap(), &y_cpu) < 1e-13,
            "f64 y {label}"
        );
        assert!(
            max_error(device.download(&slopes).unwrap(), &slope_cpu) < 1e-13,
            "f64 slope {label}"
        );

        let gpu = layer.to_device(device, |v| v as f32);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let xd = device.upload(&x32).unwrap();
        let mut y = device.zeros::<f32>(rows * output).unwrap();
        gpu.forward(device, &xd, rows, &mut y, None).unwrap();
        let got = device.download(&y).unwrap().into_iter().map(f64::from);
        assert!(max_error(got, &y_cpu) < 1e-5, "f32 y {label}");
    }
}

#[test]
fn embedding_network_matches_cpu_chain() {
    let Some(device) = device() else { return };
    // DeePMD se_e2_a embedding shape: 1->25->50->100, residual where width doubles.
    let layers = [
        CpuLayer::random(1, 25, Activation::Tanh, false, false, 200),
        CpuLayer::random(25, 50, Activation::Tanh, true, false, 210),
        CpuLayer::random(50, 100, Activation::Tanh, true, false, 220),
    ];
    let rows = 4096;
    let x: Vec<f64> = values(rows, 300).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let mut expected = x.clone();
    for layer in &layers {
        expected = layer.forward(&expected, rows).0;
    }
    let network =
        DenseNetwork::new(layers.iter().map(|l| l.to_device(device, |v| v)).collect()).unwrap();
    assert_eq!((network.input(), network.output()), (1, 100));
    let out = network
        .forward(device, &device.upload(&x).unwrap(), rows)
        .unwrap();
    assert!(max_error(device.download(&out).unwrap(), &expected) < 1e-12);

    let mismatched = vec![
        layers[0].to_device(device, |v| v),
        layers[2].to_device(device, |v| v),
    ];
    assert!(DenseNetwork::new(mismatched).is_err());
}

fn scalar_network<T: omnimd_gpu::Scalar>(
    device: &Device,
    layers: &[CpuLayer],
) -> omnimd_gpu::ScalarNetwork<T> {
    let cast = |v: &[f64]| v.iter().map(|&x| T::from_f64(x)).collect::<Vec<T>>();
    let parameters: Vec<_> = layers
        .iter()
        .map(|l| omnimd_gpu::LayerParameters {
            input: l.input,
            output: l.output,
            weights: cast(&l.weights),
            bias: cast(&l.bias),
            timestep: l.timestep.as_deref().map(cast),
            activation: l.activation,
            residual: l.residual,
        })
        .collect();
    omnimd_gpu::ScalarNetwork::new(device, &parameters).unwrap()
}

#[test]
fn fused_scalar_network_matches_cpu_chain_and_its_derivative() {
    let Some(device) = device() else { return };
    // Every layer feature: doubling and same-width residuals, a timestep, all
    // activations, widths that are not multiples of the warp size, and a row
    // count that leaves the last block partly empty.
    let layers = [
        CpuLayer::random(1, 25, Activation::Tanh, false, false, 600),
        CpuLayer::random(25, 50, Activation::Tanh, true, false, 610),
        CpuLayer::random(50, 100, Activation::Softplus, true, false, 620),
        CpuLayer::random(100, 100, Activation::Sigmoid, true, true, 630),
        CpuLayer::random(100, 37, Activation::Linear, false, false, 640),
    ];
    let rows = 1003;
    let x: Vec<f64> = values(rows, 650).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let expected = cpu_chain(&layers, &x, rows);
    let h = 1e-6;
    let shifted = |s: f64| cpu_chain(&layers, &x.iter().map(|v| v + s).collect::<Vec<_>>(), rows);
    let derivative: Vec<f64> = shifted(h)
        .iter()
        .zip(&shifted(-h))
        .map(|(p, m)| (p - m) / (2.0 * h))
        .collect();

    let network = scalar_network::<f64>(device, &layers);
    assert_eq!(network.output(), 37);
    // Poisoned outputs: every element must be written.
    let (mut y, mut dy) = (
        device.upload(&vec![f64::NAN; rows * 37]).unwrap(),
        device.upload(&vec![f64::NAN; rows * 37]).unwrap(),
    );
    network
        .forward_tangent_into(device, &device.upload(&x).unwrap(), rows, &mut y, &mut dy)
        .unwrap();
    assert!(max_error(device.download(&y).unwrap(), &expected) < 1e-12);
    assert!(max_error(device.download(&dy).unwrap(), &derivative) < 1e-6);

    let single = scalar_network::<f32>(device, &layers);
    let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let (mut y, mut dy) = (
        device.zeros::<f32>(rows * 37).unwrap(),
        device.zeros::<f32>(rows * 37).unwrap(),
    );
    single
        .forward_tangent_into(device, &device.upload(&x32).unwrap(), rows, &mut y, &mut dy)
        .unwrap();
    let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
    assert!(max_error(widen(device.download(&y).unwrap()), &expected) < 2e-4);
    assert!(max_error(widen(device.download(&dy).unwrap()), &derivative) < 2e-3);

    // A network whose first layer does not take one input is rejected.
    let wide = omnimd_gpu::LayerParameters {
        input: 2,
        output: 2,
        weights: vec![0.0f64; 4],
        bias: vec![0.0; 2],
        timestep: None,
        activation: Activation::Tanh,
        residual: false,
    };
    assert!(omnimd_gpu::ScalarNetwork::new(device, &[wide]).is_err());
}

/// A table in pieces of uneven length laid out by hand, whose quintics say
/// which piece an input was looked up in: output 0 is the place within the
/// piece, output 2 the number of the piece, output 1 a quintic with all six
/// terms, the others the number of the piece plus their own. Returns the
/// table and, of either sign, the pieces as (start, width).
fn marked_cells(
    width: usize,
    bits: u32,
    lowest: i32,
    top: i32,
) -> (omnimd_gpu::CellSegments, [Vec<(f64, f64)>; 2]) {
    let per_exponent = 1usize << bits;
    let cells = 1 + (top - lowest) as usize * per_exponent;
    let mut records = Vec::new();
    let mut coefficients = Vec::new();
    let mut sides: [Vec<(f64, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut count = 0usize;
    for (side, pieces) in sides.iter_mut().enumerate() {
        let mut add = |start: f64, h: f64, coefficients: &mut Vec<f64>| -> usize {
            let id = count as f64;
            for m in 0..width {
                let scale = 1.0 + count as f64 / 100.0;
                coefficients.extend(match m {
                    0 => [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                    1 => [0.5, -1.0, 2.0, 0.25, -0.75, 1.5].map(|c| c * scale),
                    2 => [id, 0.0, 0.0, 0.0, 0.0, 0.0],
                    _ => [id + m as f64, 0.0, 0.0, 0.0, 0.0, 0.0],
                });
            }
            pieces.push((start, h));
            count += 1;
            count - 1
        };
        // One piece from zero to twice the end of cell 0: it holds cell 0
        // and all cells of the first exponent.
        let first = add(0.0, 2f64.powi(lowest + 1), &mut coefficients);
        for _ in 0..=per_exponent {
            records.push((first as i64, lowest + 1));
        }
        // Of the last exponent the first half of the cells are one piece
        // again; every other cell is cut into one, two or four pieces, by
        // turns, and those of x < 0 one step on.
        let mut shared = None;
        for cell in per_exponent + 1..cells {
            let exponent = lowest + ((cell - 1) / per_exponent) as i32;
            let part = (cell - 1) % per_exponent;
            let (level, number) = (exponent - bits as i32, (per_exponent + part) as i64);
            if exponent == top - 1 && part < per_exponent / 2 {
                let piece = *shared.get_or_insert_with(|| {
                    add(
                        2f64.powi(exponent),
                        2f64.powi(exponent - 1),
                        &mut coefficients,
                    )
                });
                records.push((piece as i64 - 2, exponent - 1));
                continue;
            }
            let shift = ((cell + side) % 3) as i32;
            let h = 2f64.powi(level - shift);
            let mut first = 0;
            for k in 0..1i64 << shift {
                let piece = add(((number << shift) + k) as f64 * h, h, &mut coefficients);
                if k == 0 {
                    first = piece;
                }
            }
            records.push((first as i64 - (number << shift), level - shift));
        }
    }
    (
        omnimd_gpu::CellSegments {
            top,
            reach: [2f64.powi(top); 2],
            lowest,
            cells: records,
            coefficients,
        },
        sides,
    )
}

fn cell_table_finds_every_piece<T: omnimd_gpu::Scalar>(device: &Device) {
    let single = std::mem::size_of::<T>() == 4;
    let (width, bits) = (35usize, 2u32);
    // Two layouts; the set has the first twice.
    let (a, a_pieces) = marked_cells(width, bits, -2, 4);
    let (b, b_pieces) = marked_cells(width, bits, -5, 3);
    let a_count = a.coefficients.len() / (6 * width);
    let table =
        omnimd_gpu::CellTable::<T>::new_set(device, width, bits, &[a, b], &[0, 1, 0]).unwrap();
    assert_eq!((table.output(), table.tables()), (width, 3));
    assert_eq!(
        table.pieces(),
        a_count + b_pieces[0].len() + b_pieces[1].len()
    );
    // The largest number below `end` in this precision.
    let below = |end: f64| match single {
        true => f64::from(f32::from_bits((end as f32).to_bits() - 1)),
        false => f64::from_bits(end.to_bits() - 1),
    };
    let tiny = if single { 1e-40 } else { 1e-310 };
    let mut x: Vec<f64> = Vec::new();
    let mut ids: Vec<i32> = Vec::new();
    for (id, end) in [(0, 16.0), (1, 8.0), (2, 16.0)] {
        // All over the range, near zero, and at ends of pieces and cells.
        let spread = values(3000, 40 + id as u64);
        x.extend(spread[..1000].iter().map(|v| end * v));
        x.extend(spread[1000..2000].iter().map(|v| v * v * v * v));
        x.extend(
            spread[2000..]
                .iter()
                .map(|v| v.signum() * 2f64.powf(-12.0 * v.abs()) * end),
        );
        for exponent in -8..4 {
            for quarter in 4..8 {
                let knot = 2f64.powi(exponent) * f64::from(quarter) / 4.0;
                if knot < end {
                    x.extend([knot, -knot, below(knot), -below(knot)]);
                }
            }
        }
        x.extend([0.0, -0.0, tiny, -tiny, below(end), -below(end)]);
        ids.resize(x.len(), id);
    }
    // What the precision holds of the inputs is what is looked up.
    let x: Vec<T> = x.iter().map(|&v| T::from_f64(v)).collect();
    // Some rows are skipped.
    for row in (7..x.len()).step_by(97) {
        ids[row] = -1;
    }
    let rows = x.len();
    let run = |x: &[T], ids: &[i32]| {
        let (mut y, mut dy) = (
            device
                .upload(&vec![T::from_f64(f64::NAN); x.len() * width])
                .unwrap(),
            device
                .upload(&vec![T::from_f64(f64::NAN); x.len() * width])
                .unwrap(),
        );
        let mut flag = device.zeros::<i32>(1).unwrap();
        table
            .forward_tangent_by_id(
                device,
                &device.upload(x).unwrap(),
                &device.upload(ids).unwrap(),
                x.len(),
                &mut y,
                &mut dy,
                &mut flag,
            )
            .unwrap();
        (
            device.download(&y).unwrap(),
            device.download(&dy).unwrap(),
            device.download(&flag).unwrap()[0],
        )
    };
    let (y, dy, flag) = run(&x, &ids);
    assert_eq!(flag, 0);
    // The piece of an input by its place among the pieces of its side: its
    // number in its table, its start and its width.
    let expected = |id: i32, value: f64| -> (f64, f64, f64) {
        let pieces = if id == 1 { &b_pieces } else { &a_pieces };
        let side = usize::from(value < 0.0);
        let index = pieces[side]
            .iter()
            .position(|&(start, h)| start <= value.abs() && value.abs() < start + h)
            .unwrap_or_else(|| panic!("no piece holds {value}"));
        let (start, h) = pieces[side][index];
        let number = index + if side == 1 { pieces[0].len() } else { 0 };
        (number as f64, start, h)
    };
    let mut skipped = 0;
    for row in 0..rows {
        let (value, out, slope) = (
            x[row].to_f64(),
            &y[row * width..(row + 1) * width],
            &dy[row * width..(row + 1) * width],
        );
        if ids[row] < 0 {
            assert!(out.iter().chain(slope).all(|v| v.to_f64().is_nan()));
            skipped += 1;
            continue;
        }
        let (number, start, h) = expected(ids[row], value);
        let u = (value.abs() - start) / h;
        let sign = if value < 0.0 { -1.0 } else { 1.0 };
        // The place in the piece and the piece itself, to the bit.
        assert_eq!(
            out[0].to_f64(),
            T::from_f64(u).to_f64(),
            "row {row}, x {value}"
        );
        assert_eq!(out[2].to_f64(), number, "row {row}, x {value}");
        assert_eq!(slope[0].to_f64(), sign / h, "row {row}, x {value}");
        assert_eq!(slope[2].to_f64(), 0.0);
        for m in [3, 31, 32, 34] {
            assert_eq!(out[m].to_f64(), number + m as f64, "row {row}, output {m}");
        }
        // The quintic with all its terms, and its slope.
        let scale = 1.0 + number / 100.0;
        let c = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5].map(|c| c * scale);
        let full = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
        let turn = c[1] + u * (2.0 * c[2] + u * (3.0 * c[3] + u * (4.0 * c[4] + u * 5.0 * c[5])));
        let rounding = if single { 2e-6 } else { 4e-15 };
        assert!(
            (out[1].to_f64() - full).abs() <= rounding * scale * 6.0,
            "row {row}"
        );
        assert!(
            (slope[1].to_f64() - sign * turn / h).abs() <= rounding * scale * 20.0 / h,
            "row {row}: {} against {}",
            slope[1].to_f64(),
            sign * turn / h
        );
    }
    assert!(skipped > 50);

    // Outside the table, or not a number: flagged, and looked up at the end
    // of the table, in the last piece of the side.
    for (outside, id) in [
        (16.0, 0),
        (-16.0, 2),
        (8.0, 1),
        (-9.5, 1),
        (1e30, 0),
        (f64::INFINITY, 1),
        (f64::NEG_INFINITY, 0),
        (f64::NAN, 2),
    ] {
        let mut x = x.clone();
        let mut ids = ids.clone();
        (x[5], ids[5]) = (T::from_f64(outside), id);
        let (y, _, flag) = run(&x, &ids);
        assert_eq!(flag, 1, "input {outside}");
        let end = if id == 1 { 8.0 } else { 16.0 };
        let (number, start, h) = expected(
            id,
            if outside < 0.0 {
                -below(end)
            } else {
                below(end)
            },
        );
        assert_eq!(y[5 * width + 2].to_f64(), number, "input {outside}");
        let u = T::from_f64((below(end) - start) / h).to_f64();
        assert_eq!(y[5 * width].to_f64(), u, "input {outside}");
        // The other rows are what they were.
        assert_eq!(y[6 * width + 2].to_f64(), expected(ids[6], x[6].to_f64()).0);
    }

    // A table that reaches less far than its pieces go, and not at all
    // below zero: the cells of that side name the pieces of the other, and
    // whatever is beyond the reach is reported and looked up within it.
    let (mut one_sided, pieces) = marked_cells(width, bits, -2, 4);
    let per_side = one_sided.cells.len() / 2;
    one_sided.cells.copy_within(..per_side, per_side);
    one_sided.reach = [10.0, 0.0];
    let table =
        omnimd_gpu::CellTable::<T>::new_set(device, width, bits, &[one_sided], &[0]).unwrap();
    let piece_of = |value: f64| -> (f64, f64) {
        let index = pieces[0]
            .iter()
            .position(|&(start, h)| start <= value && value < start + h)
            .unwrap();
        let (start, h) = pieces[0][index];
        (index as f64, T::from_f64((value - start) / h).to_f64())
    };
    let run_one = |value: f64| {
        let (mut y, mut dy) = (
            device
                .upload(&vec![T::from_f64(f64::NAN); 2 * width])
                .unwrap(),
            device
                .upload(&vec![T::from_f64(f64::NAN); 2 * width])
                .unwrap(),
        );
        let mut flag = device.zeros::<i32>(1).unwrap();
        // A second row within the reach, which must not be touched by the
        // first.
        table
            .forward_tangent_by_id(
                device,
                &device
                    .upload(&[T::from_f64(value), T::from_f64(3.3)])
                    .unwrap(),
                &device.upload(&[0i32, 0]).unwrap(),
                2,
                &mut y,
                &mut dy,
                &mut flag,
            )
            .unwrap();
        let y = device.download(&y).unwrap();
        let within = piece_of(T::from_f64(3.3).to_f64());
        assert_eq!((y[width + 2].to_f64(), y[width].to_f64()), within);
        (
            (y[2].to_f64(), y[0].to_f64()),
            device.download(&flag).unwrap()[0],
        )
    };
    // Within the reach, up to the last float below it.
    for value in [0.0, 0.3, 7.5, below(10.0)] {
        let value = T::from_f64(value).to_f64();
        assert_eq!(run_one(value), (piece_of(value), 0), "input {value}");
    }
    // At the reach and beyond, where the table still has pieces, and past
    // them: reported, and looked up at the last float within the reach.
    for value in [10.0, 12.5, below(16.0), 16.0, 1e30, f64::INFINITY, f64::NAN] {
        assert_eq!(run_one(value), (piece_of(below(10.0)), 1), "input {value}");
    }
    // Below zero the table has nothing: reported, and looked up at zero.
    for value in [-1e-30, -0.3, -7.5, -40.0, f64::NEG_INFINITY] {
        assert_eq!(run_one(value), ((0.0, 0.0), 1), "input {value}");
    }
}

#[test]
fn cell_table_finds_the_piece_of_an_input_from_its_bits() {
    let Some(device) = device() else { return };
    cell_table_finds_every_piece::<f64>(device);
    cell_table_finds_every_piece::<f32>(device);

    // What is not a table is refused before anything is read on the device.
    let (good, _) = marked_cells(3, 2, -2, 4);
    let set = |segments: &[omnimd_gpu::CellSegments], of: &[usize]| {
        omnimd_gpu::CellTable::<f64>::new_set(device, 3, 2, segments, of).map(|_| ())
    };
    assert!(set(std::slice::from_ref(&good), &[0]).is_ok());
    assert!(set(std::slice::from_ref(&good), &[1]).is_err());
    assert!(set(std::slice::from_ref(&good), &[]).is_err());
    assert!(set(&[], &[0]).is_err());
    // A cell that names a piece past the last, or before the first.
    for (cell, by) in [(30, 400), (3, -1), (40, -400)] {
        let mut bad = good.clone();
        bad.cells[cell].0 += by;
        assert!(set(&[bad], &[0]).is_err(), "cell {cell} moved by {by}");
    }
    let mut bad = good.clone();
    bad.cells.pop();
    assert!(set(&[bad], &[0]).is_err());
    let mut bad = good.clone();
    bad.coefficients.pop();
    assert!(set(&[bad], &[0]).is_err());
    let mut bad = good.clone();
    bad.coefficients[7] = f64::NAN;
    assert!(set(&[bad], &[0]).is_err());
    let mut bad = good.clone();
    bad.top = 400;
    assert!(set(&[bad], &[0]).is_err());
    // A reach past the pieces, none above zero, or one that is no number.
    for reach in [
        [16.5, 16.0],
        [0.0, 16.0],
        [16.0, -1.0],
        [f64::NAN, 16.0],
        [16.0, 1e-40],
    ] {
        let mut bad = good.clone();
        bad.reach = reach;
        assert!(set(&[bad], &[0]).is_err(), "reach {reach:?}");
    }
    for reach in [[16.0, 0.0], [1e-3, 16.0], [9.0, 2.5]] {
        let mut fine = good.clone();
        fine.reach = reach;
        assert!(set(&[fine], &[0]).is_ok(), "reach {reach:?}");
    }
    assert!(omnimd_gpu::CellTable::<f64>::new_set(device, 3, 0, &[good], &[0]).is_err());
}

fn layer_parameters<T: omnimd_gpu::Scalar>(
    layers: &[CpuLayer],
) -> Vec<omnimd_gpu::LayerParameters<T>> {
    let cast = |v: &[f64]| v.iter().map(|&x| T::from_f64(x)).collect::<Vec<T>>();
    layers
        .iter()
        .map(|l| omnimd_gpu::LayerParameters {
            input: l.input,
            output: l.output,
            weights: cast(&l.weights),
            bias: cast(&l.bias),
            timestep: l.timestep.as_deref().map(cast),
            activation: l.activation,
            residual: l.residual,
        })
        .collect()
}

/// Value and input gradient of a scalar-output chain for one row, on the CPU.
fn cpu_value_and_gradient(layers: &[CpuLayer], x: &[f64]) -> (f64, Vec<f64>) {
    let mut inputs = vec![x.to_vec()];
    let mut slopes = Vec::new();
    for layer in layers {
        let (y, s) = layer.forward(inputs.last().unwrap(), 1);
        inputs.push(y);
        slopes.push(s);
    }
    let mut adjoint = vec![1.0];
    for (layer, slope) in layers.iter().zip(&slopes).rev() {
        let mut previous = vec![0.0; layer.input];
        for (i, p) in previous.iter_mut().enumerate() {
            *p = (0..layer.output)
                .map(|j| adjoint[j] * slope[j] * layer.weights[i * layer.output + j])
                .sum();
        }
        if layer.residual {
            for (j, a) in adjoint.iter().enumerate() {
                previous[j % layer.input] += a;
            }
        }
        adjoint = previous;
    }
    (inputs.last().unwrap()[0], adjoint)
}

#[test]
fn fused_networks_select_one_of_a_set_per_row() {
    let Some(device) = device() else { return };
    // Three embedding nets of one shape with different parameters.
    let nets: Vec<Vec<CpuLayer>> = (0..3)
        .map(|k| {
            vec![
                CpuLayer::random(1, 20, Activation::Tanh, false, false, 700 + 50 * k),
                CpuLayer::random(20, 40, Activation::Tanh, true, false, 710 + 50 * k),
                CpuLayer::random(40, 40, Activation::Tanh, true, true, 720 + 50 * k),
            ]
        })
        .collect();
    let rows = 517;
    let x: Vec<f64> = values(rows, 760).iter().map(|v| 0.5 * (v + 1.0)).collect();
    let ids: Vec<i32> = (0..rows).map(|r| ((r * 7 + r / 5) % 3) as i32).collect();
    let mut expected = vec![0.0; rows * 40];
    for r in 0..rows {
        let y = cpu_chain(&nets[ids[r] as usize], &x[r..r + 1], 1);
        expected[r * 40..(r + 1) * 40].copy_from_slice(&y);
    }
    let parameters: Vec<_> = nets.iter().map(|n| layer_parameters::<f64>(n)).collect();
    let set = omnimd_gpu::ScalarNetwork::new_set(device, &parameters).unwrap();
    assert_eq!((set.networks(), set.output()), (3, 40));
    let (mut y, mut dy) = (
        device.upload(&vec![f64::NAN; rows * 40]).unwrap(),
        device.upload(&vec![f64::NAN; rows * 40]).unwrap(),
    );
    let (xd, idsd) = (device.upload(&x).unwrap(), device.upload(&ids).unwrap());
    set.forward_tangent_by_id(device, &xd, &idsd, rows, &mut y, &mut dy)
        .unwrap();
    assert!(max_error(device.download(&y).unwrap(), &expected) < 1e-12);
    assert!(device.download(&dy).unwrap().iter().all(|v| v.is_finite()));
    // A set needs ids; networks of different shapes do not form a set.
    assert!(set
        .forward_tangent_into(device, &xd, rows, &mut y, &mut dy)
        .is_err());
    let mut odd = parameters.clone();
    odd[1][2].residual = false;
    assert!(omnimd_gpu::ScalarNetwork::new_set(device, &odd).is_err());

    // A negative id skips its row: what was there is left.
    let skipping: Vec<i32> = ids
        .iter()
        .enumerate()
        .map(|(r, &id)| if r % 3 == 1 { -1 } else { id })
        .collect();
    let skipping_d = device.upload(&skipping).unwrap();
    let mut y = device.upload(&vec![7.0f64; rows * 40]).unwrap();
    let mut dy = device.upload(&vec![-7.0f64; rows * 40]).unwrap();
    set.forward_tangent_by_id(device, &xd, &skipping_d, rows, &mut y, &mut dy)
        .unwrap();
    let (y, dy) = (device.download(&y).unwrap(), device.download(&dy).unwrap());
    for r in 0..rows {
        let (value, tangent) = (&y[r * 40..(r + 1) * 40], &dy[r * 40..(r + 1) * 40]);
        if skipping[r] < 0 {
            assert!(
                value.iter().all(|&v| v == 7.0) && tangent.iter().all(|&v| v == -7.0),
                "skipped row {r} was written"
            );
        } else {
            let error = max_error(value.iter().copied(), &expected[r * 40..(r + 1) * 40]);
            assert!(error < 1e-12, "row {r} error {error}");
            assert!(tangent.iter().all(|&v| v != -7.0), "row {r} has no tangent");
        }
    }
}

#[test]
fn gradient_network_matches_cpu_value_and_gradient() {
    let Some(device) = device() else { return };
    // Two shapes: every layer feature at small widths, and a fitting-like net
    // wider than a block (so each thread owns several neurons and inputs).
    let small = |seed: u64| {
        vec![
            CpuLayer::random(6, 12, Activation::Tanh, true, false, seed),
            CpuLayer::random(12, 12, Activation::Softplus, true, true, seed + 10),
            CpuLayer::random(12, 3, Activation::Sigmoid, false, false, seed + 20),
            CpuLayer::random(3, 1, Activation::Linear, false, false, seed + 30),
        ]
    };
    let scaled = |mut layer: CpuLayer| {
        // Keep wide layers out of saturation.
        let scale = 1.0 / (layer.input as f64).sqrt();
        layer.weights.iter_mut().for_each(|w| *w *= scale);
        layer
    };
    let wide = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                600,
                300,
                Activation::Tanh,
                false,
                false,
                seed,
            )),
            scaled(CpuLayer::random(
                300,
                300,
                Activation::Tanh,
                true,
                true,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                300,
                1,
                Activation::Linear,
                false,
                false,
                seed + 20,
            )),
        ]
    };
    for (label, nets, rows) in [
        ("small", vec![small(800), small(900)], 37usize),
        ("wide", vec![wide(1000), wide(1100), wide(1200)], 11),
    ] {
        let input = nets[0][0].input;
        let x = values(rows * input, 1300);
        let ids: Vec<i32> = (0..rows).map(|r| (r % nets.len()) as i32).collect();
        let (mut value, mut gradient) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let (v, g) = cpu_value_and_gradient(&nets[ids[r] as usize], &x[r * input..][..input]);
            value.push(v);
            gradient.extend(g);
        }
        let parameters: Vec<_> = nets.iter().map(|n| layer_parameters::<f64>(n)).collect();
        let network = omnimd_gpu::GradientNetwork::new_set(device, &parameters).unwrap();
        assert_eq!((network.networks(), network.input()), (nets.len(), input));
        let (mut v, mut g) = (
            device.upload(&vec![f64::NAN; rows]).unwrap(),
            device.upload(&vec![f64::NAN; rows * input]).unwrap(),
        );
        let (xd, idsd) = (device.upload(&x).unwrap(), device.upload(&ids).unwrap());
        network
            .forward_gradient_into(device, &xd, Some(&idsd), rows, &mut v, &mut g)
            .unwrap();
        let scale = gradient.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        assert!(
            max_error(device.download(&v).unwrap(), &value) < 1e-12,
            "{label}: value"
        );
        assert!(
            max_error(device.download(&g).unwrap(), &gradient) < 1e-12 * scale,
            "{label}: gradient"
        );

        let single = omnimd_gpu::GradientNetwork::new_set(
            device,
            &nets
                .iter()
                .map(|n| layer_parameters::<f32>(n))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let (mut v, mut g) = (
            device.zeros::<f32>(rows).unwrap(),
            device.zeros::<f32>(rows * input).unwrap(),
        );
        single
            .forward_gradient_into(
                device,
                &device.upload(&x32).unwrap(),
                Some(&idsd),
                rows,
                &mut v,
                &mut g,
            )
            .unwrap();
        let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
        assert!(
            max_error(widen(device.download(&v).unwrap()), &value) < 1e-4,
            "{label}: f32 value"
        );
        assert!(
            max_error(widen(device.download(&g).unwrap()), &gradient) < 1e-4 * scale,
            "{label}: f32 gradient"
        );
        // A set of several networks needs ids.
        let none: Option<&omnimd_gpu::CudaSlice<i32>> = None;
        assert!(network
            .forward_gradient_into(
                device,
                &xd,
                none,
                rows,
                &mut device.zeros(rows).unwrap(),
                &mut device.zeros(rows * input).unwrap()
            )
            .is_err());
    }
    // More than one output is not a gradient network.
    let vector = vec![CpuLayer::random(4, 2, Activation::Tanh, false, false, 1)];
    assert!(
        omnimd_gpu::GradientNetwork::new_set(device, &[layer_parameters::<f64>(&vector)]).is_err()
    );
}

/// Rows of nets in consecutive groups, as `(net, first row, rows)`.
fn row_groups(lengths: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut first = 0;
    lengths
        .iter()
        .map(|&(net, rows)| {
            let group = (net, first, rows);
            first += rows;
            group
        })
        .collect()
}

#[test]
fn grouped_network_matches_cpu_value_and_gradient() {
    let Some(device) = device() else { return };
    if device.blas_version().unwrap() < 120_500 {
        testing::skip("grouped products need cuBLAS 12.5");
        return;
    }
    let scaled = |mut layer: CpuLayer| {
        let scale = 1.0 / (layer.input as f64).sqrt();
        layer.weights.iter_mut().for_each(|w| *w *= scale);
        layer
    };
    // A fitting net with residual layers and timesteps; widths that change
    // after a layer without residual; one hidden layer only; and a wide one
    // (more neurons than a warp has lanes).
    let fitting = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                40,
                24,
                Activation::Tanh,
                false,
                false,
                seed,
            )),
            scaled(CpuLayer::random(
                24,
                24,
                Activation::Tanh,
                true,
                true,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                24,
                24,
                Activation::Softplus,
                true,
                false,
                seed + 20,
            )),
            scaled(CpuLayer::random(
                24,
                1,
                Activation::Linear,
                false,
                false,
                seed + 30,
            )),
        ]
    };
    let widths = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                30,
                16,
                Activation::Sigmoid,
                false,
                true,
                seed,
            )),
            scaled(CpuLayer::random(
                16,
                20,
                Activation::Tanh,
                false,
                false,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                20,
                20,
                Activation::Tanh,
                true,
                true,
                seed + 20,
            )),
            scaled(CpuLayer::random(
                20,
                1,
                Activation::Linear,
                false,
                false,
                seed + 30,
            )),
        ]
    };
    let shallow = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                12,
                8,
                Activation::Tanh,
                false,
                false,
                seed,
            )),
            scaled(CpuLayer::random(
                8,
                1,
                Activation::Linear,
                false,
                false,
                seed + 10,
            )),
        ]
    };
    let wide = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                300,
                70,
                Activation::Tanh,
                false,
                false,
                seed,
            )),
            scaled(CpuLayer::random(
                70,
                70,
                Activation::Tanh,
                true,
                true,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                70,
                1,
                Activation::Linear,
                false,
                false,
                seed + 20,
            )),
        ]
    };
    type Calls = Vec<Vec<(usize, usize)>>;
    let cases: [(&str, Vec<Vec<CpuLayer>>, Calls); 4] = [
        (
            "fitting",
            (0..5).map(|n| fitting(100 * n)).collect(),
            vec![
                vec![(0, 7), (1, 30), (2, 1), (3, 12), (4, 5)],
                vec![(2, 3), (0, 9)],
                vec![(4, 37), (1, 2), (4, 11), (0, 19), (3, 8), (2, 40)],
            ],
        ),
        (
            "widths",
            (0..3).map(|n| widths(700 + 100 * n)).collect(),
            vec![vec![(1, 13), (0, 4), (2, 21)], vec![(2, 50)]],
        ),
        (
            "shallow",
            (0..2).map(|n| shallow(1500 + 100 * n)).collect(),
            vec![vec![(0, 3), (1, 6)], vec![(1, 33), (0, 1)]],
        ),
        (
            "wide",
            (0..2).map(|n| wide(1800 + 100 * n)).collect(),
            vec![vec![(1, 9), (0, 26)], vec![(0, 5)]],
        ),
    ];
    for (label, nets, calls) in &cases {
        let input = nets[0][0].input;
        let parameters: Vec<_> = nets.iter().map(|n| layer_parameters::<f64>(n)).collect();
        let mut double = omnimd_gpu::GroupedNetwork::new_set(device, &parameters).unwrap();
        let single: Vec<_> = nets.iter().map(|n| layer_parameters::<f32>(n)).collect();
        let mut single = omnimd_gpu::GroupedNetwork::new_set(device, &single).unwrap();
        assert_eq!(double.input(), input);
        // Calls of other sizes and inputs one after another: the set keeps
        // its buffers and the addresses of its products between them.
        for (call, lengths) in calls.iter().enumerate() {
            for repeat in 0..2u64 {
                let groups = row_groups(lengths);
                let rows: usize = lengths.iter().map(|g| g.1).sum();
                let x = values(rows * input, 2000 + 10 * call as u64 + repeat);
                let (mut value, mut gradient) = (Vec::new(), Vec::new());
                for &(net, first, count) in &groups {
                    for r in first..first + count {
                        let (v, g) = cpu_value_and_gradient(&nets[net], &x[r * input..][..input]);
                        value.push(v);
                        gradient.extend(g);
                    }
                }
                let what = format!("{label}, call {call}, repeat {repeat}");
                let scale = gradient.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
                let (mut v, mut g) = (
                    device.upload(&vec![f64::NAN; rows]).unwrap(),
                    device.upload(&vec![f64::NAN; rows * input]).unwrap(),
                );
                let xd = device.upload(&x).unwrap();
                double
                    .forward_gradient_grouped(device, &xd, &groups, rows, &mut v, &mut g)
                    .unwrap();
                let error = max_error(device.download(&v).unwrap(), &value);
                assert!(error < 1e-12, "{what}: value {error:e}");
                let error = max_error(device.download(&g).unwrap(), &gradient);
                assert!(error < 1e-12 * scale, "{what}: gradient {error:e}");

                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let (mut v, mut g) = (
                    device.upload(&vec![f32::NAN; rows]).unwrap(),
                    device.upload(&vec![f32::NAN; rows * input]).unwrap(),
                );
                single
                    .forward_gradient_grouped(
                        device,
                        &device.upload(&x32).unwrap(),
                        &groups,
                        rows,
                        &mut v,
                        &mut g,
                    )
                    .unwrap();
                let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
                let error = max_error(widen(device.download(&v).unwrap()), &value);
                assert!(error < 1e-4, "{what}: f32 value {error:e}");
                let error = max_error(widen(device.download(&g).unwrap()), &gradient);
                assert!(error < 1e-4 * scale, "{what}: f32 gradient {error:e}");
            }
        }
        // Groups that are not consecutive runs of known nets, or that do not
        // cover the rows, are refused.
        let rows = 10;
        let xd = device.upload(&values(rows * input, 3)).unwrap();
        let (mut v, mut g) = (
            device.zeros::<f64>(rows).unwrap(),
            device.zeros::<f64>(rows * input).unwrap(),
        );
        for groups in [
            vec![(0, 0, 4), (1, 5, 5)],
            vec![(0, 0, 4), (1, 4, 5)],
            vec![(0, 0, 10), (nets.len(), 10, 0)],
            vec![(nets.len(), 0, 10)],
            vec![(0, 0, 0), (1, 0, 10)],
        ] {
            assert!(
                double
                    .forward_gradient_grouped(device, &xd, &groups, rows, &mut v, &mut g)
                    .is_err(),
                "{label}: {groups:?}"
            );
        }
    }
    // More row groups than the grid of the kernels takes are refused before
    // anything is launched.
    {
        let layers = vec![
            CpuLayer::random(4, 3, Activation::Tanh, false, false, 1),
            CpuLayer::random(3, 1, Activation::Linear, false, false, 2),
        ];
        let mut set =
            omnimd_gpu::GroupedNetwork::new_set(device, &[layer_parameters::<f64>(&layers)])
                .unwrap();
        let groups: Vec<(usize, usize, usize)> = (0..=omnimd_gpu::GROUPED_MAX_GROUPS)
            .map(|row| (0, row, 1))
            .collect();
        let rows = groups.len();
        let xd = device.zeros::<f64>(rows * 4).unwrap();
        let (mut v, mut g) = (
            device.zeros::<f64>(rows).unwrap(),
            device.zeros::<f64>(rows * 4).unwrap(),
        );
        let error = set
            .forward_gradient_grouped(device, &xd, &groups, rows, &mut v, &mut g)
            .unwrap_err()
            .to_string();
        assert!(error.contains("a grouped call takes"), "{error}");
    }
    // Shapes the set does not take: more than one output, no hidden layer,
    // an output that is not linear or has a timestep, a residual first
    // layer, a residual layer that doubles its width.
    let refused = [
        vec![CpuLayer::random(4, 2, Activation::Tanh, false, false, 1)],
        vec![CpuLayer::random(4, 1, Activation::Linear, false, false, 1)],
        vec![
            CpuLayer::random(4, 3, Activation::Tanh, false, false, 1),
            CpuLayer::random(3, 1, Activation::Tanh, false, false, 2),
        ],
        vec![
            CpuLayer::random(4, 3, Activation::Tanh, false, false, 1),
            CpuLayer::random(3, 1, Activation::Linear, false, true, 2),
        ],
        vec![
            CpuLayer::random(4, 4, Activation::Tanh, true, false, 1),
            CpuLayer::random(4, 1, Activation::Linear, false, false, 2),
        ],
        vec![
            CpuLayer::random(4, 3, Activation::Tanh, false, false, 1),
            CpuLayer::random(3, 6, Activation::Tanh, true, false, 2),
            CpuLayer::random(6, 1, Activation::Linear, false, false, 3),
        ],
    ];
    for (at, layers) in refused.iter().enumerate() {
        assert!(
            omnimd_gpu::GroupedNetwork::new_set(device, &[layer_parameters::<f64>(layers)])
                .is_err(),
            "shape {at}"
        );
    }
}

#[test]
fn transposed_matmul_matches_cpu() {
    let Some(device) = device() else { return };
    let (m, k, n) = (13, 9, 21);
    let (a, bt) = (values(m * k, 40), values(n * k, 41));
    // b[k][n] is the transpose of the stored bt[n][k].
    let b: Vec<f64> = (0..k * n).map(|i| bt[(i % n) * k + i / n]).collect();
    let mut c = device.zeros::<f64>(m * n).unwrap();
    let (ad, btd) = (device.upload(&a).unwrap(), device.upload(&bt).unwrap());
    device
        .matmul_bt(&ad, &btd, &mut c, MatmulShape { m, k, n }, false)
        .unwrap();
    assert!(max_error(device.download(&c).unwrap(), &matmul_cpu(&a, &b, m, k, n)) < 1e-13);
    // Views: the same product on the second half of a larger buffer.
    let mut big = device.zeros::<f64>(2 * m * n).unwrap();
    let mut view = big.slice_mut(m * n..);
    device
        .matmul_bt(&ad, &btd, &mut view, MatmulShape { m, k, n }, false)
        .unwrap();
    let got = device.download(&big).unwrap();
    assert!(got[..m * n].iter().all(|&v| v == 0.0));
    assert!(max_error(got[m * n..].to_vec(), &matmul_cpu(&a, &b, m, k, n)) < 1e-13);
}

fn cpu_chain(layers: &[CpuLayer], x: &[f64], rows: usize) -> Vec<f64> {
    layers
        .iter()
        .fold(x.to_vec(), |h, layer| layer.forward(&h, rows).0)
}

#[test]
fn network_tangent_and_backward_match_finite_differences() {
    let Some(device) = device() else { return };
    let layers = [
        CpuLayer::random(6, 12, Activation::Tanh, true, false, 500),
        CpuLayer::random(12, 12, Activation::Softplus, true, true, 510),
        CpuLayer::random(12, 3, Activation::Sigmoid, false, false, 520),
        CpuLayer::random(3, 1, Activation::Linear, false, false, 530),
    ];
    let rows = 50;
    let x = values(rows * 6, 540);
    let network =
        DenseNetwork::new(layers.iter().map(|l| l.to_device(device, |v| v)).collect()).unwrap();
    let xd = device.upload(&x).unwrap();
    let h = 1e-6;

    // Tangent along a random direction.
    let direction = values(rows * 6, 541);
    let (mut y, mut dy) = (
        device.zeros::<f64>(rows).unwrap(),
        device.zeros::<f64>(rows).unwrap(),
    );
    network
        .forward_tangent_into(
            device,
            &xd,
            &device.upload(&direction).unwrap(),
            rows,
            &mut y,
            &mut dy,
        )
        .unwrap();
    let shifted = |s: f64| -> Vec<f64> {
        let moved: Vec<f64> = x.iter().zip(&direction).map(|(x, d)| x + s * d).collect();
        cpu_chain(&layers, &moved, rows)
    };
    let (plus, minus) = (shifted(h), shifted(-h));
    let fd: Vec<f64> = plus
        .iter()
        .zip(&minus)
        .map(|(p, m)| (p - m) / (2.0 * h))
        .collect();
    assert!(max_error(device.download(&y).unwrap(), &cpu_chain(&layers, &x, rows)) < 1e-13);
    assert!(
        max_error(device.download(&dy).unwrap(), &fd) < 1e-7,
        "tangent"
    );

    // Backward of L = sum_r w_r y_r gives dL/dx row by row.
    let weights = values(rows, 542);
    let tape = network.forward_record(device, &xd, rows).unwrap();
    let mut dx = device.zeros::<f64>(rows * 6).unwrap();
    network
        .backward(device, &tape, &device.upload(&weights).unwrap(), &mut dx)
        .unwrap();
    let loss = |x: &[f64]| -> f64 {
        cpu_chain(&layers, x, rows)
            .iter()
            .zip(&weights)
            .map(|(y, w)| y * w)
            .sum()
    };
    let fd: Vec<f64> = (0..x.len())
        .map(|i| {
            let (mut p, mut m) = (x.clone(), x.clone());
            p[i] += h;
            m[i] -= h;
            (loss(&p) - loss(&m)) / (2.0 * h)
        })
        .collect();
    assert!(
        max_error(
            device.download(&tape.output).unwrap(),
            &cpu_chain(&layers, &x, rows)
        ) < 1e-13
    );
    assert!(
        max_error(device.download(&dx).unwrap(), &fd) < 1e-7,
        "backward"
    );
}

#[test]
fn grouped_rows_take_the_tiled_first_layer() {
    let Some(device) = device() else { return };
    let scaled = |mut layer: CpuLayer| {
        // Keep wide layers out of saturation.
        let scale = 1.0 / (layer.input as f64).sqrt();
        layer.weights.iter_mut().for_each(|w| *w *= scale);
        layer
    };
    // Widths that are no multiple of a warp and inputs that are no multiple
    // of a tile; one net wider than eight warps, one with four layers.
    let wide = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                600,
                300,
                Activation::Tanh,
                false,
                false,
                seed,
            )),
            scaled(CpuLayer::random(
                300,
                300,
                Activation::Tanh,
                true,
                true,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                300,
                1,
                Activation::Linear,
                false,
                false,
                seed + 20,
            )),
        ]
    };
    let deep = |seed: u64| {
        vec![
            scaled(CpuLayer::random(
                1100,
                70,
                Activation::Tanh,
                false,
                true,
                seed,
            )),
            scaled(CpuLayer::random(
                70,
                70,
                Activation::Softplus,
                true,
                false,
                seed + 10,
            )),
            scaled(CpuLayer::random(
                70,
                35,
                Activation::Tanh,
                false,
                false,
                seed + 20,
            )),
            scaled(CpuLayer::random(
                35,
                1,
                Activation::Linear,
                false,
                false,
                seed + 30,
            )),
        ]
    };
    // A second layer twice as wide as the first, which adds its input to
    // both halves of its output, then one that adds its input to its output.
    let doubling = |seed: u64| {
        let layer = |input, output, activation, residual, timestep, seed| {
            scaled(CpuLayer::random(
                input, output, activation, residual, timestep, seed,
            ))
        };
        vec![
            layer(1400, 48, Activation::Tanh, false, false, seed),
            layer(48, 96, Activation::Tanh, true, true, seed + 10),
            layer(96, 96, Activation::Softplus, true, false, seed + 20),
            // An output that is not linear: its slope differs from row to row.
            layer(96, 1, Activation::Tanh, false, true, seed + 30),
        ]
    };
    for (label, nets) in [
        ("wide", vec![wide(2000), wide(2100), wide(2200)]),
        ("deep", vec![deep(2300), deep(2400), deep(2500)]),
        (
            "doubling",
            vec![doubling(2700), doubling(2800), doubling(2900)],
        ),
    ] {
        let input = nets[0][0].input;
        // Runs longer than a chunk, of odd length, of one row, and not in
        // the order of the networks; network 1 has no rows in the second.
        let groupings: [&[(usize, usize, usize)]; 6] = [
            &[(0, 0, 37), (2, 37, 1), (1, 38, 50)],
            &[(2, 0, 45), (0, 45, 43)],
            &[(1, 0, 88)],
            &[(0, 0, 1), (1, 1, 1), (2, 2, 86)],
            &[(2, 0, 33), (1, 33, 55)],
            &[(0, 0, 37), (2, 37, 1), (1, 38, 50)],
        ];
        let rows = 88;
        let x = values(rows * input, 2600);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let (xd, xd32) = (device.upload(&x).unwrap(), device.upload(&x32).unwrap());
        let double: Vec<_> = nets.iter().map(|n| layer_parameters::<f64>(n)).collect();
        let single: Vec<_> = nets.iter().map(|n| layer_parameters::<f32>(n)).collect();
        let mut network = omnimd_gpu::GradientNetwork::new_set(device, &double).unwrap();
        let mut network32 = omnimd_gpu::GradientNetwork::new_set(device, &single).unwrap();
        // Tiles are the default in float32 for first layers this large, and
        // on request in float64.
        assert!(network32.tiled() && !network.tiled(), "{label}");
        // Without tiles a grouping holds no tile buffer; with them it does,
        // and turning them off drops it.
        let (mut v, mut g) = (
            device.zeros::<f64>(rows).unwrap(),
            device.zeros::<f64>(rows * input).unwrap(),
        );
        let groups = groupings[0];
        network
            .forward_gradient_grouped(device, &xd, groups, rows, &mut v, &mut g)
            .unwrap();
        assert_eq!(network.tile_buffer_bytes(), 0, "{label}: untiled");
        assert!(network.set_tiled(true), "{label}");
        network
            .forward_gradient_grouped(device, &xd, groups, rows, &mut v, &mut g)
            .unwrap();
        assert!(network.tile_buffer_bytes() > 0, "{label}: tiled");
        assert!(!network.set_tiled(false), "{label}");
        assert_eq!(network.tile_buffer_bytes(), 0, "{label}: off again");
        assert!(network.set_tiled(true), "{label}");
        let widen = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<f64>>();
        for groups in groupings {
            let (mut value, mut gradient) = (Vec::new(), Vec::new());
            for &(net, first, count) in groups {
                for r in first..first + count {
                    let (v, g) = cpu_value_and_gradient(&nets[net], &x[r * input..][..input]);
                    value.push(v);
                    gradient.extend(g);
                }
            }
            let scale = gradient.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for tiled in [true, false] {
                assert_eq!(network.set_tiled(tiled), tiled);
                let mut v = device.upload(&vec![f64::NAN; rows]).unwrap();
                let mut g = device.upload(&vec![f64::NAN; rows * input]).unwrap();
                network
                    .forward_gradient_grouped(device, &xd, groups, rows, &mut v, &mut g)
                    .unwrap();
                let what = format!("{label} {groups:?} tiled {tiled}");
                let error = max_error(device.download(&v).unwrap(), &value);
                assert!(error < 1e-12, "{what}: value error {error}");
                let error = max_error(device.download(&g).unwrap(), &gradient);
                assert!(error < 1e-12 * scale, "{what}: gradient error {error}");
            }
            let mut v = device.upload(&vec![f32::NAN; rows]).unwrap();
            let mut g = device.upload(&vec![f32::NAN; rows * input]).unwrap();
            network32
                .forward_gradient_grouped(device, &xd32, groups, rows, &mut v, &mut g)
                .unwrap();
            let error = max_error(widen(device.download(&v).unwrap()), &value);
            assert!(
                error < 1e-4,
                "{label} {groups:?}: float32 value error {error}"
            );
            let error = max_error(widen(device.download(&g).unwrap()), &gradient);
            assert!(
                error < 1e-4 * scale,
                "{label} {groups:?}: float32 gradient error {error}"
            );
        }
        // Groups have to be consecutive nonempty runs of known networks
        // that cover the rows.
        let mut v = device.zeros::<f64>(rows).unwrap();
        let mut g = device.zeros::<f64>(rows * input).unwrap();
        let bad: [&[(usize, usize, usize)]; 7] = [
            &[(0, 0, 40), (1, 41, 47)],
            &[(0, 0, 40), (1, 39, 49)],
            // The right number of rows, but the second run starts early.
            &[(0, 0, 40), (1, 39, 48)],
            &[(0, 0, 88), (1, 88, 0)],
            &[(3, 0, 88)],
            &[(0, 0, 87)],
            &[],
        ];
        for groups in bad {
            assert!(
                network
                    .forward_gradient_grouped(device, &xd, groups, rows, &mut v, &mut g)
                    .is_err(),
                "{label}: {groups:?} was accepted"
            );
        }
    }
    // A first layer with a residual keeps the one kernel: it needs its
    // input row again. Grouped rows still work.
    let residual = vec![
        CpuLayer::random(6, 12, Activation::Tanh, true, false, 2700),
        CpuLayer::random(12, 1, Activation::Linear, false, false, 2710),
    ];
    let mut network =
        omnimd_gpu::GradientNetwork::new_set(device, &[layer_parameters::<f64>(&residual)])
            .unwrap();
    assert!(!network.set_tiled(true));
    let x = values(5 * 6, 2720);
    let (mut v, mut g) = (
        device.zeros::<f64>(5).unwrap(),
        device.zeros::<f64>(30).unwrap(),
    );
    network
        .forward_gradient_grouped(
            device,
            &device.upload(&x).unwrap(),
            &[(0, 0, 5)],
            5,
            &mut v,
            &mut g,
        )
        .unwrap();
    let expected: Vec<f64> = (0..5)
        .map(|r| cpu_value_and_gradient(&residual, &x[6 * r..][..6]).0)
        .collect();
    assert!(max_error(device.download(&v).unwrap(), &expected) < 1e-12);
}

/// Brute-force reference: every image within `rcut`, sorted like the GPU
/// list, truncated per type. Returns (index, delta) per slot and full counts.
fn neighbors_cpu(
    positions: &[[f64; 3]],
    types: &[i32],
    cell: &Cell,
    rcut: f64,
    sel: &[usize],
) -> (Vec<i32>, Vec<f64>, Vec<i32>, f64) {
    let images = match cell {
        Cell::Open => 0,
        Cell::Periodic(_) => 3,
    };
    let slots: usize = sel.iter().sum();
    let (mut index, mut delta) = (
        vec![-1; positions.len() * slots],
        vec![0.0; positions.len() * slots * 3],
    );
    let mut counts = vec![0; positions.len() * sel.len()];
    let mut nearest = f64::INFINITY;
    for (i, pi) in positions.iter().enumerate() {
        let mut found: Vec<(f64, usize, [f64; 3])> = Vec::new();
        for (j, pj) in positions.iter().enumerate() {
            for a in -images..=images {
                for b in -images..=images {
                    for c in -images..=images {
                        if i == j && (a, b, c) == (0, 0, 0) {
                            continue;
                        }
                        let shift: [f64; 3] = match cell {
                            Cell::Open => [0.0; 3],
                            Cell::Periodic(l) => std::array::from_fn(|k| {
                                a as f64 * l[0][k] + b as f64 * l[1][k] + c as f64 * l[2][k]
                            }),
                        };
                        let d: [f64; 3] = std::array::from_fn(|k| pj[k] + shift[k] - pi[k]);
                        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        if r < rcut {
                            found.push((r, j, d));
                            counts[i * sel.len() + types[j] as usize] += 1;
                            nearest = nearest.min(r);
                        }
                    }
                }
            }
        }
        // DeePMD-kit 3 selection: the `slots` nearest of any type first,
        // then at most sel[t] of each type; equal distances in the order of
        // the atoms, images of one atom in the order of their deltas.
        found.sort_by(|x, y| {
            x.0.total_cmp(&y.0)
                .then(x.1.cmp(&y.1))
                .then(x.2.partial_cmp(&y.2).unwrap())
        });
        found.truncate(slots);
        let mut slot = i * slots;
        for (t, &room) in sel.iter().enumerate() {
            let of_type = found.iter().filter(|e| types[e.1] as usize == t);
            for (k, (_, j, d)) in of_type.take(room).enumerate() {
                index[slot + k] = *j as i32;
                delta[(slot + k) * 3..][..3].copy_from_slice(d);
            }
            slot += room;
        }
    }
    (index, delta, counts, nearest)
}

fn check_neighbors(
    label: &str,
    positions: &[[f64; 3]],
    types: &[i32],
    cell: Cell,
    rcut: f64,
    sel: &[usize],
) {
    // Default block path, all-serial fallback, and a mix of both.
    for capacity in [None, Some(0), Some(7)] {
        let label = format!("{label} (capacity {capacity:?})");
        check_neighbors_with(&label, positions, types, cell, rcut, sel, capacity);
    }
}

fn check_neighbors_with(
    label: &str,
    positions: &[[f64; 3]],
    types: &[i32],
    cell: Cell,
    rcut: f64,
    sel: &[usize],
    capacity: Option<usize>,
) {
    let device = device().unwrap();
    let list =
        NeighborList::build_with_capacity(device, positions, types, &cell, rcut, sel, capacity)
            .unwrap();
    compare_list(label, &list, positions, types, &cell, rcut, sel);
}

/// Checks a list against the brute-force reference.
fn compare_list(
    label: &str,
    list: &NeighborList,
    positions: &[[f64; 3]],
    types: &[i32],
    cell: &Cell,
    rcut: f64,
    sel: &[usize],
) {
    let device = device().unwrap();
    let (index, delta, counts, nearest) = neighbors_cpu(positions, types, cell, rcut, sel);
    assert_eq!(
        device.download(&list.types).unwrap(),
        types,
        "{label}: types"
    );
    assert_eq!(
        device.download(&list.count).unwrap(),
        counts,
        "{label}: counts"
    );
    let (got_index, got_delta, got_dist) = (
        device.download(&list.index).unwrap(),
        device.download(&list.delta).unwrap(),
        device.download(&list.dist).unwrap(),
    );
    // Images of one atom at the same distance (small boxes) differ only by
    // rounding, so compare each (center, type) segment as a set and check
    // the GPU order is nondecreasing in distance.
    let slots = list.slots;
    let mut start = 0;
    for center in 0..positions.len() {
        for &width in sel {
            let segment = center * slots + start..center * slots + start + width;
            let entries = |idx: &[i32], del: &[f64]| {
                let mut e: Vec<(i32, [f64; 3])> = segment
                    .clone()
                    .map(|s| (idx[s], [del[3 * s], del[3 * s + 1], del[3 * s + 2]]))
                    .collect();
                e.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.partial_cmp(&b.1).unwrap()));
                e
            };
            let (gpu, cpu) = (entries(&got_index, &got_delta), entries(&index, &delta));
            for (g, c) in gpu.iter().zip(&cpu) {
                assert_eq!(g.0, c.0, "{label}: atom {center} neighbor set");
                let error = (0..3).map(|a| (g.1[a] - c.1[a]).abs()).fold(0.0, f64::max);
                assert!(error < 1e-11, "{label}: atom {center} delta error {error}");
            }
            let radii: Vec<f64> = segment
                .clone()
                .filter(|&s| got_index[s] >= 0)
                .map(|s| {
                    (0..3)
                        .map(|a| got_delta[3 * s + a].powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect();
            assert!(
                radii.windows(2).all(|w| w[0] <= w[1] + 1e-12),
                "{label}: atom {center} not sorted"
            );
            // The stored distance is the length of the delta; empty slots
            // hold infinity.
            let filled = radii.len();
            for (k, s) in segment.clone().enumerate() {
                let stored = got_dist[s];
                if k < filled {
                    assert!(
                        (stored - radii[k]).abs() <= 1e-12 * radii[k].max(1.0),
                        "{label}: atom {center} distance {stored} against {}",
                        radii[k]
                    );
                } else {
                    assert!(
                        got_index[s] < 0 && stored == f64::INFINITY,
                        "{label}: atom {center} has a hole or a distance in an empty slot"
                    );
                }
            }
            start += width;
        }
        start = 0;
    }
    let stats = list.stats(device).unwrap();
    assert!(
        (stats.min_distance - nearest).abs() < 1e-12,
        "{label}: min distance"
    );
    let truncated = counts
        .iter()
        .enumerate()
        .any(|(k, &c)| c as usize > sel[k % sel.len()]);
    assert_eq!(
        list.truncated(device).unwrap(),
        truncated,
        "{label}: truncation flag"
    );
}
fn random_frame(natoms: usize, lattice: [[f64; 3]; 3], seed: u64) -> (Vec<[f64; 3]>, Vec<i32>) {
    let f = values(natoms * 3, seed);
    let positions = (0..natoms)
        .map(|i| {
            // Fractions in (-0.5, 1.5): some atoms start outside the cell.
            let frac: [f64; 3] = std::array::from_fn(|a| 0.5 + f[3 * i + a]);
            std::array::from_fn(|k| (0..3).map(|a| frac[a] * lattice[a][k]).sum())
        })
        .collect();
    let types = (0..natoms).map(|i| (i % 3 == 0) as i32).collect();
    (positions, types)
}

#[test]
fn neighbor_list_matches_brute_force() {
    if device().is_none() {
        return;
    }
    let cubic = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    let (p, t) = random_frame(300, cubic, 700);
    check_neighbors("cubic", &p, &t, Cell::Periodic(cubic), 4.0, &[40, 80]);

    let triclinic = [[11.0, 0.0, 0.0], [3.0, 10.0, 0.0], [-2.0, 1.5, 9.5]];
    let (p, t) = random_frame(250, triclinic, 701);
    check_neighbors(
        "triclinic",
        &p,
        &t,
        Cell::Periodic(triclinic),
        4.5,
        &[60, 120],
    );

    // Box narrower than the cutoff in one direction: several images per pair.
    let slab = [[3.5, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    let (p, t) = random_frame(60, slab, 702);
    check_neighbors("small box", &p, &t, Cell::Periodic(slab), 5.0, &[80, 160]);

    let (p, t) = random_frame(200, cubic, 703);
    check_neighbors("open", &p, &t, Cell::Open, 4.0, &[60, 120]);

    // Tight sel: farthest neighbors are dropped, nearest kept, counts still full.
    let (p, t) = random_frame(300, cubic, 704);
    check_neighbors("truncated", &p, &t, Cell::Periodic(cubic), 4.0, &[5, 9]);
}

/// The scan steps through the cells and images of a stencil and takes the
/// cells along the last axis a run at a time. Boxes with one, two and several
/// cells along each axis, and open ones that end inside a stencil, against
/// the reference that knows of no cells.
#[test]
fn neighbor_scan_takes_the_cells_of_any_grid_in_runs() {
    if device().is_none() {
        return;
    }
    let boxes: [(&str, [[f64; 3]; 3], usize, f64); 6] = [
        // One cell along the last axis and two images of it either way:
        // every run is a cell.
        (
            "one cell along the last axis",
            [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 3.5]],
            60,
            5.0,
        ),
        // Two cells along every axis: a run of three offsets ends an image
        // and starts the next.
        (
            "two cells along every axis",
            [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 8.5]],
            150,
            4.0,
        ),
        // Five cells along the last axis: runs of three cells inside the
        // box, cut in two at its ends.
        (
            "five cells along the last axis",
            [[8.5, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 21.0]],
            250,
            4.0,
        ),
        // One cell and two images either way along the middle axis.
        (
            "one cell along the middle axis",
            [[9.0, 0.0, 0.0], [0.0, 3.5, 0.0], [0.0, 0.0, 13.0]],
            110,
            5.0,
        ),
        (
            "one cell along the first axis",
            [[3.5, 0.0, 0.0], [0.0, 13.0, 0.0], [0.0, 0.0, 9.0]],
            110,
            5.0,
        ),
        (
            "skewed, two cells along every axis",
            [[10.0, 0.0, 0.0], [2.0, 9.0, 0.0], [3.0, -2.5, 8.6]],
            200,
            4.2,
        ),
    ];
    for (k, (label, lattice, natoms, rcut)) in boxes.into_iter().enumerate() {
        let (p, t) = random_frame(natoms, lattice, 710 + k as u64);
        check_neighbors(label, &p, &t, Cell::Periodic(lattice), rcut, &[90, 180]);
    }
    // Open boxes: a stencil ends where the cells do. A slab of one cell
    // along the last axis, and a rod of many along it.
    let slab = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 1.9]];
    let (p, t) = random_frame(220, slab, 720);
    check_neighbors("open slab", &p, &t, Cell::Open, 4.0, &[60, 120]);
    let rod = [[2.0, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 20.0]];
    let (p, t) = random_frame(220, rod, 721);
    check_neighbors("open rod", &p, &t, Cell::Open, 4.0, &[60, 120]);
}

#[test]
fn neighbor_search_gives_a_fresh_list_for_every_frame() {
    let Some(device) = device() else { return };
    let (rcut, sel) = (4.0, [40usize, 80]);
    let cubic = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    // 392 cells against the 27 of the cubic box.
    let wide = [[31.0, 0.0, 0.0], [4.0, 29.0, 0.0], [-3.0, 2.0, 33.0]];
    // 1200 cells, as many as 300 atoms can get: the largest input.
    let sparse = [[40.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 48.0]];
    let (first, types) = random_frame(300, cubic, 800);
    let moved: Vec<[f64; 3]> = first
        .iter()
        .zip(values(900, 801).chunks(3))
        .map(|(p, d)| std::array::from_fn(|a| p[a] + 0.3 * d[a]))
        .collect();
    let (spread, _) = random_frame(300, wide, 802);
    let (thin, _) = random_frame(300, sparse, 804);
    let swapped: Vec<i32> = types.iter().map(|t| 1 - t).collect();
    let (fewer, fewer_types) = random_frame(120, cubic, 803);
    let frames: [(&str, &[[f64; 3]], &[i32], Cell); 8] = [
        ("first", &first, &types, Cell::Periodic(cubic)),
        ("moved", &moved, &types, Cell::Periodic(cubic)),
        ("larger cell", &spread, &types, Cell::Periodic(wide)),
        ("most cells", &thin, &types, Cell::Periodic(sparse)),
        ("other types", &first, &swapped, Cell::Periodic(cubic)),
        ("fewer atoms", &fewer, &fewer_types, Cell::Periodic(cubic)),
        ("open", &first, &types, Cell::Open),
        ("first again", &first, &types, Cell::Periodic(cubic)),
    ];
    let mut search = NeighborSearch::new(rcut, &sel).unwrap();
    assert!(search.list().is_none());
    for (label, positions, types, cell) in &frames {
        let list = search.run(device, positions, types, cell).unwrap();
        let label = format!("reused search, {label}");
        compare_list(&label, list, positions, types, cell, rcut, &sel);
    }
    // The serial path writes through the same buffers.
    let cell = Cell::Periodic(cubic);
    let list = search
        .run_with_capacity(device, &moved, &types, &cell, Some(0))
        .unwrap();
    compare_list(
        "reused search, serial",
        list,
        &moved,
        &types,
        &cell,
        rcut,
        &sel,
    );
    // A frame the search refuses leaves the last list as it was.
    assert!(search.run(device, &first, &types[..10], &cell).is_err());
    assert!(search.run(device, &first, &vec![2; 300], &cell).is_err());
    let mut bad = first.clone();
    bad[7][1] = f64::NAN;
    assert!(search.run(device, &bad, &types, &cell).is_err());
    let list = search.list().unwrap();
    compare_list("after refusals", list, &moved, &types, &cell, rcut, &sel);
    assert_eq!(search.into_list().unwrap().natoms, 300);
    assert!(NeighborSearch::new(0.0, &sel).is_err());
    assert!(NeighborSearch::new(f64::INFINITY, &sel).is_err());
    assert!(NeighborSearch::new(4.0, &[0, 0]).is_err());
}

/// What a list holds for its atoms, on the host.
struct ListRows {
    index: Vec<i32>,
    delta: Vec<f64>,
    dist: Vec<f64>,
    count: Vec<i32>,
    nearest: Vec<f64>,
}

fn list_rows(list: &NeighborList) -> ListRows {
    let device = device().unwrap();
    ListRows {
        index: device.download(&list.index).unwrap(),
        delta: device.download(&list.delta).unwrap(),
        dist: device.download(&list.dist).unwrap(),
        count: device.download(&list.count).unwrap(),
        nearest: device.download(&list.min_distance).unwrap(),
    }
}

/// Checks the rows of systems searched together against each system
/// searched alone, with its atoms in the order they have in the one list:
/// the same neighbors in the same slots, bit for bit.
fn compare_systems(
    label: &str,
    together: &ListRows,
    positions: &[[f64; 3]],
    types: &[i32],
    system: &[i32],
    cells: &[Cell],
    rcut: f64,
    sel: &[usize],
) {
    let device = device().unwrap();
    let (slots, ntypes) = (sel.iter().sum::<usize>(), sel.len());
    for (s, cell) in cells.iter().enumerate() {
        let mine: Vec<usize> = (0..positions.len())
            .filter(|&atom| system[atom] == s as i32)
            .collect();
        let own: Vec<[f64; 3]> = mine.iter().map(|&atom| positions[atom]).collect();
        let own_types: Vec<i32> = mine.iter().map(|&atom| types[atom]).collect();
        let list = NeighborList::build(device, &own, &own_types, cell, rcut, sel).unwrap();
        let rows = list_rows(&list);
        for (local, &atom) in mine.iter().enumerate() {
            let what = format!("{label}: system {s} atom {local}");
            for slot in 0..slots {
                let (here, there) = (atom * slots + slot, local * slots + slot);
                let expected = match rows.index[there] {
                    -1 => -1,
                    neighbor => mine[neighbor as usize] as i32,
                };
                assert_eq!(together.index[here], expected, "{what} slot {slot}");
                assert_eq!(
                    together.dist[here].to_bits(),
                    rows.dist[there].to_bits(),
                    "{what} slot {slot} distance"
                );
                assert_eq!(
                    together.delta[3 * here..3 * here + 3],
                    rows.delta[3 * there..3 * there + 3],
                    "{what} slot {slot} delta"
                );
            }
            assert_eq!(
                together.count[ntypes * atom..ntypes * (atom + 1)],
                rows.count[ntypes * local..ntypes * (local + 1)],
                "{what} counts"
            );
            assert_eq!(
                together.nearest[atom], rows.nearest[local],
                "{what} nearest"
            );
        }
    }
}

#[test]
fn systems_in_one_search_do_not_see_each_other() {
    let Some(device) = device() else { return };
    let (rcut, sel) = (4.0, [40usize, 80]);
    let cubic = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    let skewed = [[14.0, 0.0, 0.0], [3.0, 13.0, 0.0], [-2.0, 1.5, 15.0]];
    // Narrower than the cutoff: several images of each atom are neighbors.
    let narrow = [[3.5, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    // One axis far thinner still: its image offsets do not fit the packed
    // form of the block path, so these centers take the serial one while
    // those of the other systems do not.
    let thin = [[0.008, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    // Two open clusters of one cell each in the same place: the stencil of
    // either ends at its own cell, next to which the cells of the other
    // system are stored.
    let cluster = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let parts: Vec<(Vec<[f64; 3]>, Vec<i32>, Cell)> = [
        (150, cubic, 810, true),
        (90, skewed, 811, true),
        (60, cubic, 812, false),
        (12, narrow, 813, true),
        (2, thin, 814, true),
        (16, cluster, 816, false),
        (16, cluster, 817, false),
    ]
    .into_iter()
    .map(|(atoms, lattice, seed, periodic)| {
        let (positions, types) = random_frame(atoms, lattice, seed);
        let cell = if periodic {
            Cell::Periodic(lattice)
        } else {
            Cell::Open
        };
        (positions, types, cell)
    })
    .collect();
    let cells: Vec<Cell> = parts.iter().map(|part| part.2).collect();
    // All atoms in one list, in a shuffled order.
    let mut places: Vec<(usize, usize)> = parts
        .iter()
        .enumerate()
        .flat_map(|(s, part)| (0..part.0.len()).map(move |atom| (s, atom)))
        .collect();
    let keys = values(places.len(), 815);
    let mut shuffled: Vec<usize> = (0..places.len()).collect();
    shuffled.sort_by(|&a, &b| keys[a].partial_cmp(&keys[b]).unwrap());
    places = shuffled.iter().map(|&k| places[k]).collect();
    let mut positions: Vec<[f64; 3]> = places.iter().map(|&(s, a)| parts[s].0[a]).collect();
    let types: Vec<i32> = places.iter().map(|&(s, a)| parts[s].1[a]).collect();
    let system: Vec<i32> = places.iter().map(|&(s, _)| s as i32).collect();
    let natoms = positions.len();
    let members = |s: i32| -> Vec<usize> { (0..natoms).filter(|&a| system[a] == s).collect() };
    let agree = |label: &str, rows: &ListRows, positions: &[[f64; 3]]| {
        compare_systems(label, rows, positions, &types, &system, &cells, rcut, &sel)
    };

    let mut search = NeighborSearch::new(rcut, &sel).unwrap();
    let list = search
        .run_systems(device, &positions, &types, &system, &cells)
        .unwrap();
    assert_eq!(list.natoms, natoms);
    // The thin system has far more neighbors than slots.
    assert!(list.check(device).unwrap());
    let rows = list_rows(list);
    agree("block path", &rows, &positions);
    // The systems really are apart: atoms of the open one have neighbors,
    // though fewer than in the box it overlaps.
    let seen = |s: i32| -> i32 {
        let of = |atom: usize| rows.count[2 * atom] + rows.count[2 * atom + 1];
        members(s).into_iter().map(of).sum()
    };
    assert!(
        seen(2) > 0 && seen(2) < seen(0) / 4,
        "{} {}",
        seen(2),
        seen(0)
    );
    // Every center on the serial path gives the same list.
    let list = search
        .run_systems_with_capacity(device, &positions, &types, &system, &cells, Some(0))
        .unwrap();
    agree("serial path", &list_rows(list), &positions);

    // A cell so thin that the image offsets of its atom's neighbors do not
    // fit the packed form, searched with a buffer that would hold all of
    // them: only the mark of its system keeps that center off the block path.
    let thinner = [[0.006, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    let both: Vec<[f64; 3]> = parts[0]
        .0
        .iter()
        .copied()
        .chain([[0.001, 4.0, 5.0]])
        .collect();
    let both_types: Vec<i32> = parts[0].1.iter().copied().chain([1]).collect();
    let mut both_system = vec![0; 150];
    both_system.push(1);
    let both_cells = [cells[0], Cell::Periodic(thinner)];
    let list = search
        .run_systems_with_capacity(
            device,
            &both,
            &both_types,
            &both_system,
            &both_cells,
            Some(2400),
        )
        .unwrap();
    let rows = list_rows(list);
    let label = "images past the packed form";
    compare_systems(
        label,
        &rows,
        &both,
        &both_types,
        &both_system,
        &both_cells,
        rcut,
        &sel,
    );
    // The atom's own images within the cutoff: 666 on either side.
    assert_eq!(rows.count[2 * 150..], [0, 1332]);

    // Two atoms of the open system at one place: an error of that system,
    // marked at its two atoms only.
    let (a, b) = (members(2)[5], members(2)[17]);
    positions[b] = positions[a];
    let mut status = device.upload(&vec![-1i32; natoms]).unwrap();
    let list = search
        .run_systems_mirrored(device, &positions, &types, &system, &cells, &mut status)
        .unwrap();
    assert!(list.check(device).is_err());
    let rows = list_rows(list);
    let status = device.download(&status).unwrap();
    for (atom, bits) in status.iter().enumerate() {
        assert_eq!(
            bits & COINCIDENT != 0,
            atom == a || atom == b,
            "atom {atom}"
        );
    }
    agree("with a coincident pair", &rows, &positions);

    // What the search refuses.
    let mut refused = |system: &[i32], cells: &[Cell]| {
        search
            .run_systems(device, &positions, &types, system, cells)
            .is_err()
    };
    assert!(refused(&system[..natoms - 1], &cells), "a system per atom");
    assert!(refused(&[], &cells), "no systems named for several cells");
    let mut wrong = system.clone();
    wrong[3] = cells.len() as i32;
    assert!(refused(&wrong, &cells), "a system that does not exist");
    wrong[3] = -1;
    assert!(refused(&wrong, &cells), "a negative system");
    assert!(refused(&system, &[]), "no cells");
    let mut more = cells.clone();
    more.push(Cell::Open);
    assert!(refused(&system, &more), "a system without atoms");
    // One system may be named or not.
    let first = members(0);
    let own: Vec<[f64; 3]> = first.iter().map(|&atom| positions[atom]).collect();
    let own_types: Vec<i32> = first.iter().map(|&atom| types[atom]).collect();
    let named = search
        .run_systems(device, &own, &own_types, &vec![0; own.len()], &cells[..1])
        .unwrap();
    let named = list_rows(named);
    let unnamed = search
        .run_systems(device, &own, &own_types, &[], &cells[..1])
        .unwrap();
    let unnamed = list_rows(unnamed);
    assert_eq!(named.index, unnamed.index);
    let zeros = vec![0; own.len()];
    compare_systems(
        "one system",
        &named,
        &own,
        &own_types,
        &zeros,
        &cells[..1],
        rcut,
        &sel,
    );
}

/// Rows of two searches, bit for bit.
fn same_rows(label: &str, rows: &ListRows, expected: &ListRows) {
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(rows.index, expected.index, "{label}: neighbors");
    assert_eq!(bits(&rows.dist), bits(&expected.dist), "{label}: distances");
    assert_eq!(bits(&rows.delta), bits(&expected.delta), "{label}: deltas");
    assert_eq!(rows.count, expected.count, "{label}: counts");
    assert_eq!(
        bits(&rows.nearest),
        bits(&expected.nearest),
        "{label}: nearest"
    );
}

/// The warps of a center share the columns of its stencil and fill one
/// buffer in whatever order their timing gives; a slot follows from the
/// ranks alone, so every count of warps gives the list of one warp, bit for
/// bit, on either path, and the same status of every center.
#[test]
fn every_count_of_warps_gives_the_list_of_one() {
    let Some(device) = device() else { return };
    // Counts that share the columns evenly and not; 0 and 64 are taken as 1
    // and 16.
    let counts = [0, 2, 3, 4, 5, 8, 16, 64];
    let cubic = [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]];
    let skewed = [[11.0, 0.0, 0.0], [3.0, 10.0, 0.0], [-2.0, 1.5, 9.5]];
    let narrow = [[3.5, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    // 392 cells.
    let wide = [[31.0, 0.0, 0.0], [4.0, 29.0, 0.0], [-3.0, 2.0, 33.0]];
    type Frame = (
        &'static str,
        usize,
        [[f64; 3]; 3],
        bool,
        f64,
        [usize; 2],
        Option<usize>,
    );
    let frames: [Frame; 7] = [
        ("cubic", 300, cubic, true, 4.0, [40, 80], None),
        ("skewed", 250, skewed, true, 4.5, [60, 120], None),
        ("narrow", 60, narrow, true, 5.0, [80, 160], None),
        ("many cells", 300, wide, true, 4.0, [40, 80], None),
        ("truncated", 300, cubic, true, 4.0, [5, 9], None),
        ("open", 200, cubic, false, 4.0, [60, 120], None),
        // Room for seven candidates: the crowded centers take the serial
        // path, the others their blocks.
        (
            "open, both paths",
            200,
            cubic,
            false,
            4.0,
            [60, 120],
            Some(7),
        ),
    ];
    for (k, (label, natoms, lattice, periodic, rcut, sel, capacity)) in
        frames.into_iter().enumerate()
    {
        let (positions, types) = random_frame(natoms, lattice, 900 + k as u64);
        let cell = if periodic {
            Cell::Periodic(lattice)
        } else {
            Cell::Open
        };
        let rows = |warps: usize| {
            let mut search = NeighborSearch::new(rcut, &sel).unwrap();
            search.set_warps_per_center(warps);
            let list = search
                .run_with_capacity(device, &positions, &types, &cell, capacity)
                .unwrap();
            list_rows(list)
        };
        let one = rows(1);
        if capacity.is_some() {
            let crowd = |atom: usize| one.count[2 * atom] + one.count[2 * atom + 1];
            assert!(
                (0..natoms).any(|a| crowd(a) > 7),
                "{label}: no serial center"
            );
            assert!(
                (0..natoms).any(|a| crowd(a) < 4),
                "{label}: no center in a block"
            );
        }
        for warps in counts {
            same_rows(&format!("{label}, {warps} warps"), &rows(warps), &one);
        }
    }

    // Systems searched together: one crowded past the packed form of image
    // offsets (serial), a tight selection that truncates some centers and not
    // others, and a coincident pair.
    let (rcut, sel) = (4.0, [12usize, 24]);
    let thin = [[0.008, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];
    let cluster = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let (mut positions, mut types, mut system, mut cells) = (vec![], vec![], vec![], vec![]);
    let parts = [
        (150, cubic, true),
        (60, narrow, true),
        (2, thin, true),
        (16, cluster, false),
    ];
    for (s, (natoms, lattice, periodic)) in parts.into_iter().enumerate() {
        let (p, t) = random_frame(natoms, lattice, 920 + s as u64);
        positions.extend(p);
        types.extend(t);
        system.resize(system.len() + natoms, s as i32);
        cells.push(if periodic {
            Cell::Periodic(lattice)
        } else {
            Cell::Open
        });
    }
    // Coincident pairs: one in the open cluster, and five among the crowded
    // centers of the narrow box, whose candidates take more than one warp.
    let natoms = positions.len();
    let pairs: Vec<(usize, usize)> = (0..5)
        .map(|m| (150 + 2 * m, 151 + 2 * m))
        .chain([(natoms - 2, natoms - 1)])
        .collect();
    for &(a, b) in &pairs {
        positions[b] = positions[a];
    }
    let rows = |warps: usize| {
        let mut search = NeighborSearch::new(rcut, &sel).unwrap();
        search.set_warps_per_center(warps);
        let mut status = device.upload(&vec![-1i32; natoms]).unwrap();
        let list = search
            .run_systems_mirrored(device, &positions, &types, &system, &cells, &mut status)
            .unwrap();
        (list_rows(list), device.download(&status).unwrap())
    };
    let (one, status) = rows(1);
    let truncated: Vec<bool> = status.iter().map(|bits| bits & TRUNCATED != 0).collect();
    assert!(truncated[..150].contains(&true) && truncated[..150].contains(&false));
    for &(a, b) in &pairs {
        assert!(status[a] & status[b] & COINCIDENT != 0, "atoms {a} and {b}");
    }
    for warps in counts {
        let label = format!("systems, {warps} warps");
        let (rows, bits) = rows(warps);
        same_rows(&label, &rows, &one);
        assert_eq!(bits, status, "{label}: status");
    }

    // More types than a warp has lanes, and only the last eight, which other
    // warps count, truncated.
    let (positions, _) = random_frame(300, cubic, 930);
    let types: Vec<i32> = (0..300).map(|atom| atom % 40).collect();
    let sel: Vec<usize> = (0..40).map(|t| if t < 32 { 12 } else { 1 }).collect();
    let cells = [Cell::Periodic(cubic)];
    let rows = |warps: usize| {
        let mut search = NeighborSearch::new(4.0, &sel).unwrap();
        search.set_warps_per_center(warps);
        let mut status = device.upload(&vec![-1i32; 300]).unwrap();
        let list = search
            .run_systems_mirrored(device, &positions, &types, &[], &cells, &mut status)
            .unwrap();
        (list_rows(list), device.download(&status).unwrap())
    };
    let (one, status) = rows(1);
    let over = |atom: usize, t: usize| one.count[40 * atom + t] as usize > sel[t];
    for (atom, bits) in status.iter().enumerate() {
        assert!((0..32).all(|t| !over(atom, t)), "atom {atom}");
        let truncated = (32..40).any(|t| over(atom, t));
        assert_eq!(bits & TRUNCATED != 0, truncated, "atom {atom}");
    }
    assert!(status.iter().any(|bits| bits & TRUNCATED != 0));
    for warps in counts {
        let label = format!("forty types, {warps} warps");
        let (rows, bits) = rows(warps);
        same_rows(&label, &rows, &one);
        assert_eq!(bits, status, "{label}: status");
    }
}

#[test]
fn neighbor_status_is_mirrored_per_center() {
    let Some(device) = device() else { return };
    // Four atoms in a row 1 Å apart and one on its own, room for two
    // neighbors each: the inner two atoms have three within 2.5 Å.
    let mut positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ];
    let types = [0; 5];
    let mut search = NeighborSearch::new(2.5, &[2]).unwrap();
    // The mirror may be part of a larger buffer of the caller.
    let mut buffer = device.upload(&[-1i32; 9]).unwrap();
    let list = search
        .run_mirrored(
            device,
            &positions,
            &types,
            &Cell::Open,
            &mut buffer.slice_mut(2..7),
        )
        .unwrap();
    assert!(list.check(device).unwrap(), "truncation is reported");
    assert_eq!(
        device.download(&buffer).unwrap(),
        [-1, -1, 0, TRUNCATED, TRUNCATED, 0, 0, -1, -1]
    );
    // The last atom onto the first: both see an atom at no distance.
    positions[4] = positions[0];
    let list = search
        .run_mirrored(
            device,
            &positions,
            &types,
            &Cell::Open,
            &mut buffer.slice_mut(2..7),
        )
        .unwrap();
    assert!(list.check(device).is_err(), "coincident atoms are an error");
    let status = device.download(&buffer).unwrap();
    assert_eq!(status[2] & COINCIDENT, COINCIDENT);
    assert_eq!(status[6] & COINCIDENT, COINCIDENT);
    assert_eq!(status[3..6], [TRUNCATED, TRUNCATED, 0]);
    // Reading the bits: any coincidence is an error, else truncation.
    assert!(!NeighborList::status(0).unwrap());
    assert!(NeighborList::status(TRUNCATED).unwrap());
    assert!(NeighborList::status(COINCIDENT).is_err());
    assert!(NeighborList::status(COINCIDENT | TRUNCATED).is_err());
    // A mirror of another length is refused.
    assert!(search
        .run_mirrored(device, &positions, &types, &Cell::Open, &mut buffer)
        .is_err());
}

#[test]
fn neighbors_at_the_cutoff_survive_the_single_precision_scan() {
    if device().is_none() {
        return;
    }
    // Pairs a part in 1e9 inside and outside the cutoff, at coordinates
    // where single precision resolves no better than 1e-5 to 1e-2 Å: the
    // first pass of the search cannot tell them apart and has to hand all
    // of them to the pass in double precision.
    let rcut = 5.0;
    let pairs = |origin: [f64; 3], spacing: f64, count: usize, seed: u64| {
        let v = values(3 * count, seed);
        let mut positions = Vec::new();
        for pair in 0..count {
            let direction: [f64; 3] = std::array::from_fn(|a| v[3 * pair + a]);
            let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
            let sign = if pair % 2 == 0 { -1.0 } else { 1.0 };
            let length = rcut * (1.0 + sign * 1e-9);
            let first: [f64; 3] =
                std::array::from_fn(|k| origin[k] + f64::from(k == 0) * spacing * pair as f64);
            positions.push(first);
            positions.push(std::array::from_fn(|k| {
                first[k] + direction[k] / norm * length
            }));
        }
        let types = vec![0; positions.len()];
        (positions, types)
    };
    // Far from the origin in an open cell.
    let (positions, types) = pairs([3.0e5, -2.0e5, 1.0e5], 20.0, 40, 900);
    let label = "pairs at the cutoff, far away";
    check_neighbors(label, &positions, &types, Cell::Open, rcut, &[4]);
    // In a long periodic cell, some pairs across its faces.
    let long = [[400.0, 0.0, 0.0], [7.0, 31.0, 0.0], [0.0, -3.0, 29.0]];
    let (positions, types) = pairs([1.0, 2.0, 3.0], 20.0, 20, 901);
    let label = "pairs at the cutoff, periodic";
    check_neighbors(label, &positions, &types, Cell::Periodic(long), rcut, &[4]);

    // The same in a search over several systems, after a system at small
    // coordinates: each system gets the margin its own coordinates call for.
    let device = device().unwrap();
    let (far, _) = pairs([3.0e5, -2.0e5, 1.0e5], 20.0, 40, 900);
    let near = [[0.0, 0.0, 0.0], [1.0, 2.0, 2.0], [-1.5, 0.5, 3.0]];
    let cells = [Cell::Open, Cell::Open, Cell::Periodic(long)];
    let all: Vec<[f64; 3]> = near.iter().chain(&far).chain(&positions).copied().collect();
    let system: Vec<i32> = [(0, near.len()), (1, far.len()), (2, positions.len())]
        .iter()
        .flat_map(|&(s, count)| std::iter::repeat_n(s, count))
        .collect();
    let types = vec![0; all.len()];
    let mut search = NeighborSearch::new(rcut, &[4]).unwrap();
    let list = search
        .run_systems(device, &all, &types, &system, &cells)
        .unwrap();
    let rows = list_rows(list);
    let label = "pairs at the cutoff, several systems";
    compare_systems(label, &rows, &all, &types, &system, &cells, rcut, &[4]);
    // Half of the pairs are inside the cutoff, in each of the two systems.
    let neighbors = |s: i32| -> i32 {
        let atoms = (0..all.len()).filter(|&atom| system[atom] == s);
        atoms.map(|atom| rows.count[atom]).sum()
    };
    assert_eq!((neighbors(1), neighbors(2)), (40, 20));
}

#[test]
fn equidistant_neighbors_are_ranked_by_atom_then_delta() {
    if device().is_none() {
        return;
    }
    // A simple cubic lattice in exact coordinates: six neighbors at exactly
    // 2 Å and room for four. Which four are kept is decided by the atom
    // index alone.
    let lattice = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
    let positions: Vec<[f64; 3]> = (0..27)
        .map(|i| {
            [
                2.0 * (i % 3) as f64,
                2.0 * (i / 3 % 3) as f64,
                2.0 * (i / 9) as f64,
            ]
        })
        .collect();
    let types = vec![0; 27];
    check_neighbors(
        "cubic lattice",
        &positions,
        &types,
        Cell::Periodic(lattice),
        2.5,
        &[4],
    );
    // The same with types that no atom is told to have and no slot is for:
    // the list of a model whose slots are for neighbors of any type.
    check_neighbors(
        "cubic lattice, all told to be of the first of three types",
        &positions,
        &types,
        Cell::Periodic(lattice),
        2.5,
        &[4, 0, 0],
    );
    // Room for exactly the six: full, and nothing dropped.
    check_neighbors(
        "full shell",
        &positions,
        &types,
        Cell::Periodic(lattice),
        2.5,
        &[6],
    );
    // Two kinds of atoms in layers: ties within each type, and a type with
    // room for all its neighbors next to one without.
    let layered: Vec<i32> = (0..27).map(|i| (i / 9 % 2) as i32).collect();
    check_neighbors(
        "layered lattice",
        &positions,
        &layered,
        Cell::Periodic(lattice),
        2.5,
        &[3, 6],
    );
    // One atom in a 2 Å box: the six are images of the atom itself and are
    // told apart by their deltas. Twelve more at 2 sqrt(2) Å, room for ten.
    let single = [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let atom = [[0.5, 0.25, 1.0]];
    check_neighbors(
        "one atom and its images",
        &atom,
        &[0],
        Cell::Periodic(single),
        2.5,
        &[4],
    );
    check_neighbors(
        "two shells of images",
        &atom,
        &[0],
        Cell::Periodic(single),
        3.0,
        &[10],
    );
}

/// Packs CPU layers into a flat parameter vector and their training layout.
fn training_layout(layers: &[CpuLayer]) -> (Vec<f64>, Vec<omnimd_gpu::TrainLayer>) {
    let mut theta = Vec::new();
    let mut layout = Vec::new();
    for layer in layers {
        let weights = theta.len();
        theta.extend_from_slice(&layer.weights);
        let bias = theta.len();
        theta.extend_from_slice(&layer.bias);
        let timestep = layer.timestep.as_ref().map(|t| {
            let offset = theta.len();
            theta.extend_from_slice(t);
            offset
        });
        layout.push(omnimd_gpu::TrainLayer {
            input: layer.input,
            output: layer.output,
            activation: layer.activation,
            residual: layer.residual,
            weights,
            bias,
            timestep,
        });
    }
    (theta, layout)
}

#[test]
fn training_network_gradients_match_finite_differences() {
    let Some(device) = device() else { return };
    let layers = [
        CpuLayer::random(3, 6, Activation::Tanh, true, false, 1400),
        CpuLayer::random(6, 6, Activation::Softplus, true, true, 1410),
        CpuLayer::random(6, 4, Activation::Sigmoid, false, false, 1420),
        CpuLayer::random(4, 2, Activation::Tanh, false, true, 1430),
        CpuLayer::random(2, 1, Activation::Linear, false, false, 1440),
    ];
    let (theta, layout) = training_layout(&layers);
    let network = omnimd_gpu::TrainNetwork::<f64>::new(device, layout.clone()).unwrap();
    assert_eq!((network.input(), network.output()), (3, 1));
    let rows = 9;
    let (x, xdot) = (values(rows * 3, 1450), values(rows * 3, 1451));
    // Phi = sum_r (wy_r y_r + wd_r ydot_r): depends on values and tangents.
    let (wy, wd) = (values(rows, 1452), values(rows, 1453));
    let phi = |theta: &[f64], x: &[f64], xdot: &[f64]| -> f64 {
        let tape = network
            .forward(
                device,
                &device.upload(theta).unwrap(),
                &device.upload(x).unwrap(),
                &device.upload(xdot).unwrap(),
                rows,
            )
            .unwrap();
        let y = device.download(tape.output()).unwrap();
        let ydot = device.download(tape.tangent()).unwrap();
        (0..rows).map(|r| wy[r] * y[r] + wd[r] * ydot[r]).sum()
    };

    // The forward values agree with the CPU chain, and the tangent with its
    // directional finite difference.
    let theta_d = device.upload(&theta).unwrap();
    let (xd, xdotd) = (device.upload(&x).unwrap(), device.upload(&xdot).unwrap());
    let tape = network
        .forward(device, &theta_d, &xd, &xdotd, rows)
        .unwrap();
    assert!(
        max_error(
            device.download(tape.output()).unwrap(),
            &cpu_chain(&layers, &x, rows)
        ) < 1e-13
    );
    let h = 1e-6;
    let moved = |s: f64| -> Vec<f64> { x.iter().zip(&xdot).map(|(a, b)| a + s * b).collect() };
    let directional: Vec<f64> = cpu_chain(&layers, &moved(h), rows)
        .iter()
        .zip(&cpu_chain(&layers, &moved(-h), rows))
        .map(|(p, m)| (p - m) / (2.0 * h))
        .collect();
    assert!(max_error(device.download(tape.tangent()).unwrap(), &directional) < 1e-8);

    // Reverse pass: parameter gradient and input adjoints.
    let mut gradient = device.zeros::<f64>(theta.len()).unwrap();
    let (mut xbar, mut xdbar) = (
        device.zeros::<f64>(rows * 3).unwrap(),
        device.zeros::<f64>(rows * 3).unwrap(),
    );
    let ones = device.upload(&vec![1.0f64; rows]).unwrap();
    network
        .backward_to_input(
            device,
            &theta_d,
            &mut gradient,
            true,
            &tape,
            &xd,
            &xdotd,
            &device.upload(&wy).unwrap(),
            &device.upload(&wd).unwrap(),
            &ones,
            &mut xbar,
            &mut xdbar,
        )
        .unwrap();
    let central = |f: &dyn Fn(f64) -> f64| (f(h) - f(-h)) / (2.0 * h);
    let analytic = device.download(&gradient).unwrap();
    for k in 0..theta.len() {
        let numeric = central(&|s| {
            let mut t = theta.clone();
            t[k] += s;
            phi(&t, &x, &xdot)
        });
        assert!(
            (analytic[k] - numeric).abs() < 1e-7 * numeric.abs().max(1.0),
            "parameter {k}: {} vs {numeric}",
            analytic[k]
        );
    }
    let (got_x, got_xdot) = (
        device.download(&xbar).unwrap(),
        device.download(&xdbar).unwrap(),
    );
    for k in 0..rows * 3 {
        let numeric = central(&|s| {
            let mut moved = x.clone();
            moved[k] += s;
            phi(&theta, &moved, &xdot)
        });
        assert!(
            (got_x[k] - numeric).abs() < 1e-7 * numeric.abs().max(1.0),
            "x {k}"
        );
        let numeric = central(&|s| {
            let mut moved = xdot.clone();
            moved[k] += s;
            phi(&theta, &x, &moved)
        });
        assert!(
            (got_xdot[k] - numeric).abs() < 1e-7 * numeric.abs().max(1.0),
            "xdot {k}"
        );
    }

    // Without input adjoints the parameter gradient is the same, and it
    // accumulates into what the buffer already holds.
    network
        .backward(
            device,
            &theta_d,
            &mut gradient,
            &tape,
            &xd,
            &xdotd,
            &device.upload(&wy).unwrap(),
            &device.upload(&wd).unwrap(),
            &ones,
        )
        .unwrap();
    let doubled: Vec<f64> = analytic.iter().map(|g| 2.0 * g).collect();
    assert!(max_error(device.download(&gradient).unwrap(), &doubled) < 1e-12);

    // Layers that do not chain are rejected.
    let mut broken = layout;
    broken[1].input = 5;
    assert!(omnimd_gpu::TrainNetwork::<f64>::new(device, broken).is_err());
}

/// A set of same-shaped networks against its networks evaluated one by one:
/// outputs, tangents, parameter gradient and input adjoints, for inputs
/// `x[rows][input]` with tangents `xdot`.
fn compare_training_set<T: omnimd_gpu::Scalar>(
    device: &Device,
    theta: &[f64],
    layouts: &[Vec<omnimd_gpu::TrainLayer>],
    x: &[f64],
    xdot: &[f64],
    blocks: &[(usize, usize, usize)],
    tolerance: f64,
) {
    let cast = |values: &[f64]| -> Vec<T> { values.iter().map(|&v| T::from_f64(v)).collect() };
    let widen = |values: Vec<T>| -> Vec<f64> { values.into_iter().map(T::to_f64).collect() };
    let (input, width) = (layouts[0][0].input, layouts[0].last().unwrap().output);
    let rows = x.len() / input;
    let (ybar, ydotbar) = (values(rows * width, 2501), values(rows * width, 2502));
    let theta_d = device.upload(&cast(theta)).unwrap();
    let ones = device.upload(&vec![T::ONE; rows]).unwrap();
    let mut ids = vec![0i32; rows];
    let (mut expected, mut expected_tangent) = (vec![0.0; rows * width], vec![0.0; rows * width]);
    let (mut expected_xbar, mut expected_xdbar) =
        (vec![0.0; rows * input], vec![0.0; rows * input]);
    let mut reference = device.zeros::<T>(theta.len()).unwrap();
    for &(net, first, count) in blocks {
        ids[first..first + count].fill(net as i32);
        let network = omnimd_gpu::TrainNetwork::<T>::new(device, layouts[net].clone()).unwrap();
        let (inputs, outputs) = (
            first * input..(first + count) * input,
            first * width..(first + count) * width,
        );
        let block = device.upload(&cast(&x[inputs.clone()])).unwrap();
        let block_dot = device.upload(&cast(&xdot[inputs.clone()])).unwrap();
        let tape = network
            .forward(device, &theta_d, &block, &block_dot, count)
            .unwrap();
        expected[outputs.clone()].copy_from_slice(&widen(device.download(tape.output()).unwrap()));
        expected_tangent[outputs.clone()]
            .copy_from_slice(&widen(device.download(tape.tangent()).unwrap()));
        let (mut xbar, mut xdbar) = (
            device.zeros::<T>(count * input).unwrap(),
            device.zeros::<T>(count * input).unwrap(),
        );
        network
            .backward_to_input(
                device,
                &theta_d,
                &mut reference,
                true,
                &tape,
                &block,
                &block_dot,
                &device.upload(&cast(&ybar[outputs.clone()])).unwrap(),
                &device.upload(&cast(&ydotbar[outputs])).unwrap(),
                &ones,
                &mut xbar,
                &mut xdbar,
            )
            .unwrap();
        expected_xbar[inputs.clone()].copy_from_slice(&widen(device.download(&xbar).unwrap()));
        expected_xdbar[inputs].copy_from_slice(&widen(device.download(&xdbar).unwrap()));
    }
    let reference = widen(device.download(&reference).unwrap());
    let largest = reference.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    assert!(largest > 0.1, "the gradient should not vanish");

    let set = omnimd_gpu::TrainSet::<T>::new(device, layouts.to_vec()).unwrap();
    assert_eq!((set.input(), set.output()), (input, width));
    let (xd, xdotd, idsd) = (
        device.upload(&cast(x)).unwrap(),
        device.upload(&cast(xdot)).unwrap(),
        device.upload(&ids).unwrap(),
    );
    let tape = set
        .forward_with_tangent(device, &theta_d, &xd, &xdotd, &idsd, rows)
        .unwrap();
    let close = |name: &str, got: Vec<T>, expected: &[f64], scale: f64| {
        let error = max_error(widen(got), expected);
        assert!(error < tolerance * scale, "set {name} differs by {error}");
    };
    close(
        "outputs",
        device.download(tape.output()).unwrap(),
        &expected,
        1.0,
    );
    close(
        "tangents",
        device.download(tape.tangent()).unwrap(),
        &expected_tangent,
        1.0,
    );
    let (ybar_d, ydotbar_d) = (
        device.upload(&cast(&ybar)).unwrap(),
        device.upload(&cast(&ydotbar)).unwrap(),
    );
    let mut gradient = device.zeros::<T>(theta.len()).unwrap();
    let (mut xbar, mut xdbar) = (
        device.zeros::<T>(rows * input).unwrap(),
        device.zeros::<T>(rows * input).unwrap(),
    );
    for pass in 1..=2 {
        // The gradient accumulates: a second pass doubles it.
        set.backward_to_input(
            device,
            &theta_d,
            &mut gradient,
            true,
            &tape,
            &idsd,
            &ybar_d,
            &ydotbar_d,
            blocks,
            &mut xbar,
            &mut xdbar,
        )
        .unwrap();
        let scaled: Vec<f64> = reference.iter().map(|g| g * f64::from(pass)).collect();
        close(
            "gradient",
            device.download(&gradient).unwrap(),
            &scaled,
            1.0 + largest,
        );
        close(
            "input adjoints",
            device.download(&xbar).unwrap(),
            &expected_xbar,
            1.0,
        );
        close(
            "input tangent adjoints",
            device.download(&xdbar).unwrap(),
            &expected_xdbar,
            1.0,
        );
    }
    // Without `parameters` only the input adjoints are produced, and
    // `backward` alone gives the same gradient.
    set.backward_to_input(
        device,
        &theta_d,
        &mut gradient,
        false,
        &tape,
        &idsd,
        &ybar_d,
        &ydotbar_d,
        blocks,
        &mut xbar,
        &mut xdbar,
    )
    .unwrap();
    let doubled: Vec<f64> = reference.iter().map(|g| 2.0 * g).collect();
    close(
        "untouched gradient",
        device.download(&gradient).unwrap(),
        &doubled,
        1.0 + largest,
    );
    let mut alone = device.zeros::<T>(theta.len()).unwrap();
    set.backward(
        device, &theta_d, &mut alone, &tape, &idsd, &ybar_d, &ydotbar_d, blocks,
    )
    .unwrap();
    close(
        "gradient alone",
        device.download(&alone).unwrap(),
        &reference,
        1.0 + largest,
    );
    // Blocks outside the rows are refused.
    let mut bad = blocks.to_vec();
    bad[0].2 += rows;
    assert!(set
        .backward(device, &theta_d, &mut alone, &tape, &idsd, &ybar_d, &ydotbar_d, &bad)
        .is_err());
    // So is a gradient buffer that does not reach the last parameter.
    let mut short = device.zeros::<T>(theta.len() - 1).unwrap();
    assert!(set
        .backward(device, &theta_d, &mut short, &tape, &idsd, &ybar_d, &ydotbar_d, blocks)
        .is_err());
}

/// Lays `count` networks of the shape `shapes(seed)` out back to back.
fn set_layout(
    count: u64,
    shapes: impl Fn(u64) -> Vec<CpuLayer>,
) -> (Vec<f64>, Vec<Vec<omnimd_gpu::TrainLayer>>) {
    let (mut theta, mut layouts) = (Vec::new(), Vec::new());
    for k in 0..count {
        let (part, mut layout) = training_layout(&shapes(2000 + 100 * k));
        for layer in &mut layout {
            layer.weights += theta.len();
            layer.bias += theta.len();
            layer.timestep = layer.timestep.map(|t| t + theta.len());
        }
        theta.extend(part);
        layouts.push(layout);
    }
    (theta, layouts)
}

#[test]
fn training_set_matches_its_networks_one_by_one() {
    let Some(device) = device() else { return };
    // Blocks of 13, 3 and 21 rows (kernel blocks hold eight) in the network
    // order 2, 0, 1.
    let blocks = [(2, 0, 13), (0, 13, 3), (1, 16, 21)];
    let rows = 37;

    // One input, as the embedding nets: both residual kinds, timesteps and
    // three activations.
    let (theta, layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(1, 6, Activation::Tanh, false, false, seed),
            CpuLayer::random(6, 12, Activation::Tanh, true, true, seed + 10),
            CpuLayer::random(12, 12, Activation::Softplus, true, true, seed + 20),
            CpuLayer::random(12, 5, Activation::Sigmoid, false, false, seed + 30),
        ]
    });
    let (x, xdot) = (values(rows, 2500), values(rows, 2503));
    compare_training_set::<f64>(device, &theta, &layouts, &x, &xdot, &blocks, 1e-12);
    compare_training_set::<f32>(device, &theta, &layouts, &x, &xdot, &blocks, 2e-5);
    // `forward` is the forward pass with unit tangents.
    let set = omnimd_gpu::TrainSet::<f64>::new(device, layouts.clone()).unwrap();
    let theta_d = device.upload(&theta).unwrap();
    let ids: Vec<i32> = (0..rows as i32).map(|r| r % 3).collect();
    let (xd, idsd) = (device.upload(&x).unwrap(), device.upload(&ids).unwrap());
    let unit = set.forward(device, &theta_d, &xd, &idsd, rows).unwrap();
    let ones = device.upload(&vec![1.0f64; rows]).unwrap();
    let explicit = set
        .forward_with_tangent(device, &theta_d, &xd, &ones, &idsd, rows)
        .unwrap();
    assert_eq!(
        device.download(unit.tangent()).unwrap(),
        device.download(explicit.tangent()).unwrap()
    );

    // Several inputs and one linear output, as the fitting nets, with a
    // residual first layer.
    let (theta, layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(7, 7, Activation::Tanh, true, false, seed),
            CpuLayer::random(7, 6, Activation::Tanh, false, false, seed + 10),
            CpuLayer::random(6, 6, Activation::Tanh, true, true, seed + 20),
            CpuLayer::random(6, 1, Activation::Linear, false, false, seed + 30),
        ]
    });
    let (x, xdot) = (values(rows * 7, 2510), values(rows * 7, 2511));
    compare_training_set::<f64>(device, &theta, &layouts, &x, &xdot, &blocks, 1e-12);
    compare_training_set::<f32>(device, &theta, &layouts, &x, &xdot, &blocks, 2e-5);

    // A layer wider than a warp can serve: these rows get a whole thread
    // block each.
    let (wide_theta, wide_layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(140, 9, Activation::Tanh, false, false, seed),
            CpuLayer::random(9, 9, Activation::Tanh, true, true, seed + 10),
            CpuLayer::random(9, 1, Activation::Linear, false, false, seed + 20),
        ]
    });
    let (wide_x, wide_xdot) = (values(rows * 140, 2520), values(rows * 140, 2521));
    for (theta, layouts, x, xdot) in [(&wide_theta, &wide_layouts, &wide_x, &wide_xdot)] {
        compare_training_set::<f64>(device, theta, layouts, x, xdot, &blocks, 1e-11);
        compare_training_set::<f32>(device, theta, layouts, x, xdot, &blocks, 1e-4);
    }

    // Layers larger than one piece of the gradient kernel (16 inputs by 64
    // outputs, four outputs per thread): the widths of the se_e2_a embedding
    // nets, with a last piece of 36 outputs and of 3 inputs and the constant.
    let (tiled_theta, tiled_layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(1, 25, Activation::Tanh, false, false, seed),
            CpuLayer::random(25, 50, Activation::Tanh, true, true, seed + 10),
            CpuLayer::random(50, 100, Activation::Tanh, true, false, seed + 20),
        ]
    });
    let (x, xdot) = (values(rows, 2530), values(rows, 2531));
    compare_training_set::<f64>(
        device,
        &tiled_theta,
        &tiled_layouts,
        &x,
        &xdot,
        &blocks,
        1e-11,
    );
    compare_training_set::<f32>(
        device,
        &tiled_theta,
        &tiled_layouts,
        &x,
        &xdot,
        &blocks,
        1e-4,
    );
    // More rows of one network than a piece of the gradient kernel holds
    // (128): the sums of its pieces meet in the gradient.
    let long = [(1, 0, 290), (0, 290, 10)];
    let (x, xdot) = (values(300, 2550), values(300, 2551));
    compare_training_set::<f64>(
        device,
        &tiled_theta,
        &tiled_layouts,
        &x,
        &xdot,
        &long,
        1e-11,
    );
    compare_training_set::<f32>(device, &tiled_theta, &tiled_layouts, &x, &xdot, &long, 1e-4);
    // The same with a whole thread block per row, timesteps wider than one
    // warp, and output counts that end inside every position of a thread's
    // four outputs (70, 140, 37, 1).
    let (tiled_theta, tiled_layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(20, 70, Activation::Tanh, false, false, seed),
            CpuLayer::random(70, 140, Activation::Tanh, true, true, seed + 10),
            CpuLayer::random(140, 37, Activation::Tanh, false, false, seed + 20),
            CpuLayer::random(37, 1, Activation::Linear, false, false, seed + 30),
        ]
    });
    let (x, xdot) = (values(rows * 20, 2540), values(rows * 20, 2541));
    compare_training_set::<f64>(
        device,
        &tiled_theta,
        &tiled_layouts,
        &x,
        &xdot,
        &blocks,
        1e-11,
    );
    compare_training_set::<f32>(
        device,
        &tiled_theta,
        &tiled_layouts,
        &x,
        &xdot,
        &blocks,
        1e-4,
    );

    // As many inputs as a piece holds, like the 1600 of an se_e2_a fitting
    // net: the bias, the row after the inputs, is a piece of its own.
    let (edge_theta, edge_layouts) = set_layout(3, |seed| {
        vec![
            CpuLayer::random(64, 9, Activation::Tanh, false, false, seed),
            CpuLayer::random(9, 1, Activation::Linear, false, false, seed + 10),
        ]
    });
    let (x, xdot) = (values(rows * 64, 2560), values(rows * 64, 2561));
    compare_training_set::<f64>(
        device,
        &edge_theta,
        &edge_layouts,
        &x,
        &xdot,
        &blocks,
        1e-11,
    );
    compare_training_set::<f32>(device, &edge_theta, &edge_layouts, &x, &xdot, &blocks, 1e-4);

    // Refused: no network, different shapes, a bias away from its weights.
    let new = |networks: Vec<Vec<omnimd_gpu::TrainLayer>>| {
        omnimd_gpu::TrainSet::<f64>::new(device, networks)
    };
    let layout = layouts[0].clone();
    assert!(new(vec![]).is_err());
    let mut other = layout.clone();
    other[2].residual = false;
    assert!(new(vec![layout.clone(), other]).is_err());
    let mut apart = layout.clone();
    apart[1].bias += 1;
    assert!(new(vec![apart]).is_err());
    let mut unchained = layout.clone();
    unchained[1].input = 5;
    assert!(new(vec![unchained]).is_err());
    assert!(new(vec![layout]).is_ok());
}

#[test]
fn sibling_handles_work_at_the_same_time() {
    let Some(device) = device() else { return };
    // Three threads, each with a handle of its own on the same context,
    // multiply their own matrices while the others do.
    let handles: Vec<Device> = (0..3).map(|_| device.sibling().unwrap()).collect();
    assert_eq!(handles[0].name(), device.name());
    std::thread::scope(|scope| {
        for (index, handle) in handles.into_iter().enumerate() {
            scope.spawn(move || {
                let shape = MatmulShape {
                    m: 40 + index,
                    k: 30,
                    n: 20,
                };
                for round in 0..25 {
                    let seed = 3000 + 100 * index as u64 + round;
                    let (a, b) = (
                        values(shape.m * shape.k, seed),
                        values(shape.k * shape.n, seed + 50),
                    );
                    let mut c = handle.zeros::<f64>(shape.m * shape.n).unwrap();
                    handle
                        .matmul(
                            &handle.upload(&a).unwrap(),
                            &handle.upload(&b).unwrap(),
                            &mut c,
                            shape,
                            false,
                        )
                        .unwrap();
                    let expected = matmul_cpu(&a, &b, shape.m, shape.k, shape.n);
                    assert!(max_error(handle.download(&c).unwrap(), &expected) < 1e-12);
                }
            });
        }
    });
}
