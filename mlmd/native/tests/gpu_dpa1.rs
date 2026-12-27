//! DPA-1 without attention layers on the omnimd-gpu runtime: against
//! DeePMD-kit's own numbers, against the CPU reference, and what happens to
//! a frame in which an atom has more neighbors than `sel`: the CPU refuses
//! it, the GPU keeps the nearest and reports it. Skips without a CUDA driver
//! unless OMNIMD_REQUIRE_GPU=1; the first tests need none.
#![cfg(feature = "gpu")]
mod common;
use common::{compare, device, frame, layer, model, FLOAT64, TYPES};
use omnimd_gpu::{Device, Scalar};
use omnimd_ml_contract::{Committee, Evaluation, Frame, Potential, Units};
use omnimd_native::{
    dpa1::{Dpa1Descriptor, Dpa1Model},
    gpu_model::{committee_mismatch, open, GpuOptions, GpuPotential},
    gpu_train::GpuTrainer,
    Activation, Layer, Model, NativePotential, Network, Normalization, Residual,
};
use std::sync::Arc;

/// The bar of float32 networks, and that of float64 ones as tables.
const FLOAT32: (f64, f64) = (1e-6, 1e-4);
const TABLES: (f64, f64) = (1e-11, 1e-9);

const TRICLINIC: [[f64; 3]; 3] = [[9.0, 0.0, 0.0], [1.5, 8.5, 0.0], [-1.0, 0.8, 9.2]];
const CUBIC: [[f64; 3]; 3] = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];
/// Narrower than the cutoffs here: neighbors include several images.
const SMALL: [[f64; 3]; 3] = [[4.2, 0.0, 0.0], [0.0, 4.2, 0.0], [0.0, 0.0, 4.2]];

#[derive(Clone, Copy)]
struct Shape {
    ntypes: usize,
    sel: usize,
    rcut: f64,
    width: usize,
    axis: usize,
    one_side: bool,
    /// How the first layers of both nets hand on their inputs, the constant
    /// ones among them. `None` is the usual case, without a layer more.
    first: Residual,
}

const USUAL: Shape = Shape {
    ntypes: 3,
    sel: 120,
    rcut: 4.5,
    width: 40,
    axis: 4,
    one_side: false,
    first: Residual::None,
};

/// A model of random shared nets, folded. The widths of the environment
/// entries differ from type to type.
fn mixed(shape: Shape, seed: u64) -> Model {
    const TEBD: usize = 4;
    let tanh = Activation::Tanh;
    let Shape { width, axis, .. } = shape;
    // The layer in front of the others, if any, and what it gives them.
    let lead = |inputs: usize, seed: u64| -> (Vec<Layer>, usize) {
        let outputs = match shape.first {
            Residual::None => return (Vec::new(), inputs),
            Residual::Concat2 => 2 * inputs,
            _ => inputs,
        };
        let first = layer(inputs, outputs, tanh, shape.first, false, seed);
        (vec![first], outputs)
    };
    let sides = if shape.one_side { 1 } else { 2 };
    let (mut embedding, inputs) = lead(1 + TEBD * sides, seed + 100);
    embedding.extend([
        layer(inputs, width / 2, tanh, Residual::None, false, seed + 200),
        layer(width / 2, width, tanh, Residual::Concat2, false, seed + 300),
        layer(width, width, tanh, Residual::Identity, true, seed + 400),
    ]);
    let (mut fitting, inputs) = lead(width * axis + TEBD, seed + 500);
    fitting.extend([
        layer(inputs, 20, tanh, Residual::None, false, seed + 600),
        layer(20, 20, tanh, Residual::Identity, true, seed + 700),
        layer(20, 1, Activation::Linear, Residual::None, false, seed + 800),
    ]);
    let shared = Dpa1Model {
        format: "omnimd-native-dpa1".into(),
        version: 1,
        precision: "float64".into(),
        units: Units::EvAngstrom,
        type_map: TYPES[..shape.ntypes]
            .iter()
            .map(|t| t.to_string())
            .collect(),
        descriptor: Dpa1Descriptor {
            kind: "dpa1".into(),
            attn_layer: 0,
            tebd_input_mode: "concat".into(),
            rcut: shape.rcut,
            rcut_smth: 0.5,
            sel: vec![shape.sel],
            axis_neuron: axis,
            normalization: (0..shape.ntypes)
                .map(|t| {
                    let angular = 0.15 + 0.04 * t as f64;
                    Normalization {
                        mean: [0.0; 4],
                        std: [0.35 - 0.05 * t as f64, angular, angular, angular],
                    }
                })
                .collect(),
            type_one_side: shape.one_side,
            concat_output_tebd: true,
            use_tebd_bias: true,
            type_embedding: Network {
                layers: vec![layer(
                    shape.ntypes,
                    TEBD,
                    Activation::Linear,
                    Residual::None,
                    false,
                    seed,
                )],
            },
            embedding: Network { layers: embedding },
        },
        fitting: Network { layers: fitting },
        atom_energy_bias: (0..shape.ntypes).map(|t| -3.0 - t as f64).collect(),
    };
    shared.folded().unwrap()
}

/// The numbers of neighbors of every atom within the cutoff: of any type,
/// and of the type it has most of.
fn neighbors(model: &Model, frame: &Frame) -> Vec<(usize, usize)> {
    let images: Vec<[f64; 3]> = match frame.cell {
        None => vec![[0.0; 3]],
        Some(cell) => (0..343)
            .map(|k| [k / 49, k / 7 % 7, k % 7].map(|n| n as f64 - 3.0))
            .map(|n| std::array::from_fn(|c| (0..3).map(|a| n[a] * cell[a][c]).sum()))
            .collect(),
    };
    let rcut = model.descriptor.rcut;
    frame
        .positions
        .iter()
        .map(|center| {
            let mut of_type = vec![0; model.type_map.len()];
            for (other, kind) in frame.positions.iter().zip(&frame.species) {
                let t = model.type_map.iter().position(|name| name == kind).unwrap();
                of_type[t] += images
                    .iter()
                    .filter(|image| {
                        let square: f64 = (0..3)
                            .map(|a| (other[a] + image[a] - center[a]).powi(2))
                            .sum();
                        square > 1e-12 && square < rcut * rcut
                    })
                    .count();
            }
            (of_type.iter().sum(), *of_type.iter().max().unwrap())
        })
        .collect()
}

fn most(model: &Model, frame: &Frame) -> usize {
    neighbors(model, frame).iter().map(|n| n.0).max().unwrap()
}

/// The model with `sel` slots.
fn with_sel(mut model: Model, sel: usize) -> Model {
    model.descriptor.sel = vec![sel];
    model
}

fn on_cpu(model: &Model, frame: &Frame) -> Evaluation {
    NativePotential::new(model.clone())
        .unwrap()
        .eval(frame)
        .unwrap()
}

fn fixture(name: &str) -> String {
    let path = format!("{}/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path).unwrap()
}

/// The folded model of a file of `fixtures/`.
fn folded(name: &str) -> Model {
    NativePotential::from_json(&fixture(name))
        .unwrap()
        .model()
        .clone()
}

const TIGHT: &str = "dpa1-tight-model.native.json";

#[derive(serde::Deserialize)]
struct Case {
    model: String,
    frame: Frame,
    energy: f64,
    forces: Vec<[f64; 3]>,
    virial: [[f64; 3]; 3],
}

/// DeePMD-kit 3.1.3's evaluations of the fixtures.
fn cases() -> Vec<(String, Frame, Evaluation)> {
    #[derive(serde::Deserialize)]
    struct Reference {
        cases: Vec<Case>,
    }
    let read: Reference = serde_json::from_str(&fixture("dpa1-deepmd-reference.json")).unwrap();
    read.cases
        .into_iter()
        .map(|case| {
            let evaluation = Evaluation {
                energy: case.energy,
                forces: case.forces,
                virial: case.virial,
                units: Units::EvAngstrom,
            };
            (case.model, case.frame, evaluation)
        })
        .collect()
}

/// The two cases of the tight model: with a cell, where every center has
/// more neighbors than slots, and without, where some have.
fn cut_cases() -> [(Frame, Evaluation); 2] {
    let model = folded(TIGHT);
    let sel = model.descriptor.sel[0];
    let cut: Vec<_> = cases()
        .into_iter()
        .filter(|(name, ..)| name == TIGHT)
        .map(|(_, frame, evaluation)| (frame, evaluation))
        .collect();
    let [all, some]: [_; 2] = cut.try_into().ok().unwrap();
    let over = |frame: &Frame| {
        let counts = neighbors(&model, frame);
        counts.iter().filter(|n| n.0 > sel).count()
    };
    assert_eq!(over(&all.0), all.0.positions.len());
    assert!((1..some.0.positions.len()).contains(&over(&some.0)));
    [all, some]
}

// Without a card.

#[test]
fn a_committee_is_of_models_with_the_same_slots_for_any_type() {
    let a = mixed(USUAL, 1);
    let b = mixed(USUAL, 2);
    assert_eq!(committee_mismatch(&[&a, &b]), None);
    let fewer = with_sel(b, 119);
    assert_eq!(
        committee_mismatch(&[&a, &fewer]).unwrap(),
        "model 1 differs from the first in its sel"
    );
    // The same nets and cutoffs around slots by type.
    let by_type = model(3, vec![40, 40, 40], 4.5, 3);
    for pair in [[&a, &by_type], [&by_type, &a]] {
        assert_eq!(
            committee_mismatch(&pair).unwrap(),
            "model 1 differs from the first in its descriptor"
        );
    }
}

// On a card.

/// What DeePMD-kit gives, in both precisions, whole and in chunks, and for
/// the frames the CPU reference refuses too: those have the nearest `sel`
/// neighbors here as there, and only they are reported.
#[test]
fn every_case_matches_deepmd_kit() {
    fn run<P: Scalar>(device: &Arc<Device>, tolerance: (f64, f64)) {
        let cases = cases();
        assert_eq!(cases.len(), 14);
        let mut reported = 0;
        for (index, (name, frame, expected)) in cases.iter().enumerate() {
            let label = format!("{name} (case {index}, {} bytes)", size_of::<P>());
            let mut gpu = GpuPotential::<P>::new(&folded(name), device.clone()).unwrap();
            assert_eq!(gpu.metadata().backend, "native-gpu-dpa1");
            for chunk in [None, Some(5)] {
                if let Some(atoms) = chunk {
                    gpu.set_chunk_atoms(atoms);
                }
                let got = gpu.eval(frame).unwrap();
                compare(
                    &format!("{label}, chunks {chunk:?}"),
                    &got,
                    expected,
                    tolerance,
                );
                assert_eq!(gpu.last_truncated(), name == TIGHT, "{label}");
                assert_eq!(gpu.truncated_frames(), [name == TIGHT], "{label}");
            }
            reported += usize::from(gpu.last_truncated());
        }
        assert_eq!(reported, 2);
    }
    let Some(device) = device() else { return };
    run::<f64>(&device, FLOAT64);
    run::<f32>(&device, FLOAT32);
}

/// Every way the evaluator has for the fitting nets and the chunks, those
/// the model does not suit left out, against the CPU.
fn check<P: Scalar>(
    label: &str,
    model: &Model,
    frame: &Frame,
    device: &Arc<Device>,
    tolerance: (f64, f64),
) {
    let expected = on_cpu(model, frame);
    let mut gpu = GpuPotential::<P>::new(model, device.clone()).unwrap();
    let against = |gpu: &mut GpuPotential<P>, way: &str| {
        let label = format!("{label}, {way}, {} bytes", size_of::<P>());
        compare(&label, &gpu.eval(frame).unwrap(), &expected, tolerance);
        assert!(!gpu.last_truncated(), "{label}");
    };
    against(&mut gpu, "as it comes");
    against(&mut gpu, "again");
    gpu.set_fused_fitting_max_rows(0);
    if gpu.set_grouped_fitting(true) {
        against(&mut gpu, "grouped products");
    }
    gpu.set_grouped_fitting(false);
    against(&mut gpu, "a net at a time");
    gpu.set_grouped_fitting(true);
    gpu.set_fused_fitting_max_rows(usize::MAX);
    if gpu.set_tiled_fitting(true) {
        against(&mut gpu, "tiled fitting");
    }
    gpu.set_chunk_atoms(7);
    against(&mut gpu, "chunks of 7");
}

#[test]
fn the_gpu_follows_the_cpu() {
    let Some(device) = device() else { return };
    let frames = |ntypes: usize| {
        [
            ("periodic", frame(TRICLINIC, 5, ntypes, true, 11)),
            ("small cell", frame(SMALL, 2, ntypes, true, 12)),
            ("open", frame(CUBIC, 4, ntypes, false, 13)),
        ]
    };
    let shapes = [
        ("two-sided", USUAL),
        (
            "one-sided",
            Shape {
                one_side: true,
                ..USUAL
            },
        ),
        (
            "identity first",
            Shape {
                first: Residual::Identity,
                ..USUAL
            },
        ),
        (
            "doubling first",
            Shape {
                first: Residual::Concat2,
                ..USUAL
            },
        ),
    ];
    for (seed, (name, shape)) in shapes.into_iter().enumerate() {
        let model = mixed(shape, 1000 * seed as u64 + 20);
        for (kind, frame) in frames(shape.ntypes) {
            let label = format!("{name}, {kind}");
            check::<f64>(&label, &model, &frame, &device, FLOAT64);
            check::<f32>(&label, &model, &frame, &device, FLOAT32);
        }
    }
}

/// The size of the HAP models, and more neighbors than a block has threads.
#[test]
fn many_neighbors_and_wide_nets() {
    let Some(device) = device() else { return };
    let frame = frame(TRICLINIC, 5, 5, true, 14);
    let large = Shape {
        ntypes: 5,
        sel: 212,
        rcut: 6.0,
        width: 100,
        axis: 16,
        ..USUAL
    };
    let model = mixed(large, 30);
    assert!(most(&model, &frame) > 128);
    check::<f64>("212 slots", &model, &frame, &device, FLOAT64);
    check::<f32>("212 slots", &model, &frame, &device, FLOAT32);
    let far = Shape {
        sel: 400,
        rcut: 7.5,
        width: 40,
        axis: 4,
        ..large
    };
    let model = mixed(far, 31);
    let counts = neighbors(&model, &frame);
    assert!(counts.iter().any(|n| n.0 > 256), "{counts:?}");
    check::<f64>("400 slots", &model, &frame, &device, FLOAT64);
    check::<f32>("400 slots", &model, &frame, &device, FLOAT32);
}

/// Slots for exactly the neighbors there are, and one slot fewer.
#[test]
fn only_more_neighbors_than_slots_are_reported() {
    let Some(device) = device() else { return };
    let frame = frame(TRICLINIC, 4, 3, true, 15);
    let model = mixed(USUAL, 40);
    let counts = neighbors(&model, &frame);
    let most = counts.iter().map(|n| n.0).max().unwrap();
    // Some centers have as many, others fewer, and none has that many of
    // one type: a count by type would find nothing to report.
    assert!(counts.iter().any(|n| n.0 < most));
    assert!(counts.iter().all(|n| n.1 < most - 1));
    let full = with_sel(model.clone(), most);
    let mut gpu = GpuPotential::<f64>::new(&full, device.clone()).unwrap();
    compare(
        "every slot taken",
        &gpu.eval(&frame).unwrap(),
        &on_cpu(&full, &frame),
        FLOAT64,
    );
    assert!(!gpu.last_truncated());
    let short = with_sel(model, most - 1);
    let mut gpu = GpuPotential::<f64>::new(&short, device).unwrap();
    gpu.eval(&frame).unwrap().validate(64).unwrap();
    assert_eq!(gpu.truncated_frames(), [true]);
    let refused = NativePotential::new(short).unwrap().eval(&frame);
    let error = refused.unwrap_err().to_string();
    assert!(error.contains("The CPU evaluator refuses"), "{error}");
}

/// Six neighbors at the same distance and slots for four: which are kept
/// goes by the order of the atoms, in which programs differ, so the report
/// is what counts. With slots for all six there is nothing to report.
#[test]
fn neighbors_at_one_distance_across_the_last_slot_are_reported() {
    let Some(device) = device() else { return };
    let cell = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
    let mut crystal = frame(cell, 3, 3, true, 16);
    for (i, position) in crystal.positions.iter_mut().enumerate() {
        *position = [i / 9, i / 3 % 3, i % 3].map(|n| 2.0 * n as f64);
    }
    let model = mixed(Shape { rcut: 2.5, ..USUAL }, 41);
    assert!(neighbors(&model, &crystal).iter().all(|n| n.0 == 6));
    let four = with_sel(model.clone(), 4);
    let mut gpu = GpuPotential::<f64>::new(&four, device.clone()).unwrap();
    gpu.eval(&crystal).unwrap().validate(27).unwrap();
    assert!(gpu.last_truncated());
    let six = with_sel(model, 6);
    let mut gpu = GpuPotential::<f64>::new(&six, device).unwrap();
    compare(
        "a full shell",
        &gpu.eval(&crystal).unwrap(),
        &on_cpu(&six, &crystal),
        FLOAT64,
    );
    assert!(!gpu.last_truncated());
}

/// The potential keeps the types of the atoms on the device between
/// evaluations. Frames of one size whose types differ, in how many there are
/// of each and in who has them, each get their own.
#[test]
fn the_types_of_the_atoms_are_those_of_the_frame() {
    let Some(device) = device() else { return };
    let model = mixed(USUAL, 50);
    let first = frame(TRICLINIC, 4, 3, true, 17);
    // As many of each type, two atoms exchanged.
    let mut exchanged = first.clone();
    let other = (1..64)
        .find(|&i| first.species[i] != first.species[0])
        .unwrap();
    exchanged.species.swap(0, other);
    // An atom of another type, and no atom of the first type at all.
    let mut changed = first.clone();
    changed.species[0] = first.species[other].clone();
    let mut without = first.clone();
    for kind in &mut without.species {
        if kind == TYPES[0] {
            *kind = TYPES[2].into();
        }
    }
    let one_kind = Frame {
        species: vec![TYPES[1].into(); 64],
        ..first.clone()
    };
    let frames = [&first, &exchanged, &changed, &without, &one_kind, &first];
    let expected = frames.map(|frame| on_cpu(&model, frame));
    for pair in expected.windows(2) {
        assert!((pair[0].energy - pair[1].energy).abs() > 1e-6);
    }
    let mut double = GpuPotential::<f64>::new(&model, device.clone()).unwrap();
    let mut single = GpuPotential::<f32>::new(&model, device).unwrap();
    for (index, (frame, expected)) in frames.iter().zip(&expected).enumerate() {
        let label = format!("types of frame {index}");
        compare(&label, &double.eval(frame).unwrap(), expected, FLOAT64);
        compare(&label, &single.eval(frame).unwrap(), expected, FLOAT32);
    }
    // All of them as one batch, then the first alone again.
    let batch = double.eval_batch(&frames).unwrap();
    for (index, (got, expected)) in batch.iter().zip(&expected).enumerate() {
        compare(&format!("in a batch, {index}"), got, expected, FLOAT64);
    }
    let again = double.eval(&first).unwrap();
    compare("after the batch", &again, &expected[0], FLOAT64);
}

/// The report names the frame, wherever in a batch it is and however few of
/// its centers have too many neighbors, and the neighbors kept are those
/// kept for the frame alone.
#[test]
fn a_batch_reports_the_frames_that_lost_neighbors() {
    fn run<P: Scalar>(device: &Arc<Device>, tolerance: (f64, f64)) {
        let model = folded(TIGHT);
        let [(all, of_all), (some, of_some)] = cut_cases();
        // Fewer atoms than slots: nothing to lose, and the CPU takes it.
        let mut few = some.clone();
        few.positions.truncate(8);
        few.species.truncate(8);
        let of_few = on_cpu(&model, &few);
        let mut gpu = GpuPotential::<P>::new(&model, device.clone()).unwrap();
        type Entry<'a> = (&'a Frame, &'a Evaluation, bool);
        let (all, some) = ((&all, &of_all, true), (&some, &of_some, true));
        let few = (&few, &of_few, false);
        let batches: [&[Entry]; 6] = [
            &[few, some],
            &[some, few],
            &[few, all],
            &[few, some, few, all, few],
            &[few, few],
            &[some],
        ];
        for chunk in [usize::MAX, 11] {
            if chunk != usize::MAX {
                gpu.set_chunk_atoms(chunk);
            }
            for (index, batch) in batches.iter().enumerate() {
                let label = format!("batch {index}, chunks of {chunk}");
                let frames: Vec<&Frame> = batch.iter().map(|entry| entry.0).collect();
                let got = gpu.eval_batch(&frames).unwrap();
                let wanted: Vec<bool> = batch.iter().map(|entry| entry.2).collect();
                assert_eq!(gpu.truncated_frames(), wanted, "{label}");
                assert_eq!(Potential::truncated(&gpu), wanted, "{label}");
                assert_eq!(gpu.last_truncated(), wanted.contains(&true), "{label}");
                for (got, (_, expected, _)) in got.iter().zip(*batch) {
                    compare(&label, got, expected, tolerance);
                }
            }
        }
    }
    let Some(device) = device() else { return };
    run::<f64>(&device, FLOAT64);
    run::<f32>(&device, FLOAT32);
}

/// The nets as tables, looked up in the kernels that need them or stored for
/// every row, and a pair closer than the tables reach.
#[test]
fn tables_give_what_the_nets_give() {
    let Some(device) = device() else { return };
    let shape = Shape { ntypes: 5, ..USUAL };
    for one_side in [false, true] {
        let model = mixed(Shape { one_side, ..shape }, 60);
        let frame = frame(TRICLINIC, 5, 5, true, 18);
        let expected = on_cpu(&model, &frame);
        let mut close = frame.clone();
        close.positions[1] = close.positions[0];
        close.positions[1][0] += 0.1;
        let of_close = on_cpu(&model, &close);
        let mut double = GpuPotential::<f64>::new(&model, device.clone()).unwrap();
        let mut single = GpuPotential::<f32>::new(&model, device.clone()).unwrap();
        double.compress(0.8, 0.01).unwrap();
        single.compress(0.8, 0.01).unwrap();
        for looked_up in [true, false] {
            double.set_inline_tables(Some(looked_up));
            single.set_inline_tables(Some(looked_up));
            let label = format!("tables, one-sided {one_side}, looked up {looked_up}");
            compare(&label, &double.eval(&frame).unwrap(), &expected, TABLES);
            compare(&label, &single.eval(&frame).unwrap(), &expected, FLOAT32);
            assert_eq!(double.tables_looked_up(), looked_up, "{label}");
            assert_eq!(single.tables_looked_up(), looked_up, "{label}");
        }
        assert_eq!((double.table_fallbacks(), single.table_fallbacks()), (0, 0));
        compare(
            "a close pair",
            &double.eval(&close).unwrap(),
            &of_close,
            FLOAT64,
        );
        assert!(double.table_fallbacks() > 0);
    }
    // A frame that loses neighbors loses the same with tables.
    let [(all, of_all), (some, of_some)] = cut_cases();
    let mut gpu = GpuPotential::<f32>::new(&folded(TIGHT), device).unwrap();
    gpu.compress(0.8, 0.01).unwrap();
    for (frame, expected) in [(all, of_all), (some, of_some)] {
        compare("cut", &gpu.eval(&frame).unwrap(), &expected, FLOAT32);
        assert!(gpu.last_truncated());
    }
}

#[test]
fn a_committee_gives_what_its_members_give() {
    let Some(device) = device() else { return };
    let models = [70, 5070, 9070].map(|seed| mixed(USUAL, seed));
    let members: Vec<&Model> = models.iter().collect();
    let frames = [
        frame(TRICLINIC, 5, 3, true, 19),
        frame(CUBIC, 4, 3, false, 20),
        frame(SMALL, 2, 3, true, 21),
    ];
    let batch: Vec<&Frame> = frames.iter().collect();
    let expected = frames
        .each_ref()
        .map(|frame| models.each_ref().map(|model| on_cpu(model, frame)));
    let against = |label: &str, got: Vec<Vec<Evaluation>>, tolerance: (f64, f64)| {
        assert_eq!(got.len(), 3);
        for (frame, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(got.len(), 3);
            for (member, (got, expected)) in got.iter().zip(expected).enumerate() {
                let label = format!("{label}, frame {frame}, member {member}");
                compare(&label, got, expected, tolerance);
            }
        }
    };
    let mut double = GpuPotential::<f64>::committee(&members, device.clone()).unwrap();
    assert_eq!(double.members(), 3);
    against("nets", double.eval_members(&batch).unwrap(), FLOAT64);
    double.compress(0.8, 0.01).unwrap();
    against("tables", double.eval_members(&batch).unwrap(), TABLES);
    let mut single = GpuPotential::<f32>::committee(&members, device.clone()).unwrap();
    against("float32", single.eval_members(&batch).unwrap(), FLOAT32);
    single.compress(0.8, 0.01).unwrap();
    against(
        "float32, tables",
        single.eval_members(&batch).unwrap(),
        FLOAT32,
    );
    // Slots for fewer: every member lost neighbors in the same frames.
    let fewest = most(&models[0], &frames[1]).min(most(&models[0], &frames[2]));
    let counts = frames.each_ref().map(|frame| most(&models[0], frame));
    let short = models.map(|model| with_sel(model, fewest));
    let members: Vec<&Model> = short.iter().collect();
    let mut cut = GpuPotential::<f64>::committee(&members, device.clone()).unwrap();
    let got = cut.eval_members(&batch).unwrap();
    let wanted = counts.map(|count| count > fewest);
    assert!(wanted.contains(&true) && wanted.contains(&false));
    for (index, over) in wanted.into_iter().enumerate() {
        for (member, model) in short.iter().enumerate() {
            assert_eq!(cut.member_dropped_neighbors(index, member), Some(over));
            // The CPU has no numbers for the frame that lost neighbors: the
            // member alone has.
            let expected = match over {
                false => on_cpu(model, &frames[index]),
                true => GpuPotential::<f64>::new(model, device.clone())
                    .unwrap()
                    .eval(&frames[index])
                    .unwrap(),
            };
            let label = format!("short, frame {index}, member {member}");
            compare(&label, &got[index][member], &expected, FLOAT64);
        }
    }
}

/// `frame` with the strain that adds `amount` of every coordinate `a` to the
/// coordinate `b`.
fn deform(frame: &Frame, a: usize, b: usize, amount: f64) -> Frame {
    let mut frame = frame.clone();
    let cell = frame.cell.iter_mut().flatten();
    for row in frame.positions.iter_mut().chain(cell) {
        row[b] += amount * row[a];
    }
    frame
}

/// Also where neighbors are lost: with the same neighbors kept, the energy
/// is a smooth function of their places.
#[test]
fn forces_and_virial_are_the_derivatives_of_the_energy() {
    let Some(device) = device() else { return };
    let [(all, _), (some, _)] = cut_cases();
    let runs = [
        ("whole", mixed(USUAL, 80), frame(TRICLINIC, 3, 3, true, 22)),
        ("cut", folded(TIGHT), all),
        ("some cut", folded(TIGHT), some),
    ];
    let close = |label: &str, got: f64, slope: f64| {
        let error = (got - slope).abs();
        assert!(
            error < 1e-7 * got.abs().max(1.0),
            "{label}: {got} vs {slope}"
        );
    };
    for (name, model, frame) in runs {
        let mut gpu = GpuPotential::<f64>::new(&model, device.clone()).unwrap();
        let got = gpu.eval(&frame).unwrap();
        assert_eq!(gpu.last_truncated(), name != "whole", "{name}");
        // Of the order of a third of the least distance, 3e-5 angstrom,
        // between the last neighbor kept and the first lost in the cut frames.
        let h = 1e-5;
        let mut slope = |plus: Frame, minus: Frame| {
            let mut energy = |f: Frame| gpu.eval(&f).unwrap().energy;
            (energy(plus) - energy(minus)) / (2.0 * h)
        };
        for atom in [0, 7, 19] {
            for axis in 0..3 {
                let moved = |by: f64| {
                    let mut frame = frame.clone();
                    frame.positions[atom][axis] += by;
                    frame
                };
                let expected = -slope(moved(h), moved(-h));
                let label = format!("{name}, force on atom {atom}, axis {axis}");
                close(&label, got.forces[atom][axis], expected);
            }
        }
        // A strain moves neighbors by as much as 4e-5 angstrom against each
        // other: enough to exchange the last one kept in the cut frames.
        if name != "whole" {
            continue;
        }
        for a in 0..3 {
            for b in 0..3 {
                let expected = -slope(deform(&frame, a, b, h), deform(&frame, a, b, -h));
                let label = format!("{name}, virial {a}{b}");
                close(&label, got.virial[a][b], expected);
            }
        }
    }
}

/// Through the trait, as the engine opens a model.
#[test]
fn open_takes_a_dpa1_model() {
    if device().is_none() {
        return;
    }
    let model = mixed(USUAL, 90);
    let frame = frame(TRICLINIC, 4, 3, true, 23);
    let expected = on_cpu(&model, &frame);
    let fast = GpuOptions {
        float32: true,
        compress: Some((0.8, 0.01)),
    };
    for (options, tolerance) in [(GpuOptions::default(), FLOAT64), (fast, FLOAT32)] {
        let mut potential = open(&model, 0, options).unwrap();
        assert_eq!(potential.metadata().backend, "native-gpu-dpa1");
        assert!(potential.reports_truncation());
        let got = potential.eval(&frame).unwrap();
        compare("open", &got, &expected, tolerance);
        assert_eq!(potential.truncated(), [false]);
    }
}

#[test]
fn the_trainer_refuses_dpa1() {
    let Some(device) = device() else { return };
    let error = GpuTrainer::<f64>::new(&mixed(USUAL, 91), device).err();
    let error = error.unwrap().to_string();
    assert!(
        error.contains("the GPU trainer has no dpa1 descriptor yet"),
        "{error}"
    );
}
