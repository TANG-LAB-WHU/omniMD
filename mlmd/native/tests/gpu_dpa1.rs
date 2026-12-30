//! DPA-1 without attention layers on the omnimd-gpu runtime: against
//! DeePMD-kit's own numbers, against the CPU reference, and what happens to
//! a frame in which an atom has more neighbors than `sel`: the CPU refuses
//! it, the GPU keeps the nearest and reports it. Then the trainer of the
//! shared nets: its gradient against DeePMD-kit's, the CPU's and slopes of
//! its loss, and its updates. Skips without a CUDA driver unless
//! OMNIMD_REQUIRE_GPU=1; the first tests need none.
#![cfg(feature = "gpu")]
mod common;
use common::{compare, device, frame, layer, model, values, FLOAT64, TYPES};
use omnimd_gpu::{Device, Scalar};
use omnimd_ml_contract::{Committee, Evaluation, Frame, Potential, Units};
use omnimd_native::{
    dpa1::{Dpa1Descriptor, Dpa1Model},
    dpa1_gradient::{dpa1_frame_gradient, Dpa1Layout, Dpa1Network, Dpa1Parameter},
    full_gradient::ParameterField,
    full_training::VirialLoss,
    gpu_model::{committee_mismatch, open, GpuOptions, GpuPotential},
    gpu_train::{FrameLabels, GpuTrainer, LossWeights},
    training::{Split, TrainConfig},
    training_data::{DatasetFrame, Labels},
    Activation, Layer, Model, NativeModel, NativePotential, Network, Normalization, Residual,
};
use serde_json::Value;
use std::collections::BTreeMap;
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
    /// What the layer of the type embedding does with the one-hot vector.
    /// `None` leaves it, and the embedding has four components; the others
    /// add it, and it has as many as there are types, or twice as many.
    types: Residual,
    /// `use_tebd_bias` and `concat_output_tebd`.
    bias: bool,
    concat: bool,
}

const USUAL: Shape = Shape {
    ntypes: 3,
    sel: 120,
    rcut: 4.5,
    width: 40,
    axis: 4,
    one_side: false,
    first: Residual::None,
    types: Residual::None,
    bias: true,
    concat: true,
};

/// A model of random shared nets. The widths of the environment entries
/// differ from type to type.
fn with_shared_nets(shape: Shape, seed: u64) -> Dpa1Model {
    let tebd = match shape.types {
        Residual::None => 4,
        Residual::Concat2 => 2 * shape.ntypes,
        _ => shape.ntypes,
    };
    let linear = Activation::Linear;
    let mut types = layer(shape.ntypes, tebd, linear, shape.types, false, seed);
    if !shape.bias {
        types.bias.fill(0.0);
    }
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
    let (mut embedding, inputs) = lead(1 + tebd * sides, seed + 100);
    embedding.extend([
        layer(inputs, width / 2, tanh, Residual::None, false, seed + 200),
        layer(width / 2, width, tanh, Residual::Concat2, false, seed + 300),
        layer(width, width, tanh, Residual::Identity, true, seed + 400),
    ]);
    let behind = if shape.concat { tebd } else { 0 };
    let (mut fitting, inputs) = lead(width * axis + behind, seed + 500);
    fitting.extend([
        layer(inputs, 20, tanh, Residual::None, false, seed + 600),
        layer(20, 20, tanh, Residual::Identity, true, seed + 700),
        layer(20, 1, linear, Residual::None, false, seed + 800),
    ]);
    Dpa1Model {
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
            concat_output_tebd: shape.concat,
            use_tebd_bias: shape.bias,
            type_embedding: Network {
                layers: vec![types],
            },
            embedding: Network { layers: embedding },
        },
        fitting: Network { layers: fitting },
        atom_energy_bias: (0..shape.ntypes).map(|t| -3.0 - t as f64).collect(),
    }
}

/// The same, folded.
fn mixed(shape: Shape, seed: u64) -> Model {
    with_shared_nets(shape, seed).folded().unwrap()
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

// The trainer, on a card.

/// A trainer of the shared nets of `model`.
fn trainer<P: Scalar>(model: &Dpa1Model, device: &Arc<Device>) -> GpuTrainer<P> {
    GpuTrainer::for_model(&NativeModel::Dpa1(model.clone()), device.clone()).unwrap()
}

/// The model a trainer has now.
fn shared_nets<P: Scalar>(trainer: &GpuTrainer<P>) -> Dpa1Model {
    match trainer.native_model().unwrap() {
        NativeModel::Dpa1(model) => model,
        NativeModel::PerType(_) => panic!("the shared nets are gone"),
    }
}

/// `frame` with labels some way off `prediction`, so that every term of the
/// loss has something to it.
fn labeled(frame: &Frame, prediction: &Evaluation, seed: u64) -> DatasetFrame {
    let atoms = frame.positions.len();
    let noise = values(9 + 3 * atoms, seed);
    let (of_virial, of_forces) = noise.split_at(9);
    let forces = prediction.forces.iter().zip(of_forces.chunks_exact(3));
    let row = |a: usize| std::array::from_fn(|b| prediction.virial[a][b] + of_virial[3 * a + b]);
    DatasetFrame {
        index: 0,
        id: "0".into(),
        frame: frame.clone(),
        labels: Labels {
            energy: Some(prediction.energy + 0.5 * atoms as f64),
            forces: Some(
                forces
                    .map(|(f, by)| std::array::from_fn(|a| f[a] + 0.2 * by[a]))
                    .collect(),
            ),
            virial: Some(std::array::from_fn(row)),
        },
    }
}

/// [`labeled`] for a frame the CPU takes.
fn near(model: &Dpa1Model, frame: &Frame, seed: u64) -> DatasetFrame {
    labeled(frame, &on_cpu(&model.folded().unwrap(), frame), seed)
}

/// The weights a, b and c of the loss of the CPU's gradient and of the
/// fixtures, a (dE/N)² + b mean(dF²) + c mean((dV/N)²).
const EACH: [f64; 3] = [0.7, 1.3, 0.4];

/// The same loss by the weights of the trainer. Its loss of a frame is that
/// of DeePMD-kit's `ener`, p_e dE²/N + p_f mean(dF²) + p_v mean(dV²)/N, with
/// N where the other has N², so p_e = a/N, p_f = b and p_v = c/N.
fn prefactors([a, b, c]: [f64; 3], atoms: usize) -> LossWeights {
    LossWeights {
        energy: a / atoms as f64,
        force: b,
        virial: c / atoms as f64,
    }
}

/// Adds `scale` times the gradient of a frame; its loss and its prediction.
fn accumulate<P: Scalar>(
    trainer: &mut GpuTrainer<P>,
    data: &DatasetFrame,
    weights: [f64; 3],
    scale: f64,
) -> (f64, Evaluation) {
    let labels = FrameLabels {
        energy: data.labels.energy,
        forces: data.labels.forces.as_deref(),
        virial: data.labels.virial,
    };
    let weights = prefactors(weights, data.frame.positions.len());
    let (terms, prediction) = trainer
        .accumulate(&data.frame, &labels, &weights, scale)
        .unwrap();
    (terms.loss, prediction)
}

/// The loss and the gradient of one frame.
fn gradient_of<P: Scalar>(
    trainer: &mut GpuTrainer<P>,
    data: &DatasetFrame,
    weights: [f64; 3],
) -> (f64, Vec<f64>) {
    trainer.zero_gradient().unwrap();
    let (loss, _) = accumulate(trainer, data, weights, 1.0);
    (loss, trainer.gradient().unwrap())
}

/// The same by the CPU's own arithmetic.
fn on_a_tape(model: &Dpa1Model, data: &DatasetFrame, [a, b, c]: [f64; 3]) -> (f64, Vec<f64>) {
    let loss = TrainConfig {
        split: Split::Explicit {
            validation_ids: Vec::new(),
        },
        fit_bias: false,
        energy_weight: a,
        force_weight: b,
        energy_scale_ev_per_atom: 1.0,
        force_scale_ev_per_angstrom: 1.0,
        ridge_inverse_ev2: 0.0,
        rank_rtol: 1e-12,
    };
    let virial = VirialLoss {
        weight: c,
        scale_ev_per_atom: 1.0,
    };
    dpa1_frame_gradient(model, data, &loss, (c > 0.0).then_some(&virial), 1).unwrap()
}

fn largest(numbers: &[f64]) -> f64 {
    assert!(numbers.iter().all(|x| x.is_finite()));
    numbers.iter().fold(0.0, |m, x| m.max(x.abs()))
}

/// The name of the array of a parameter in DeePMD-kit's PyTorch model, and
/// its place there (as in `dpa1_gradient.rs`).
fn place(p: &Dpa1Parameter) -> (String, usize, Option<usize>) {
    let net = match p.network {
        Dpa1Network::TypeEmbedding => "descriptor.type_embedding.embedding.embedding_net",
        Dpa1Network::Embedding => "descriptor.se_atten.filter_layers.networks.0",
        Dpa1Network::Fitting => "fitting_net.filter_layers.networks.0",
    };
    let (field, first, second) = match p.field {
        ParameterField::Weight { input, output } => ("matrix", input, Some(output)),
        ParameterField::Bias { output } => ("bias", output, None),
        ParameterField::Timestep { output } => ("idt", output, None),
    };
    let array = format!("atomic_model.{net}.layers.{}.{field}", p.layer);
    (array, first, second)
}

/// Loss and gradient against `expected`: the loss within 1e-12 of itself,
/// every array of parameters within 1e-9 of its largest entry, or of `least`
/// times the largest of all where that is more (arrays of zeros). The number
/// of arrays, and by how much of its scale the worst was off.
fn same_gradient(
    label: &str,
    model: &Dpa1Model,
    got: (f64, Vec<f64>),
    expected: (f64, Vec<f64>),
    least: f64,
) -> (usize, f64) {
    let error = (got.0 - expected.0).abs();
    assert!(
        error <= 1e-12 * expected.0,
        "{label}: loss {} vs {}",
        got.0,
        expected.0
    );
    let layout = Dpa1Layout::new(model).unwrap();
    assert_eq!(got.1.len(), layout.parameters.len(), "{label}");
    assert_eq!(expected.1.len(), layout.parameters.len(), "{label}");
    let floor = least * largest(&expected.1);
    assert!(largest(&expected.1) > 1e-6 && largest(&got.1) > 1e-6);
    // By array: the largest difference and the largest entry.
    let mut arrays = BTreeMap::<String, (f64, f64)>::new();
    for (p, (got, expected)) in layout.parameters.iter().zip(got.1.iter().zip(&expected.1)) {
        let (off, scale) = arrays.entry(place(p).0).or_default();
        *off = off.max((got - expected).abs());
        *scale = scale.max(expected.abs());
    }
    let mut worst = 0.0_f64;
    for (array, (off, scale)) in &arrays {
        let scale = scale.max(floor);
        assert!(
            *off <= 1e-9 * scale,
            "{label}, {array}: off by {off:e} of {scale:e}"
        );
        worst = worst.max(off / scale);
    }
    (arrays.len(), worst)
}

/// PyTorch's gradients of DeePMD-kit's own models, among them those of the
/// two frames with more neighbors than slots, which the CPU refuses.
#[test]
fn the_trainer_has_deepmd_kits_gradient() {
    #[derive(serde::Deserialize)]
    struct Reference {
        deepmd_version: String,
        weights: Weights,
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Weights {
        energy: f64,
        force: f64,
        virial: f64,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        model: String,
        frame: Frame,
        labels: Labels,
        loss: f64,
        gradient: BTreeMap<String, Value>,
    }
    fn numbers(value: &Value) -> usize {
        match value {
            Value::Array(rows) => rows.iter().map(numbers).sum(),
            _ => 1,
        }
    }
    let Some(device) = device() else { return };
    let files = [
        ("dpa1-gradient-deepmd-reference.json", false, (7, 96)),
        ("dpa1-cut-gradient-deepmd-reference.json", true, (2, 22)),
    ];
    for (file, cut, counts) in files {
        let read: Reference = serde_json::from_str(&fixture(file)).unwrap();
        assert_eq!(read.deepmd_version, "3.1.3");
        let w = &read.weights;
        let weights = [w.energy, w.force, w.virial];
        let (cases, mut arrays, mut worst) = (read.cases.len(), 0, 0.0_f64);
        for (index, case) in read.cases.into_iter().enumerate() {
            let label = format!("{file}, case {index}");
            let model: Dpa1Model = serde_json::from_str(&fixture(&case.model)).unwrap();
            let layout = Dpa1Layout::new(&model).unwrap();
            let expected: Vec<f64> = layout
                .parameters
                .iter()
                .map(|p| {
                    let (array, first, second) = place(p);
                    let row = &case.gradient[&array][first];
                    second.map_or(row, |i| &row[i]).as_f64().unwrap()
                })
                .collect();
            // Every number of the file has its parameter.
            let entries: usize = case.gradient.values().map(numbers).sum();
            assert_eq!(expected.len(), entries, "{label}");
            let data = DatasetFrame {
                index: 0,
                id: "0".into(),
                frame: case.frame,
                labels: case.labels,
            };
            let mut trainer = trainer::<f64>(&model, &device);
            let got = gradient_of(&mut trainer, &data, weights);
            assert_eq!(trainer.last_truncated(), cut, "{label}");
            let (count, off) = same_gradient(&label, &model, got, (case.loss, expected), 0.0);
            assert_eq!(count, case.gradient.len(), "{label}");
            arrays += count;
            worst = worst.max(off);
        }
        eprintln!("{file}: the worst of {arrays} arrays within {worst:.1e} of its largest entry");
        assert_eq!((cases, arrays), counts);
    }
}

/// Every way the types go into the nets, against the CPU's gradient, which
/// goes back through the shared nets on a tape of its own.
#[test]
fn the_trainer_has_the_gradient_of_the_cpu() {
    use Residual::{Concat2, Identity};
    let Some(device) = device() else { return };
    let narrow = Shape { width: 16, ..USUAL };
    let shapes = [
        ("two-sided", narrow),
        (
            "one-sided",
            Shape {
                one_side: true,
                ..narrow
            },
        ),
        (
            "without a bias",
            Shape {
                bias: false,
                ..narrow
            },
        ),
        (
            "no type for the fitting net",
            Shape {
                concat: false,
                ..narrow
            },
        ),
        (
            "the type of the neighbor only",
            Shape {
                one_side: true,
                bias: false,
                concat: false,
                ..narrow
            },
        ),
        (
            "one-hot vector added",
            Shape {
                types: Identity,
                ..narrow
            },
        ),
        (
            "one-hot vector added twice, one-sided, without a bias",
            Shape {
                types: Concat2,
                one_side: true,
                bias: false,
                ..narrow
            },
        ),
        (
            "identity first",
            Shape {
                first: Identity,
                ..narrow
            },
        ),
        (
            "doubling first, one-hot vector added twice",
            Shape {
                first: Concat2,
                types: Concat2,
                ..narrow
            },
        ),
    ];
    let mut without = frame(CUBIC, 3, 3, false, 103);
    for kind in &mut without.species {
        if kind == TYPES[0] {
            *kind = TYPES[2].into();
        }
    }
    let mut alone = frame(CUBIC, 2, 3, false, 104);
    alone.positions.truncate(1);
    alone.species.truncate(1);
    let frames = [
        ("periodic", frame(TRICLINIC, 3, 3, true, 101)),
        ("small cell", frame(SMALL, 2, 3, true, 102)),
        ("open, without the first type", without),
        ("one atom", alone),
    ];
    let mut worst = 0.0_f64;
    for (seed, (name, shape)) in shapes.into_iter().enumerate() {
        let model = with_shared_nets(shape, 1000 * seed as u64 + 105);
        let mut trainer = trainer::<f64>(&model, &device);
        for (kind, frame) in &frames {
            let data = near(&model, frame, 106);
            // Each term alone, where a frame costs the CPU the least and has
            // the most neighbors.
            let terms: &[[f64; 3]] = match *kind {
                "small cell" => &[EACH, [0.7, 0.0, 0.0], [0.0, 1.3, 0.0], [0.0, 0.0, 0.4]],
                _ => &[EACH],
            };
            for &weights in terms {
                let label = format!("{name}, {kind}, {weights:?}");
                let got = gradient_of(&mut trainer, &data, weights);
                assert!(!trainer.last_truncated(), "{label}");
                let expected = on_a_tape(&model, &data, weights);
                let (_, off) = same_gradient(&label, &model, got, expected, 1e-5);
                worst = worst.max(off);
            }
        }
    }
    eprintln!("dpa1 gradient against the CPU: the worst array within {worst:.1e} of its scale");
}

/// The gradient against central differences of the trainer's own loss, for
/// every parameter of the type embedding and some 60 of the two nets: at the
/// size of the HAP models, and where atoms lose neighbors.
#[test]
fn the_trainers_gradient_is_the_slope_of_its_loss() {
    let Some(device) = device() else { return };
    let wide = Shape {
        ntypes: 5,
        sel: 212,
        rcut: 6.0,
        width: 100,
        axis: 16,
        ..USUAL
    };
    let wide = with_shared_nets(wide, 110);
    let many = frame(TRICLINIC, 5, 5, true, 111);
    assert!(most(&wide.folded().unwrap(), &many) > 128);
    let tight: Dpa1Model = serde_json::from_str(&fixture(TIGHT)).unwrap();
    let [(all, of_all), (some, of_some)] = cut_cases();
    let runs = [
        ("wide", &wide, near(&wide, &many, 112)),
        ("cut", &tight, labeled(&all, &of_all, 113)),
        ("some cut", &tight, labeled(&some, &of_some, 114)),
    ];
    for (name, model, data) in runs {
        let mut trainer = trainer::<f64>(model, &device);
        let (_, gradient) = gradient_of(&mut trainer, &data, EACH);
        assert_eq!(trainer.last_truncated(), name != "wide", "{name}");
        let theta = trainer.parameters().unwrap();
        let scale = largest(&gradient);
        let types = Dpa1Layout::new(model)
            .unwrap()
            .range(Dpa1Network::TypeEmbedding);
        assert!(largest(&gradient[types.clone()]) > 1e-3 * scale, "{name}");
        let stride = (theta.len() - types.end) / 60 + 1;
        let others = (types.end..theta.len()).step_by(stride);
        let h = 1e-5;
        for k in types.chain(others) {
            let mut loss = |shift: f64| {
                let mut moved = theta.clone();
                moved[k] += shift;
                trainer.set_parameters(&moved).unwrap();
                accumulate(&mut trainer, &data, EACH, 1.0).0
            };
            let slope = (loss(h) - loss(-h)) / (2.0 * h);
            assert!(
                (gradient[k] - slope).abs() < 1e-6 * scale + 1e-5 * slope.abs(),
                "{name}, parameter {k}: {} vs {slope} (scale {scale})",
                gradient[k]
            );
        }
    }
}

/// What the trainer predicts is what the potential gives for its model, also
/// after an update: nothing of the types is left from before it.
#[test]
fn the_trainer_predicts_what_the_potential_gives() {
    let Some(device) = device() else { return };
    let usual = with_shared_nets(USUAL, 120);
    let tight: Dpa1Model = serde_json::from_str(&fixture(TIGHT)).unwrap();
    let [(all, of_all), (some, of_some)] = cut_cases();
    let whole = |frame: Frame| near(&usual, &frame, 121);
    let runs = [
        ("whole", &usual, whole(frame(TRICLINIC, 5, 3, true, 122))),
        ("whole", &usual, whole(frame(SMALL, 2, 3, true, 123))),
        ("cut", &tight, labeled(&all, &of_all, 124)),
        ("cut", &tight, labeled(&some, &of_some, 125)),
    ];
    for (name, model, data) in runs {
        let mut trainer = trainer::<f64>(model, &device);
        assert_eq!(&shared_nets(&trainer), model);
        assert!(trainer.model().is_err());
        for updates in 0..3 {
            let label = format!("{name}, {updates} updates");
            trainer.zero_gradient().unwrap();
            let (_, got) = accumulate(&mut trainer, &data, EACH, 1.0);
            let now = shared_nets(&trainer).folded().unwrap();
            let mut potential = GpuPotential::<f64>::new(&now, device.clone()).unwrap();
            let expected = potential.eval(&data.frame).unwrap();
            assert_eq!(trainer.last_truncated(), name == "cut", "{label}");
            assert_eq!(potential.last_truncated(), name == "cut", "{label}");
            let error = (got.energy - expected.energy).abs();
            assert!(error < 1e-10, "{label}: energy off by {error:e}");
            let off = |a: &[[f64; 3]], b: &[[f64; 3]]| {
                let pairs = a.iter().flatten().zip(b.iter().flatten());
                pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            };
            let error = off(&got.forces, &expected.forces);
            assert!(error < 1e-10, "{label}: forces off by {error:e}");
            let error = off(&got.virial, &expected.virial);
            assert!(error < 1e-9, "{label}: virial off by {error:e}");
            trainer.adam_step(1e-3).unwrap();
        }
        assert_ne!(&shared_nets(&trainer), model);
    }
}

#[test]
fn the_trainer_in_float32_follows_the_one_in_float64() {
    let Some(device) = device() else { return };
    for one_side in [false, true] {
        let model = with_shared_nets(Shape { one_side, ..USUAL }, 130);
        let data = near(&model, &frame(TRICLINIC, 5, 3, true, 131), 132);
        let mut double = trainer::<f64>(&model, &device);
        let mut single = trainer::<f32>(&model, &device);
        // The parameters it keeps are not rounded.
        assert_eq!(shared_nets(&single), model);
        let (exact, of_double) = gradient_of(&mut double, &data, EACH);
        let (rounded, of_single) = gradient_of(&mut single, &data, EACH);
        assert!(
            (rounded - exact).abs() < 1e-5 * exact,
            "loss {rounded} vs {exact}"
        );
        let differences: Vec<f64> = of_double
            .iter()
            .zip(&of_single)
            .map(|(a, b)| a - b)
            .collect();
        let (worst, scale) = (largest(&differences), largest(&of_double));
        eprintln!(
            "dpa1 in float32, one-sided {one_side}: loss off by {:.1e}, gradient by {:.1e} of its largest entry",
            (rounded - exact).abs() / exact,
            worst / scale
        );
        assert!(worst < 2e-5 * scale, "{worst:e} of {scale:e}");
    }
}

/// Two frames of other sizes as a batch, then two updates against
/// `torch.optim.Adam`'s rule.
#[test]
fn a_batch_averages_and_adam_updates_the_shared_nets() {
    let Some(device) = device() else { return };
    let model = with_shared_nets(USUAL, 140);
    let mut trainer = trainer::<f64>(&model, &device);
    let batch = [
        near(&model, &frame(TRICLINIC, 4, 3, true, 141), 142),
        near(&model, &frame(CUBIC, 3, 3, false, 143), 144),
    ];
    let alone = batch
        .each_ref()
        .map(|data| gradient_of(&mut trainer, data, EACH).1);
    trainer.zero_gradient().unwrap();
    for data in &batch {
        accumulate(&mut trainer, data, EACH, 0.5);
    }
    let gradient = trainer.gradient().unwrap();
    let scale = largest(&gradient);
    for (g, (a, b)) in gradient.iter().zip(alone[0].iter().zip(&alone[1])) {
        assert!((g - 0.5 * (a + b)).abs() < 1e-11 * scale);
    }
    let mut expected = trainer.parameters().unwrap();
    assert_eq!(expected, Dpa1Layout::new(&model).unwrap().values(&model));
    let (mut m, mut v) = (vec![0.0; gradient.len()], vec![0.0; gradient.len()]);
    for step in 1..=2 {
        trainer.adam_step(1e-3).unwrap();
        for (k, g) in gradient.iter().enumerate() {
            m[k] = 0.9 * m[k] + 0.1 * g;
            v[k] = 0.999 * v[k] + 0.001 * g * g;
            let first = m[k] / (1.0 - 0.9_f64.powi(step));
            let second = v[k] / (1.0 - 0.999_f64.powi(step));
            expected[k] -= 1e-3 * first / (second.sqrt() + 1e-8);
        }
    }
    let got = trainer.parameters().unwrap();
    for (k, (got, expected)) in got.iter().zip(&expected).enumerate() {
        assert!((got - expected).abs() < 1e-12, "parameter {k}");
    }
}

/// Six updates in one run, and three with three more by a trainer of the
/// model and the optimizer state that the first three left.
#[test]
fn a_run_of_shared_nets_goes_on_from_its_model_and_optimizer_state() {
    let Some(device) = device() else { return };
    let model = with_shared_nets(USUAL, 150);
    let data = near(&model, &frame(TRICLINIC, 4, 3, true, 151), 152);
    let steps = |trainer: &mut GpuTrainer<f64>, count: usize| {
        for _ in 0..count {
            trainer.zero_gradient().unwrap();
            accumulate(trainer, &data, EACH, 1.0);
            trainer.adam_step(1e-3).unwrap();
        }
    };
    let mut straight = trainer::<f64>(&model, &device);
    steps(&mut straight, 6);
    let mut first = trainer::<f64>(&model, &device);
    steps(&mut first, 3);
    let (snapshot, state) = (shared_nets(&first), first.optimizer_state().unwrap());
    assert_eq!(state.step, 3);
    assert_eq!(state.m.len(), first.parameter_count());
    let mut second = trainer::<f64>(&snapshot, &device);
    second.set_optimizer_state(&state).unwrap();
    steps(&mut second, 3);
    let mut cold = trainer::<f64>(&snapshot, &device);
    steps(&mut cold, 3);
    let one = straight.parameters().unwrap();
    let apart = |other: &GpuTrainer<f64>| {
        let other = other.parameters().unwrap();
        let differences: Vec<f64> = one.iter().zip(&other).map(|(a, b)| a - b).collect();
        largest(&differences)
    };
    assert!(apart(&second) < 1e-11, "{:e}", apart(&second));
    // Without the state it is another run.
    assert!(apart(&cold) > 1e-6, "{:e}", apart(&cold));
}

/// Slots for exactly the neighbors there are, and one slot fewer: then the
/// frame is trained with the nearest ones, and the trainer says so.
#[test]
fn the_trainer_reports_only_more_neighbors_than_slots() {
    let Some(device) = device() else { return };
    let frame = frame(TRICLINIC, 3, 3, true, 160);
    let mut model = with_shared_nets(Shape { width: 16, ..USUAL }, 161);
    let most = most(&model.folded().unwrap(), &frame);
    model.descriptor.sel = vec![most];
    let data = near(&model, &frame, 162);
    let mut full = trainer::<f64>(&model, &device);
    let got = gradient_of(&mut full, &data, EACH);
    assert!(!full.last_truncated());
    let expected = on_a_tape(&model, &data, EACH);
    same_gradient("every slot taken", &model, got, expected, 1e-5);
    model.descriptor.sel = vec![most - 1];
    let mut short = trainer::<f64>(&model, &device);
    let (_, got) = accumulate(&mut short, &data, EACH, 1.0);
    assert!(short.last_truncated());
    let folded = model.folded().unwrap();
    let mut potential = GpuPotential::<f64>::new(&folded, device).unwrap();
    let expected = potential.eval(&frame).unwrap();
    compare("one slot fewer", &got, &expected, FLOAT64);
}

/// What validation does: the loss, and a gradient that stays as it is.
#[test]
fn a_frame_at_scale_zero_adds_nothing_to_the_gradient() {
    let Some(device) = device() else { return };
    let model = with_shared_nets(USUAL, 170);
    let mut trainer = trainer::<f64>(&model, &device);
    let trained = near(&model, &frame(TRICLINIC, 3, 3, true, 171), 172);
    let looked_at = near(&model, &frame(SMALL, 2, 3, true, 173), 174);
    let (loss, _) = gradient_of(&mut trainer, &looked_at, EACH);
    let (_, before) = gradient_of(&mut trainer, &trained, EACH);
    let (again, _) = accumulate(&mut trainer, &looked_at, EACH, 0.0);
    assert!((again - loss).abs() <= 1e-12 * loss);
    assert_eq!(trainer.gradient().unwrap(), before);
}

/// Folded, a dpa1 model has the nets of a model by types; trained so, they
/// would no longer be shared.
#[test]
fn the_trainer_refuses_a_folded_dpa1_model() {
    let Some(device) = device() else { return };
    let error = GpuTrainer::<f64>::new(&mixed(USUAL, 91), device).err();
    let error = error.unwrap().to_string();
    assert!(
        error.contains("a folded dpa1 model cannot be trained"),
        "{error}"
    );
}
