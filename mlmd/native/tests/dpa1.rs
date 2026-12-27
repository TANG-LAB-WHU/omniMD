//! DPA-1 without attention layers on the CPU: against DeePMD-kit itself,
//! against finite differences and its definition written out, and what the
//! format refuses.
use omnimd_ml_contract::{Evaluation, Frame, Potential, Units};
use omnimd_native::{
    dpa1::{Dpa1Descriptor, Dpa1Model, MAX_FOLDED},
    full_gradient::ParameterLayout,
    readout::ReadoutBasis,
    Activation, Layer, Model, NativePotential, Network, Normalization, Residual,
};
use serde_json::{json, Value};
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[derive(serde::Deserialize)]
struct Case {
    model: String,
    sel: usize,
    frame: Frame,
    energy: f64,
    forces: Vec<[f64; 3]>,
    virial: [[f64; 3]; 3],
}

#[derive(serde::Deserialize)]
struct Reference {
    deepmd_version: String,
    cases: Vec<Case>,
}

const TWO_SIDE: &str = include_str!("../fixtures/dpa1-two-side-model.native.json");
const ONE_SIDE: &str = include_str!("../fixtures/dpa1-one-side-model.native.json");
const TIGHT: &str = include_str!("../fixtures/dpa1-tight-model.native.json");
const DOUBLING: &str = include_str!("../fixtures/dpa1-doubling-model.native.json");

/// The type map of a model for every element.
const ELEMENTS: &str =
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga \
    Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr \
    Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr \
    Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc \
    Lv Ts Og";

fn text(name: &str) -> &'static str {
    match name {
        "dpa1-two-side-model.native.json" => TWO_SIDE,
        "dpa1-one-side-model.native.json" => ONE_SIDE,
        "dpa1-tight-model.native.json" => TIGHT,
        "dpa1-doubling-model.native.json" => DOUBLING,
        _ => panic!("no fixture {name}"),
    }
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("../fixtures/dpa1-deepmd-reference.json")).unwrap()
}

fn read(text: &str) -> Dpa1Model {
    serde_json::from_str(text).unwrap()
}

fn potential(model: &Dpa1Model) -> NativePotential {
    NativePotential::new(model.folded().unwrap()).unwrap()
}

fn eval(model: &Dpa1Model, frame: &Frame) -> Evaluation {
    potential(model).eval(frame).unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance * (1.0 + a.abs().max(b.abs())),
        "{a:.16e} != {b:.16e} (tol {tolerance:e})"
    );
}

#[test]
fn energy_forces_and_virial_match_deepmd_kit() {
    let reference = reference();
    assert_eq!(reference.deepmd_version, "3.1.3");
    let mut worst = [0.0f64; 3];
    let mut largest = 0.0f64;
    let (mut compared, mut refused) = (0, 0);
    for case in &reference.cases {
        let mut potential = NativePotential::from_json(text(&case.model)).unwrap();
        assert_eq!(potential.metadata().backend, "native-dpa1-v1");
        assert_eq!(potential.model().descriptor.sel, [case.sel]);
        if case.model == "dpa1-tight-model.native.json" {
            // More neighbors than slots: DeePMD-kit's numbers are those of
            // the nearest ones. The CPU evaluator refuses, and says so.
            let error = potential.eval(&case.frame).unwrap_err().to_string();
            assert!(
                error.contains("more than sel=9. The CPU evaluator refuses such a frame; DeePMD-kit keeps the 9 nearest without a message"),
                "{error}"
            );
            refused += 1;
            continue;
        }
        let ours = potential.eval(&case.frame).unwrap();
        let far = |a: &f64, b: &f64| (a - b).abs();
        worst[0] = worst[0].max(far(&ours.energy, &case.energy));
        for (a, b) in ours
            .forces
            .iter()
            .flatten()
            .zip(case.forces.iter().flatten())
        {
            worst[1] = worst[1].max(far(a, b));
            largest = largest.max(b.abs());
        }
        for (a, b) in ours
            .virial
            .iter()
            .flatten()
            .zip(case.virial.iter().flatten())
        {
            worst[2] = worst[2].max(far(a, b));
        }
        compared += 1;
    }
    eprintln!(
        "dpa1 on the CPU against DeePMD-kit: energy within {:.1e} eV, forces {:.1e} eV/A, virial {:.1e} eV",
        worst[0], worst[1], worst[2]
    );
    assert_eq!((compared, refused), (12, 2));
    assert!(
        worst[0] < 1e-12 && worst[1] < 1e-13 && worst[2] < 1e-13,
        "{worst:?}"
    );
    // The forces are not small: the comparison means something.
    assert!(largest > 1e-2, "{largest}");
}

fn deform(f: &Frame, a: usize, b: usize, amount: f64) -> Frame {
    let mut f = f.clone();
    for p in &mut f.positions {
        p[b] += amount * p[a];
    }
    if let Some(cell) = &mut f.cell {
        for row in cell {
            row[b] += amount * row[a];
        }
    }
    f
}

#[test]
fn forces_and_virial_are_the_derivatives_of_the_energy() {
    for (model, periodic) in [(TWO_SIDE, true), (DOUBLING, false)] {
        let mut frame = cluster();
        if periodic {
            // Longer than the reach of the cutoff in every direction.
            frame.cell = Some([[5.1, 0.0, 0.0], [0.4, 4.9, 0.0], [-0.3, 0.2, 5.3]]);
            for kind in &mut frame.species {
                *kind = if kind == "O" { "O" } else { "H" }.into();
            }
        }
        let mut potential = NativePotential::from_json(model).unwrap();
        let mut energy = |f: &Frame| potential.eval(f).unwrap();
        let result = energy(&frame);
        let h = 2e-5;
        for i in 0..frame.positions.len() {
            for a in 0..3 {
                let (mut plus, mut minus) = (frame.clone(), frame.clone());
                plus.positions[i][a] += h;
                minus.positions[i][a] -= h;
                let slope = (energy(&plus).energy - energy(&minus).energy) / (2.0 * h);
                close(result.forces[i][a], -slope, 2e-8);
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let (plus, minus) = (deform(&frame, a, b, h), deform(&frame, a, b, -h));
                let slope = (energy(&plus).energy - energy(&minus).energy) / (2.0 * h);
                close(result.virial[a][b], -slope, 3e-8);
            }
        }
    }
}

/// Seven atoms of four types; every pair is within the cutoff of 4 Å of the
/// fixtures or beyond it, none near it.
fn cluster() -> Frame {
    Frame {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.1, 0.2, -0.1],
            [-0.3, 1.2, 0.4],
            [0.5, -0.6, 1.3],
            [-0.9, -0.7, -0.5],
            [0.8, 1.0, 0.9],
            [2.4, 2.1, -0.6],
        ],
        species: ["O", "H", "Ca", "P", "H", "O", "Ca"]
            .map(String::from)
            .to_vec(),
        cell: None,
        units: Units::EvAngstrom,
    }
}

/// A net as DeePMD-kit defines it, written out.
fn net(network: &Network, mut x: Vec<f64>) -> Vec<f64> {
    for layer in &network.layers {
        assert_eq!(layer.weights.len(), x.len());
        let width = layer.bias.len();
        let y = (0..width)
            .map(|o| {
                let sum: f64 = x.iter().zip(&layer.weights).map(|(x, w)| x * w[o]).sum();
                let value = match layer.activation {
                    Activation::Tanh => (sum + layer.bias[o]).tanh(),
                    Activation::Linear => sum + layer.bias[o],
                    _ => panic!("not in these models"),
                };
                let step = layer.timestep.as_ref().map_or(1.0, |dt| dt[o]);
                let handed_on = match layer.residual {
                    Residual::None => 0.0,
                    Residual::Identity => x[o],
                    Residual::Concat2 => x[o % x.len()],
                };
                value * step + handed_on
            })
            .collect();
        x = y;
    }
    x
}

/// The energy of a frame without a cell from the definition of the model with
/// its shared nets, nothing folded.
fn written_out(model: &Dpa1Model, frame: &Frame) -> f64 {
    let d = &model.descriptor;
    let kinds: Vec<usize> = frame
        .species
        .iter()
        .map(|s| model.type_map.iter().position(|t| t == s).unwrap())
        .collect();
    let embedded = |kind: usize| {
        let one_hot = (0..model.type_map.len()).map(|t| f64::from(t == kind));
        net(&d.type_embedding, one_hot.collect())
    };
    let mut energy = 0.0;
    for (i, center) in frame.positions.iter().enumerate() {
        let std = d.normalization[kinds[i]].std;
        let mut b: Vec<[f64; 4]> = Vec::new();
        for (j, other) in frame.positions.iter().enumerate() {
            let v: [f64; 3] = std::array::from_fn(|a| other[a] - center[a]);
            let r = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if i == j || r >= d.rcut {
                continue;
            }
            let u = ((r - d.rcut_smth) / (d.rcut - d.rcut_smth)).max(0.0);
            let s = (u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0) / r;
            let row = [
                s / std[0],
                s * v[0] / r / std[1],
                s * v[1] / r / std[2],
                s * v[2] / r / std[3],
            ];
            // The radial entry, the type of the neighbor, that of the center.
            let mut input = vec![row[0]];
            input.extend(embedded(kinds[j]));
            if !d.type_one_side {
                input.extend(embedded(kinds[i]));
            }
            let g = net(&d.embedding, input);
            b.resize(g.len(), [0.0; 4]);
            for (b, g) in b.iter_mut().zip(g) {
                for a in 0..4 {
                    b[a] += g * row[a] / d.sel[0] as f64;
                }
            }
        }
        b.resize(d.embedding.layers.last().unwrap().bias.len(), [0.0; 4]);
        let mut input: Vec<f64> = b
            .iter()
            .flat_map(|x| {
                b[..d.axis_neuron]
                    .iter()
                    .map(move |y| (0..4).map(|a| x[a] * y[a]).sum())
            })
            .collect();
        if d.concat_output_tebd {
            input.extend(embedded(kinds[i]));
        }
        energy += net(&model.fitting, input)[0] + model.atom_energy_bias[kinds[i]];
    }
    energy
}

fn layer(input: usize, output: usize, linear: bool, residual: Residual, seed: usize) -> Layer {
    let value = |k: usize| ((seed * 7919 + k * 104729 + 13) % 2003) as f64 / 1001.5 - 1.0;
    Layer {
        weights: (0..input)
            .map(|i| (0..output).map(|o| 0.5 * value(i * output + o)).collect())
            .collect(),
        bias: (0..output).map(|o| 0.3 * value(9000 + o)).collect(),
        activation: if linear {
            Activation::Linear
        } else {
            Activation::Tanh
        },
        residual,
        timestep: None,
    }
}

/// Four types, a model whose first layers hand on their inputs, the constant
/// ones too: 1 + 2·2 -> 5 in the embedding net and 5·2 + 2 -> 12 in the
/// fitting net.
fn residual_model() -> Dpa1Model {
    Dpa1Model {
        format: "omnimd-native-dpa1".into(),
        version: 1,
        precision: "float64".into(),
        units: Units::EvAngstrom,
        type_map: ["O", "H", "Ca", "P"].map(String::from).to_vec(),
        descriptor: Dpa1Descriptor {
            kind: "dpa1".into(),
            attn_layer: 0,
            tebd_input_mode: "concat".into(),
            rcut: 4.0,
            rcut_smth: 0.5,
            sel: vec![6],
            axis_neuron: 2,
            normalization: (0..4)
                .map(|t| {
                    let w = 0.2 + 0.05 * t as f64;
                    Normalization {
                        mean: [0.0; 4],
                        std: [0.4 - w / 2.0, w, w, w],
                    }
                })
                .collect(),
            type_one_side: false,
            concat_output_tebd: true,
            use_tebd_bias: true,
            type_embedding: Network {
                layers: vec![layer(4, 2, true, Residual::None, 1)],
            },
            embedding: Network {
                layers: vec![
                    layer(5, 5, false, Residual::Identity, 2),
                    layer(5, 5, false, Residual::Identity, 3),
                ],
            },
        },
        fitting: Network {
            layers: vec![
                layer(12, 12, false, Residual::Identity, 4),
                layer(12, 1, true, Residual::None, 5),
            ],
        },
        atom_energy_bias: vec![-1.0, -2.0, -3.0, -4.0],
    }
}

/// The cluster with the types a model has.
fn cluster_for(model: &Dpa1Model) -> Frame {
    let mut frame = cluster();
    for (i, kind) in frame.species.iter_mut().enumerate() {
        *kind = model.type_map[(i * 5 + i / 3) % model.type_map.len()].clone();
    }
    frame
}

#[test]
fn the_folded_model_is_the_shared_nets_as_deepmd_kit_defines_them() {
    let models = [TWO_SIDE, ONE_SIDE, TIGHT, DOUBLING].map(read);
    for model in models.into_iter().chain([residual_model()]) {
        let frame = cluster_for(&model);
        let energy = eval(&model, &frame).energy;
        close(energy, written_out(&model, &frame), 1e-14);
        // The energy is more than the constants of the atoms.
        let mut apart = frame.clone();
        for (i, p) in apart.positions.iter_mut().enumerate() {
            p[0] += 100.0 * i as f64;
        }
        assert!((energy - eval(&model, &apart).energy).abs() > 1e-5);
    }
}

#[test]
fn the_order_of_the_types_and_atoms_does_not_matter() {
    let model = residual_model();
    let frame = cluster_for(&model);
    let e = eval(&model, &frame);
    // The types in another order: the inputs of the type embedding, the
    // normalization and the biases go with them, the shared nets do not.
    let order = [2, 0, 3, 1];
    let mut other = model.clone();
    other.type_map = order.map(|t| model.type_map[t].clone()).to_vec();
    other.descriptor.normalization = order
        .map(|t| model.descriptor.normalization[t].clone())
        .to_vec();
    other.atom_energy_bias = order.map(|t| model.atom_energy_bias[t]).to_vec();
    other.descriptor.type_embedding.layers[0].weights = order
        .map(|t| model.descriptor.type_embedding.layers[0].weights[t].clone())
        .to_vec();
    let mut reversed = frame.clone();
    reversed.positions.reverse();
    reversed.species.reverse();
    let p = eval(&other, &reversed);
    close(p.energy, e.energy, 1e-14);
    for (a, b) in p
        .forces
        .iter()
        .rev()
        .flatten()
        .zip(e.forces.iter().flatten())
    {
        close(*a, *b, 1e-13);
    }
    // The type of a neighbor and that of the center each count.
    for swap in [0, 1] {
        let mut swapped = frame.clone();
        let other = (swap + 1..7)
            .find(|&i| frame.species[i] != frame.species[swap])
            .unwrap();
        swapped.species.swap(swap, other);
        assert!((eval(&model, &swapped).energy - e.energy).abs() > 1e-5);
    }
}

#[test]
fn the_slots_are_for_neighbors_of_any_type() {
    let model = residual_model();
    // Six slots, and six neighbors of every atom: of one type, or of four.
    let mut frame = cluster_for(&model);
    assert!(potential(&model).eval(&frame).is_ok());
    frame.species = vec!["P".into(); 7];
    close(
        eval(&model, &frame).energy,
        written_out(&model, &frame),
        1e-14,
    );
    // One more, whatever its type.
    for kind in ["O", "P"] {
        let mut more = frame.clone();
        more.positions.push([0.4, 0.5, -1.2]);
        more.species.push(kind.into());
        let error = potential(&model).eval(&more).unwrap_err().to_string();
        assert!(
            error.contains("atom 0: 7 neighbors within 4 angstrom, more than sel=6"),
            "{error}"
        );
    }
    // An atom alone has the energy of its type.
    frame.positions.truncate(1);
    frame.species.truncate(1);
    close(
        eval(&model, &frame).energy,
        written_out(&model, &frame),
        1e-15,
    );
}

#[test]
fn a_file_says_what_it_is_and_other_models_are_refused() {
    let file = || serde_json::to_value(residual_model()).unwrap();
    let load = |v: &Value| NativePotential::from_json(&v.to_string()).map(|_| ());
    load(&file()).unwrap();
    // The file as the converter writes it comes back as it was.
    for text in [TWO_SIDE, ONE_SIDE, TIGHT, DOUBLING] {
        let written: Value = serde_json::from_str(text).unwrap();
        assert_eq!(serde_json::to_value(read(text)).unwrap(), written);
    }
    let refused = |name: &str, change: &dyn Fn(&mut Value), why: &str| {
        let mut value = file();
        change(&mut value);
        let error = load(&value).expect_err(name).to_string();
        assert!(error.contains(why), "{name}: {error}");
    };
    let d = |v: &mut Value, key: &str, value: Value| {
        v["descriptor"][key] = value;
    };
    let drop = |v: &mut Value, key: &str| {
        v["descriptor"]
            .as_object_mut()
            .unwrap()
            .remove(key)
            .unwrap();
    };
    refused(
        "attention layers",
        &|v| d(v, "attn_layer", json!(2)),
        "attn_layer 2: omnimd-native-dpa1 v1 has no attention layers",
    );
    for key in [
        "attn_layer",
        "tebd_input_mode",
        "type_one_side",
        "concat_output_tebd",
        "use_tebd_bias",
    ] {
        let why = format!("missing field `{key}`");
        refused(key, &|v| drop(v, key), &why);
    }
    refused(
        "an unknown key of the descriptor",
        &|v| d(v, "attn_dotr", json!(true)),
        "unknown field `attn_dotr`",
    );
    refused(
        "an unknown key of the model",
        &|v| v["attention"] = json!([]),
        "unknown field `attention`",
    );
    refused(
        "a net of the types beside the embedding net",
        &|v| d(v, "tebd_input_mode", json!("strip")),
        "tebd_input_mode \"strip\"",
    );
    refused(
        "another version",
        &|v| v["version"] = json!(2),
        "format/version",
    );
    refused(
        "another descriptor",
        &|v| d(v, "kind", json!("se_e2_a")),
        "unsupported descriptor \"se_e2_a\"",
    );
    refused(
        "slots per type",
        &|v| d(v, "sel", json!([3, 3, 3, 3])),
        "sel must have one entry",
    );
    refused(
        "a mean, which the empty slots would have too",
        &|v| v["descriptor"]["normalization"][1]["mean"][0] = json!(0.1),
        "the means of dpa1 must be zero",
    );
    refused(
        "a bias of the type embedding it says it has not",
        &|v| d(v, "use_tebd_bias", json!(false)),
        "the bias must be zero when use_tebd_bias is false",
    );
    refused(
        "a type embedding of two layers",
        &|v| {
            let layers = v["descriptor"]["type_embedding"]["layers"].as_array_mut();
            let second = serde_json::to_value(layer(2, 2, true, Residual::None, 6)).unwrap();
            layers.unwrap().push(second);
        },
        "type_embedding must have one layer",
    );
    for (key, value) in [
        ("activation", json!("tanh")),
        ("timestep", json!([0.1, 0.1])),
    ] {
        refused(
            key,
            &|v| v["descriptor"]["type_embedding"]["layers"][0][key] = value.clone(),
            "type_embedding must be linear without a timestep",
        );
    }
    refused(
        "a one-sided model with the inputs of a two-sided one",
        &|v| d(v, "type_one_side", json!(true)),
        "embedding",
    );
    refused(
        "a fitting net without the type of the center",
        &|v| d(v, "concat_output_tebd", json!(false)),
        "fitting",
    );
    refused(
        "a fitting net per type",
        &|v| v["fitting"] = json!([v["fitting"]]),
        "native model JSON",
    );
    refused(
        "too many axis neurons",
        &|v| d(v, "axis_neuron", json!(6)),
        "axis_neuron must be in 1..=embedding width",
    );
    refused(
        "a bias too few",
        &|v| {
            v["atom_energy_bias"].as_array_mut().unwrap().pop();
        },
        "atom_energy_bias",
    );
}

#[test]
fn the_limit_is_on_the_numbers_the_folded_nets_have() {
    let count = |net: &Network| -> usize {
        let of = |l: &Layer| {
            l.weights.iter().map(Vec::len).sum::<usize>()
                + l.bias.len()
                + l.timestep.as_ref().map_or(0, Vec::len)
        };
        net.layers.iter().map(of).sum()
    };
    // With and without the layer in front, one-sided, without the output.
    let models = [TWO_SIDE, ONE_SIDE, TIGHT, DOUBLING].map(read);
    for model in models.into_iter().chain([residual_model()]) {
        let folded = model.folded().unwrap();
        let nets = folded.descriptor.embedding.iter().flatten();
        let made: usize = nets.chain(&folded.fitting).map(count).sum();
        assert_eq!(model.folded_numbers(), made);
    }
    // The widths DeePMD-kit's documentation has, for `n` types.
    let model = |n: usize| {
        let mut model = residual_model();
        let elements = ELEMENTS;
        model.type_map = elements
            .split_whitespace()
            .take(n)
            .map(String::from)
            .collect();
        let plain = |i, o| layer(i, o, false, Residual::None, i + o);
        let twice = |i| layer(i, 2 * i, false, Residual::Concat2, i);
        let same = |i| layer(i, i, false, Residual::Identity, i);
        let d = &mut model.descriptor;
        d.axis_neuron = 16;
        d.normalization = vec![d.normalization[0].clone(); n];
        d.type_embedding.layers = vec![layer(n, 8, true, Residual::None, 1)];
        d.embedding.layers = vec![plain(17, 25), twice(25), twice(50)];
        let output = layer(240, 1, true, Residual::None, 5);
        model.fitting.layers = vec![plain(1608, 240), same(240), same(240), output];
        model.atom_energy_bias = vec![0.0; n];
        model
    };
    let numbers =
        118 * 118 * (2 * 25 + 26 * 50 + 51 * 100) + 118 * (1601 * 240 + 2 * 241 * 240 + 241);
    assert_eq!(model(118).folded_numbers(), numbers);
    assert!(numbers < MAX_FOLDED, "{numbers}");
    // Over it, and refused before anything of that size is made.
    let mut large = model(118);
    let wide = |i, o| layer(i, o, false, Residual::None, i + o);
    large.descriptor.embedding.layers = vec![wide(17, 100), wide(100, 200)];
    large.fitting.layers = vec![wide(3208, 240), layer(240, 1, true, Residual::None, 5)];
    let error = large.folded().unwrap_err().to_string();
    let numbers = large.folded_numbers();
    assert!(numbers > MAX_FOLDED);
    assert!(
        error.contains(&format!(
            "the nets of 118 types would take {numbers} numbers"
        )),
        "{error}"
    );
}

/// What the user of `omnimd-native-eval` sees.
#[test]
fn the_program_says_that_it_refuses_what_deepmd_kit_cuts() {
    let run = |model: &str, frame: &Frame| {
        let mut program = Command::new(env!("CARGO_BIN_EXE_omnimd-native-eval"))
            .arg(format!("{}/fixtures/{model}", env!("CARGO_MANIFEST_DIR")))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let line = serde_json::to_string(frame).unwrap() + "\n";
        let mut input = program.stdin.take().unwrap();
        input.write_all(line.as_bytes()).unwrap();
        drop(input);
        program.wait_with_output().unwrap()
    };
    for case in reference().cases {
        let output = run(&case.model, &case.frame);
        let error = String::from_utf8(output.stderr).unwrap();
        if case.model == "dpa1-tight-model.native.json" {
            assert_eq!(output.status.code(), Some(1));
            assert!(output.stdout.is_empty());
            assert!(
                error.starts_with("frame line 1: neighbor capacity overflow at atom")
                    && error.contains("The CPU evaluator refuses such a frame; DeePMD-kit keeps the 9 nearest without a message"),
                "{error}"
            );
        } else {
            assert!(output.status.success(), "{error}");
            let ours: Evaluation = serde_json::from_slice(&output.stdout).unwrap();
            assert!((ours.energy - case.energy).abs() < 1e-12);
        }
    }
}

/// Before any device is opened, so this runs without one.
#[cfg(feature = "gpu")]
#[test]
fn the_gpu_potential_refuses_dpa1_and_names_the_way() {
    use omnimd_native::gpu_model::{open, open_committee};
    let model = residual_model().folded().unwrap();
    let said = [
        open(&model, 0, Default::default()).err().unwrap(),
        open_committee(&[&model, &model], 0, Default::default())
            .err()
            .unwrap(),
    ];
    for error in said.map(|e| e.to_string()) {
        assert!(
            error.contains("the GPU potential has no dpa1 descriptor yet: only the CPU evaluator (device \"cpu\") does"),
            "{error}"
        );
    }
}

/// The constructors that take a device refuse it too. Skips without one.
#[cfg(feature = "gpu")]
#[test]
fn the_constructors_on_a_device_refuse_dpa1() {
    use omnimd_native::{gpu_model::GpuPotential, gpu_train::GpuTrainer};
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let device = std::sync::Arc::new(omnimd_gpu::Device::new(0).unwrap());
    let model = residual_model().folded().unwrap();
    let potential = GpuPotential::<f64>::new(&model, device.clone()).err();
    let trainer = GpuTrainer::<f64>::new(&model, device).err();
    for (error, what) in [
        (potential, "the GPU potential"),
        (trainer, "the GPU trainer"),
    ] {
        let error = error.unwrap().to_string();
        assert!(
            error.contains(&format!("{what} has no dpa1 descriptor yet")),
            "{error}"
        );
    }
}

#[test]
fn what_has_no_dpa1_yet_says_so() {
    let model = residual_model().folded().unwrap();
    let said = [
        ParameterLayout::new(&model).err().unwrap(),
        ReadoutBasis::new(&model, false).err().unwrap(),
    ];
    for error in said.map(|e| e.to_string()) {
        assert!(
            error.contains("supports the se_e2_a descriptor only, not dpa1"),
            "{error}"
        );
    }
    // The folded model is no file, and the file no folded model.
    let error = serde_json::to_string(&model).unwrap_err().to_string();
    assert!(error.contains("Dpa1Model"), "{error}");
    let error = serde_json::from_str::<Model>(ONE_SIDE).unwrap_err();
    assert!(error.to_string().contains("Dpa1Model"), "{error}");
    // Nor is it a descriptor of a hybrid.
    let mut hybrid: Model =
        serde_json::from_str(include_str!("../fixtures/hybrid-model.native.json")).unwrap();
    hybrid.descriptor.list[0].kind = "dpa1".into();
    let error = NativePotential::new(hybrid).err().unwrap().to_string();
    assert!(error.contains("unsupported descriptor \"dpa1\""), "{error}");
}
