//! The gradient of a loss of energy, forces and virial for the shared
//! parameters of a dpa1 model: against DeePMD-kit's and against finite
//! differences of the evaluator, which has the folded nets.
use omnimd_ml_contract::{Evaluation, Frame, Potential, Units};
use omnimd_native::{
    dpa1::{Dpa1Descriptor, Dpa1Model},
    dpa1_gradient::{dpa1_frame_gradient, Dpa1Layout, Dpa1Network, Dpa1Parameter},
    full_gradient::ParameterField,
    full_training::VirialLoss,
    training::{Split, TrainConfig},
    training_data::{DatasetFrame, Labels},
    Activation, Layer, NativePotential, Network, Normalization, Residual,
};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(serde::Deserialize)]
struct Reference {
    deepmd_version: String,
    weights: Weights,
    cases: Vec<Case>,
}

/// Of a (dE/N)² + b mean(dF²) + c mean((dV/N)²), in eV and Å.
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
    labels: CaseLabels,
    loss: f64,
    /// The parameters by the names they have in DeePMD-kit's PyTorch model.
    gradient: BTreeMap<String, Value>,
}

#[derive(serde::Deserialize)]
struct CaseLabels {
    energy: f64,
    forces: Vec<[f64; 3]>,
    virial: [[f64; 3]; 3],
}

fn model(name: &str) -> Dpa1Model {
    let text = match name {
        "dpa1-two-side-model.native.json" => {
            include_str!("../fixtures/dpa1-two-side-model.native.json")
        }
        "dpa1-one-side-model.native.json" => {
            include_str!("../fixtures/dpa1-one-side-model.native.json")
        }
        "dpa1-doubling-model.native.json" => {
            include_str!("../fixtures/dpa1-doubling-model.native.json")
        }
        "dpa1-tight-model.native.json" => include_str!("../fixtures/dpa1-tight-model.native.json"),
        _ => panic!("no fixture {name}"),
    };
    serde_json::from_str(text).unwrap()
}

fn loss(energy_weight: f64, force_weight: f64) -> TrainConfig {
    TrainConfig {
        split: Split::Explicit {
            validation_ids: Vec::new(),
        },
        fit_bias: false,
        energy_weight,
        force_weight,
        energy_scale_ev_per_atom: 1.0,
        force_scale_ev_per_angstrom: 1.0,
        ridge_inverse_ev2: 0.0,
        rank_rtol: 1e-12,
    }
}

fn virial_loss(weight: f64) -> VirialLoss {
    VirialLoss {
        weight,
        scale_ev_per_atom: 1.0,
    }
}

fn record(frame: Frame, energy: f64, forces: Vec<[f64; 3]>, virial: [[f64; 3]; 3]) -> DatasetFrame {
    DatasetFrame {
        index: 0,
        id: "0".into(),
        frame,
        labels: Labels {
            energy: Some(energy),
            forces: Some(forces),
            virial: Some(virial),
        },
    }
}

/// The name of the array of a parameter in DeePMD-kit, and its place there.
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

fn numbers(value: &Value) -> usize {
    match value {
        Value::Array(rows) => rows.iter().map(numbers).sum(),
        _ => 1,
    }
}

#[test]
fn the_gradient_is_deepmd_kits() {
    let reference: Reference = serde_json::from_str(include_str!(
        "../fixtures/dpa1-gradient-deepmd-reference.json"
    ))
    .unwrap();
    assert_eq!(reference.deepmd_version, "3.1.3");
    let w = &reference.weights;
    let (mut worst, mut worst_loss) = (0.0_f64, 0.0_f64);
    let cases = reference.cases.len();
    let mut arrays = 0;
    for case in reference.cases {
        let model = model(&case.model);
        let labels = case.labels;
        let record = record(case.frame, labels.energy, labels.forces, labels.virial);
        let (objective, gradient) = dpa1_frame_gradient(
            &model,
            &record,
            &loss(w.energy, w.force),
            Some(&virial_loss(w.virial)),
            1,
        )
        .unwrap();
        worst_loss = worst_loss.max((objective - case.loss).abs() / case.loss);

        // The same parameters, each once.
        let layout = Dpa1Layout::new(&model).unwrap();
        assert_eq!(layout.parameters.len(), gradient.len());
        let count: usize = case.gradient.values().map(numbers).sum();
        assert_eq!(gradient.len(), count, "{}", case.model);
        let mut seen = std::collections::HashSet::new();
        // By array: the largest difference and the largest entry.
        let mut scales = BTreeMap::<String, (f64, f64)>::new();
        for (p, ours) in layout.parameters.iter().zip(&gradient) {
            let (array, first, second) = place(p);
            assert!(seen.insert((array.clone(), first, second)));
            let values = case.gradient.get(&array);
            let row = &values.unwrap_or_else(|| panic!("DeePMD-kit has no {array}"))[first];
            let theirs = second.map_or(row, |i| &row[i]).as_f64().unwrap();
            let (off, scale) = scales.entry(array).or_default();
            *off = off.max((ours - theirs).abs());
            *scale = scale.max(theirs.abs());
        }
        assert_eq!(scales.len(), case.gradient.len());
        arrays += scales.len();
        for (array, (off, scale)) in scales {
            // Every array has a gradient that is worth comparing.
            assert!(scale > 1e-6, "{} {array}: {scale:e}", case.model);
            assert!(
                off <= 1e-9 * scale,
                "{} {array}: off by {off:e} of {scale:e}",
                case.model
            );
            worst = worst.max(off / scale);
        }
    }
    eprintln!(
        "dpa1 gradient against DeePMD-kit: {arrays} arrays, the worst within {worst:.1e} of its largest entry, the loss within {worst_loss:.1e}"
    );
    assert_eq!((cases, arrays), (7, 96));
    assert!(worst_loss < 1e-12, "{worst_loss:e}");
}

fn layer(input: usize, output: usize, activation: Activation, residual: Residual) -> Layer {
    let value = |k: usize| ((input * 7919 + k * 104729 + 13 * output) % 2003) as f64 / 1001.5 - 1.0;
    Layer {
        weights: (0..input)
            .map(|i| (0..output).map(|o| 0.6 * value(i * output + o)).collect())
            .collect(),
        bias: (0..output).map(|o| 0.4 * value(900 + o)).collect(),
        activation,
        residual,
        timestep: None,
    }
}

/// Small models that together have every way a parameter goes into the energy.
/// The first: both types in the embedding net and that of the center in the
/// fitting net, a type embedding with a bias that hands on the one-hot
/// vector, a first layer of the embedding net that hands on its inputs, the
/// types among them, twice, timesteps in both nets. The second has a type embedding without a
/// bias, tells the embedding net the neighbor's type only and the fitting net
/// nothing, and has a linear layer in the middle.
fn small_models() -> [Dpa1Model; 2] {
    use Activation::{Linear, Tanh};
    use Residual::{Concat2, Identity, None as Plain};
    let steps = |mut l: Layer| {
        l.timestep = Some((0..l.bias.len()).map(|o| 0.8 + 0.1 * o as f64).collect());
        l
    };
    let first = Dpa1Model {
        format: "omnimd-native-dpa1".into(),
        version: 1,
        precision: "float64".into(),
        units: Units::EvAngstrom,
        type_map: ["O", "H", "Ca"].map(String::from).to_vec(),
        descriptor: Dpa1Descriptor {
            kind: "dpa1".into(),
            attn_layer: 0,
            tebd_input_mode: "concat".into(),
            rcut: 4.0,
            rcut_smth: 0.5,
            sel: vec![40],
            axis_neuron: 2,
            normalization: (0..3)
                .map(|t| Normalization {
                    mean: [0.0; 4],
                    std: [0.1 + 0.02 * t as f64, 0.07, 0.07, 0.07],
                })
                .collect(),
            type_one_side: false,
            concat_output_tebd: true,
            use_tebd_bias: true,
            type_embedding: Network {
                layers: vec![layer(3, 3, Linear, Identity)],
            },
            embedding: Network {
                layers: vec![
                    steps(layer(7, 14, Tanh, Concat2)),
                    layer(14, 6, Tanh, Plain),
                ],
            },
        },
        fitting: Network {
            layers: vec![
                layer(15, 4, Tanh, Plain),
                steps(layer(4, 4, Tanh, Identity)),
                layer(4, 1, Linear, Plain),
            ],
        },
        atom_energy_bias: vec![-1.0, -2.0, -3.0],
    };
    let mut second = first.clone();
    let d = &mut second.descriptor;
    d.type_one_side = true;
    d.concat_output_tebd = false;
    d.use_tebd_bias = false;
    d.type_embedding.layers = vec![layer(3, 2, Linear, Plain)];
    d.type_embedding.layers[0].bias = vec![0.0; 2];
    d.embedding.layers = vec![layer(3, 3, Tanh, Identity), layer(3, 4, Linear, Plain)];
    second.fitting.layers = vec![layer(8, 3, Tanh, Plain), layer(3, 1, Linear, Plain)];
    [first, second]
}

/// Four atoms; with the cell every atom has images of itself in reach.
fn frame(periodic: bool) -> Frame {
    Frame {
        positions: vec![
            [0.0, 0.0, 0.0],
            [1.1, 0.2, -0.1],
            [-0.3, 1.2, 0.4],
            [0.5, -0.6, 1.3],
        ],
        species: ["O", "H", "Ca", "H"].map(String::from).to_vec(),
        cell: periodic.then_some([[3.7, 0.0, 0.0], [0.3, 3.9, 0.0], [-0.2, 0.1, 3.8]]),
        units: Units::EvAngstrom,
    }
}

fn eval(model: &Dpa1Model, frame: &Frame) -> Evaluation {
    NativePotential::new(model.folded().unwrap())
        .unwrap()
        .eval(frame)
        .unwrap()
}

/// The loss written out, of the evaluator.
fn objective(model: &Dpa1Model, record: &DatasetFrame, [a, b, c]: [f64; 3]) -> f64 {
    let p = eval(model, &record.frame);
    let labels = &record.labels;
    let atoms = record.frame.positions.len() as f64;
    let squares = |x: &[[f64; 3]], y: &[[f64; 3]]| -> f64 {
        let pairs = x.iter().flatten().zip(y.iter().flatten());
        pairs.map(|(x, y)| (x - y).powi(2)).sum()
    };
    a * ((p.energy - labels.energy.unwrap()) / atoms).powi(2)
        + b * squares(&p.forces, labels.forces.as_ref().unwrap()) / (3.0 * atoms)
        + c * squares(&p.virial, labels.virial.as_ref().unwrap()) / 9.0 / atoms.powi(2)
}

#[test]
fn the_gradient_is_the_slope_of_the_loss_for_every_parameter() {
    for (which, model) in small_models().iter().enumerate() {
        let layout = Dpa1Layout::new(model).unwrap();
        let values = layout.values(model);
        for periodic in [false, true] {
            let frame = frame(periodic);
            let p = eval(model, &frame);
            let mut wave = (1..).map(|k| (k as f64 * 0.618).sin());
            let mut near = |x: f64| x + 0.2 * wave.next().unwrap();
            let forces = p.forces.iter().map(|f| f.map(&mut near)).collect();
            let virial = p.virial.map(|v| v.map(&mut near));
            let record = record(frame, near(p.energy) + 1.0, forces, virial);
            for weights in [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.7, 1.3, 0.4],
            ] {
                let [a, b, c] = weights;
                let strain = virial_loss(c);
                let (value, gradient) = dpa1_frame_gradient(
                    model,
                    &record,
                    &loss(a, b),
                    (c > 0.0).then_some(&strain),
                    1,
                )
                .unwrap();
                let direct = objective(model, &record, weights);
                assert!((value - direct).abs() < 1e-12 * (1.0 + direct));
                let largest = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
                assert!(largest > 1e-3, "{largest:e}");
                for (i, g) in gradient.iter().enumerate() {
                    let h = 1e-5;
                    let slope = |step: f64| {
                        let mut moved = model.clone();
                        let mut v = values.clone();
                        v[i] += step;
                        layout.apply(&mut moved, &v).unwrap();
                        objective(&moved, &record, weights)
                    };
                    let fd = (slope(h) - slope(-h)) / (2.0 * h);
                    assert!(
                        (g - fd).abs() < 1e-7 * (largest + fd.abs()),
                        "model {which}, periodic {periodic}, {weights:?}, {:?}: {g:e} and {fd:e}",
                        layout.parameters[i]
                    );
                }
            }
        }
    }
}

#[test]
fn the_type_embedding_has_the_bias_only_if_the_model_says_so() {
    for model in small_models() {
        let layout = Dpa1Layout::new(&model).unwrap();
        let biases = layout.parameters.iter().filter(|p| {
            p.network == Dpa1Network::TypeEmbedding
                && matches!(p.field, ParameterField::Bias { .. })
        });
        let with_bias = model.descriptor.use_tebd_bias;
        assert_eq!(biases.count(), if with_bias { 3 } else { 0 });
        // Written back, the parameters are the model.
        let values = layout.values(&model);
        let mut other = model.clone();
        let moved: Vec<f64> = values.iter().map(|x| x + 0.25).collect();
        layout.apply(&mut other, &moved).unwrap();
        assert_eq!(layout.values(&other), moved);
        assert_eq!(
            other.descriptor.type_embedding.layers[0].bias[0] == 0.0,
            !with_bias
        );
        layout.apply(&mut other, &values).unwrap();
        assert_eq!(other, model);
    }
}

#[test]
fn what_the_gradient_does_not_do_is_refused() {
    let gradient = |model: &Dpa1Model, record: &DatasetFrame| {
        dpa1_frame_gradient(model, record, &loss(1.0, 1.0), None, 1)
    };
    let [model, _] = small_models();
    let labelled = |frame: Frame| {
        let p = eval(&model, &frame);
        record(frame, p.energy, p.forces, p.virial)
    };
    let crystal = labelled(frame(true));
    assert!(gradient(&model, &crystal).is_ok());

    // More neighbors than slots, like the evaluator.
    let mut full = model.clone();
    full.descriptor.sel = vec![9];
    let error = gradient(&full, &crystal).unwrap_err().to_string();
    assert!(error.contains("more than sel=9"), "{error}");

    // The evaluator has these layers, the gradient has not.
    let mut others = [model.clone(), model.clone(), model.clone()];
    others[0].fitting.layers[0].activation = Activation::Sigmoid;
    others[1].fitting.layers[0].activation = Activation::Softplus;
    others[2].descriptor.embedding.layers[1].activation = Activation::Sigmoid;
    for other in &others {
        eval(other, &crystal.frame);
        let error = gradient(other, &crystal).unwrap_err().to_string();
        assert!(error.contains("tanh and linear"), "{error}");
    }

    // A label that the loss needs and the frame has not, and no loss at all.
    let refused = |record: &DatasetFrame, loss: &TrainConfig, virial: Option<&VirialLoss>| {
        let result = dpa1_frame_gradient(&model, record, loss, virial, 1);
        result.unwrap_err().to_string()
    };
    let mut unlabelled = crystal.clone();
    unlabelled.labels.virial = None;
    assert!(gradient(&model, &unlabelled).is_ok());
    let error = refused(&unlabelled, &loss(1.0, 1.0), Some(&virial_loss(1.0)));
    assert!(error.contains("nine finite virial labels"), "{error}");
    let mut short = crystal.clone();
    short.labels.forces.as_mut().unwrap().pop();
    let error = refused(&short, &loss(1.0, 1.0), None);
    assert!(error.contains("all force labels"), "{error}");
    let error = refused(&crystal, &loss(0.0, 0.0), None);
    assert!(error.contains("invalid training loss weights"), "{error}");

    let layout = Dpa1Layout::new(&model).unwrap();
    let mut values = layout.values(&model);
    assert!(layout.apply(&mut model.clone(), &values[1..]).is_err());
    values[0] = f64::NAN;
    assert!(layout.apply(&mut model.clone(), &values).is_err());
}

/// The mean over the frames of a batch and the scales of the loss: each is a
/// factor of the weights.
#[test]
fn the_scales_and_the_number_of_frames_divide_the_loss() {
    let [model, _] = small_models();
    let frame = frame(true);
    let p = eval(&model, &frame);
    let forces = p.forces.iter().map(|f| f.map(|x| 0.8 * x + 0.1));
    let record = record(
        frame,
        p.energy - 0.7,
        forces.collect(),
        p.virial.map(|v| v.map(|x| 0.9 * x - 0.2)),
    );
    let mut config = loss(0.7, 1.3);
    config.energy_scale_ev_per_atom = 0.5;
    config.force_scale_ev_per_angstrom = 0.25;
    let mut strain = virial_loss(0.4);
    strain.scale_ev_per_atom = 2.0;
    let of = |config: &TrainConfig, strain: &VirialLoss, frames: usize| {
        dpa1_frame_gradient(&model, &record, config, Some(strain), frames).unwrap()
    };
    let (value, gradient) = of(&config, &strain, 3);
    let weights = [0.7 / 0.25, 1.3 / 0.0625, 0.4 / 4.0].map(|w: f64| w / 3.0);
    let direct = objective(&model, &record, weights);
    assert!((value - direct).abs() < 1e-12 * direct);
    let [a, b, c] = weights;
    let (_, plain) = of(&loss(a, b), &virial_loss(c), 1);
    let largest = plain.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    for (g, plain) in gradient.iter().zip(&plain) {
        assert!((g - plain).abs() < 1e-12 * largest);
    }
}

#[test]
fn an_atom_without_neighbors_counts_with_its_constant() {
    let [model, _] = small_models();
    let mut alone = frame(false);
    alone.positions.truncate(1);
    alone.species.truncate(1);
    let p = eval(&model, &alone);
    let record = record(alone, p.energy - 0.5, p.forces, p.virial);
    let (_, gradient) = dpa1_frame_gradient(&model, &record, &loss(1.0, 1.0), None, 1).unwrap();
    let layout = Dpa1Layout::new(&model).unwrap();
    let largest = |network: Dpa1Network| {
        let of = layout.parameters.iter().zip(&gradient);
        of.filter(|(p, _)| p.network == network)
            .fold(0.0_f64, |m, (_, g)| m.max(g.abs()))
    };
    // Its type reaches the fitting net, the embedding net has no input.
    assert!(largest(Dpa1Network::Fitting) > 1e-3);
    assert!(largest(Dpa1Network::TypeEmbedding) > 1e-3);
    assert_eq!(largest(Dpa1Network::Embedding), 0.0);
}
