//! What a training of a dpa1 model needs before its first step and when it
//! writes a file: the `model` section, fresh parameters, the selection and
//! statistics from the dataset, the file with the shared nets, and the order
//! of the parameters. Nothing here needs a device, and nothing is trained.
use omnimd_ml_contract::{Frame, Potential, Units};
use omnimd_native::{
    dpa1::Dpa1Model,
    dpa1_gradient::{Dpa1Layout, Dpa1Network},
    model_init::{initialize_dpa1, Dpa1ModelSpec, Dpa1Sel, Dpa1Spec, ModelSection},
    stats::{dpa1_env_mat_stat, energy_bias, neighbor_stat, neighbor_stat_any_type},
    training_data::Dataset,
    Activation, NativeModel, NativePotential, Network, Normalization, Residual,
};
use serde_json::{json, Value};
use std::path::Path;

const DPA1_FILES: [&str; 4] = [
    include_str!("../fixtures/dpa1-two-side-model.native.json"),
    include_str!("../fixtures/dpa1-one-side-model.native.json"),
    include_str!("../fixtures/dpa1-tight-model.native.json"),
    include_str!("../fixtures/dpa1-doubling-model.native.json"),
];
const OTHER_FILES: [&str; 3] = [
    include_str!("../fixtures/hybrid-model.native.json"),
    include_str!("../fixtures/se-r-model.native.json"),
    include_str!("../fixtures/se-e3-model.native.json"),
];

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

/// A `model` section with these keys in its descriptor beside the type and
/// `attn_layer` 0.
fn section(keys: Value) -> Value {
    let mut descriptor = json!({"type": "dpa1", "attn_layer": 0});
    for (key, value) in keys.as_object().unwrap() {
        descriptor[key] = value.clone();
    }
    json!({
        "type_map": ["O", "H", "C"],
        "descriptor": descriptor,
        "fitting_net": {"neuron": [8, 8], "seed": 3}
    })
}

fn read(section: Value) -> Dpa1ModelSpec {
    match serde_json::from_value::<ModelSection>(section).unwrap() {
        ModelSection::Dpa1(spec) => spec,
        ModelSection::PerType(_) => panic!("read as another descriptor"),
    }
}

fn error(section: Value) -> String {
    let read = serde_json::from_value::<ModelSection>(section);
    read.unwrap_err().to_string()
}

fn unit(ntypes: usize) -> Vec<Normalization> {
    let entry = Normalization {
        mean: [0.0; 4],
        std: [0.2, 0.1, 0.1, 0.1],
    };
    vec![entry; ntypes]
}

fn fresh(spec: &Dpa1ModelSpec) -> Dpa1Model {
    let ntypes = spec.type_map.len();
    initialize_dpa1(spec, 12, unit(ntypes), vec![-1.0; ntypes]).unwrap()
}

#[test]
fn a_section_has_deepmd_kits_defaults_and_names() {
    let defaults = Dpa1Spec {
        sel: Dpa1Sel::Auto(1.1),
        rcut: 6.0,
        rcut_smth: 0.5,
        neuron: vec![10, 20, 40],
        axis_neuron: 4,
        resnet_dt: false,
        type_one_side: false,
        concat_output_tebd: true,
        tebd_dim: 8,
        use_tebd_bias: false,
        seed: 0,
    };
    assert_eq!(read(section(json!({}))).descriptor, defaults);
    let older = read(section(json!({"type": "se_atten", "seed": null})));
    assert_eq!(older.descriptor, defaults);

    let written = read(section(json!({
        "sel": 120, "rcut": 5.0, "rcut_smth": 1.0, "neuron": [4, 8], "n_axis_neuron": 2,
        "resnet_dt": true, "type_one_side": true, "concat_output_tebd": false,
        "tebd_dim": 3, "use_tebd_bias": true, "seed": 7
    })));
    let expected = Dpa1Spec {
        sel: Dpa1Sel::Slots(120),
        rcut: 5.0,
        rcut_smth: 1.0,
        neuron: vec![4, 8],
        axis_neuron: 2,
        resnet_dt: true,
        type_one_side: true,
        concat_output_tebd: false,
        tebd_dim: 3,
        use_tebd_bias: true,
        seed: 7,
    };
    assert_eq!(written.descriptor, expected);
    let auto = read(section(json!({"sel": "auto:1.5"})));
    assert_eq!(auto.descriptor.sel, Dpa1Sel::Auto(1.5));

    // Without attention layers nothing reads their options; the values that
    // are built may be written out.
    let same = read(section(json!({
        "attn": 64, "attn_dotr": false, "ln_eps": 1e-3, "normalize": false,
        "scaling_factor": 2.0, "smooth_type_embedding": true, "smooth_type_embdding": true,
        "temperature": 0.5, "trainable_ln": false,
        "attn_mask": false, "tebd_input_mode": "concat", "stripped_type_embedding": null,
        "set_davg_zero": true, "use_econf_tebd": false, "exclude_types": [],
        "env_protection": 0.0, "trainable": true, "activation_function": "tanh",
        "precision": "float64"
    })));
    assert_eq!(same.descriptor, defaults);
    // The older key for the mode decides, as in DeePMD-kit.
    let mode = json!({"tebd_input_mode": "strip", "stripped_type_embedding": false});
    assert_eq!(read(section(mode)).descriptor, defaults);
}

#[test]
fn what_is_not_built_is_refused_by_its_name() {
    let mut left_out = section(json!({}));
    let descriptor = left_out["descriptor"].as_object_mut().unwrap();
    descriptor.remove("attn_layer");
    let message = error(left_out);
    assert!(
        message.contains("descriptor: attn_layer must be written as 0"),
        "{message}"
    );
    for (key, value) in [
        ("attn_layer", json!(2)),
        ("attn_mask", json!(true)),
        ("tebd_input_mode", json!("strip")),
        ("stripped_type_embedding", json!(true)),
        ("set_davg_zero", json!(false)),
        ("use_econf_tebd", json!(true)),
        ("exclude_types", json!([[0, 1]])),
        ("env_protection", json!(1e-6)),
        ("trainable", json!(false)),
        ("activation_function", json!("gelu")),
        ("precision", json!("float32")),
        ("sel", json!([60, 30, 30])),
        ("sel", json!(0)),
        ("sel", json!("auto:x")),
        ("rcut_smooth", json!(0.5)),
    ] {
        let mut keys = json!({});
        keys[key] = value;
        let message = error(section(keys));
        assert!(message.starts_with("descriptor: "), "{key}: {message}");
        assert!(message.contains(key), "{key}: {message}");
    }
    // Of the fitting net: the key means something else in DeePMD-kit.
    for (energies, built) in [
        (json!([-3.0, -2.0, -1.0]), false),
        (json!([null, -2.0, null]), false),
        (json!([]), true),
        (json!(null), true),
    ] {
        let mut given = section(json!({}));
        given["fitting_net"]["atom_ener"] = energies.clone();
        if built {
            read(given);
            continue;
        }
        let message = error(given);
        assert!(
            message.starts_with("fitting_net: atom_ener is not built for dpa1"),
            "{energies}: {message}"
        );
    }
}

#[test]
fn a_hybrid_with_a_dpa1_descriptor_is_refused_by_its_place() {
    let own = json!({"type": "se_e2_a", "sel": "auto", "rcut": 4.0, "rcut_smth": 0.5,
                     "neuron": [4, 8], "axis_neuron": 2});
    for kind in ["dpa1", "se_atten"] {
        let mut hybrid = section(json!({}));
        hybrid["descriptor"] = json!({
            "type": "hybrid", "list": [own, {"type": kind, "attn_layer": 0, "tebd_dim": 4}]
        });
        let message = error(hybrid);
        assert!(
            message.contains("descriptor.list[1]: only se_e2_a, se_e2_r and se_e3 descriptors"),
            "{message}"
        );
        assert!(message.contains("dpa1"), "{message}");
    }
    // The other descriptors are read as before.
    let mut plain = section(json!({}));
    plain["descriptor"] = own;
    let plain = serde_json::from_value::<ModelSection>(plain).unwrap();
    assert!(matches!(plain, ModelSection::PerType(_)));
}

/// The inputs and outputs of every layer.
fn shapes(network: &Network) -> Vec<(usize, usize)> {
    let layers = network.layers.iter();
    layers.map(|l| (l.weights.len(), l.bias.len())).collect()
}

#[test]
fn fresh_nets_have_deepmd_kits_shapes() {
    let keys = json!({
        "neuron": [4, 8, 8], "axis_neuron": 2, "tebd_dim": 5, "resnet_dt": true
    });
    let model = fresh(&read(section(keys)));
    let d = &model.descriptor;
    assert_eq!(d.sel, [12]);
    assert_eq!(shapes(&d.type_embedding), [(3, 5)]);
    assert_eq!(shapes(&d.embedding), [(1 + 2 * 5, 4), (4, 8), (8, 8)]);
    assert_eq!(shapes(&model.fitting), [(8 * 2 + 5, 8), (8, 8), (8, 1)]);
    let types = &d.type_embedding.layers[0];
    assert_eq!(types.activation, Activation::Linear);
    let residual: Vec<_> = d.embedding.layers.iter().map(|l| l.residual).collect();
    assert_eq!(
        residual,
        [Residual::None, Residual::Concat2, Residual::Identity]
    );
    let timesteps = d.embedding.layers.iter().map(|l| l.timestep.is_some());
    assert_eq!(timesteps.collect::<Vec<_>>(), [false, true, true]);

    let keys = json!({
        "neuron": [4], "axis_neuron": 2, "tebd_dim": 5,
        "type_one_side": true, "concat_output_tebd": false
    });
    let model = fresh(&read(section(keys)));
    assert_eq!(shapes(&model.descriptor.embedding), [(1 + 5, 4)]);
    assert_eq!(shapes(&model.fitting), [(4 * 2, 8), (8, 8), (8, 1)]);

    // The type embedding adds its one-hot input where the widths allow it,
    // and never has a timestep.
    for (tebd_dim, residual) in [
        (2, Residual::None),
        (3, Residual::Identity),
        (4, Residual::None),
        (6, Residual::Concat2),
    ] {
        let keys = json!({"neuron": [4], "tebd_dim": tebd_dim, "resnet_dt": true});
        let types = fresh(&read(section(keys))).descriptor.type_embedding;
        assert_eq!(types.layers[0].residual, residual, "tebd_dim {tebd_dim}");
        assert!(types.layers[0].timestep.is_none());
    }
}

#[test]
fn a_seed_gives_one_model_and_a_bias_only_where_it_is_trained() {
    let make = |seed: u64, bias: bool| {
        let keys = json!({"neuron": [4, 8], "seed": seed, "use_tebd_bias": bias});
        fresh(&read(section(keys)))
    };
    let one = make(5, false);
    assert_eq!(one, make(5, false));
    let other = make(6, false);
    assert_ne!(one.descriptor.embedding, other.descriptor.embedding);
    let types = &one.descriptor.type_embedding.layers[0];
    assert_ne!(
        types.weights,
        other.descriptor.type_embedding.layers[0].weights
    );
    // The seed of the fitting net is its own.
    assert_eq!(one.fitting, other.fitting);

    assert!(types.bias.iter().all(|b| *b == 0.0));
    let biased = make(5, true);
    let with_bias = &biased.descriptor.type_embedding.layers[0];
    assert!(with_bias.bias.iter().all(|b| *b != 0.0));
    assert_eq!(with_bias.weights, types.weights);
    assert_eq!(biased.descriptor.embedding, one.descriptor.embedding);
    let count = |model: &Dpa1Model| Dpa1Layout::new(model).unwrap().parameters.len();
    assert_eq!(count(&biased), count(&one) + 8);
}

/// The average and the standard deviation about it.
fn moments(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let square = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, square.sqrt())
}

#[test]
fn fresh_parameters_have_deepmd_kits_distributions() {
    // Many types and wide nets, for enough numbers of every kind. Five
    // standard errors are allowed, and the seeds are fixed.
    let mut wide = section(json!({
        "neuron": [8], "tebd_dim": 128, "use_tebd_bias": true, "seed": 1
    }));
    let elements =
        "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn \
                    Ga Ge As Se Br Kr Rb Sr Y Zr";
    let types: Vec<&str> = elements.split_whitespace().collect();
    assert_eq!(types.len(), 40);
    wide["type_map"] = json!(types);
    wide["fitting_net"] = json!({"neuron": [150, 150], "seed": 1});
    let model = fresh(&read(wide));
    let check = |what: &str, values: Vec<f64>, mean: f64, std: f64| {
        let (found, spread) = moments(&values);
        let error = 5.0 * std / (values.len() as f64).sqrt();
        assert!((found - mean).abs() < error, "{what}: mean {found}");
        assert!((spread - std).abs() < error, "{what}: deviation {spread}");
    };
    let of_width = |sum: f64| 1.0 / sum.sqrt();
    let types = &model.descriptor.type_embedding.layers[0];
    let weights = types.weights.concat();
    check("type embedding", weights, 0.0, of_width(40.0 + 128.0));
    check("type embedding bias", types.bias.clone(), 0.0, 1.0);
    let first = &model.descriptor.embedding.layers[0];
    let weights = first.weights.concat();
    check("embedding", weights, 0.0, of_width(257.0 + 8.0));
    let hidden = &model.fitting.layers[1];
    let weights = hidden.weights.concat();
    check("fitting", weights, 0.0, of_width(150.0 + 150.0));
    check("fitting bias", hidden.bias.clone(), 0.0, 1.0);
    let timestep = hidden.timestep.clone().unwrap();
    check("fitting timestep", timestep, 0.1, 0.001);
}

#[test]
fn a_model_that_cannot_be_made_is_refused() {
    let spec = |keys| read(section(keys));
    let small = spec(json!({"neuron": [4]}));
    let bias = vec![0.0; 3];
    assert!(initialize_dpa1(&small, 12, unit(3), bias.clone()).is_ok());
    assert!(initialize_dpa1(&small, 0, unit(3), bias.clone()).is_err());
    assert!(initialize_dpa1(&small, 12, unit(2), bias.clone()).is_err());
    assert!(initialize_dpa1(&small, 12, unit(3), vec![0.0; 2]).is_err());
    for keys in [
        json!({"neuron": []}),
        json!({"neuron": [4, 0]}),
        json!({"neuron": [4], "tebd_dim": 0}),
        json!({"neuron": [4], "axis_neuron": 0}),
        json!({"neuron": [4], "axis_neuron": 5}),
        json!({"neuron": [4], "rcut": 1.0, "rcut_smth": 1.0}),
    ] {
        let made = initialize_dpa1(&spec(keys.clone()), 12, unit(3), bias.clone());
        assert!(made.is_err(), "{keys}");
    }
    let mut relu = section(json!({"neuron": [4]}));
    relu["fitting_net"]["activation_function"] = json!("relu");
    let refused = initialize_dpa1(&read(relu), 12, unit(3), bias).unwrap_err();
    assert!(refused.to_string().contains("tanh"), "{refused}");
}

fn frame(species: &[&str], positions: &[[f64; 3]], cell: Option<[[f64; 3]; 3]>) -> Frame {
    Frame {
        species: names(species),
        positions: positions.to_vec(),
        cell,
        units: Units::EvAngstrom,
    }
}

#[test]
fn neighbors_are_counted_over_all_types() {
    // The middle atom has two H in one frame and two O in the other: two of
    // each type at most, but never more than two together.
    let line = [[0.0; 3], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    let water = frame(&["O", "H", "H"], &line, None);
    let oxygen = frame(&["O", "O", "O"], &line, None);
    let types = names(&["O", "H"]);
    let frames = [&water, &oxygen];
    let per_type = neighbor_stat(&frames, &types, 1.5).unwrap();
    assert_eq!(per_type.max_nbor_size, [2, 2]);
    let together = neighbor_stat_any_type(&frames, &types, 1.5).unwrap();
    assert_eq!(together.max_nbor_size, [2]);
    assert_eq!(together.min_nbor_dist, per_type.min_nbor_dist);
    // Within 2.5 A every atom sees the two others, of either type.
    let wider = neighbor_stat_any_type(&frames, &types, 2.5).unwrap();
    assert_eq!(wider.max_nbor_size, [2]);
    // One atom in a 3 A cube has 6 images within 3.5 A: 6.6 -> 6 -> 8.
    let cube = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
    let single = frame(&["H"], &[[0.2, 0.3, 0.4]], Some(cube));
    let images = neighbor_stat_any_type(&[&single], &types, 3.5).unwrap();
    assert_eq!(images.max_nbor_size, [6]);
    assert_eq!(images.auto_sel(1.1), [8]);
    assert!(neighbor_stat_any_type(&[&single], &types, 0.0).is_err());
}

#[test]
fn a_fresh_model_of_a_dataset_is_evaluated_and_written() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/stats-dataset.jsonl");
    let data = Dataset::load(path).unwrap();
    let frames: Vec<&Frame> = data.frames.iter().map(|f| &f.frame).collect();
    let energies: Vec<f64> = data
        .frames
        .iter()
        .map(|f| f.labels.energy.unwrap())
        .collect();
    let mut keys = section(json!({"rcut": 4.0, "neuron": [4, 8], "axis_neuron": 2}));
    keys["type_map"] = json!(data.header.type_map);
    let spec = read(keys);
    let (d, types) = (&spec.descriptor, &spec.type_map);
    let per_type = neighbor_stat(&frames, types, d.rcut).unwrap().max_nbor_size;
    let stat = neighbor_stat_any_type(&frames, types, d.rcut).unwrap();
    let most = stat.max_nbor_size[0];
    assert!(per_type.iter().all(|count| *count <= most));
    assert!(most <= per_type.iter().sum::<usize>());
    let sel = stat.auto_sel(1.1)[0];
    assert!(sel >= most && sel % 4 == 0);

    let normalization = dpa1_env_mat_stat(&frames, types, d.rcut, d.rcut_smth, sel).unwrap();
    let bias = energy_bias(&frames, &energies, types).unwrap().bias;
    let model = initialize_dpa1(&spec, sel, normalization, bias).unwrap();
    let mut potential = NativePotential::new(model.folded().unwrap()).unwrap();
    assert!(potential.eval(frames[0]).unwrap().energy.is_finite());
    NativeModel::Dpa1(model).check_file().unwrap();
}

#[test]
fn a_file_is_read_and_written_in_its_own_kind() {
    for text in DPA1_FILES {
        let model: Dpa1Model = serde_json::from_str(text).unwrap();
        let read = NativeModel::from_json(text).unwrap();
        assert_eq!(read, NativeModel::Dpa1(model.clone()));
        assert_eq!(read.type_map(), &model.type_map[..]);
        assert_eq!(read.to_json().unwrap(), serde_json::to_vec(&model).unwrap());
        read.check_file().unwrap();
    }
    for text in OTHER_FILES {
        let read = NativeModel::from_json(text).unwrap();
        let NativeModel::PerType(model) = &read else {
            panic!("read as a dpa1 model");
        };
        assert_eq!(read.to_json().unwrap(), serde_json::to_vec(model).unwrap());
        read.check_file().unwrap();
    }
}

#[test]
fn a_file_that_does_not_come_back_is_found() {
    let mut value: Value = serde_json::from_str(DPA1_FILES[0]).unwrap();
    let mut model: Dpa1Model = serde_json::from_value(value.clone()).unwrap();
    // JSON has no NaN: it is written as null.
    model.atom_energy_bias[0] = f64::NAN;
    assert!(NativeModel::Dpa1(model).check_file().is_err());
    value["version"] = json!(2);
    assert!(NativeModel::from_json(&value.to_string()).is_err());
    let message = NativeModel::from_json("{}").unwrap_err().to_string();
    assert!(message.contains("native model JSON"), "{message}");
}

/// The parameters of a net, layer by layer: weights `[input][output]`, bias,
/// timestep.
fn in_order(network: &Network) -> Vec<f64> {
    let mut values = Vec::new();
    for layer in &network.layers {
        values.extend(layer.weights.iter().flatten());
        values.extend(&layer.bias);
        values.extend(layer.timestep.iter().flatten());
    }
    values
}

#[test]
fn the_parameters_of_a_net_follow_each_other() {
    let biased = json!({"neuron": [4, 8], "resnet_dt": true, "use_tebd_bias": true});
    let mut models = vec![fresh(&read(section(biased)))];
    models.extend(DPA1_FILES.map(|text| serde_json::from_str::<Dpa1Model>(text).unwrap()));
    for mut model in models {
        let layout = Dpa1Layout::new(&model).unwrap();
        let values = layout.values(&model);
        let types = layout.range(Dpa1Network::TypeEmbedding);
        let embedding = layout.range(Dpa1Network::Embedding);
        let fitting = layout.range(Dpa1Network::Fitting);
        assert_eq!(types.start, 0);
        assert_eq!(types.end, embedding.start);
        assert_eq!(embedding.end, fitting.start);
        assert_eq!(fitting.end, values.len());
        // Without use_tebd_bias the weights alone.
        let d = &model.descriptor;
        let own = in_order(&d.type_embedding);
        let count = match d.use_tebd_bias {
            true => own.len(),
            false => own.len() - d.type_embedding.layers[0].bias.len(),
        };
        assert_eq!(types.len(), count);
        assert_eq!(values[types.clone()], own[..types.len()]);
        assert_eq!(values[embedding], in_order(&d.embedding));
        assert_eq!(values[fitting], in_order(&model.fitting));

        let moved: Vec<f64> = values.iter().map(|v| v + 0.5).collect();
        layout.apply(&mut model, &moved).unwrap();
        assert_eq!(layout.values(&model), moved);
        NativeModel::Dpa1(model).check_file().unwrap();
    }
}
