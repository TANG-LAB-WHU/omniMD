//! DeePMD-kit's DPA-1 without attention layers: one embedding net and one
//! fitting net for all types, which are told the types by the output of a
//! third net, the type embedding.
//!
//! [`Dpa1Model`] is the file: the three nets as DeePMD-kit stores them.
//! With its parameters fixed, the embedding T of a type is a constant. The
//! embedding net G(s, T_neighbor, T_center) of a pair of types is then a net
//! of the scalar s alone, and the fitting net of a central type one of the
//! components of the descriptor alone: the constants go into the biases.
//! [`Dpa1Model::folded`] makes the [`Model`] with those nets, whose
//! arithmetic is that of se_e2_a. What stays different is the neighbor list:
//! the slots are for neighbors of any type.
use crate::{
    Activation, Descriptor, Layer, Model, Network, Normalization, Residual, DPA1_FORMAT, DPA1_KIND,
};
use omnimd_ml_contract::{Error, Result, Units};
use serde::{Deserialize, Serialize};

/// The `tebd_input_mode` this version has: the type embeddings are inputs of
/// the embedding net beside the radial entry.
pub(crate) const INPUT_MODE: &str = "concat";
/// The most numbers the folded nets may have (2 GiB): they have an embedding
/// net for every pair of types. The usual widths with 118 types fit.
pub const MAX_FOLDED: usize = 1 << 28;

/// A native DPA-1 model as its file has it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dpa1Model {
    /// `omnimd-native-dpa1`.
    pub format: String,
    pub version: u32,
    pub precision: String,
    pub units: Units,
    pub type_map: Vec<String>,
    pub descriptor: Dpa1Descriptor,
    /// One net for all types. Its input is the descriptor, followed by the
    /// embedding of the central type with `concat_output_tebd`.
    pub fitting: Network,
    pub atom_energy_bias: Vec<f64>,
}

/// The keys have DeePMD-kit's names where it has them, and none has a
/// default: a file says what it is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dpa1Descriptor {
    /// `dpa1`.
    pub kind: String,
    /// Attention layers: zero is the only number this version has.
    pub attn_layer: u32,
    /// `concat`.
    pub tebd_input_mode: String,
    pub rcut: f64,
    pub rcut_smth: f64,
    /// One number: the slots for neighbors of any type. The sum over the
    /// neighbors is divided by it.
    pub sel: Vec<usize>,
    pub axis_neuron: usize,
    /// Per central type, the same for every slot. The means are zero: an
    /// empty slot has no type, so it must not count.
    pub normalization: Vec<Normalization>,
    /// The embedding net gets the type of the neighbor only, not also that
    /// of the central atom.
    pub type_one_side: bool,
    /// The fitting net gets the embedding of the central type too.
    pub concat_output_tebd: bool,
    /// Whether the type embedding has a bias. Without one its bias is zero
    /// here and is not a parameter.
    pub use_tebd_bias: bool,
    /// One linear layer from the one-hot vector of a type to its embedding.
    pub type_embedding: Network,
    /// Its inputs are the normalized radial entry s, the embedding of the
    /// neighbor's type and, unless `type_one_side`, that of the central type.
    pub embedding: Network,
}

fn require(ok: bool, text: impl FnOnce() -> String) -> Result<()> {
    match ok {
        true => Ok(()),
        false => Err(Error(text())),
    }
}

/// How many numbers [`hold`] makes of a checked `network` with `held` inputs
/// held.
fn numbers(network: &Network, held: usize) -> usize {
    let own: usize = network
        .layers
        .iter()
        .map(|l| (l.weights.len() + 1 + usize::from(l.timestep.is_some())) * l.bias.len())
        .sum();
    let first = &network.layers[0];
    let inputs = first.weights.len();
    match first.residual {
        _ if held == 0 => own,
        Residual::None => own - held * first.bias.len(),
        _ => own + (inputs - held + 1) * inputs,
    }
}

/// `network` as a function of its first `free` inputs, with the others, its
/// last ones, held at `constants`.
fn hold(network: &Network, free: usize, constants: &[f64]) -> Network {
    let mut layers = network.layers.clone();
    if constants.is_empty() {
        return Network { layers };
    }
    let first = &mut layers[0];
    if matches!(first.residual, Residual::None) {
        let held = first.weights.split_off(free);
        for (constant, weights) in constants.iter().zip(&held) {
            for (bias, weight) in first.bias.iter_mut().zip(weights) {
                *bias += constant * weight;
            }
        }
    } else {
        // The layer adds its inputs to its outputs, the constants too: a
        // linear layer in front hands them all on.
        let inputs = free + constants.len();
        let mut bias = vec![0.0; free];
        bias.extend(constants);
        layers.insert(
            0,
            Layer {
                weights: (0..free)
                    .map(|i| (0..inputs).map(|j| f64::from(i == j)).collect())
                    .collect(),
                bias,
                activation: Activation::Linear,
                residual: Residual::None,
                timestep: None,
            },
        );
    }
    Network { layers }
}

impl Dpa1Model {
    /// What [`Self::folded`] checks before it makes the nets that depend on
    /// the types.
    fn check(&self) -> Result<()> {
        require(self.format == DPA1_FORMAT && self.version == 1, || {
            format!("unsupported native format/version (expected {DPA1_FORMAT} v1)")
        })?;
        let (d, n) = (&self.descriptor, self.type_map.len());
        require(d.kind == DPA1_KIND, || {
            format!(
                "unsupported descriptor {:?} for native format {DPA1_FORMAT}: it has dpa1",
                d.kind
            )
        })?;
        require(d.attn_layer == 0, || {
            format!(
                "attn_layer {}: {DPA1_FORMAT} v1 has no attention layers, only attn_layer 0",
                d.attn_layer
            )
        })?;
        require(d.tebd_input_mode == INPUT_MODE, || {
            format!(
                "tebd_input_mode {:?}: {DPA1_FORMAT} v1 has only {INPUT_MODE:?}",
                d.tebd_input_mode
            )
        })?;
        require((1..=256).contains(&n), || {
            "native v1 supports 1 to 256 types".into()
        })?;
        require(d.sel.len() == 1, || {
            "dpa1: sel must have one entry, the slots for neighbors of any type".into()
        })?;
        let tebd = d.type_embedding.validate(n, "type_embedding")?;
        let [layer] = &d.type_embedding.layers[..] else {
            return Err(Error("type_embedding must have one layer".into()));
        };
        require(
            layer.activation == Activation::Linear && layer.timestep.is_none(),
            || "type_embedding must be linear without a timestep".into(),
        )?;
        require(
            d.use_tebd_bias || layer.bias.iter().all(|b| *b == 0.0),
            || "type_embedding: the bias must be zero when use_tebd_bias is false".into(),
        )?;
        let sides = if d.type_one_side { 1 } else { 2 };
        let width = d.embedding.validate(1 + sides * tebd, "embedding")?;
        require(d.axis_neuron > 0 && d.axis_neuron <= width, || {
            "axis_neuron must be in 1..=embedding width".into()
        })?;
        let features = width
            .checked_mul(d.axis_neuron)
            .ok_or_else(|| Error("descriptor width overflow".into()))?;
        let output = if d.concat_output_tebd { tebd } else { 0 };
        self.fitting.validate(features + output, "fitting")?;
        let folded = self.folded_numbers();
        require(folded <= MAX_FOLDED, || {
            format!("dpa1: the nets of {n} types would take {folded} numbers, more than the limit of {MAX_FOLDED}")
        })
    }

    /// How many numbers the nets of the folded model have, those of
    /// [`Self::folded`] of a model whose nets are valid.
    pub fn folded_numbers(&self) -> usize {
        let (d, n) = (&self.descriptor, self.type_map.len());
        let tebd = d.type_embedding.output_size();
        let sides = if d.type_one_side { 1 } else { 2 };
        let output = if d.concat_output_tebd { tebd } else { 0 };
        numbers(&d.embedding, sides * tebd)
            .saturating_mul(n * n)
            .saturating_add(numbers(&self.fitting, output).saturating_mul(n))
    }

    /// The model with one embedding net per pair of types and one fitting
    /// net per central type that this one is with its parameters fixed. Its
    /// descriptor is still of the kind `dpa1`, for its neighbor list. Fails
    /// for a model that is not valid.
    pub fn folded(&self) -> Result<Model> {
        self.check()?;
        let (d, n) = (&self.descriptor, self.type_map.len());
        let types = (0..n)
            .map(|t| {
                let one_hot: Vec<f64> = (0..n).map(|i| f64::from(i == t)).collect();
                d.type_embedding.layers[0].forward(&one_hot).map(|y| y.0)
            })
            .collect::<Result<Vec<_>>>()?;
        let embedding = (0..n)
            .map(|center| {
                (0..n)
                    .map(|neighbor| {
                        let mut constants = types[neighbor].clone();
                        if !d.type_one_side {
                            constants.extend(&types[center]);
                        }
                        hold(&d.embedding, 1, &constants)
                    })
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let features = embedding[0][0].output_size() * d.axis_neuron;
        let fitting = types
            .iter()
            .map(|own| match d.concat_output_tebd {
                true => hold(&self.fitting, features, own),
                false => self.fitting.clone(),
            })
            .collect();
        let model = Model {
            format: self.format.clone(),
            version: self.version,
            precision: self.precision.clone(),
            units: self.units,
            type_map: self.type_map.clone(),
            descriptor: Descriptor {
                kind: d.kind.clone(),
                rcut: d.rcut,
                rcut_smth: d.rcut_smth,
                sel: d.sel.clone(),
                axis_neuron: d.axis_neuron,
                normalization: d.normalization.clone(),
                type_one_side: d.type_one_side,
                embedding,
                list: Vec::new(),
            },
            fitting,
            atom_energy_bias: self.atom_energy_bias.clone(),
        };
        model.validate()?;
        Ok(model)
    }
}
