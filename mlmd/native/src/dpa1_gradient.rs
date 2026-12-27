//! Exact joint energy/force/optional-virial gradient of a dpa1 model for its
//! shared parameters.
//!
//! The shared nets are on the tape as they are, with the types among their
//! inputs and the type embedding in front of them. Nothing is folded, so this
//! is also a check of [`Dpa1Model::folded`], which makes the evaluator that
//! the predictions come from. It is the reference for small models: the tape
//! of a central atom has at most two million nodes, and a weight takes four
//! of them each time it is used, in the embedding net for every neighbor.
use crate::{
    autodiff::{Dual, Id, Tape},
    dpa1::Dpa1Model,
    full_gradient::{descriptor, NetIds, ParameterField},
    full_loss::{validate_loss, validate_record, LossSeeds, VirialLoss},
    neighbor::Geometry,
    training::TrainConfig,
    training_data::DatasetFrame,
    Activation, NativePotential, Network,
};
use omnimd_ml_contract::{Error, Potential, Result};
use std::ops::Range;

/// The nets of a dpa1 model, each shared by all types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dpa1Network {
    TypeEmbedding,
    Embedding,
    Fitting,
}

impl Dpa1Network {
    const ALL: [Self; 3] = [Self::TypeEmbedding, Self::Embedding, Self::Fitting];

    fn of(self, model: &Dpa1Model) -> &Network {
        match self {
            Self::TypeEmbedding => &model.descriptor.type_embedding,
            Self::Embedding => &model.descriptor.embedding,
            Self::Fitting => &model.fitting,
        }
    }

    fn of_mut(self, model: &mut Dpa1Model) -> &mut Network {
        match self {
            Self::TypeEmbedding => &mut model.descriptor.type_embedding,
            Self::Embedding => &mut model.descriptor.embedding,
            Self::Fitting => &mut model.fitting,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Dpa1Parameter {
    pub network: Dpa1Network,
    pub layer: usize,
    pub field: ParameterField,
}

/// The parameters of a dpa1 model in the order of its gradient: those of the
/// type embedding, the embedding net and the fitting net. The bias of the type
/// embedding is one only with `use_tebd_bias`; the energy biases are none.
#[derive(Clone, Debug)]
pub struct Dpa1Layout {
    pub parameters: Vec<Dpa1Parameter>,
}

fn is_parameter(model: &Dpa1Model, network: Dpa1Network, field: &ParameterField) -> bool {
    model.descriptor.use_tebd_bias
        || network != Dpa1Network::TypeEmbedding
        || !matches!(field, ParameterField::Bias { .. })
}

impl Dpa1Layout {
    pub fn new(model: &Dpa1Model) -> Result<Self> {
        model.folded()?;
        let mut parameters = Vec::new();
        for network in Dpa1Network::ALL {
            let net = network.of(model);
            if net
                .layers
                .iter()
                .any(|l| !matches!(l.activation, Activation::Tanh | Activation::Linear))
            {
                return Err(Error(
                    "the dpa1 gradient supports tanh and linear layers only".into(),
                ));
            }
            for (layer, field) in ParameterField::all(net) {
                if is_parameter(model, network, &field) {
                    parameters.push(Dpa1Parameter {
                        network,
                        layer,
                        field,
                    });
                }
            }
        }
        Ok(Self { parameters })
    }

    /// Where the parameters of a net stand among all of them, one after the
    /// other: layer by layer the weights `[input][output]`, the bias and the
    /// timestep. Of the type embedding they are the weights and, only if it
    /// is a parameter, the bias.
    pub fn range(&self, network: Dpa1Network) -> Range<usize> {
        let own = |p: &&Dpa1Parameter| p.network == network;
        let first = self.parameters.iter().take_while(|p| !own(p)).count();
        first..first + self.parameters.iter().filter(own).count()
    }

    pub fn values(&self, model: &Dpa1Model) -> Vec<f64> {
        self.parameters
            .iter()
            .map(|p| p.field.value(&p.network.of(model).layers[p.layer]))
            .collect()
    }

    pub fn apply(&self, model: &mut Dpa1Model, values: &[f64]) -> Result<()> {
        if values.len() != self.parameters.len() || values.iter().any(|x| !x.is_finite()) {
            return Err(Error("invalid dpa1 parameter vector".into()));
        }
        for (p, &x) in self.parameters.iter().zip(values) {
            p.field.set(&mut p.network.of_mut(model).layers[p.layer], x);
        }
        model.folded()?;
        Ok(())
    }
}

/// The objective of a frame and its gradient in the order of [`Dpa1Layout`].
/// The loss is that of [`crate::full_gradient::frame_gradient_with_virial`].
/// Like the CPU evaluator it refuses a frame in which an atom has more
/// neighbors than `sel`.
pub fn dpa1_frame_gradient(
    model: &Dpa1Model,
    record: &DatasetFrame,
    loss: &TrainConfig,
    virial: Option<&VirialLoss>,
    normalizing_frames: usize,
) -> Result<(f64, Vec<f64>)> {
    validate_loss(loss, virial)?;
    validate_record(record, virial)?;
    let layout = Dpa1Layout::new(model)?;
    let values = layout.values(model);
    let mut potential = NativePotential::new(model.folded()?)?;
    let predicted = potential.eval(&record.frame)?;
    let seeds = LossSeeds::new(&predicted, record, loss, virial, normalizing_frames)?;
    let d = &model.descriptor;
    let types = record.frame.type_ids(potential.metadata())?;
    let geometry = Geometry::new(&record.frame, d.rcut)?;
    let mut gradient = vec![0.0; values.len()];
    let mut energy = 0.0;
    // The seeds are numbers, so the objective is a sum over the central atoms
    // as far as the gradient is concerned: a tape for each.
    for center in 0..types.len() {
        let mut tape = Tape::new();
        let parameters: Vec<Id> = values.iter().map(|&x| tape.leaf(x)).collect();
        let [type_embedding, embedding, fitting] = nets(model, &parameters);
        let neighbors =
            geometry.all_neighbors(&record.frame, &types, center, model.type_map.len())?;
        let kind = types[center] as usize;
        let embedded = |tape: &mut Tape, kind: usize| {
            let one_hot: Vec<Dual> = (0..model.type_map.len())
                .map(|t| tape.dual_constant(f64::from(t == kind), 0.0))
                .collect();
            type_embedding.forward(tape, &one_hot)
        };
        let own = embedded(&mut tape, kind);
        let zero = Dual {
            value: 0,
            tangent: 0,
        };
        let mut b = vec![[zero; 4]; d.embedding.output_size()];
        for (species, group) in neighbors.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let theirs = embedded(&mut tape, species);
            for neighbor in group {
                let (r, jac) =
                    crate::environment(Some(neighbor), &d.normalization[kind], d.rcut_smth, d.rcut);
                let row: [Dual; 4] = std::array::from_fn(|a| {
                    tape.dual_constant(r[a], seeds.tangent(jac[a], neighbor, center))
                });
                let mut input = vec![row[0]];
                input.extend(&theirs);
                if !d.type_one_side {
                    input.extend(&own);
                }
                let g = embedding.forward(&mut tape, &input);
                for (b, g) in b.iter_mut().zip(g) {
                    for a in 0..4 {
                        let product = tape.dmul(g, row[a]);
                        b[a] = tape.dadd(b[a], product);
                    }
                }
            }
        }
        // Divided by the slots, the empty ones too: their rows are zero.
        for entry in b.iter_mut().flatten() {
            *entry = tape.dscale(*entry, 1.0 / d.sel[0] as f64);
        }
        let mut input = descriptor(&mut tape, &b, d.axis_neuron);
        if d.concat_output_tebd {
            input.extend(&own);
        }
        let atomic = fitting.forward(&mut tape, &input)[0];
        energy += tape.value(atomic.value) + model.atom_energy_bias[kind];
        let adjoint = tape.reverse(&[(atomic.value, seeds.energy), (atomic.tangent, -1.0)])?;
        for (sum, id) in gradient.iter_mut().zip(&parameters) {
            *sum += adjoint[*id];
        }
    }
    if (energy - predicted.energy).abs() > 1e-11 * (1.0 + predicted.energy.abs()) {
        return Err(Error(
            "dpa1 gradient: the shared nets disagree with the evaluator".into(),
        ));
    }
    Ok((seeds.objective, gradient))
}

/// The nets on the tape, with the constant zero for what is no parameter.
fn nets(model: &Dpa1Model, parameters: &[Id]) -> [NetIds; 3] {
    let mut next = parameters.iter();
    Dpa1Network::ALL.map(|network| {
        let net = network.of(model);
        let ids: Vec<Id> = ParameterField::all(net)
            .iter()
            .map(|(_, field)| match is_parameter(model, network, field) {
                true => *next.next().expect("as many as the layout has"),
                false => 0,
            })
            .collect();
        NetIds::build(net, &ids, &mut 0)
    })
}
