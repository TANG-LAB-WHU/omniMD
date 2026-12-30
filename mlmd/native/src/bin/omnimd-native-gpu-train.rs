//! Trains a native se_e2_a, se_e2_r, se_e3 or dpa1 model, or a hybrid of the
//! first three descriptors, on the omnimd-gpu runtime (device 0).
//!
//! ```text
//! omnimd-native-gpu-train REQUEST.json [REQUEST.json ...]
//! ```
//!
//! The request names a dataset and a new output file, and carries the
//! `learning_rate`, `loss` and `training` sections of a DeePMD input script
//! with the same meaning (see `GPU_TRAINING.md`). `model` is either the path
//! of a native model to continue from, or the `model` section of a DeePMD
//! input script (`se_e2_a`, or `se_e2_r` under that name or `se_r`, with
//! `type_one_side` one embedding net per neighbor type; `se_e3` under that
//! name, `se_at` or `se_a_3be`; or `hybrid` with a `list` of such
//! descriptors): then the networks are drawn afresh, and the
//! normalization (`davg`, `dstd`), the energy bias and an `"auto"` `sel` are
//! computed from the dataset, for every descriptor of a hybrid its own.
//! A `dpa1` (`se_atten`) section without attention layers is read the same way;
//! its `sel` is one number, for neighbors of any type.
//!
//! ```json
//! {"model": "/abs/initial.native.json", "dataset": "/abs/train.jsonl",
//!  "output": "/abs/trained.native.json", "precision": "float64",
//!  "learning_rate": {"start_lr": 1e-3, "stop_lr": 3e-8, "decay_steps": 5000},
//!  "loss": {"start_pref_e": 0.02, "limit_pref_e": 1, "start_pref_f": 1000,
//!           "limit_pref_f": 1, "start_pref_v": 0, "limit_pref_v": 0},
//!  "training": {"numb_steps": 100000, "batch_size": 1, "seed": 1,
//!               "disp_freq": 100, "disp_file": "/abs/lcurve.out"}}
//! ```
//!
//! Existing output files are never replaced.
use omnimd_gpu::{Device, Scalar};
use omnimd_ml_contract::Frame;
use omnimd_native::dpa1::Dpa1Model;
use omnimd_native::gpu_train::{
    FrameLabels, GpuTrainer, LossTerms, LossWeights, OptimizerState, TrainStageTimes,
};
use omnimd_native::model_init::{
    initialize, initialize_dpa1, DescriptorInput, Dpa1ModelSpec, Dpa1Sel, ModelSection, ModelSpec,
    SelSpec,
};
use omnimd_native::stats::{
    dpa1_env_mat_stat, energy_bias, env_mat_stat, neighbor_stat, neighbor_stat_any_type,
};
use omnimd_native::training_data::{Dataset, DatasetFrame};
use omnimd_native::{Model, NativeModel};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Precision {
    #[default]
    Float64,
    Float32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LearningRate {
    start_lr: f64,
    stop_lr: f64,
    #[serde(default = "default_decay_steps")]
    decay_steps: u64,
}

fn default_decay_steps() -> u64 {
    5000
}

/// DeePMD's `ener` loss prefactors, with its defaults.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Loss {
    #[serde(default = "pref_e_start")]
    start_pref_e: f64,
    #[serde(default = "one")]
    limit_pref_e: f64,
    #[serde(default = "pref_f_start")]
    start_pref_f: f64,
    #[serde(default = "one")]
    limit_pref_f: f64,
    #[serde(default)]
    start_pref_v: f64,
    #[serde(default)]
    limit_pref_v: f64,
}

impl Loss {
    /// `(name, start, limit)` of the three terms.
    fn terms(&self) -> [(&'static str, f64, f64); 3] {
        [
            ("energy", self.start_pref_e, self.limit_pref_e),
            ("force", self.start_pref_f, self.limit_pref_f),
            ("virial", self.start_pref_v, self.limit_pref_v),
        ]
    }

    /// The prefactors when the learning rate is `coefficient` times its
    /// starting value. A term is part of the loss only when both of its
    /// prefactors are nonzero: the rule of DeePMD-kit's PyTorch backend,
    /// where `start_pref_v: 0` switches the virial term off whatever
    /// `limit_pref_v` is.
    fn weights(&self, coefficient: f64) -> LossWeights {
        let [energy, force, virial] = self.terms().map(|(_, start, limit)| {
            if start != 0.0 && limit != 0.0 {
                limit + (start - limit) * coefficient
            } else {
                0.0
            }
        });
        LossWeights {
            energy,
            force,
            virial,
        }
    }
}

fn pref_e_start() -> f64 {
    0.02
}

fn pref_f_start() -> f64 {
    1000.0
}

fn one() -> f64 {
    1.0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Training {
    numb_steps: u64,
    #[serde(default = "one_frame")]
    batch_size: usize,
    #[serde(default)]
    seed: u64,
    #[serde(default = "default_disp_freq")]
    disp_freq: u64,
    disp_file: Option<PathBuf>,
    /// Write `<output>.step-N` (model) and `<output>.step-N.adam` (optimizer
    /// state) every this many steps.
    save_freq: Option<u64>,
    /// An `.adam` file written by `save_freq`: continue from its step with
    /// its optimizer state; `model` must then be the snapshot written with
    /// it, which the file names by its SHA-256.
    optimizer_state: Option<PathBuf>,
    /// Frames that are scored, but never trained on, whenever a line of the
    /// learning curve is written.
    validation_data: Option<ValidationData>,
    /// Time every stage of a step and report the means in the summary. The
    /// device is synchronized after each stage, so the run is slower.
    #[serde(default)]
    profile_stages: bool,
}

impl Training {
    /// Whether the run writes a snapshot after `done` steps: at the multiples
    /// of `save_freq`, but not at the end, where it writes the output.
    fn saves_after(&self, done: u64) -> bool {
        self.save_freq.is_some_and(|f| f > 0 && done % f == 0) && done < self.numb_steps
    }

    /// The first existing file in the place of a snapshot that a run from
    /// `first_step` would write.
    fn old_snapshot(&self, output: &Path, first_step: u64) -> Option<PathBuf> {
        (first_step + 1..self.numb_steps)
            .filter(|&done| self.saves_after(done))
            .flat_map(|done| <[PathBuf; 2]>::from(snapshot_paths(output, done)))
            .find(|path| path.exists())
    }
}

/// The sections of a request without a `seed`, which then is 0.
fn seeds_left_out(request: &serde_json::Value) -> Vec<String> {
    let mut sections = vec![("training".to_string(), &request["training"])];
    let model = &request["model"];
    // Not the path of a model, whose nets are not drawn.
    if model.is_object() {
        let descriptor = &model["descriptor"];
        match descriptor["list"].as_array() {
            Some(list) => sections.extend(
                list.iter()
                    .enumerate()
                    .map(|(number, d)| (format!("model.descriptor.list[{number}]"), d)),
            ),
            None => sections.push(("model.descriptor".into(), descriptor)),
        }
        sections.push(("model.fitting_net".into(), &model["fitting_net"]));
    }
    sections.retain(|(_, section)| section["seed"].is_null());
    sections.into_iter().map(|(name, _)| name).collect()
}

/// Stage times as milliseconds per step.
fn stages_per_step(times: &TrainStageTimes, steps: u64) -> serde_json::Value {
    let mut value = serde_json::to_value(times).unwrap_or_default();
    if let Some(stages) = value.as_object_mut() {
        stages.remove("frames");
        for time in stages.values_mut() {
            *time = (time.as_f64().unwrap_or(0.0) / steps as f64).into();
        }
    }
    value
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ValidationData {
    dataset: PathBuf,
    /// Frames scored per line of the learning curve.
    #[serde(default = "one_batch")]
    numb_btch: usize,
}

fn one_batch() -> usize {
    1
}

fn one_frame() -> usize {
    1
}

fn default_disp_freq() -> u64 {
    100
}

/// A native model file to continue from, or a DeePMD `model` section.
enum ModelSource {
    Path(PathBuf),
    Spec(ModelSection),
}

/// A string is the path; anything else is read as a `model` section, so
/// that what is wrong with a section is said (a key it does not have, a
/// descriptor of a hybrid by its place in the list).
impl<'de> Deserialize<'de> for ModelSource {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(path) => Ok(Self::Path(path.into())),
            section => serde_json::from_value(section)
                .map(Self::Spec)
                .map_err(|e| D::Error::custom(format!("model: {e}"))),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: ModelSource,
    dataset: PathBuf,
    output: PathBuf,
    #[serde(default)]
    precision: Precision,
    learning_rate: LearningRate,
    loss: Loss,
    training: Training,
}

/// DeePMD's stepped exponential decay (`LearningRateExp`, no warmup).
struct Schedule {
    start: f64,
    stop: f64,
    decay_steps: u64,
    rate: f64,
}

impl Schedule {
    fn new(lr: &LearningRate, steps: u64) -> Result<Self, String> {
        if !(lr.start_lr.is_finite() && lr.start_lr > 0.0)
            || !(lr.stop_lr.is_finite() && lr.stop_lr > 0.0 && lr.stop_lr <= lr.start_lr)
            || lr.decay_steps == 0
        {
            return Err("learning_rate needs 0 < stop_lr <= start_lr and decay_steps > 0".into());
        }
        // As DeePMD: a decay period no shorter than the run is replaced.
        let decay_steps = if lr.decay_steps >= steps {
            if steps / 10 > 100 {
                100
            } else {
                steps / 100 + 1
            }
        } else {
            lr.decay_steps
        };
        let rate = ((lr.stop_lr.max(1e-10) / lr.start_lr).ln()
            / (steps as f64 / decay_steps as f64))
            .exp();
        Ok(Self {
            start: lr.start_lr,
            stop: lr.stop_lr,
            decay_steps,
            rate,
        })
    }

    fn value(&self, step: u64) -> f64 {
        (self.start * self.rate.powf((step / self.decay_steps) as f64)).max(self.stop)
    }
}

type Sha = [u8; 32];

fn sha256(bytes: &[u8]) -> Sha {
    Sha256::digest(bytes).into()
}

fn hex(sha: &Sha) -> String {
    sha.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Writes a file that must not exist yet.
fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(bytes)
}

/// The first version of the optimizer state file, still read: magic, step,
/// count, then the first and second moments, all little-endian (the moments
/// float64). Nothing in it says to which model it belongs.
const ADAM_MAGIC_1: &[u8; 8] = b"OMDADAM1";
/// The second version has, after the count, the SHA-256 of the model file
/// written with it and, at its end, the SHA-256 of everything before.
const ADAM_MAGIC_2: &[u8; 8] = b"OMDADAM2";

/// Writes the optimizer state of the model file whose SHA-256 is `model`.
fn write_optimizer_state(path: &Path, state: &OptimizerState, model: &Sha) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(88 + 16 * state.m.len());
    bytes.extend_from_slice(ADAM_MAGIC_2);
    bytes.extend_from_slice(&state.step.to_le_bytes());
    bytes.extend_from_slice(&(state.m.len() as u64).to_le_bytes());
    bytes.extend_from_slice(model);
    for value in state.m.iter().chain(&state.v) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let end = sha256(&bytes);
    bytes.extend_from_slice(&end);
    write_new(path, &bytes)
}

/// An optimizer state and the SHA-256 of the model file it belongs to, which
/// a file of the first version does not have.
fn read_optimizer_state(path: &Path) -> Result<(OptimizerState, Option<Sha>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let named = match bytes.get(..8) {
        Some(magic) if magic == ADAM_MAGIC_1 => false,
        Some(magic) if magic == ADAM_MAGIC_2 => true,
        _ => return Err(format!("{} is not an optimizer state file", path.display())),
    };
    let damaged = || {
        format!(
            "optimizer state {} is damaged or incomplete; continue from another snapshot",
            path.display()
        )
    };
    let word = |at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
    };
    let step = word(8).ok_or_else(damaged)?;
    let count = word(16).ok_or_else(damaged)? as usize;
    let (first, around) = if named { (56, 88) } else { (24, 24) };
    if count.checked_mul(16).and_then(|n| n.checked_add(around)) != Some(bytes.len()) {
        return Err(damaged());
    }
    let model: Option<Sha> = if named {
        let (content, end) = bytes.split_at(bytes.len() - 32);
        if sha256(content) != end {
            return Err(damaged());
        }
        Some(content[24..56].try_into().unwrap())
    } else {
        None
    };
    let values = |skip: usize| -> Vec<f64> {
        (0..count)
            .map(|k| f64::from_bits(word(first + 8 * (skip + k)).unwrap()))
            .collect()
    };
    let state = OptimizerState {
        step,
        m: values(0),
        v: values(count),
    };
    Ok((state, model))
}

/// The optimizer state to continue the model file `model` with, whose
/// SHA-256 is `sha`. A state written with another model file is refused; one
/// that names none is taken with a warning.
fn state_of_model(path: &Path, model: &Path, sha: &Sha) -> Result<OptimizerState, String> {
    let (state, named) = read_optimizer_state(path)?;
    match named {
        Some(named) if &named != sha => Err(format!(
            "optimizer state {} belongs to another model file (SHA-256 {}) than {} ({}): give the snapshot written with it; if the model was changed on purpose, leave out optimizer_state, and the run starts at step 0 with a fresh Adam state",
            path.display(),
            hex(&named),
            model.display(),
            hex(sha)
        )),
        Some(_) => Ok(state),
        None => {
            note(format_args!(
                "warning: optimizer state {} is of the first version, which does not name its model: whether it belongs to {} is not checked",
                path.display(),
                model.display()
            ));
            Ok(state)
        }
    }
}

fn snapshot_paths(output: &Path, step: u64) -> (PathBuf, PathBuf) {
    let mut model = output.as_os_str().to_owned();
    model.push(format!(".step-{step}"));
    let mut adam = model.clone();
    adam.push(".adam");
    (PathBuf::from(model), PathBuf::from(adam))
}

/// SplitMix64, for a reproducible frame order.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle(&mut self, order: &mut [usize]) {
        for i in (1..order.len()).rev() {
            order.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

fn labels(frame: &DatasetFrame) -> FrameLabels<'_> {
    FrameLabels {
        energy: frame.labels.energy,
        forces: frame.labels.forces.as_deref(),
        virial: frame.labels.virial,
    }
}

thread_local! {
    /// Prefix of this thread's progress lines: the request's file name when
    /// several requests train at once, empty otherwise.
    static TAG: std::cell::RefCell<String> = std::cell::RefCell::new(String::new());
}

/// A progress line on standard error.
fn note(line: std::fmt::Arguments) {
    TAG.with(|tag| eprintln!("{}{line}", tag.borrow()));
}

/// The frames of a dataset that the run has used, and those of them with
/// more neighbors than the model has slots for (`sel`): each frame counts
/// once, however often it comes up.
struct Slots {
    seen: Vec<bool>,
    exceeding: usize,
}

impl Slots {
    fn new(frames: usize) -> Self {
        Self {
            seen: vec![false; frames],
            exceeding: 0,
        }
    }

    /// Counts frame `index` of `data`; the first one with neighbors left out
    /// is named.
    fn count(&mut self, index: usize, truncated: bool, data: &Dataset, set: &str) {
        if std::mem::replace(&mut self.seen[index], true) || !truncated {
            return;
        }
        self.exceeding += 1;
        if self.exceeding == 1 {
            note(format_args!(
                "warning: {set} frame {} has more neighbors than sel; nearest kept (the summary counts such frames)",
                data.frames[index].id
            ));
        }
    }

    fn visited(&self) -> usize {
        self.seen.iter().filter(|&&seen| seen).count()
    }
}

/// A fresh model for a `model` section, with statistics from the training
/// frames.
fn fresh(
    section: &ModelSection,
    data: &Dataset,
) -> Result<NativeModel, Box<dyn std::error::Error>> {
    Ok(match section {
        ModelSection::PerType(spec) => NativeModel::PerType(fresh_model(spec, data)?),
        ModelSection::Dpa1(spec) => NativeModel::Dpa1(fresh_dpa1(spec, data)?),
    })
}

/// The training frames and their energies.
fn with_energies(data: &Dataset) -> Result<(Vec<&Frame>, Vec<f64>), &'static str> {
    let frames = data.frames.iter().map(|f| &f.frame).collect();
    let energies = data
        .frames
        .iter()
        .map(|f| f.labels.energy.ok_or("frame without an energy label"))
        .collect::<Result<_, _>>()?;
    Ok((frames, energies))
}

/// The energy bias of every type: `atom_ener` of the fitting net, or a fit
/// to the energies. The line about it starts with `selection`.
fn energy_shift(
    given: Option<&Vec<f64>>,
    type_map: &[String],
    frames: &[&Frame],
    energies: &[f64],
    selection: &str,
) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    match given {
        Some(given) => {
            if given.len() != type_map.len() || given.iter().any(|b| !b.is_finite()) {
                return Err("atom_ener needs one finite energy for every type".into());
            }
            note(format_args!(
                "{selection}energy bias per type {given:?} (atom_ener)"
            ));
            note(format_args!(
                "atom_ener: the numbers are the energy bias here; DeePMD-kit's PyTorch backend never uses them as the bias, but subtracts the fitting net's output at zero input for this key, which is another model"
            ));
            Ok(given.clone())
        }
        None => {
            let fitted = energy_bias(frames, energies, type_map)?;
            note(format_args!(
                "{selection}energy bias per type {:?} (rank {})",
                fitted.bias, fitted.rank
            ));
            Ok(fitted.bias)
        }
    }
}

/// [`fresh`] for a dpa1 section. Its slots are for neighbors of any type: an
/// `"auto"` selection comes from the neighbors of all types together, and
/// the normalization from the nearest ones that fill the slots.
fn fresh_dpa1(
    spec: &Dpa1ModelSpec,
    data: &Dataset,
) -> Result<Dpa1Model, Box<dyn std::error::Error>> {
    let (frames, energies) = with_energies(data)?;
    let (d, type_map) = (&spec.descriptor, &spec.type_map);
    let sel = match d.sel {
        Dpa1Sel::Slots(slots) => slots,
        Dpa1Sel::Auto(factor) => {
            let stat = neighbor_stat_any_type(&frames, type_map, d.rcut)?;
            note(format_args!(
                "neighbor statistics: nearest pair {:.4} A, most neighbors of any type {}",
                stat.min_nbor_dist, stat.max_nbor_size[0]
            ));
            stat.auto_sel(factor)[0]
        }
    };
    if sel == 0 {
        return Err("sel \"auto\" gives no slots: rcut or its factor is too small".into());
    }
    let normalization = dpa1_env_mat_stat(&frames, type_map, d.rcut, d.rcut_smth, sel)?;
    let selection = format!("sel {sel}; ");
    // atom_ener was refused when the section was read.
    let bias = energy_shift(None, type_map, &frames, &energies, &selection)?;
    Ok(initialize_dpa1(spec, sel, normalization, bias)?)
}

/// [`fresh`] for a descriptor with a net for every type or pair of types, or
/// a hybrid of such ones.
///
/// Every descriptor of a hybrid gets its own: an `"auto"` selection from
/// the neighbors within its cutoff, and the normalization of the neighbors
/// it would select if it were the descriptor of a model, as in DeePMD-kit
/// (whose descriptors each take their statistics with their own cutoff and
/// selection, not with the neighbor list they share in the hybrid).
fn fresh_model(spec: &ModelSpec, data: &Dataset) -> Result<Model, Box<dyn std::error::Error>> {
    let (frames, energies) = with_energies(data)?;
    let section = &spec.descriptor;
    let mut inputs = Vec::with_capacity(section.parts().len());
    for (number, d) in section.parts().iter().enumerate() {
        // Before the lines about a descriptor of a hybrid: its place.
        let place = section.context(number);
        if matches!(d.kind.as_str(), "se_e2_r" | "se_r") && !d.type_one_side {
            note(format_args!(
                "{place}se_e2_r with an embedding net for every pair of types, as type_one_side says; DeePMD-kit's PyTorch backend gives this descriptor one net per neighbor type whatever that key is: set it to true for that model"
            ));
        }
        let sel = match (&d.sel, d.sel.auto_factor()?) {
            (_, Some(factor)) => {
                let stat = neighbor_stat(&frames, &spec.type_map, d.rcut)?;
                note(format_args!(
                    "{place}neighbor statistics: nearest pair {:.4} A, most neighbors per type {:?}",
                    stat.min_nbor_dist, stat.max_nbor_size
                ));
                stat.auto_sel(factor)
            }
            (SelSpec::Counts(counts), None) => counts.clone(),
            _ => unreachable!("auto_factor is None only for explicit counts"),
        };
        let normalization = env_mat_stat(&frames, &spec.type_map, d.rcut, d.rcut_smth, &sel)?;
        if section.is_hybrid() {
            note(format_args!(
                "{place}{} within {} A, sel {sel:?}",
                d.kind, d.rcut
            ));
        }
        inputs.push(DescriptorInput { sel, normalization });
    }
    // The line about the bias names the selection of a model's one
    // descriptor; those of a hybrid have had a line each.
    let selection = match section.is_hybrid() {
        true => String::new(),
        false => format!("sel {:?}; ", inputs[0].sel),
    };
    let given = spec.fitting_net.atom_ener.as_ref();
    let bias = energy_shift(given, &spec.type_map, &frames, &energies, &selection)?;
    Ok(initialize(spec, inputs, bias)?)
}

fn train<P: Scalar>(
    request: &Request,
    model: &NativeModel,
    saved: Option<&OptimizerState>,
    data: &Dataset,
    validation: Option<&Dataset>,
    device: Arc<Device>,
) -> Result<(), Box<dyn std::error::Error>> {
    let training = &request.training;
    if training.numb_steps == 0 || training.batch_size == 0 || training.disp_freq == 0 {
        return Err("numb_steps, batch_size and disp_freq must be positive".into());
    }
    let schedule = Schedule::new(&request.learning_rate, training.numb_steps)?;
    let loss = &request.loss;
    if training.save_freq == Some(0) {
        return Err("save_freq must be positive".into());
    }
    let mut trainer = GpuTrainer::<P>::for_model(model, device)?;
    let first_step = match saved {
        Some(state) => {
            if state.step >= training.numb_steps {
                return Err(format!(
                    "optimizer state is at step {}, at or past numb_steps {}",
                    state.step, training.numb_steps
                )
                .into());
            }
            trainer.set_optimizer_state(state)?;
            note(format_args!("continuing from step {}", state.step));
            state.step
        }
        None => 0,
    };
    // A model whose file cannot be written, or is read back as another one,
    // must show now: the first file may be written only after hours.
    {
        let begins = trainer.native_model()?;
        begins.check_file()?;
        if matches!(model, NativeModel::Dpa1(_)) && begins != *model {
            return Err("the trainer gives back another dpa1 model than it was given".into());
        }
    }
    // Reserve the outputs before any work; never replace existing files.
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&request.output)
        .map_err(|e| format!("output {}: {e}", request.output.display()))?;
    let mut curve = match &training.disp_file {
        Some(path) => {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map_err(|e| format!("disp_file {}: {e}", path.display()))?;
            match validation {
                Some(_) => writeln!(
                    file,
                    "#  step      rmse_e_val    rmse_e_trn    rmse_f_val    rmse_f_trn    rmse_v_val    rmse_v_trn            lr"
                )?,
                None => writeln!(
                    file,
                    "#  step      rmse_e_trn    rmse_f_trn    rmse_v_trn            lr"
                )?,
            }
            Some(file)
        }
        None => None,
    };
    note(format_args!(
        "training {} parameters on {} frames, network {}",
        trainer.parameter_count(),
        data.frames.len(),
        P::SUFFIX
    ));
    for (name, start, limit) in loss.terms() {
        if (start == 0.0) != (limit == 0.0) {
            note(format_args!(
                "the {name} term is off: one of its prefactors is zero ({start} to {limit}), and as in DeePMD-kit's PyTorch backend a term needs both"
            ));
        }
    }
    trainer.set_profiling(training.profile_stages);
    // A continued run draws a new frame order from its starting step.
    let mut rng = Rng(training.seed ^ first_step.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut order: Vec<usize> = (0..data.frames.len()).collect();
    let mut cursor = order.len();
    // Validation frames in an order of their own.
    let batches = training.validation_data.as_ref().map_or(0, |v| v.numb_btch);
    if validation.is_some() && batches == 0 {
        return Err("validation_data numb_btch must be positive".into());
    }
    let mut validation_rng = Rng(training.seed ^ 0x5851_f42d_4c95_7f2d);
    let mut validation_order: Vec<usize> = (0..validation.map_or(0, |v| v.frames.len())).collect();
    let mut validation_cursor = validation_order.len();
    let mut last_validation = None;
    let mut slots = Slots::new(data.frames.len());
    let mut validation_slots = validation.map(|v| Slots::new(v.frames.len()));
    let start = Instant::now();
    let mut last = LossTerms::default();
    for step in first_step..training.numb_steps {
        let lr = schedule.value(step);
        let coefficient = lr / schedule.start;
        let weights = loss.weights(coefficient);
        trainer.zero_gradient()?;
        // Batch means of the squared errors, as DeePMD reports them.
        let mut batch = LossTerms::default();
        for _ in 0..training.batch_size {
            if cursor == order.len() {
                rng.shuffle(&mut order);
                cursor = 0;
            }
            let index = order[cursor];
            let frame = &data.frames[index];
            cursor += 1;
            let scale = 1.0 / training.batch_size as f64;
            let (terms, _) = trainer.accumulate(&frame.frame, &labels(frame), &weights, scale)?;
            slots.count(index, trainer.last_truncated(), data, "training");
            if !terms.loss.is_finite() {
                return Err(format!("nonfinite loss at step {step} on frame {}", frame.id).into());
            }
            batch.loss += terms.loss * scale;
            batch.l2_energy += terms.l2_energy * scale;
            batch.l2_force += terms.l2_force * scale;
            batch.l2_virial += terms.l2_virial * scale;
            batch.natoms = terms.natoms;
        }
        trainer.adam_step(lr)?;
        last = batch;
        let done = step + 1;
        if training.saves_after(done) {
            let (model_path, adam_path) = snapshot_paths(&request.output, done);
            // The model first, then the state that names it: a run stopped
            // in between leaves no state without its model.
            let snapshot = trainer.native_model()?.to_json()?;
            write_new(&model_path, &snapshot)
                .map_err(|e| format!("snapshot {}: {e}", model_path.display()))?;
            let state = trainer.optimizer_state()?;
            write_optimizer_state(&adam_path, &state, &sha256(&snapshot))
                .map_err(|e| format!("snapshot {}: {e}", adam_path.display()))?;
        }
        if step % training.disp_freq == 0 || step + 1 == training.numb_steps {
            let line = match validation {
                Some(held_out) => {
                    // Scored with the updated parameters; a zero scale leaves
                    // the gradient alone.
                    let mut scored = LossTerms::default();
                    for _ in 0..batches {
                        if validation_cursor == validation_order.len() {
                            validation_rng.shuffle(&mut validation_order);
                            validation_cursor = 0;
                        }
                        let index = validation_order[validation_cursor];
                        let frame = &held_out.frames[index];
                        validation_cursor += 1;
                        let (terms, _) =
                            trainer.accumulate(&frame.frame, &labels(frame), &weights, 0.0)?;
                        if let Some(slots) = &mut validation_slots {
                            slots.count(index, trainer.last_truncated(), held_out, "validation");
                        }
                        let share = 1.0 / batches as f64;
                        scored.loss += terms.loss * share;
                        scored.l2_energy += terms.l2_energy * share;
                        scored.l2_force += terms.l2_force * share;
                        scored.l2_virial += terms.l2_virial * share;
                        scored.natoms = terms.natoms;
                    }
                    last_validation = Some(scored);
                    format!(
                        "{:>7} {:>15.6e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e} {:>13.6e}",
                        step,
                        scored.rmse_energy_per_atom(),
                        batch.rmse_energy_per_atom(),
                        scored.rmse_force(),
                        batch.rmse_force(),
                        scored.rmse_virial_per_atom(),
                        batch.rmse_virial_per_atom(),
                        lr
                    )
                }
                None => format!(
                    "{:>7} {:>15.6e} {:>13.6e} {:>13.6e} {:>13.6e}",
                    step,
                    batch.rmse_energy_per_atom(),
                    batch.rmse_force(),
                    batch.rmse_virial_per_atom(),
                    lr
                ),
            };
            if let Some(file) = &mut curve {
                writeln!(file, "{line}")?;
            }
            note(format_args!("{line}"));
        }
    }
    let trained = trainer.native_model()?;
    let elapsed = start.elapsed().as_secs_f64();
    output.write_all(&trained.to_json()?)?;
    output.flush()?;
    println!(
        "{}",
        serde_json::json!({
            "steps": training.numb_steps,
            "first_step": first_step,
            "batch_size": training.batch_size,
            "frames": data.frames.len(),
            "frames_visited": slots.visited(),
            "frames_exceeding_sel": slots.exceeding,
            "validation_frames_visited": validation_slots.as_ref().map(Slots::visited),
            "validation_frames_exceeding_sel": validation_slots.as_ref().map(|s| s.exceeding),
            "parameters": trainer.parameter_count(),
            "precision": P::SUFFIX,
            "seconds": elapsed,
            "steps_per_second": (training.numb_steps - first_step) as f64 / elapsed,
            "stages_ms_per_step": trainer
                .stage_times()
                .map(|times| stages_per_step(times, training.numb_steps - first_step)),
            "final_batch": {"loss": last.loss, "rmse_e_per_atom": last.rmse_energy_per_atom(),
                            "rmse_f": last.rmse_force(), "rmse_v_per_atom": last.rmse_virial_per_atom()},
            "final_validation": last_validation.map(|v: LossTerms| serde_json::json!({
                "rmse_e_per_atom": v.rmse_energy_per_atom(), "rmse_f": v.rmse_force(),
                "rmse_v_per_atom": v.rmse_virial_per_atom()})),
            "output": request.output,
        })
    );
    Ok(())
}

/// What a run starts from.
enum Start<'a> {
    Model(Box<NativeModel>),
    Section(&'a ModelSection),
}

/// The model or `model` section a request starts from, and the optimizer
/// state it continues with. The model file is read once, so the bytes the
/// state is checked against are those of the model that is trained.
fn starting_point(
    request: &Request,
) -> Result<(Start<'_>, Option<OptimizerState>), Box<dyn std::error::Error>> {
    let state = request.training.optimizer_state.as_deref();
    match (&request.model, state) {
        (ModelSource::Path(path), state) => {
            let json = std::fs::read_to_string(path)
                .map_err(|e| format!("read native model {}: {e}", path.display()))?;
            let saved = match state {
                Some(state) => Some(state_of_model(state, path, &sha256(json.as_bytes()))?),
                None => None,
            };
            // Of a dpa1 model its shared nets: folded, as the evaluators have
            // it, it could be neither trained nor written.
            let model = NativeModel::from_json(&json)?;
            Ok((Start::Model(Box::new(model)), saved))
        }
        (ModelSource::Spec(spec), None) => Ok((Start::Section(spec), None)),
        (ModelSource::Spec(_), Some(state)) => Err(format!(
            "optimizer_state {} needs the snapshot written with it as the model, not a model section",
            state.display()
        )
        .into()),
    }
}

/// One request, from its file to its trained model, on `device`.
fn train_request(path: &str, device: Device) -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path)?;
    let request: Request = serde_json::from_str(&text)?;
    if request.output.exists() {
        return Err(format!("output {} already exists", request.output.display()).into());
    }
    let (start, saved) = starting_point(&request)?;
    // An old snapshot in the way would end the run where it writes its own.
    let first_step = saved.as_ref().map_or(0, |state| state.step);
    if let Some(old) = request.training.old_snapshot(&request.output, first_step) {
        return Err(format!(
            "snapshot {} exists, and this run would write it: move it away or choose another output",
            old.display()
        )
        .into());
    }
    let sections: serde_json::Value = serde_json::from_str(&text)?;
    let unseeded = seeds_left_out(&sections);
    if !unseeded.is_empty() {
        note(format_args!(
            "no seed in {}: 0 is used, so requests that are otherwise the same train the same model, unlike in DeePMD-kit; give every member of an ensemble its own seeds",
            unseeded.join(", ")
        ));
    }
    let data = Dataset::load(&request.dataset)?;
    let declared = match &start {
        Start::Model(model) => model.type_map().to_vec(),
        Start::Section(section) => section.type_map().to_vec(),
    };
    if data.header.type_map != declared {
        return Err(format!(
            "dataset type map {:?} differs from the model's {declared:?}",
            data.header.type_map
        )
        .into());
    }
    let model = match start {
        Start::Model(model) => *model,
        Start::Section(section) => fresh(section, &data)?,
    };
    let validation = match &request.training.validation_data {
        Some(held_out) => {
            let frames = Dataset::load(&held_out.dataset)?;
            if frames.header.type_map != declared {
                return Err("validation dataset and model type maps differ".into());
            }
            Some(frames)
        }
        None => None,
    };
    let device = Arc::new(device);
    let (saved, held_out) = (saved.as_ref(), validation.as_ref());
    match request.precision {
        Precision::Float64 => train::<f64>(&request, &model, saved, &data, held_out, device),
        Precision::Float32 => train::<f32>(&request, &model, saved, &data, held_out, device),
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        return Err("usage: omnimd-native-gpu-train REQUEST.json [REQUEST.json ...]".into());
    }
    let first = Device::new(0)?;
    eprintln!("device: {}", first.name());
    let several = paths.len() > 1;
    // Several requests train at the same time, each on a stream of its own.
    // None of them takes the device's default stream: work on that one waits
    // for the others, which slowed its request to 0.6 of their speed.
    let devices = if several {
        let mut devices = Vec::with_capacity(paths.len());
        for _ in &paths {
            devices.push(first.sibling()?);
        }
        devices
    } else {
        vec![first]
    };
    let failures: Vec<String> = std::thread::scope(|scope| {
        let workers: Vec<_> = paths
            .iter()
            .zip(devices)
            .map(|(path, device)| {
                scope.spawn(move || {
                    if several {
                        let name = std::path::Path::new(path)
                            .file_name()
                            .map_or(path.as_str().into(), |name| name.to_string_lossy());
                        TAG.with(|tag| *tag.borrow_mut() = format!("[{name}] "));
                    }
                    train_request(path, device).map_err(|e| format!("{path}: {e}"))
                })
            })
            .collect();
        workers
            .into_iter()
            .filter_map(|worker| match worker.join() {
                Ok(result) => result.err(),
                Err(_) => Some("a training thread panicked".to_string()),
            })
            .collect()
    });
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; ").into())
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("training stopped: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        energy_bias, energy_shift, fresh, hex, neighbor_stat_any_type, read_optimizer_state,
        seeds_left_out, sha256, snapshot_paths, starting_point, with_energies,
        write_optimizer_state, Dataset, Dpa1Model, LearningRate, Loss, NativeModel, OptimizerState,
        Request, Rng, Schedule, Start, Training,
    };
    use std::path::{Path, PathBuf};

    #[test]
    fn a_loss_term_needs_both_prefactors() {
        let loss = |start_pref_v, limit_pref_v| Loss {
            start_pref_e: 0.02,
            limit_pref_e: 1.0,
            start_pref_f: 1000.0,
            limit_pref_f: 1.0,
            start_pref_v,
            limit_pref_v,
        };
        // Between start and limit in proportion to the learning rate.
        let weights = loss(0.5, 0.02).weights(0.25);
        assert!((weights.energy - (1.0 - 0.98 * 0.25)).abs() < 1e-15);
        assert!((weights.force - (1.0 + 999.0 * 0.25)).abs() < 1e-12);
        assert!((weights.virial - (0.02 + 0.48 * 0.25)).abs() < 1e-15);
        // DeePMD-kit 3.1.3, deepmd/pt/loss/ener.py: has_v is
        // `start_pref_v != 0.0 and limit_pref_v != 0.0`.
        for (start, limit) in [(0.0, 0.02), (0.02, 0.0), (0.0, 0.0)] {
            for coefficient in [1.0, 0.3, 0.0] {
                assert_eq!(loss(start, limit).weights(coefficient).virial, 0.0);
            }
        }
        assert!(loss(1e-9, 0.02).weights(0.0).virial == 0.02);
    }

    /// Values printed by DeePMD-kit 3.1.3's `LearningRateExp(...).value(step)`.
    #[test]
    fn learning_rate_matches_deepmd() {
        let cases: [(f64, f64, u64, u64, &[(u64, f64)]); 3] = [
            (
                1e-3,
                3e-8,
                5000,
                100_000,
                &[
                    (0, 0.001),
                    (4999, 0.001),
                    (5000, 0.0005940952263100285),
                    (99_999, 5.049695515369199e-08),
                ],
            ),
            // A decay period longer than the run is replaced by 100 steps.
            (
                1e-3,
                1e-6,
                5000,
                2000,
                &[
                    (0, 0.001),
                    (699, 0.00012589254117941674),
                    (700, 8.912509381337455e-05),
                    (1999, 1.4125375446227544e-06),
                ],
            ),
            (
                2e-4,
                1e-8,
                700,
                300_000,
                &[
                    (699, 0.0002),
                    (700, 0.00019543136212907288),
                    (4999, 0.00017012958360663712),
                    (299_999, 1.0132922164651701e-08),
                ],
            ),
        ];
        for (start_lr, stop_lr, decay_steps, steps, expected) in cases {
            let schedule = Schedule::new(
                &LearningRate {
                    start_lr,
                    stop_lr,
                    decay_steps,
                },
                steps,
            )
            .unwrap();
            for &(step, value) in expected {
                let got = schedule.value(step);
                assert!(
                    (got - value).abs() < 1e-12 * value,
                    "step {step}: {got} vs {value}"
                );
            }
        }
        let bad = LearningRate {
            start_lr: 1e-3,
            stop_lr: 1e-2,
            decay_steps: 10,
        };
        assert!(Schedule::new(&bad, 100).is_err());
    }

    fn new_directory(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!("omnimd-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn state() -> OptimizerState {
        OptimizerState {
            step: 4000,
            m: vec![0.25, -1.5e-7, 3.0],
            v: vec![1e-12, 2.0, 0.0],
        }
    }

    /// A state file of the first version, as the program wrote it until then.
    fn first_version(state: &OptimizerState) -> Vec<u8> {
        let mut bytes = b"OMDADAM1".to_vec();
        bytes.extend(state.step.to_le_bytes());
        bytes.extend((state.m.len() as u64).to_le_bytes());
        for value in state.m.iter().chain(&state.v) {
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn optimizer_state_files_round_trip_and_reject_damage() {
        let directory = new_directory("adam");
        let (model, adam) = snapshot_paths(&directory.join("out.json"), 4000);
        assert!(model.ends_with("out.json.step-4000") && adam.ends_with("out.json.step-4000.adam"));
        // The SHA-256 of "abc", from FIPS 180-2.
        let sha = sha256(b"abc");
        assert_eq!(
            hex(&sha),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        write_optimizer_state(&adam, &state(), &sha).unwrap();
        assert_eq!(read_optimizer_state(&adam).unwrap(), (state(), Some(sha)));
        // Existing files are never replaced.
        assert!(write_optimizer_state(&adam, &state(), &sha).is_err());
        // The first version is still read; it names no model.
        let damaged = directory.join("damaged.adam");
        let read = |bytes: &[u8]| {
            std::fs::write(&damaged, bytes).unwrap();
            read_optimizer_state(&damaged)
        };
        let first = first_version(&state());
        assert_eq!(read(&first).unwrap(), (state(), None));
        assert!(read(&first[..first.len() - 1]).is_err());
        // One changed bit anywhere, a byte less or more, and a version taken
        // for the other are all refused.
        let bytes = std::fs::read(&adam).unwrap();
        assert_eq!(bytes.len(), 88 + 16 * 3);
        for place in 0..bytes.len() {
            let mut changed = bytes.clone();
            changed[place] ^= 1;
            assert!(read(&changed).is_err(), "byte {place}");
        }
        for length in 0..bytes.len() {
            assert!(read(&bytes[..length]).is_err(), "{length} bytes");
        }
        assert!(read(&[&bytes[..], &[0]].concat()).is_err());
        assert!(read(&[&b"OMDADAM1"[..], &bytes[8..]].concat()).is_err());
        assert!(read(&[&b"OMDADAM2"[..], &first[8..]].concat()).is_err());
        assert_eq!(read(&bytes).unwrap(), (state(), Some(sha)));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn an_optimizer_state_continues_only_its_own_model() {
        let directory = new_directory("adam-model");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let snapshot = directory.join("out.json.step-4000");
        let mut json = std::fs::read(fixtures.join("hybrid-model.native.json")).unwrap();
        std::fs::write(&snapshot, &json).unwrap();
        let adam = directory.join("out.json.step-4000.adam");
        write_optimizer_state(&adam, &state(), &sha256(&json)).unwrap();
        let request = |model: serde_json::Value, adam: Option<&Path>| -> Request {
            let mut training = serde_json::json!({"numb_steps": 5000});
            if let Some(path) = adam {
                training["optimizer_state"] = serde_json::json!(path);
            }
            serde_json::from_value(serde_json::json!({
                "model": model, "dataset": "frames.jsonl", "output": "out.json",
                "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-4}, "loss": {},
                "training": training
            }))
            .unwrap()
        };
        let begin = |model: &serde_json::Value, adam: Option<&Path>| {
            starting_point(&request(model.clone(), adam))
                .map(|(start, saved)| (matches!(start, Start::Model(_)), saved))
                .map_err(|e| e.to_string())
        };
        let own = serde_json::json!(snapshot);
        assert_eq!(begin(&own, Some(&adam)), Ok((true, Some(state()))));
        assert_eq!(begin(&own, None), Ok((true, None)));
        // The same model in a file with one byte more is another file.
        json.push(b'\n');
        let other = directory.join("other.json");
        std::fs::write(&other, &json).unwrap();
        let other = serde_json::json!(other);
        let error = begin(&other, Some(&adam)).unwrap_err();
        assert!(error.contains("belongs to another model file"), "{error}");
        assert!(error.contains("leave out optimizer_state"), "{error}");
        assert_eq!(begin(&other, None), Ok((true, None)));
        // The first version names no model: taken for any, with a warning.
        let old = directory.join("old.adam");
        std::fs::write(&old, first_version(&state())).unwrap();
        assert_eq!(begin(&other, Some(&old)), Ok((true, Some(state()))));
        // A model section starts anew and has no state to continue from.
        let section = serde_json::json!({
            "type_map": ["O", "H"],
            "descriptor": {"type": "se_e2_a", "sel": "auto", "rcut": 4.0, "rcut_smth": 0.5,
                           "neuron": [4, 8], "axis_neuron": 2},
            "fitting_net": {"neuron": [8, 8]}
        });
        assert_eq!(begin(&section, None), Ok((false, None)));
        for path in [&adam, &old] {
            let error = begin(&section, Some(path)).unwrap_err();
            assert!(error.contains("not a model section"), "{error}");
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_dpa1_request_starts_from_the_shared_nets() {
        let directory = new_directory("dpa1-start");
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        let request = |model: serde_json::Value, training: serde_json::Value| -> Request {
            serde_json::from_value(serde_json::json!({
                "model": model, "dataset": "frames.jsonl", "output": "out.json",
                "learning_rate": {"start_lr": 1e-3, "stop_lr": 1e-4}, "loss": {},
                "training": training
            }))
            .unwrap()
        };
        // A file, with the state of the optimizer that was written with it.
        let file = fixtures.join("dpa1-two-side-model.native.json");
        let json = std::fs::read(&file).unwrap();
        let adam = directory.join("dpa1.adam");
        write_optimizer_state(&adam, &state(), &sha256(&json)).unwrap();
        let training = serde_json::json!({"numb_steps": 5000, "optimizer_state": adam});
        let from_file = request(serde_json::json!(file), training);
        let (start, saved) = starting_point(&from_file).unwrap();
        assert_eq!(saved, Some(state()));
        let Start::Model(model) = start else {
            panic!("a file is no model section");
        };
        let expected: Dpa1Model = serde_json::from_slice(&json).unwrap();
        assert_eq!(*model, NativeModel::Dpa1(expected));

        // A section: sel from the neighbors of all types together, and the
        // bias fitted to the energies.
        let data = Dataset::load(fixtures.join("stats-dataset.jsonl")).unwrap();
        let section = serde_json::json!({
            "type_map": ["O", "H", "C"],
            "descriptor": {"type": "dpa1", "attn_layer": 0, "rcut": 4.0, "neuron": [4, 8]},
            "fitting_net": {"neuron": [8, 8]}
        });
        let training = serde_json::json!({"numb_steps": 5000});
        let from_section = request(section, training);
        let (Start::Section(section), None) = starting_point(&from_section).unwrap() else {
            panic!("a model section starts without a state");
        };
        let NativeModel::Dpa1(model) = fresh(section, &data).unwrap() else {
            panic!("a dpa1 section gives a dpa1 model");
        };
        let (frames, energies) = with_energies(&data).unwrap();
        let types = &data.header.type_map;
        let stat = neighbor_stat_any_type(&frames, types, 4.0).unwrap();
        assert_eq!(model.descriptor.sel, stat.auto_sel(1.1));
        let fitted = energy_bias(&frames, &energies, types).unwrap();
        assert_eq!(model.atom_energy_bias, fitted.bias);
        std::fs::remove_dir_all(directory).unwrap();
    }

    /// `atom_ener`, for the descriptors that still take it.
    #[test]
    fn given_energies_are_the_bias() {
        let types = ["O", "H"].map(String::from);
        let shift = |given: &Vec<f64>| energy_shift(Some(given), &types, &[], &[], "");
        assert_eq!(shift(&vec![-3.0, -2.0]).unwrap(), [-3.0, -2.0]);
        assert!(shift(&vec![-3.0]).is_err());
    }

    #[test]
    fn sections_without_a_seed_are_named() {
        let left_out = |model: serde_json::Value, training: serde_json::Value| {
            seeds_left_out(&serde_json::json!({"model": model, "training": training}))
        };
        let (none, seeded) = (serde_json::json!({}), serde_json::json!({"seed": 0}));
        let null = serde_json::json!({"seed": null});
        fn model(descriptor: &serde_json::Value, fitting: &serde_json::Value) -> serde_json::Value {
            serde_json::json!({"descriptor": descriptor, "fitting_net": fitting})
        }
        let all = model(&seeded, &seeded);
        assert!(left_out(all, seeded.clone()).is_empty());
        assert_eq!(
            left_out(model(&null, &none), none.clone()),
            ["training", "model.descriptor", "model.fitting_net"]
        );
        // In a hybrid every descriptor has its own seed.
        let hybrid = serde_json::json!({"type": "hybrid", "list": [seeded, none]});
        assert_eq!(
            left_out(model(&hybrid, &seeded), seeded.clone()),
            ["model.descriptor.list[1]"]
        );
        // The nets of a model file are not drawn.
        let file = serde_json::json!("model.json");
        assert_eq!(left_out(file.clone(), none.clone()), ["training"]);
        assert!(left_out(file, seeded.clone()).is_empty());
    }

    #[test]
    fn an_old_snapshot_is_found_only_where_the_run_would_write() {
        let directory = new_directory("old-snapshot");
        let output = directory.join("out.json");
        let training = |save_freq: Option<u64>| -> Training {
            let keys = serde_json::json!({"numb_steps": 12, "save_freq": save_freq});
            serde_json::from_value(keys).unwrap()
        };
        let every = training(Some(4));
        let saved: Vec<u64> = (1..=16).filter(|&done| every.saves_after(done)).collect();
        assert_eq!(saved, [4, 8]);
        // Other steps, the end of the run and what is past it.
        for step in [3, 12, 16] {
            std::fs::write(snapshot_paths(&output, step).0, "").unwrap();
        }
        assert_eq!(every.old_snapshot(&output, 0), None);
        // A state without its model is in the way too.
        let (_, adam) = snapshot_paths(&output, 4);
        std::fs::write(&adam, "").unwrap();
        assert_eq!(every.old_snapshot(&output, 0), Some(adam));
        // A run that goes on from step 4 writes only the next one.
        assert_eq!(every.old_snapshot(&output, 4), None);
        let (model, _) = snapshot_paths(&output, 8);
        std::fs::write(&model, "").unwrap();
        assert_eq!(every.old_snapshot(&output, 4), Some(model));
        assert_eq!(every.old_snapshot(&output, 8), None);
        // Without snapshots nothing is in the way; 0 is refused later.
        for save_freq in [None, Some(0)] {
            assert_eq!(training(save_freq).old_snapshot(&output, 0), None);
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn frame_order_is_a_reproducible_permutation() {
        let mut order: Vec<usize> = (0..97).collect();
        Rng(5).shuffle(&mut order);
        let mut again: Vec<usize> = (0..97).collect();
        Rng(5).shuffle(&mut again);
        assert_eq!(order, again);
        assert_ne!(order, (0..97).collect::<Vec<_>>());
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..97).collect::<Vec<_>>());
        // The order itself is pinned: `bench/deepmd_replay.py` lays a
        // dataset out by it, so that the frames are visited in the order of
        // a DeePMD-kit run.
        let mut order: Vec<usize> = (0..12).collect();
        Rng(5).shuffle(&mut order);
        assert_eq!(order, [7, 1, 8, 10, 6, 9, 0, 5, 11, 3, 4, 2]);
        let mut order: Vec<usize> = (0..12).collect();
        Rng(11).shuffle(&mut order);
        assert_eq!(order, [7, 5, 1, 6, 3, 0, 2, 4, 8, 10, 11, 9]);
    }
}
