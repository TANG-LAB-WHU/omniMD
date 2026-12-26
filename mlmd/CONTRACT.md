# Shared MLMD interface v1

Crate: `omnimd-ml-contract` ([contract/src/lib.rs](contract/src/lib.rs)).
Checked 2026-12-21 against the source at `c5090d1`. The documentation comments
there are the reference; this page gathers them.

## Frame

A `Frame` has `positions: Vec<[f64;3]>`, `species: Vec<String>`,
`cell: Option<[[f64;3];3]>` and the mandatory `units: Units::EvAngstrom`.
- Positions are Cartesian, in angstrom. Species are element symbols; no
  atomic number is guessed and no mass matched.
- `cell: None` means nonperiodic, `Some` periodic in ALL three axes. The cell's
  rows are the lattice vectors a, b, c in angstrom. A cell must be finite,
  right handed and well conditioned.
- `Frame::validate` checks the counts (at least one atom, one species a
  position, and at most `i32::MAX / 9` atoms, so that the C API's buffer sizes
  fit a C int), that the positions are finite, and the cell. It does not look
  at the species' names; the mapping to type IDs does.

## Model metadata and type IDs

`ModelMetadata` has `type_map` (ordered, unique element symbols), `cutoff`
(finite and positive), the strings `backend` and `precision`, and
`units: Units`.
A type ID is an index into the model's `type_map`. The caller must not change a
model's ordered type map to fit a frame.
- `Frame::type_ids(&metadata)` validates the frame and the metadata, and maps
  the names. A name outside the type map is an error.
- For many frames, `ModelMetadata::type_keys` validates the metadata once and
  returns the keys of its type map; `Frame::type_ids_into(&keys, &mut types)`
  still validates each frame and writes what `type_ids` returns into a kept
  buffer.

## Evaluation

An `Evaluation` has `energy: f64` in eV, `forces: Vec<[f64;3]>` in eV/angstrom,
`virial: [[f64;3];3]` in eV, and `units`. All three come from one evaluation of
the model; a missing output is an error, never zero.
- Force = -dE/dr.
- The virial follows DeepMD's row-major order: W_ab = -dE/d epsilon_ab, where
  r'_b = r_b + sum_a r_a epsilon_ab and the cell's rows deform the same way. It
  is a virial, not a stress: nothing is divided by the volume. A new backend
  checks the off-diagonal strain derivatives too.
- `Evaluation::validate(natoms)` checks the number of forces and that every
  value is finite.

## `Potential`

One model. Only the first two methods are required.

| Method | Contract | Default |
| --- | --- | --- |
| `metadata(&self) -> &ModelMetadata` | The model's metadata | none |
| `eval(&mut self, &Frame) -> Result<Evaluation>` | One combined evaluation | none |
| `eval_into(&mut self, &Frame, &mut Evaluation) -> Result<()>` | `eval` written into an evaluation the caller keeps. None of its old values is read, and the frames need not be alike. After an error its content is unspecified | Replaces the kept evaluation by `eval`'s |
| `eval_batch(&mut self, &[&Frame]) -> Result<Vec<Evaluation>>` | One evaluation per frame, each as `eval` gives it. The frames need not be alike. An error of any frame fails the batch | `eval`, a frame at a time |
| `truncated(&self) -> &[bool]` | For each frame of the last evaluation, in order: whether neighbors beyond the model's `sel` were dropped. Unspecified after an error | Empty |
| `reports_truncation(&self) -> bool` | Whether an empty or all-false `truncated` means that nothing was dropped | `false`: the backend cannot tell |
| `dropped_neighbors(&self, index, frames) -> Option<bool>` | The two above for frame `index` of the last evaluation, which was of `frames` frames; `None` when the backend cannot tell. Not to be overridden | From the two above |

An adapter around another potential forwards `truncated` and
`reports_truncation`, or their defaults hide what the backend reports. It
forwards `eval_batch` too: with the default, `truncated` would hold only the
last frame's flag after a batch, and the backend's shared pass would be lost.
Forwarding `eval_into` keeps what the backend saves there.

What the backends do:

| Backend | `eval_into` | `eval_batch` | More neighbors than `sel` |
| --- | --- | --- | --- |
| CPU `NativePotential` | default | default | the frame fails; `reports_truncation` is true |
| Bounded CUDA `CudaPotential` | default | default | the frame fails and the instance stops (see [below](#validation-and-errors)); `reports_truncation` is true |
| GPU runtime `GpuPotential` | writes the forces in place | one pass over the device | dropped as DeePMD-kit 3 drops them and reported for every frame |
| DeePMD-kit C API `DeepMd` | default | default (its own `evaluate` takes a batch) | cannot tell; `reports_truncation` is false |

## `Committee`

Several models of one type map, evaluated together for their disagreement on a
frame (model deviation). As a `Potential` a committee is its first member.
- `members(&self) -> usize`
- `eval_members(&mut self, &[&Frame]) -> Result<Vec<Vec<Evaluation>>>` returns
  `[frame][member]`, each as the member alone would give it.
- `member_dropped_neighbors(&self, frame, member) -> Option<bool>`: whether that
  member dropped neighbors beyond its `sel` for that frame of the last
  `eval_members`; `None`, also the default, when that is not known.

There are two. `Separate<P>` holds models of any backend and evaluates them one
after the other; `Separate::new` wants at least one model and identical ordered
type maps and units. `GpuPotential::committee` evaluates models of one
architecture in one pass; its members share the cutoffs and `sel`, and so the
neighbor list.

`truncated` and `reports_truncation` of a committee speak for its first member,
as its other `Potential` methods do. Members with another `sel` can drop
neighbors where the first does not: `Separate` keeps what each of its models
says, and the members of a GPU committee share one list, so its flag holds for
all of them. `model-deviation` and a run with `deviation` report every member.

## Precision

Everything that crosses the interface is float64. What a backend computes in
is its own choice, and `ModelMetadata::precision` names it:

| Backend | `precision` | Arithmetic |
| --- | --- | --- |
| CPU `NativePotential`, bounded `CudaPotential` | `float64` | float64 throughout |
| GPU runtime | `float64` or `float32` | The precision of the networks. In float32 the embedding and fitting nets, the stored environment rows, the descriptor and their adjoints are single precision; the geometry and the sums that give forces and virial stay float64 |
| DeePMD-kit C API | `float64-io` | The double API guarantees double input and output only; it cannot raise the internal precision of a frozen model |

The GPU runtime adds forces with atomic operations, whose order the hardware
picks: two runs of one build on one frame can differ in the last bits.

## Validation and errors

A backend validates its metadata, the frame and the mapping before it computes,
checks runtime errors after, and validates every output's shape and values.
Errors are `Error(String)` with their context. A failed `eval`, `eval_batch` or
`eval_members` returns the error and no partial output; what a failed
`eval_into` leaves in the caller's evaluation must not be used. A mutable
evaluation owns the backend's caches; the traits ask for neither `Send` nor
`Sync`.

After a failed evaluation the CPU reference and the GPU runtime take the next
frame. A `CudaPotential` stays stopped after any failure, a refused frame
included: every later evaluation fails, and a new instance is needed. The
DeePMD-kit C API on CUDA stops the same way once its check of the GPU's work
has failed, but not for a frame it refused.

## The omniMD side

omniMD's own cell stores the lattice vectors as columns, so
`omnimd-sim/src/md/mlip.rs` transposes it. It keeps the model's energy and
virial in eV, and converts the kinetic energy and the kinetic tensor to eV to
add them. Only the forces are converted to internal units, by one factor
(`ev_to_internal`), where they accelerate the atoms.
