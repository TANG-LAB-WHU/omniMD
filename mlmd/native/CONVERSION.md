# DeepMD 3.1.3 weight conversion

`tools/convert_deepmd.py` imports **DeepMD-kit 3.1.3** interchange `.dp` (HDF5)
or `.yaml`/`.yml` data. It produces a new native v1 JSON file without executing a
model graph, importing DeepMD/TensorFlow, loading pickle, or installing anything.
The Python conversion tool needs existing `h5py` for `.dp` or existing `PyYAML`
for YAML; native Rust inference does not acquire either dependency.

```sh
python mlmd/native/tools/convert_deepmd.py model.dp native.json \
  --units EvAngstrom --geometry tensorflow
```

The output path must not already exist. Both switches are mandatory: DeepMD
serialization does not reliably attest the training units, and its backends do
not encode geometry identically. Use `--geometry dpmodel` to preserve the stored
float64 cutoff/smoothing radii. Use `--geometry tensorflow` to reproduce a
TensorFlow frozen model's effective radii: TF `AttrValue.float` stores those
operator attributes as IEEE float32, even with float64 weights and coordinates.
The converter rounds only these two radii, then stores/evaluates them as float64.
This is not a general downcast of model weights or native arithmetic.

For example, `rcut_smth=2.1` becomes `2.0999999046325684` in a TF environment
operator. Ignoring this caused a measured periodic virial discrepancy of
3.82e-9 eV in the new fixture; the explicit conversion resolves it to roundoff.
Do not choose a mode merely to obtain a smaller comparison error: it must match
the intended source backend. Source/output SHA-256 values and the selected mode
are printed by the converter, with the file's `min_nbor_dist` if it has one (the
native model does not keep it). Native JSON remains schema v1. The way back is
described in [Back to DeePMD-kit](#back-to-deepmd-kit).

## Exact supported input subset

- Envelope: `software=deepmd-kit`, `version=3.1.3`; no claimed support for other
  producer versions. The `model` tree is authoritative, not `model_def_script`.
- Serialized classes/versions: Model 2, Descriptor 2, Fitting 4,
  NetworkCollection 1, EmbeddingNetwork 2, FittingNetwork 1, Layer 2, ndarray 1;
  for `dpa1` also TypeEmbedNet 2 and NeighborGatedAttention 1.
- A standard energy model with a single `se_e2_a` descriptor, with a single
  `se_e2_r` descriptor (serialized as `se_r`; see below), with a single
  `se_e3` descriptor (see below) or with a `hybrid` of such descriptors
  (Descriptor version 1; see below); explicit float64 arrays; scalar,
  species-specific energy fitting; ordered chemical type maps. Or a `dpa1`
  descriptor without attention layers, which has one fitting net for all types
  (see below).
- One-sided or two-sided embeddings. For two-sided collections, DeepMD's flat
  index is `central + ntypes*neighbor`; the importer reorders this into native
  `[central][neighbor]`. A one-sided collection (`type_one_side`: one net per
  neighbor type) is repeated for every central type, and the native model is
  marked `"type_one_side": true`, which tells a trainer to keep the copies
  one net. Per-layer activation, residual, and timestep are retained.
- Uniform per-central-type normalization across all slots, zero angular means,
  equal positive angular standard deviations; quintic switching and zero
  environment protection. Stored means are retained even when `set_davg_zero`
  appears in training metadata.
- `fitting.bias_atom_e` and `model.out_bias` are added exactly once. `out_std`
  must be all ones because v3.1.3 dpmodel and TensorFlow interpret it differently.
- No nonempty exclusions, spin, attention layers, compression,
  frame/atomic/case parameters, total-energy-zero
  transform, or meaningful `atom_ener` vacuum subtraction. A type embedding
  and a fitting net shared by the types (`mixed_types`) with `dpa1` only.
  Unknown fields,
  classes, schema versions, malformed shapes, unsupported activations, and
  nonfinite parameter values fail. Known training-only metadata such as
  `rcond`, `preset_out_bias`, layer names, and trainability do not replace stored
  inference arrays.
- HDF5 reads ordinary internal, uncompressed float64 datasets; external/soft
  links, virtual/external datasets, object dtypes, and other layouts fail. YAML
  uses SafeLoader with duplicate-key rejection; executable tags are not accepted.
  Input size is capped at 256 MiB and each HDF5 dataset at 8 million values.

An `se_r` descriptor becomes a native `omnimd-native-se-e2-r` model: its
`davg`/`dstd` hold one entry per slot (the radial one), again uniform per
central type; it has no `axis_neuron`; its fitting nets take `neuron[-1]`
inputs. DeePMD-kit 3.1.3 serializes it with one embedding net per neighbor
type, which the native table repeats for every central type under the
`type_one_side` mark. It is converted
with `--geometry dpmodel` only: its radii in a frozen TensorFlow graph have
not been checked. `tools/make_se_r_fixture.py` builds two such models in the
DeePMD-kit image, converts them and records DeePMD's energy, forces and
virial, against which `tests/se_e2_r.rs` (CPU) and `tests/gpu_parity.rs` (GPU
runtime) compare.

An `se_e3` descriptor becomes a native `omnimd-native-se-e3` model: it has
no `axis_neuron` and no `type_one_side`, and its fitting nets take
`neuron[-1]` inputs. Its `davg`/`dstd` hold four entries per slot like those
of se_e2_a, uniform per central type. The descriptor reads the three
direction entries only, so the radial mean and width DeePMD-kit stores are
not carried over: the native model has a zero and a one there. Its network
collection has a net for every ordered pair of neighbor types, of which
DeePMD-kit evaluates those at `t + ntypes*u` with `t <= u` (its reference
backend writes the others as zeros, its PyTorch backend as they were drawn);
the native table gets the evaluated net of a pair in both orders. It is
converted with `--geometry dpmodel` only, like `se_r`.
`tools/make_se_e3_fixture.py` builds two such models of three types in the
DeePMD-kit image, converts them and records DeePMD's energy, forces and
virial, against which `tests/se_e3.rs` (CPU) and `tests/gpu_parity.rs` (GPU
runtime) compare.

A `hybrid` descriptor becomes a native `omnimd-native-hybrid` model. Every
descriptor of its `list` is converted as it would be alone, by the rules
above, and keeps its own radii, `sel`, normalization and nets; a hybrid in a
hybrid is refused. The fitting nets take the components of all descriptors
(`dim_descrpt` is checked against their sum). DeePMD-kit does not store the
neighbor list the descriptors share, it works it out from them; the native
model states it: `rcut` the largest cutoff, `rcut_smth` the smallest
smoothing radius, `sel` for every type the largest of the list. It is
converted with `--geometry dpmodel` only: how a frozen TensorFlow graph
selects the neighbors of the descriptors of a hybrid has not been checked.
`tools/make_hybrid_fixture.py` builds two models of three types in the
DeePMD-kit image, each a hybrid of an se_e2_a, an se_e2_r and an se_e3
descriptor with radii, slots, widths and statistics of their own, converts
them and records DeePMD's energy, forces and virial, against which
`tests/hybrid.rs` (CPU) and `tests/gpu_parity.rs` (GPU runtime) compare. In
the first model every descriptor has room for the neighbors within its
cutoff; in the second the slots are far below the neighbor counts, in the
list and in every descriptor, and the script checks that this is a case
where the descriptors of a hybrid do not have the neighbors they would
select alone (for 16, 22 and 18 of the 27 atoms).

A `dpa1` descriptor (Descriptor version 2, also `se_atten` in an input file)
becomes a native `omnimd-native-dpa1` model with the shared nets as DeePMD-kit
stores them ([format](README.md#dpa-1-without-attention-layers)). It must have
`attn_layer` 0, `tebd_input_mode` `"concat"`, and no `use_econf_tebd`. What
the options of the attention layers say (`smooth_type_embedding`, `normalize`,
`temperature` and the like) does not matter then: in the sources of both
DeePMD-kit backends only those layers and the mode `"strip"` read them. That
was read, not run; the fixtures have the defaults. `attn_mask` is refused. The
stored means must all be zero; the flag `set_davg_zero` is not taken as proof
of it. Only the sum of `sel` counts: it is the number of slots for neighbors of
any type. It is converted with `--geometry dpmodel` only. **DeePMD-kit evaluates an atom with more neighbors
than that with the nearest ones and gives no message; the native CPU evaluator
refuses the frame, and the GPU runtime evaluates it as DeePMD-kit does and
reports it.** So a converted model can fail on the CPU on a frame that
DeePMD-kit evaluates.
`tools/make_dpa1_fixture.py` builds four such models in the DeePMD-kit image,
converts them and records DeePMD's energy, forces and virial, against which
`tests/dpa1.rs` compares. `tools/test_convert_dpa1.py` runs without
DeePMD-kit, in CI too: two of the files DeePMD-kit wrote against their native
models, and the refusals. `tests/dpa1_gradient.rs` compares the parameter
gradient of a loss with DeePMD-kit's. That fixture was made by another script
with the same arithmetic; `tools/make_dpa1_gradient_fixture.py` gives the same
numbers (run in the image on 2026-12-28). `tests/gpu_dpa1.rs` compares the GPU
trainer with these numbers and with those of two frames that have more
neighbors than slots (`fixtures/dpa1-cut-gradient-deepmd-reference.json`, also
made by the other script and given again by the tool, with that name as its
third argument).

This interchange converter does **not** consume `.pb`, `.pth`, checkpoint
folders, or pickle. A separate [frozen-graph exporter](FROZEN.md) now supports
two audited exact graph profiles, including the public `deeppot.pb` fixture
without `train_attr/training_script`. It verifies the actual output graph and
does not reconstruct a training configuration.

An exploratory official TF `.pb` -> serialized-dictionary roundtrip also lost
nonzero **model-level** `out_bias` in this synthetic case, shifting total energy
by 0.02 eV while forces/virial stayed equal. The accepted path starts from the
complete original `.dp`/YAML arrays and freezes the same complete model for the
C API comparison. Do not assume an external exporter is lossless merely because
its output passes structural validation.

## Back to DeePMD-kit

`tools/export_deepmd.py` is the inverse of the converter: it writes a native
model, trained by omniMD or converted before, as a DeePMD-kit 3.1.3 `.dp` or
`.yaml` file. DeePMD-kit's own commands make of it the frozen model that
LAMMPS loads (`pair_style deepmd`), and compress that:

```sh
python mlmd/native/tools/export_deepmd.py model.native.json model.dp --min-nbor-dist 0.85
dp convert-backend model.dp graph.pth                      # frozen, PyTorch backend
dp convert-backend graph.pth model.pb                      # optional: TensorFlow backend, see the faults below
dp --pt compress -i graph.pth -o graph-compress.pth        # optional, see the faults below
```

`dp convert-backend` takes the place of `dp --pt freeze`, which wants a
training checkpoint; the exporter writes none, since that needs PyTorch and
pickle. (`dp --pt train --init-frz-model graph.pth` is DeePMD-kit's way to
train on from a frozen model; it has not been tried here.) The exporter needs
`h5py` for `.dp` or `PyYAML` for `.yaml`, not DeePMD-kit. The output must not
exist yet, and a refused model leaves no file.

`--min-nbor-dist` is the shortest distance of the training data in Å, from
which `dp compress` takes the range of its tables. The native model does not
keep it: `omnimd-native-stat DATASET.jsonl --rcut RCUT` prints it as
`neighbor_stat.min_nbor_dist`, and `convert_deepmd.py` prints the one a
DeePMD-kit file states. Without it `dp --pt compress` asks for the training
data (`-t input.json`).

What the import accepts can go back: `se_e2_a` with a net per pair of types or
per neighbor type, `se_e2_r`, `se_e3`, hybrids of them, and `dpa1` without
attention layers, with their radii, `sel`, widths, activations, timesteps,
statistics, type map and energy bias, all in float64. Exclusions, spin and parameters do not exist in a native model.
Whatever DeePMD-kit has no counterpart of is refused with a message that names
it:

- a residual other than DeePMD-kit's (`identity` between layers of one width,
  `concat2` to twice the width, and always there);
- timesteps in some residual layers of a descriptor or of the fitting nets and
  not in others (`resnet_dt` is one switch for all of them), or in a layer
  without a residual;
- nets of different widths or activations in one descriptor or in the fitting.
  `dp compress` builds the nets again from the input section alone, so such a
  model would change there without a word;
- `se_e2_r` with a net per pair of types: DeePMD-kit 3.1.3 has one per neighbor
  type only;
- a zero in the `sel` of an `se_e2_r` or `se_e3` descriptor, alone or in a
  hybrid. DeePMD-kit divides by the slots of every type there and gives NaN;
  omniMD does not. `"sel": "auto"` sets a zero for a type that is never found
  within the cutoff. `se_e2_a` may have one;
- in `dpa1`, a type embedding that is not one linear layer without a timestep;
- any field or value that does not read back. The exporter converts its own
  output with `convert_deepmd.py` before it writes, and the result must be the
  native model again.

What a model does not get back after DeePMD-kit → native → DeePMD-kit:

- where the energy bias stood. The native model has one number per type; it
  goes to the model's `out_bias`, where the PyTorch trainer keeps it, and the
  fitting's `bias_atom_e` is zero. A source with both comes back with their sum;
- of `se_e3`, the radial statistics and the nets of neighbor types in descending
  order, which DeePMD-kit stores and never evaluates. The nets are written as
  zeros, as its reference backend does, and the radial width equal to that of
  the directions (see the first fault below);
- `seed`, `trainable`, `set_davg_zero` and the training section, which have no
  effect on what the model computes;
- of `dpa1`, the options of the attention layers it does not have. The file has
  the defaults of DeePMD-kit's input files, `smooth_type_embedding` false among
  them: by its sources, its TensorFlow backend refuses a file with true. `sel` comes back as one
  number, the sum;
- radii rounded with `--geometry tensorflow` stay rounded.

**A dpa1 model goes to a frozen `.pth` only.** `dp compress` refuses it, because
DeePMD-kit compresses the mode `"strip"` alone. For the `.pb`, DeePMD-kit
refuses a model with `concat_output_tebd` false. Of those with true, one small
model was checked and evaluates as its `.pth` does. Two others, whose fitting
nets have residuals that the TensorFlow backend leaves out (see the faults
below), are off by 0.33 and 0.27 eV per atom; the exporter warns of them.
One exported dpa1 model has been run in LAMMPS, as the `.pth`
([below](#checks)). The exporter says at
the end of every such export that compression is out and that the `.pb` has
been checked for a few small models only, not all of them right.
And DeePMD-kit evaluates, without a message, frames with the exported model that
omniMD refuses on the CPU and reports on the GPU runtime: those in which an atom
has more neighbors than `sel`. That DeePMD-kit refuses to compress was tried;
that it refuses the `.pb` was read in its sources.

### Faults of DeePMD-kit 3.1.3 to know about

Found while checking the export, with models that DeePMD-kit made as well as
with exported ones:

- `dp --pt compress` of an `se_e3` descriptor takes the length of its tables
  from the radial width, which the descriptor does not use otherwise. Where
  that is larger than the width of the directions, the tables are read past
  their end: NaN, or energies off by tenths of an eV per atom. An exported
  model has the direction width there and compresses correctly.
- `dp --pt compress` leaves out the timesteps of the embedding nets
  (`resnet_dt: true` in the descriptor) without a message, and the compressed
  model is wrong. The exporter warns about such a model; do not compress it.
  Timesteps in the fitting nets are no problem.
- `pair_style deepmd` with a `.pth` needs `neighbor 0.0 bin`. With a skin of
  2 Å the forces were wrong by several eV/Å, for a compressed model at 0.3 Å
  already. A `.pb` is right with a skin.
- `pair_style deepmd` with a `.pth` of a single descriptor (seen for
  `se_e2_a`), compressed or not, is wrong even without a skin when an atom has
  more neighbors of one type than its `sel`: the list of LAMMPS is not sorted by
  distance, so the neighbors kept need not be the nearest. For a hybrid
  DeePMD-kit sorts the list, and a small exported one gave DeePMD-kit's own forces
  in the three steps it was run (on the CPU; the numbers of omniMD beside it were
  of the same model with another `sel`, so they show nothing). For
  the single descriptor the forces were off by 8e-4 eV/Å at step 0 on the CPU for a frame
  with 21 neighbors against a `sel` of 20, and by up to 5e-3 eV/Å in 200 steps
  for one with 22. The `.pb` was right at every step of 200 from both frames.
- `pair_style deepmd` with a compressed `.pth` can be wrong at single steps
  besides, when a neighbor stands so close to the cutoff (within about 1e-5 Å)
  that its weight rounds to zero. In a run of 200 steps one atom's energy was
  0.9 eV off, with a neighbor 7e-6 Å inside the cutoff; in states made for the
  test, forces were off by up to 9 eV/Å. Longer runs will meet it again. This
  was seen on the CPU; two runs of 200 steps on a GPU did not show it, which
  does not exclude it there. The uncompressed `.pth` was right in all these
  states, and the `.pb` in that of the run.
- `dp convert-backend` to `.pb` leaves out residuals of some fitting nets
  without a message. The fitting net of the TensorFlow backend has a residual,
  and the timestep in it, only between hidden layers of the same width; the
  PyTorch backend and omniMD have one also where the first hidden layer is as
  wide as the descriptor output or twice as wide, and where a later layer is
  twice as wide as the one before. Small models of these shapes with random
  weights were off by 3e-3 to 0.7 eV per atom, and in the forces by about as
  much as the forces themselves. The exporter warns about such a model; its
  `.pth` is right.

For LAMMPS the uncompressed `.pb` is the choice that has none of these, unless
the exporter warns that the model must not be converted to `.pb`. For such a
model only the uncompressed `.pth` is left, with `neighbor 0.0 bin` and, unless
it is a hybrid, a `sel` that no atom exceeds.

Of a model without that warning, the `.pb` equals the `.pth` to rounding under
two conditions. The `.pb` stores the two radii as float32 (see the top of this
page), so they must be exact there, such as 0.5 and 6.0, not 2.1. And no atom
may have more neighbors in all than the sum of `sel`: beyond that the two
backends keep different neighbors, and omniMD follows the `.pth`.

### Checks

`tools/test_export_deepmd.py` runs without DeePMD-kit, in CI too: every native
model of `fixtures/` that DeePMD-kit can express (all but `synthetic-v1.json`)
out and back bit for bit, a small hybrid that DeePMD-kit's PyTorch backend
wrote (`fixtures/deepmd-3.1.3-interchange.yaml`, from
`tools/make_interchange_fixture.py`) and two dpa1 models it wrote
(`fixtures/dpa1-*-deepmd-3.1.3.yaml`) in and out against the files themselves,
both file types, and the refusals.

`tools/check_export_deepmd.py` holds the export to DeePMD-kit itself. It runs in
a DeePMD-kit image with LAMMPS, from any directory, on the CPU or a GPU:

```sh
T=mlmd/native/tools
python $T/check_export_deepmd.py repository WORK report.json
omnimd-native-gpu-eval model.native.json < frames.jsonl > omnimd.jsonl         # on the host
python $T/check_export_deepmd.py model model.native.json frames.jsonl omnimd.jsonl WORK report.json --min-nbor-dist 0.85
python $T/check_export_deepmd.py errors graph.pth score.json report.json SYSTEM...
python $T/check_export_deepmd.py lammps model.pb frames.jsonl omnimd.jsonl INDEX WORK report.json
python $T/check_export_deepmd.py lammps graph-compress.pth frames.jsonl omnimd.jsonl INDEX WORK report.json --exact graph.pth
```

`model` reports the error of the compressed model and judges it only beside that
of a model DeePMD-kit trained and compressed (`--deepmd GRAPH.pth
GRAPH-COMPRESS.pth`). `lammps` allows no difference from omniMD but rounding;
for a compressed model `--exact` names the uncompressed one, and what the two
differ by on the frame is allowed at step 0.

**For dpa1 `repository`, `errors` and `lammps` have been run**, with DeePMD-kit
3.1.3, the first two on the CPU. `repository`, on 2026-12-28: five small untrained models of DeePMD-kit, converted, exported and
frozen, have the energy, forces and virial of their sources with no difference
at all, also with other options of the absent attention layers, and DeePMD-kit
refuses to compress them. `errors`, on 2026-12-31 in the
[replays of whole trainings](../bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31):
for six models that DeePMD-kit trained and six that omniMD trained, the latter
exported and frozen, `dp test` and omniMD give the same errors on the test frames,
within 4.4e-7 of their value, and on 2027-01-02 in the
[trainings from omniMD's own start](../bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02)
for two more of each, within 3.7e-7. `model` cannot be used for
dpa1: it compresses the model, which DeePMD-kit refuses. What `lammps` gave on
2027-01-02 stands at the end of this section.

Results of 2026-12-21 (DeePMD-kit 3.1.3, PyTorch 2.10), all in float64, the
largest differences over all frames and components:

| Compared | Energy (eV/atom) | Force (eV/Å) | Virial (eV) |
| --- | ---: | ---: | ---: |
| `se_e2_a` model of five types (2.7 million numbers) trained by omniMD, exported and frozen, against omniMD on 123 frames (14,570 atoms) | 1.6e-13 | 5.6e-13 | 1.1e-12 |
| the same model as `.pb` against `.pth` | 1.8e-13 | 4.5e-13 | 2.4e-12 |
| the same model compressed against uncompressed | 4.5e-8 | 3.5e-6 | 3.3e-5 |
| for comparison, a model DeePMD-kit trained on the same data, compressed against uncompressed | 4.5e-8 | 4.1e-6 | 3.7e-5 |

`dp test` of the exported model gives, for each of the 18 systems those frames
come from, the energy and force errors that `omnimd-native-gpu-test` gave, and
for the 16 of them that have virials the virial error, to the seven digits it
prints. The model DeePMD-kit trained went to the native format and back with
every one of its 456 tensors the same, and evaluates to the same bits. So do the
nine small models `repository` had then, except for the last bit of the energy of one,
whose two biases become one.

LAMMPS ran an 88-atom crystal, in which no atom has more neighbors of a type
than its `sel`, for 200 steps of NVT with the exported `.pb` and with the
uncompressed `.pth`. On the CPU its energy and forces are DeePMD-kit's in Python
at every step, and at step 0 omniMD's, to 2e-13 eV per atom and 2e-13 eV/Å. On
the GPU its forces are DeePMD-kit's in Python at every step to 2e-13 eV/Å (the
energy was not compared at every step), and at step 0 omniMD's to 2e-13 for the
`.pb`; the uncompressed `.pth` was not compared with omniMD in LAMMPS there. The
compressed `.pth` does the same as the `.pb` on the GPU, 2.9e-7 from omniMD's
exact forces; on the CPU it fails this check at one of the 200 steps, as
DeePMD-kit's own compressed model does in the same state (see the faults above).
Not checked in LAMMPS: pressure and NPT, several models in one `pair_style`,
slabs.

**A dpa1 model in LAMMPS, 2027-01-02.** One dpa1 model that omniMD trained (five
types; seed 1 of the HAP case of the replays), exported and frozen, ran the same
crystal of 88 atoms for 200 steps of NVT as the uncompressed `.pth` with
`neighbor 0.0 bin`, once on the CPU and once with the card visible. No atom had
more than 84 neighbors within the cutoff in any of the 201 states of either run;
`sel` is 212. Largest differences of LAMMPS, in float64:

| LAMMPS against | States | Energy (eV/atom), CPU | with the card | Force (eV/Å), CPU | with the card |
| --- | --- | ---: | ---: | ---: | ---: |
| omniMD | step 0 | 8.3e-14 | 8.3e-14 | 1.6e-13 | 1.7e-13 |
| DeePMD-kit in Python | all 201 | 1.7e-13 | 1.7e-13 | 1.8e-13 | 1.6e-13 |
| omniMD | all 201 | 5.0e-13 | 4.1e-13 | 1.0e-13 | 9.4e-14 |

omniMD's numbers are those of `omnimd-native-eval` on the CPU. The first two rows
are the script's, whose limits are 1e-10 eV per atom and 1e-9 eV/Å; the third was
calculated afterwards from the states that LAMMPS wrote, and no limit had been set for
it. The two rows with omniMD are different comparisons: in the third it evaluated the
states in the cell of LAMMPS, in the first the frame as given, to which the forces of
LAMMPS were turned back. So the first can show more at step 0 than the third at any
state. That LAMMPS computed on the card in the second run was not measured: the report
says only that PyTorch saw it. Not run with a dpa1 model: a neighbor skin above 0,
frames in which an atom has more neighbors than `sel`, pressure and NPT, slabs, several
models in one `pair_style`, a longer run, a second model.

This is agreement of two programs on one set of parameters, not a statement
about the potential.

## Replay the actual C API/native comparison

First build the native evaluator with Cargo. Supply an **already installed,
trusted local** DeepMD 3.1.3 + TensorFlow Docker image, A's already built Linux
`omnimd-deepmd` evaluator, and the host native executable:

```sh
python mlmd/native/tools/replay_deepmd.py \
  --image YOUR_EXISTING_DEEPMD_IMAGE \
  --capi-exe /path/on/host/to/linux/omnimd-deepmd \
  --native-exe /path/on/host/to/omnimd-native-eval \
  --output-dir /new/output/directory
```

Windows host executable paths are supported. The C API executable runs in the
existing Linux image, mounted read-only. Containers use `--pull never` and
`--network none`; source is read-only and only the new output directory is
writable. No private input is used. The harness creates an original untrained
model with seeds 20261014 and 20261015, nonzero normalization and both energy
bias locations, two distinct element types and type-pair networks, and residual
timesteps. It writes official `.dp`/YAML, freezes the same weights to `.pb`, checks
both encodings convert identically, and evaluates nonperiodic, triclinic-periodic,
and periodically wrapped versions of the same four-atom frame.

`tools/check_conversion.py` performs the focused encoding, pair-order, bias,
geometry, and eight rejection checks. `tools/compare_evaluations.py` compares all
E/F/virial components at absolute+relative tolerances of 1e-12. No finite-difference
or broad regression suite is rerun by this harness. It writes source models,
converted weights, frames, both evaluation streams, and `report.json` including
hashes. Generated binary models are local artifacts, not committed dependencies.
The committed `fixtures/deepmd-3.1.3-report.json` records the successful run.

Measured maximum absolute differences over three frames:

| Energy (eV) | Force (eV/angstrom) | Virial (eV) |
| ---: | ---: | ---: |
| 4.440892098500626e-16 | 5.0306980803327406e-17 | 3.469446951953614e-17 |

This is **synthetic-model numerical compatibility**, not a trained potential,
chemical-accuracy result, full DeepMD compatibility claim, or speed benchmark.
The separate frozen-graph exporter now retains those complete offsets and
effective radii; see [FROZEN.md](FROZEN.md) for its narrower graph-profile scope.
