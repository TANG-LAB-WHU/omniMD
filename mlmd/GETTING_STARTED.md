# Stepwise setup and use

This guide covers the MLIP workspace in `mlmd/`. Read the
[versioned feature matrix](FEATURE_MATRIX.md) before selecting a model. There
are four ways to evaluate one: the native CPU reference (the default), the
official DeepMD runtime through its C API, the bounded native CUDA path of
October 2026, and the GPU runtime, which has none of the network-size bounds of
that path, runs MD and trains (step 28). The last three are selected explicitly.

The guide was tested at integrated runtime 9b8d184 (2026-10-16; native source
b6b7aa7 and C API source 1aee39c), when it had steps 1 to 8. Those steps have
been edited since, step 3 the most, and steps 9 to 28 added. No later replay of
the whole guide is on record, so take what was added from the evidence it
names. CI builds the workspace
and runs its CPU tests on every change under `mlmd/`. Steps 11, 12 and 14 are opt-in
features. Steps 10, 13 and 15 to 27, opt-in too and most of them of the bounded trainers of
October 2026, are on [a page of their own](BOUNDED_TRAINING_GUIDE.md).

Commands that name files of the repository (`mlmd/...`) run from its root.
`omnimd-mlmd` means the binary built in step 1, not a globally installed
program. Use its full path unless you have explicitly added its directory to
your current shell's PATH. An output name without a directory lands where you
stand: run the programs from a work directory outside the repository. JSON
examples use absolute paths; replace `/absolute/...` with your own existing
files. On Windows use `D:/path/file.json` or escaped `D:\\path\\file.json` inside
JSON, and save requests as UTF-8 without a byte order mark: in PowerShell 5.1
`>` writes UTF-16 and `Set-Content -Encoding utf8` writes the mark, and both are
refused. Always choose new output names: existing outputs are never overwritten.

## 1. Build the standalone MLIP workspace

Install Git and Rust/Cargo using the [official Rust installer](https://rust-lang.org/tools/install/)
and the linker required by your target. Windows MSVC requires the corresponding
C++ build tools; the recorded Windows acceptance used an isolated GNU toolchain.
Rust 1.88 or newer is needed; CI compiles with 1.88 and tests with the current
stable version.
No Python, TensorFlow, DeepMD, LibTorch or CUDA is needed for native CPU inference.
Python 3 is needed only for the optional tutorial and model conversion scripts.

For a new checkout (choose an unused directory):

```sh
git clone --branch shawn_dev https://github.com/TANG-LAB-WHU/omniMD.git omniMD
cd omniMD
git rev-parse HEAD
```

The [plan](PLAN.md) says where the work stands, the
[feature matrix](FEATURE_MATRIX.md) what is supported; the
[publication history](archive/RELEASE.md) ends on 2026-10-16. Existing contributors
should keep their current worktree rather than cloning or resetting over existing work.

```sh
rustc --version
cargo --version
cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd -p omnimd-native --bin omnimd-mlmd --bin omnimd-native-eval --bin omnimd-native-train
```

Use `--offline` as well when the locked dependencies are already cached.
The initial normal build can download crates. This nested workspace avoids the
legacy workspace's optional Torch/chemfiles requirements. Windows binaries have
`.exe`; Linux binaries do not. Preserve separate binaries when comparing versions.

On the already provisioned isolated Windows setup, activate it for this shell
only before building (the script installs nothing). Where Windows refuses to run
scripts, as it does by default, start the shell with
`powershell -NoProfile -ExecutionPolicy Bypass`, which holds for that window only:

```powershell
. .\mlmd\scripts\windows-env.ps1 -ToolchainRoot C:/path/to/omnimd-toolchain
```

That helper expects the documented isolated GNU layout; it is unnecessary for a
normal working Rust installation. Do not point it at a random existing directory.
With that toolchain plain cargo builds the programs of steps 1 to 7, but not the
GPU runtime of step 28. The scripts that build and test with it, GPU tests
included, are in [`scripts/local`](scripts/local/README.md).

## 2. Run a complete CPU example with no external model

Use a new work directory outside the checkout. The script creates original
synthetic teacher weights, evaluates labels with Rust, imports extxyz, inspects
the dataset, trains a final readout, evaluates the exported model, runs ten
CSVR steps and checks exact continuation from step five. It saves every request,
step output, model, report and checkpoint. It does not install or download files.
The three binaries from step 1 must be built; the trainer must sit beside the
engine binary. All model options explicitly select CPU.

Windows PowerShell:

```powershell
python mlmd/scripts/run_cpu_tutorial.py --engine mlmd/target/release/omnimd-mlmd.exe --eval-exe mlmd/target/release/omnimd-native-eval.exe --work D:/omnimd-runs/tutorial-01
```

Linux:

```sh
python3 mlmd/scripts/run_cpu_tutorial.py --engine mlmd/target/release/omnimd-mlmd --eval-exe mlmd/target/release/omnimd-native-eval --work /absolute/omnimd-runs/tutorial-01
```

Expected final message: `Passed.` The receipt records 48 frames, 36 training
and 12 explicit validation IDs, dataset/executable hashes, complete label
preservation and exact resumed snapshots/checkpoint. The
[final integrated receipt](evidence/cpu-tutorial-integrated.json) records held-out E/atom RMSE
6.72e-16 eV and force RMSE 3.17e-17 eV/A for this manufactured readout problem.
These values demonstrate software consistency, not chemical accuracy. The small
time step, temperature and system in this recipe are demonstration settings.

To repeat one saved request manually, choose a different output path:

```sh
omnimd-mlmd model-info /absolute/omnimd-runs/tutorial-01/model-info.request.json new-info.json
omnimd-mlmd inspect-dataset /absolute/omnimd-runs/tutorial-01/dataset.jsonl new-inspection.json
omnimd-mlmd batch-eval /absolute/omnimd-runs/tutorial-01/batch.request.json new-predictions.jsonl
omnimd-mlmd check /absolute/omnimd-runs/tutorial-01/md.request.json
```

The saved training request already names an existing trained directory after the
first run. Change `output_directory` before running it again.

## 3. Choose and connect a model

### A. Native Rust weights

Start with a native-v1 model or convert a supported DeepMD model. Native CPU
loading itself has no external model-runtime dependency.

For the bounded DeepMD 3.1.3 interchange format:

```sh
python mlmd/native/tools/convert_deepmd.py /absolute/model.dp /absolute/new-native.json --units EvAngstrom --geometry tensorflow
```

Use an existing Python environment with `h5py` for `.dp` or `PyYAML` for safe YAML.
For a source using dpmodel geometry, select `--geometry dpmodel`. The TensorFlow
mode reproduces float32 operator cutoff attributes while keeping weights and
arithmetic f64; choose according to the source backend. The converter takes
`tensorflow` for se_e2_a alone: it refuses se_e2_r (`se_r`), se_e3, hybrid and
dpa1 models unless `--geometry dpmodel` is given. Review
[conversion restrictions](native/CONVERSION.md), including normalization, offset,
architecture and version checks. This is not a generic `.pth`/pickle importer.

A native model, for example one trained by omniMD, goes back to DeePMD-kit 3.1.3,
and from there to LAMMPS, with `native/tools/export_deepmd.py`:
[Back to DeePMD-kit](native/CONVERSION.md#back-to-deepmd-kit). The synthetic
model of step 2 does not: only some of the residual layers of its descriptor
have a timestep, and DeePMD-kit has it there in all or in none.

For one of the two audited frozen TensorFlow graph profiles:

```sh
python mlmd/native/tools/export_frozen.py /absolute/model.pb /absolute/new-native.json --units EvAngstrom
```

This separate tool needs existing TensorFlow/protobuf/NumPy for decoding; it does
not execute the supplied graph. [Exact profile matching](native/FROZEN.md) is
required. An unsupported graph is an error; missing training metadata is never
filled by guessing. Retain source/output hashes and compare E/F/V on identical
frames against the source runtime before using a new conversion.

Create `model-info.request.json`:

```json
{"options":{"native_model":"/absolute/new-native.json","device":"cpu"}}
```

```sh
omnimd-mlmd capabilities
omnimd-mlmd model-info model-info.request.json new-model-info.json
```

`capabilities` does not load a runtime. `model-info` loads the chosen model and
validates its metadata; it does not test physical accuracy or infer training units.

### B. Official DeepMD runtime through C API

1. Obtain a trusted matching official runtime for your OS/architecture, backend
   and model. Use the pinned [3.1.3 installation guidance](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/install/easy-install.html)
   or [precompiled C library instructions](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/install/install-from-c-library.html).
   Record its version and file hash. The precompiled library documented there is
   a Linux distribution, not a Windows DLL. Installing only a Python module is
   not evidence that a loadable matching C library is available.
2. For a downloaded official Linux archive, extract it into a dedicated runtime
   directory, inspect its `lib` contents and dependencies, then use the actual
   absolute path to `libdeepmd_c.so`. Keep matching TensorFlow/CUDA dependencies
   with that runtime. A Windows build needs matching official DLLs; a Linux `.so`
   cannot be loaded by a Windows executable. Run Linux binaries inside the same
   Linux/container environment as their libraries.
3. Build the optional standalone C API evaluator if desired:

```sh
cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-deepmd --bin omnimd-deepmd
```

4. Use this `options` object in model-info, batch, minimize or MD requests:

```json
{
  "options": {
    "library": "/absolute/runtime/lib/libdeepmd_c.so",
    "model": "/absolute/model.pb",
    "device": "cpu",
    "type_map": ["O", "H"],
    "units": "EvAngstrom"
  }
}
```

Replace the ordered type map with the model's actual chemical symbols. Explicit
units assert the model's training convention. The wrapper cannot discover that
convention or upgrade float32 weights by passing double buffers. Spin remains
unsupported. A model with frame or atomic parameters runs in the engine on the
CPU, in `batch-eval` and in `run`/`check` with fixed parameters (step 12), or in
the standalone evaluator described next. See
[C API runtime/error contract](deepmd/README.md).

### C. Standalone C API batches, parameters and atomic outputs

The integrated `omnimd-deepmd` executable additionally exposes explicit homogeneous
batches, parameter arrays and optional atomic energy/virial outputs. On the CPU
they passed [comparisons with the official runtime](deepmd/BACKEND_VALIDATION.md)
on small TensorFlow and PyTorch fixtures (batches with TensorFlow only); on a
GPU they have not been validated.
Of these options `omnimd-mlmd` has the parameters only, for C API models (step 12).
Native inference has neither parameters nor atomic outputs; its batches on the GPU
runtime are another path (step 5).

Create `options.cpu.json` containing the C API `options` object from above
**without** its outer `options` key, then query dimensions:

```sh
omnimd-deepmd inspect options.cpu.json new-inspection.json
```

The output reports `model_details.frame_parameter_dim` and `atom_parameter_dim`.
For ordinary unparameterized models, the standalone evaluation request contains
`options`, an array of shared `frames`, `batch_size:2` and `atomic:true`. Each
consecutive batch must share atom count, ordered species and periodicity; cells
and coordinates may differ. `batch_size:1` preserves serial behavior.

For a model reporting two frame and one atomic parameter, provide one explicit
object per frame, for example three atoms:

```json
"parameters": [{"fparam":[300.0,1.0],"aparam":[[0.1],[0.2],[0.3]]}]
```

This is a member of the full request, with exactly as many objects as `frames`.
Values here illustrate shape only; their units/meaning must match the model.
Nonzero dimensions require explicit values, with no broadcasting or guessed
zeros. Requested `atomic_evaluations` use input atom order and the official
runtime's decomposition; they are not independently measurable atomic energies.
Use the [complete standalone requests](deepmd/BACKEND_GUIDE.md) and read
[the current validation boundary](deepmd/BACKEND_VALIDATION.md). Standalone C API
output publication requires a filesystem supporting hard links (NTFS/ext4 are
examples); existing outputs are preserved.

## 4. Import and inspect your data

For DeepMD standard NPY, create `import.request.json` with explicit set order:

```json
{"system":"/absolute/deepmd-system","sets":["set.000","set.001"],"units":"EvAngstrom","pbc":"Periodic"}
```

```sh
omnimd-mlmd import-deepmd import.request.json new-dataset.jsonl
```

The supported subset requires `type_map.raw`, `type.raw`, C-order float64
coordinates and periodic boxes; E/F/V labels are optional. `NonPeriodic` requires
the explicit `nopbc` convention and no conflicting boxes. Mixed-type arrays,
parameters without a `parameter_layout` (step 12), object/pickle arrays and
unsupported shapes/dtypes fail. No automatic set selection, physical unit
conversion or splitting occurs.

A DeepMD data set of several systems is imported one system at a time and then
merged. Two optional fields make the results mergeable: `"id_prefix": "bulk"`
names the frames `bulk/set.000/0` instead of `set.000/0`, and
`"type_map": ["Ca", "P", "O", "H", "C"]` declares the type map of the dataset
when it must be wider than, or ordered differently from, the system's
`type_map.raw` (it has to contain every element of that file). Then

```sh
omnimd-mlmd merge-datasets merge.request.json new-training-set.jsonl
```

with `{"schema":"omnimd-dataset-merge-v1","datasets":["/absolute/bulk.jsonl","/absolute/slab.jsonl"]}`
writes the frames of all of them, in that order, as one dataset. The label test
of step 28 groups its errors by the ID prefix, so the prefix is also the name
under which a system is reported.

For labeled extxyz, create `import.request.json`:

```json
{"input":"/absolute/structures.extxyz","format":"Extxyz","type_map":["O","H"],"units":"EvAngstrom","pbc":"NonPeriodic"}
```

```sh
omnimd-mlmd import-xyz import.request.json new-dataset.jsonl
omnimd-mlmd inspect-dataset /absolute/new-dataset.jsonl new-inspection.json
```

Use `format:"Xyz"` for plain species/position XYZ. Periodic plain XYZ needs an
explicit row-vector `cell` in the request; periodic extxyz needs `Lattice`.
The other way, `omnimd-mlmd export-xyz export.json new-file.extxyz` writes a
dataset as extended XYZ with the labels its frames have
([format](engine/DATA.md#exporting-a-dataset)).
Only all-axis periodicity or no periodicity is supported. See
[the exact extxyz/NPY/JSONL layouts](engine/DATA.md) before converting tensors;
virial is not stress and no stress-to-virial conversion is inferred.

Inspection succeeds only after the complete header/frame/completed stream passes
validation. It hashes those exact bytes in the same pass, reports frame/atom and
PBC counts plus independent E/F/V coverage, and lists at most 32 missing E/F IDs.
A valid unlabeled dataset succeeds with `all_frames_have_energy_and_forces:false`;
it can be used for prediction, not this trainer. Source hashes are retained
provenance declarations, not verified source files. Label coverage alone does not
validate model type-map agreement, trainer size/rank/split limits or label quality.

## 5. Evaluate and train

Create `batch.request.json` using either backend's complete `options`:

```json
{"options":{"native_model":"/absolute/native.json","device":"cpu"},"dataset":"/absolute/dataset.jsonl"}
```

```sh
omnimd-mlmd batch-eval batch.request.json new-predictions.jsonl
```

Without `gpu_runtime` (CPU, native CUDA and C API models) the engine evaluates
one frame at a time and retains the model; a native model with `gpu_runtime` on
`cuda:N` takes up to 64 frames or 8192 atoms per device pass, with the same
predictions in the same order (see
[the engine README](engine/README.md#the-omnimd-gpu-runtime)).
The last `completed` record contains metrics over actual supplied labels;
missing labels never become zeros. A failed process or missing completion is not
successful assessment. The integrated adapter-level multi-frame call is available
through `omnimd-deepmd`; the engine command does not yet pack frames into that API.

For a readout fit, adapt the complete `train.request.json` generated in step 2.
Keep both E and F labels, choose held-out systems/trajectory IDs deliberately,
and set physically appropriate loss scales. Then:

```sh
omnimd-mlmd train-native train.request.json
```

The wrapper runs the adjacent CPU `omnimd-native-train`. Output `model.json`
uses the same inference schema; `report.json` contains rank, held-out identities,
hashes, initial/final metrics and serialization checks. Readout training keeps
hidden parameters fixed by default: [full contract](native/TRAINING.md).

Full supported tanh-network training uses `omnimd-native-full-train-v1`; all
embedding/fitting weights, biases and timesteps train with exact E/F gradients.
Use the complete request in [FULL_TRAINING.md](native/FULL_TRAINING.md). It needs
an initialized supported model, fixed normalization and explicit scales; it is
not the official DeepMD `input.json` interface. To reproduce its existing tiny
full-network learning and exact checkpoint acceptance:

```sh
python mlmd/native/tools/replay_full_training.py --eval-exe /absolute/omnimd-native-eval --train-exe /absolute/omnimd-native-train --output-dir /absolute/new-full-training-run
```

Append `.exe` to executable paths on Windows. Full-network resume requests replace
`initial_model` with `checkpoint`, name a new output directory, retain the dataset
and fixed configuration, and specify additional steps; see the training document.
Training checkpoints are distinct from MD checkpoints. Explicit deterministic
minibatching is described in [step 18](BOUNDED_TRAINING_GUIDE.md#18-select-deterministic-minibatches) and bounded indexed access in [step 19](BOUNDED_TRAINING_GUIDE.md#19-read-training-data-through-a-bounded-index);
sharded/distributed training remains future work. Optional full-network virial supervision is now
explicitly available on CPU/CUDA ([step 15](BOUNDED_TRAINING_GUIDE.md#15-enable-full-network-virial-supervision-explicitly)); readout fitting still uses E/F only.

## 6. Minimize, run MD and restart

The generated `md.request.json` already contains explicit masses, time units,
initial velocities, ensemble, frame reference and cadence. Adapt those values
for your real model/system rather than treating tutorial values as defaults.

```sh
omnimd-mlmd check md.request.json
omnimd-mlmd run md.request.json new-trajectory.jsonl
```

`check` performs an actual initial evaluation on the selected device. `run`
uses NVE (`{"kind":"nve"}`), CSVR NVT or constant-pressure NPT
(`npt_csvr_crescale`), one combined E/F/V per step after initialization (plus
one per cell move in NPT), and explicit eV/angstrom/fs/u dynamics units. Mass order must
match atom order. The final checkpoint is `new-trajectory.jsonl.checkpoint.json`;
interval checkpoints include `.step-N`. Validate the terminal completion record.

A resume request uses the same model and timestep, with no fresh frame, masses,
velocities or thermal initialization:

```json
{"options":{"native_model":"/absolute/native.json","device":"cpu"},"restart":"/absolute/new-trajectory.jsonl.checkpoint.json","timestep_fs":0.001,"steps":10,"sample_every":1}
```

```sh
omnimd-mlmd run resume.request.json new-resumed.jsonl
```

`steps` is additional work. The checkpoint restores ensemble, COM policy and
full thermostat RNG state and verifies model SHA256. Exact continuation is
validated within the same binary/backend/environment; it is not guaranteed
across hardware, compiler or runtime changes.

For fixed-cell minimization use the complete request in
[WORKFLOW.md](WORKFLOW.md#4-minimize-at-fixed-cell) and run:

```sh
omnimd-mlmd minimize minimize.request.json new-minimization.jsonl
```

Inspect convergence and both force/energy criteria, not just the output geometry.
A limit or failed line search returns nonzero with an explicit reason. Exported
extxyz and dataset files contain geometry only; they are not labeled training
data. Cell relaxation and constraints are not part of this runner; constant-pressure
dynamics is the `npt_csvr_crescale` ensemble of `run`
([engine README](engine/README.md#configuration-and-units)).

## 7. Enable CUDA deliberately

First establish CPU E/F/V and dataset correctness. CUDA availability and supported
model shapes depend on the chosen path. Stop after a device/context/launch failure
and inspect it; a new CPU request is an explicit fallback. No automatic retry,
driver reset or change to global system settings is performed.

For native CUDA, use an existing compatible NVIDIA driver and CUDA Toolkit NVRTC.
The recorded Windows runtime is CUDA 12.8; the current loader uses the documented
CUDA 12 DLL layout. For installation on a new host follow the
[official NVIDIA Windows guide](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html).
Native Rust build/link does not itself require CUDA libraries; actual execution
loads the Driver API and NVRTC. An already installed toolkit can be selected for
the current shell with `CUDA_PATH`; an explicit absolute `OMNIMD_NVRTC_LIBRARY`
selects its NVRTC library. See [runtime lookup and supported bounds](native/CUDA.md).

```sh
cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd --features native-cuda --bin omnimd-mlmd
```

This replaces the engine of step 1; copy that one aside first if you want to
keep it. Change only native options to
`{"native_model":"/absolute/native.json","device":"cuda:0"}` and choose new
outputs for a paired batch/MD comparison. `cuda:N` selects an entry from an
inherited visibility mask; the dedicated worker exposes that entry as ordinal
zero. `model-info` with CUDA loads a context/model, so use `capabilities` when no
GPU interaction is intended. Rebuilding only the engine keeps the CPU trainer
beside it. CUDA readout feature generation additionally requires an explicit
training request device. Full-network CUDA gradients/Adam use the same explicit
selection with stricter shape bounds; see [step 13](BOUNDED_TRAINING_GUIDE.md#13-train-the-supported-full-network-with-explicit-cuda).

For official C API CUDA, no native-cuda feature is needed. Use a matching official
TensorFlow `.pb` runtime and add actual absolute CUDA runtime/CUPTI paths:

```json
{"library":"/absolute/runtime/lib/libdeepmd_c.so","model":"/absolute/model.pb","device":"cuda:0","type_map":["O","H"],"units":"EvAngstrom","cuda":{"runtime":"/absolute/runtime/lib/libcudart.so.12","cupti":"/absolute/runtime/lib/libcupti.so.12"}}
```

This is the `options` object. The adapter requires observed direct kernels and
synchronization during evaluation. A model-info result can still be marked
pending; it does not prove GPU computation. Different backend/runtime versions
need their own acceptance. [Recorded C API CUDA evidence](deepmd/CUDA_VALIDATION.md)
is Linux DeepMD 3.1.0, not Windows runtime acceptance or a 3.1.3 GPU claim.

Measure loading, first evaluation, warmed evaluation and complete MD separately.
Keep identical frames, precision, output/checkpoint cadence and hardware. Current
native cooperative-kernel integration measured a complete 20-step, 192-atom MD
job at 412 ms CUDA versus 662 ms previous CUDA and 1352 ms CPU. This is a bounded
same-window result including startup and IO; the earlier cache-only short run
was slower than CPU. Small C API GPU models were also slower. See [measured release scopes](archive/RELEASE.md); GPU presence is not a speedup.

## 8. Diagnose failures and preserve provenance

| Symptom | Action |
| --- | --- |
| Cargo tries to build Torch/chemfiles | Use `--manifest-path mlmd/Cargo.toml`, not the root legacy workspace. |
| Offline dependency unavailable | Populate the locked cache using a normal authorized build; do not silently change dependency versions. |
| Trainer executable missing | Build `omnimd-native-train` in the same profile/target directory as the engine. |
| Relative model/dataset/library path rejected | Use absolute paths in engine requests; native training paths resolve relative to its request file. |
| Existing output error | Select a new file/directory; do not delete unrelated data to rerun. |
| Inspection fails at completion | Check truncation, consecutive IDs/indices, final count, trailing records and newline; do not manufacture missing labels. |
| All E/F labels present but training rejects | Check ordered type map, model activation/size bounds, split, rank and positive loss scales. |
| Conversion rejects graph/schema | Compare exact supported formats/profiles; do not rename files or remove guards. Use compatible official runtime inference where supported. |
| Dynamic library not found / ABI error | Match OS, architecture, DeepMD backend and dependent libraries; a Python import alone does not validate C API loading. |
| Native CUDA feature disabled | Build with `--features native-cuda`, or explicitly choose CPU. |
| CUDA/CUPTI/launch/synchronization error | Preserve the error and runtime paths; stop the failed run. Check exclusive device use and compatible libraries before a new attempt. |
| Nonconverged minimization | Read its stated stopping reason and criteria; an exported geometry is not proof of a minimum. |
| Restart model mismatch | Use the exact model bytes and compatible checkpoint; changing trained weights starts a new trajectory. |

Retain the Git commit, commands, binary/model/dataset hashes, runtime versions,
request files, completed metrics and checkpoint. Generated data, weights and raw
logs stay in the external work directory. Compact committed receipts record
software acceptance without distributing those inputs. No private research model
or data is needed for this tutorial.

## 9. Compare models on the same dataset

Use [the model-deviation workflow](engine/MODEL_DEVIATION.md) to load 2..16 models
once and stream absolute E/F/virial population deviations, on the CPU or, when
every member has `gpu_runtime` and the same `cuda:N`,
[on the GPU runtime](engine/MODEL_DEVIATION.md#6-on-the-gpu-runtime-all-members-in-one-pass).
Start with an inspected dataset, explicit member IDs and identical ordered type
maps/units.
For the frames of an MD run, `import-trajectory` writes that dataset from the
trajectory (request format in the same document). Runs that carried the
members along (`deviation` in `run` or `run-replicas`) need no second pass:
`collect-candidates` writes their candidate frames as one dataset and
summarizes how far the members agree
([section 8 there](engine/MODEL_DEVIATION.md#8-the-candidates-of-an-exploration)).
Run without a force window to inspect disagreements, then choose a justified
half-open max-force interval and review candidate IDs. The completed output binds
them to the consumed dataset SHA256. A candidate can enter existing MD or
minimization through its source `dataset_frame` index; no labeling or training is
triggered. The linked replay exercises independent Python statistical oracles,
label independence, invalid-input refusal and a two-step candidate MD job.

Steps 10, 13 and 15 to 27 are on the [page of the bounded trainers](BOUNDED_TRAINING_GUIDE.md)
under their old numbers, hence the gaps in the numbers here.

## 11. Extract reviewed candidates for reuse

Follow [dataset selection](engine/DATASET_SELECTION.md): take the completed
model-deviation dataset hash and reviewed IDs, create a strict selection request,
and run `select-dataset REQUEST.json NEW_DIRECTORY`. The new bundle retains
frame IDs and label values, gives them contiguous local indices, and records
source/output hashes and index mapping. Inspect it before assessment or fitting.
The linked replay takes six candidates through assessment and uses three already-
labeled records for CPU readout fitting; it refuses missing-label training.
External labeling remains a separate step for unlabeled candidates
(step 14).

## 12. Import and simulate parameterized CPU C API models

Follow [the parameter guide](engine/PARAMETERS.md). Inspect runtime `df`/`da` and
stored-default availability, declare ordered parameter names/units, and opt into
dataset v2 using `parameter_layout` in the NPY import request. Supply exact
float64 frame and atomic arrays; no broadcasting or semantic inference occurs.
`batch-eval` then propagates each frame's conditions through one combined call.

A v2 `dataset_frame` binds its conditions for the entire new MD run. A direct
frame can instead supply versioned `fixed_parameters`, including ordered atom
species. Checkpoint v3 preserves that context, rejecting changes on restart.
Model-default policy must be explicitly selected; atomic rows remain explicit.
The TF/PT CPU replay includes same-species parameter-row permutation and every
moving-frame comparison with standalone C API. TF restart is exact; PT has
measured runtime first-call roundoff and numerical restart parity. Native,
engine CUDA, parameterized ensembles/minimization/training remain unsupported.

## 14. Return external labels and retrain explicitly

After reviewing model-deviation candidates and selecting a subset, follow the
[external label guide](engine/EXTERNAL_LABELS.md): inspect the immediate subset
hash, run `prepare-labels`, adapt external results into its exact return schema,
then bind the return-file hash and run `import-labels` into a new directory.
The returned geometry and parameter context must match exactly. Missing/duplicate
frames, shape/unit errors and conflicting existing labels fail. Existing virial
is retained if the return omits it. Source order and v2 parameters are preserved.

Inspect the labeled output before pointing a CPU training request at it. Dataset
v2 preservation does not add parameterized native training; use the documented
CPU C API route for parameterized assessment/MD. The synthetic acceptance closes
candidate selection, label import and v1 CPU retraining using saved software
fixture predictions, without launching an external calculation. Calculator
accuracy, convergence and provenance authenticity remain the user's scientific
validation responsibilities; no automatic job submission or active learning loop
is introduced.

## 28. Run models on the GPU runtime and compute dataset statistics

This step uses the `omnimd-gpu` runtime, which is separate from the bounded
`cuda` feature of steps 7, [13 and 15 to 27](BOUNDED_TRAINING_GUIDE.md). It covers inference of a native se_e2_a
model, without the network-size bounds of that feature (a descriptor
whose kernels need more than 48 KiB of shared memory is refused), standalone or behind the engine's dynamics,
minimization, batch evaluation and model deviation, and a trainer and a
label test of their own (below). The `train-native` trainers do not use it.
A model with the radial descriptor se_e2_r
([format](native/README.md#model-format-v1), converted from DeePMD-kit like
an se_e2_a one) is evaluated by the same commands and trained by the same
trainer. A model with the three-body descriptor se_e3 is evaluated by the
same commands too and trained by the same trainer. With `--compress` the
embedding nets of any of these descriptors become tables in pieces of
uneven length, each within a tolerance of its net
([what they are](native/README.md#embedding-tables)).
A hybrid model, with several of these descriptors side by side (DeePMD-kit's
`hybrid`; [format](native/README.md#model-format-v1)), is evaluated by the
same commands as well, with tables for every descriptor if asked. The
trainer trains a hybrid of any of the three descriptors.
A DPA-1 model without attention layers (DeePMD-kit's `dpa1` with `attn_layer`
0; [format](native/README.md#dpa-1-without-attention-layers)) is evaluated by
the same commands too, with tables if asked. The GPU trainer takes it too
([state](native/GPU_TRAINING.md#dpa1-what-is-there)): whole trainings of
DeePMD-kit have been replayed. Whole trainings of dpa1 from omniMD's own fresh
networks, statistics and order were compared with DeePMD-kit's by a rule, in two
cases; its verdict is "not decided", since omniMD's energy error for water,
1.054 times DeePMD-kit's, is shown neither to be below the margin of the rule,
1.10 times DeePMD-kit's, nor to be larger than DeePMD-kit's at all, so neither
"as good" nor "worse" is shown
([record](bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02),
2027-01-02). The `sel` of such a model is one number for neighbors of any type.
A frame in which an atom has more
neighbors than that is refused by the CPU (`"device":"cpu"`), while this
runtime evaluates it with the nearest `sel` and reports it: energy and forces
then jump whenever another atom becomes the last neighbor kept, so choose a
`sel` that no atom exceeds.

Requirements: an NVIDIA GPU with a current driver, and the CUDA 12 runtime
libraries for NVRTC and cuBLAS on the library path (`%CUDA_PATH%\bin` on Windows,
`LD_LIBRARY_PATH` on Linux). The libraries are loaded at run time, so the build
itself needs no CUDA toolkit and a machine without a GPU reports an error instead
of failing to start.

```sh
cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-native --features gpu --bin omnimd-native-gpu-eval --bin omnimd-native-stat --bin omnimd-native-gpu-test --bin omnimd-native-gpu-train
```

On Windows this works with the MSVC toolchain, which CI uses. With the isolated
GNU toolchain of step 1 it stops with `dlltool could not create import library`;
build through [`cargo-wt.ps1`](scripts/local/README.md#the-toolchain-and-the-patch)
instead, without `--locked`:

```powershell
$env:OMNIMD_TOOLCHAIN_ROOT = 'C:/path/to/omnimd-toolchain'
powershell -NoProfile -ExecutionPolicy Bypass -File mlmd/scripts/local/cargo-wt.ps1 step28 . mlmd/Cargo.toml D:/path/to/target "build --release -p omnimd-native --features gpu --bin omnimd-native-gpu-eval --bin omnimd-native-stat --bin omnimd-native-gpu-test --bin omnimd-native-gpu-train"
```

The programs are then in `D:/path/to/target/release`.

On Windows run the commands below that have `<` or `>` in Git Bash or cmd:
PowerShell 5.1 refuses `<`, and its `>` writes UTF-16.

Evaluate frames (one JSON `Frame` per input line, one `Evaluation` per output
line, same formats as `omnimd-native-eval`):

```text
omnimd-native-gpu-eval MODEL.json [--precision float64|float32] [--compress RMIN[:STEP]] [--bench K] [--profile] [--chunk ATOMS] [--member MODEL.json]... [--batch FRAMES] < frames.jsonl > evaluations.jsonl
```

- `--precision float32` runs the embedding and fitting networks, the stored
  environment rows, the descriptor and their adjoints in float32. Geometry and
  the sums that give forces and virial stay float64. On the benchmark model
  float32 forces stay within 1e-8 eV/angstrom of float64.
- `--compress RMIN` replaces the embedding networks by tables in pieces of
  uneven length, each within a tolerance of its network (`:STEP` names another
  tolerance than that of 0.01; see
  [embedding tables](native/README.md#embedding-tables)). Choose `RMIN` below the
  shortest distance you expect. The tables reach to a fifth of `RMIN`; a frame
  with an even closer pair is evaluated with the exact networks instead, so the
  value affects speed only. With tables the descriptor and force kernels of
  se_e2_a look the embedding values up in them themselves in float32, and in
  float64, where that is cheaper, read what a kernel of the tables stored for
  every neighbor; `--inline-tables on|off` has them do one or the other
  whatever the precision. Both give the same numbers, and the `precision:`
  line of the header says which a pass will do.
- `--bench K` prints the mean time of K in-process evaluations per frame to
  standard error; `--profile` adds the times of the stages (`stages_ms`),
  means over as many further evaluations: the whole (`wall`), the host's
  time to issue the calls of each stage (`issue`; for `download` with its
  wait for the device) and the device's time over each stage (`device`),
  taken between marks in the device's stream with nothing waited for. The
  marks cost the host 5 microseconds each, which shows in the shortest
  passes: where it was measured, a profiled evaluation of 88 atoms in
  float32 took 180 microseconds where a plain one took 151, with up to 5
  microseconds too many on a stage, and two passes of 208 and 388
  microseconds had their stages right to a microsecond. Read a profile of
  a short pass with the `--bench` time of the same run beside it: what the
  marks add goes by the pace of the host. The device's time of the first
  stage holds its wait while the host packs the input of the neighbor
  search. Model loading and JSON parsing are not included in either. Stage
  times printed before 2026-11-19 were taken with a wait for the device
  after every stage and are not comparable.
- `--fused-fitting ROWS` (the most rows of the fitting nets, atoms times
  models, run in the fused kernel; 0 disables it) moves a limit that was
  measured on an RTX 4090, and `--tiled-fitting on|off` has the fused
  fitting kernel take its first layer in tiles always or never instead of
  by its size.
  `--wide-forces CENTERS` sets by the centers of a pass whether the
  two-body force kernel takes its wide blocks, and `--block-sums CENTERS`
  whether a force kernel forms the sums of a block across its warps (for
  every descriptor, where the block has room). Each sets only its own half
  of the way: where the driver says what the device keeps at once, the
  other half is still chosen by it among the ways the flag leaves, so one
  flag alone can change both (at 300 centers of the HAP se_e2_a model with
  tables, `--wide-forces 1000000` gives wide blocks without the sums,
  where neither flag gives narrow blocks with the sums); give both (0 or
  1000000 each) to force one of the four ways. The header line
  `force blocks at once` prints what the device keeps of each way, and the
  bench lines `force_threads` and `force_sums` give the way of the last
  two-body pass.
  `--grouped-fitting on|off` has the fitting nets on cuBLAS take grouped
  products always or never. `--device-sums CENTERS` sets the fewest
  centers of a pass (atoms times models) whose sums of every frame, its
  energy by type and its virial, the device forms (0: every pass); a
  smaller pass copies the energies and virials of its atoms back and the
  host adds them in the kernel's order, to the same bits. The bench lines'
  `sums_on_device` says which the last pass did. These are for
  comparison; the default rules need no flag. The header of
  `native/src/bin/omnimd-native-gpu-eval.rs` says what each is.
  `--fused-fitting` counts rows of the fitting nets (atoms times models)
  since 2026-11-21, no longer atoms.
- Frames larger than the device memory budget are processed in chunks of atoms
  automatically; `--chunk ATOMS` overrides the chunk size.
- A warning is printed when an atom has more neighbors than `sel`. The runtime
  then keeps the nearest `sum(sel)` neighbors of any type and at most `sel[t]` of
  each type, like DeepMD-kit 3; for a dpa1 model, whose `sel` is one number, the
  nearest `sel` of any type. The CPU `omnimd-native-eval` rejects such frames.
- `--batch FRAMES` evaluates that many frames in one pass over the device (the
  frames need not be alike). The output is the same; small systems cost a third
  to a quarter per frame in batches of sixteen and more, because the passes of
  one small frame leave most of the card idle.
- `--member MODEL.json` (repeatable) adds a model of the same architecture, for
  example the other members of an ensemble. The models are then evaluated
  together, with one neighbor search per frame for all of them, and each output
  line is the array of their evaluations of a frame, in the order given.

Compiled kernels are cached in `OMNIMD_KERNEL_CACHE` (default: `omnimd-kernel-cache`
in the system temporary directory), so the first run of a build compiles for a few
seconds and later runs do not.

Always compare one frame with the CPU evaluator before relying on a new model:

```text
omnimd-native-eval MODEL.json < frame.jsonl > cpu.jsonl
omnimd-native-gpu-eval MODEL.json < frame.jsonl > gpu.jsonl
```

To use the runtime for molecular dynamics, minimization, batch evaluation or
model deviation, build the engine with `--features native-gpu`:

```sh
cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd --features native-gpu --bin omnimd-mlmd
```

With the isolated GNU toolchain this needs `cargo-wt.ps1` as well
([the call](scripts/local/README.md)). The new engine replaces the one built
before in the same target directory and refuses the native CUDA requests of
step 7, so copy that one aside first. `--features native-cuda,native-gpu` puts
both into one engine; CI compiles them together, but no run of such an engine is
recorded.

Then add `"device":"cuda:0","gpu_runtime":{...}` to the native model options of
an existing request, for example:

```json
{"native_model":"/absolute/model.native.json","device":"cuda:0",
 "gpu_runtime":{"precision":"float32","compress_min_distance":0.5}}
```

[The engine README](engine/README.md#the-omnimd-gpu-runtime) lists the
fields. All other request fields, outputs, checkpoints and restart rules are
unchanged.

Dataset statistics with DeepMD-kit semantics, for one imported JSONL dataset:

```text
omnimd-native-stat DATASET.jsonl --rcut 6.0 --rcut-smth 0.5 --sel auto
```

The JSON output holds `neighbor_stat` (smallest neighbor distance and the largest
neighbor count per type), the `sel` used (`auto` is the largest count times 1.1,
the fraction dropped, then rounded up to a multiple of 4; `auto:FACTOR` or an
explicit list `46,92` also work), `davg` and `dstd` per center type, and
`energy_bias` from a minimum-norm least-squares fit of frame energies to type counts. Without `--rcut-smth` and
`--sel` only `neighbor_stat` and `energy_bias` are printed. The values match
DeepMD-kit 3.1.3 to 1e-8 on `native/fixtures/stats-dataset.jsonl`. The tool does
not write them into a model, and the bounded trainers do not use them;
`omnimd-native-gpu-train` computes the same statistics itself when it starts
from a DeePMD `model` section. The dataset must
be an `omnimd-dataset-jsonl-v1` file of at most 128 MiB and 10,000 frames in
which every frame has a finite energy and all forces (and a finite virial where
present). v2 (parameterized), partially labeled and unlabeled datasets are
rejected with the loader's error, even though `neighbor_stat`, `davg` and `dstd`
use only the geometry.

To run the device tests on a machine with a GPU (without one they skip, each
with a line `SKIPPED DEVICE TEST` in the log although cargo counts them as
passed, or fail if `OMNIMD_REQUIRE_GPU` is set; with one, a missing CUDA
toolkit fails them): the first command runs those of `omnimd-gpu` and
`omnimd-native` only, the second the engine's GPU-runtime tests, which compile
only with its `native-gpu` feature, together with the rest of the engine's
suite. Their tests passed on an RTX 4090 on 2026-11-26, at af9ff5a.

```sh
OMNIMD_REQUIRE_GPU=1 cargo test --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-gpu -p omnimd-native --features omnimd-native/gpu
OMNIMD_REQUIRE_GPU=1 cargo test --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd --features native-gpu
```

In PowerShell run `$env:OMNIMD_REQUIRE_GPU = '1'` first and leave
`OMNIMD_REQUIRE_GPU=1` off the commands.
With the isolated GNU toolchain use
[`wt_suites.sh`](scripts/local/README.md) instead, which runs both and more.

To score a native model against the labels of a dataset (the counterpart of
`dp test`; the group of a frame is its id up to the first `/`):

```text
omnimd-native-gpu-test MODEL.json DATASET.jsonl [--precision float64|float32] > report.json
```

To train a model on the GPU, write a request with the
`model`, `learning_rate`, `loss` and `training` sections of a DeePMD input
script plus `dataset` and `output` paths, and run:

```text
omnimd-native-gpu-train REQUEST.json
```

The descriptor of the `model` section is `se_e2_a`, or `se_e2_r` (also
written `se_r`) without `axis_neuron`; with `"type_one_side": true` either
has one embedding net per neighbor type instead of one per pair of types.
The three-body `se_e3` and `dpa1` with `"attn_layer": 0` are trained as well
(how far [dpa1](native/GPU_TRAINING.md#dpa1-what-is-there) was compared with
DeePMD-kit is said there). `{"type": "hybrid", "list": [...]}` puts several of
these
descriptors, but not `dpa1`, side by side, each with its own cutoffs, `sel`, nets and seed, as in a DeePMD input
script; every descriptor of the list then gets its own `sel` and
normalization from the data.

[`native/GPU_TRAINING.md`](native/GPU_TRAINING.md) gives the request format, the
loss and schedule definitions, what is computed from the data, the limits and
the checks. This trainer is separate from `omnimd-mlmd train-native` (steps 5
and [13 to 27](BOUNDED_TRAINING_GUIDE.md)), whose requests and bounds are unchanged.

Timings against DeepMD-kit and how to reproduce them are in
[`bench/README.md`](bench/README.md) and [`bench/results/SUMMARY.md`](bench/results/SUMMARY.md).
The benchmark model has untrained weights: those results show throughput and
same-model agreement, not physical accuracy.
