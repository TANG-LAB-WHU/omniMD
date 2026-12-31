# Minimal end-to-end local workflow

For installation and a fully executable synthetic CPU walkthrough, start with
[GETTING_STARTED.md](GETTING_STARTED.md). [FEATURE_MATRIX.md](FEATURE_MATRIX.md)
pins the official DeepMD comparison version and records implementation gaps.

The same explicit units and Frame representation connect structure conversion,
prediction or bounded training, fixed-cell relaxation and MD. This page uses
native inference after model conversion; C API model options can replace native
options for prediction, minimization and MD.

## 1. Build and choose a supported model

    cargo build --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd -p omnimd-native --bins
    omnimd-mlmd capabilities
    omnimd-mlmd model-info model.json new-model-info.json

Executables are under mlmd/target/debug. model.json contains:

    {"options":{"native_model":"/absolute/native-model.json"}}

Use an already supported native-v1 model, or explicitly convert the supported
DeepMD .dp/safe-YAML subset using [CONVERSION.md](native/CONVERSION.md).
The bounded .pb route is documented separately in [FROZEN.md](native/FROZEN.md);
only two audited graph profiles are supported. Runtime/model units are an
operator assertion. The checked-in synthetic model tests software, not chemistry.

## 2. Import structures and optional reference labels

    omnimd-mlmd import-xyz import.json new-data.jsonl

    {
      "input": "/absolute/structures.extxyz",
      "format": "Extxyz",
      "units": "EvAngstrom",
      "pbc": "Periodic",
      "type_map": ["O", "H"]
    }

Plain Xyz and explicit DeepMD NPY set import are also available; see
[DATA.md](engine/DATA.md). No reference labels, split or unit conversion are
inferred. Unknown physical fields or unsupported PBC fail explicitly.

## 3. Predict; optionally train the native model

    omnimd-mlmd batch-eval evaluate.json new-predictions.jsonl

    {
      "options":{"native_model":"/absolute/native-model.json"},
      "dataset":"/absolute/new-data.jsonl"
    }

The final record reports label coverage and E, E/atom, force-component and
virial-component MAE/RMSE/max residuals. Unlabeled structures still get predictions.

Training is an explicit separate command, requires E and F labels on every frame,
and offers two strict modes. The readout mode below fits only the final linear
readout with descriptor/embedding and hidden layers frozen; see
[TRAINING.md](native/TRAINING.md):

    {
      "schema":"omnimd-native-readout-train-v1",
      "initial_model":"/absolute/native-model.json",
      "dataset":"/absolute/new-data.jsonl",
      "output_directory":"/absolute/new-trained-directory",
      "config":{
        "split":{"mode":"explicit","validation_ids":["xyz/18","xyz/19"]},
        "fit_bias":false,
        "energy_weight":1.0,
        "force_weight":1.0,
        "energy_scale_ev_per_atom":1.0,
        "force_scale_ev_per_angstrom":0.01,
        "ridge_inverse_ev2":0.0,
        "rank_rtol":1e-12
      }
    }

    omnimd-mlmd train-native train.json

The wrapper runs the adjacent omnimd-native-train executable unchanged.
Choose validation IDs appropriate to your own dataset; the example IDs are
placeholders. Inspect training/validation metrics and rank in report.json.
Validation labels never enter the fit. Confirm model suitability from held-out
metrics and the intended physical use before selecting the saved model.json as
native_model for subsequent commands. A successful fit/export alone is insufficient.

For all neural weights/biases/timesteps in the supported tanh network, use the
complete omnimd-native-full-train-v1 request in
[FULL_TRAINING.md](native/FULL_TRAINING.md) with the same train-native command.
That mode uses exact mixed E/F gradients and Adam, with checkpoint restart.
Normalization, geometry/type metadata and atomic offsets remain fixed; the
document lists bounds, independent one-side copies and unsupported activations.
Both training modes export the same native-v1 model for the steps below.

CPU stays the default. With a CUDA-enabled sibling trainer, full training also
supports reverse tiling and optional `config.cuda_loss="gpu"` for GPU E/F/V
predictions and detached seeds. GPU loss requires reverse+tiling and binds v8;
default CPU loss with tiling keeps v7, and geometry/reduction/assessment remain CPU work.
Follow [step 23](GETTING_STARTED.md#23-select-gpu-prediction-and-loss-preparation-explicitly)
for selection/restart rules. State residency now activates automatically in that
explicit GPU-loss path, preserving each status check and the existing checkpoint
cadence. [Step 27](GETTING_STARTED.md#27-use-resident-gpu-training-state-and-interpret-measured-speed)
records combined whole-process reductions versus `201cdef`: public E/F 7.7%, medium
synthetic 2.4%; medium incremental gain over transfer-only remains unresolved.
Tiny CPU remains faster (504.19 versus 703.56 ms GPU). These Windows measurements
do not generalize to every workload or establish physical accuracy. Limits remain.
For larger physical frames, [step 25](GETTING_STARTED.md#25-opt-in-to-resource-bounded-larger-training-frames)
adds explicit `cuda_tiling.max_atoms_per_frame=64..256`; >64 selects v9 and
GPU-loss backend v2. Default 64 and CPU/untiled limits remain. Unchanged work/payload
budgets can reject frames below the configured ceiling: the 466-parameter example
fits only 138 atoms and rejects 256. New v9 Linux execution remains unverified.

The [physical-label pilot and diagnosis](validation/PHYSICAL_DATA_VALIDATION.md#bounded-training-diagnosis)
illustrate that distinction. With the same initial model/split/1,000 steps, energy
weight 1->0.1 improved validation force RMSE 4.164336->3.707381 eV/angstrom, while
E/atom RMSE worsened 0.455950->0.523472 eV/atom. New training total-energy RMSE
6.650750 eV also exceeds initial 6.626241 eV. Both models remain unsuitable for
scientific minimization or MD. The 43 diagnostic-validation frames are no longer
an untouched test. Two-step optimizer parity is limited numerical evidence;
see [step 26](GETTING_STARTED.md#26-interpret-the-physical-label-pilot-and-controlled-diagnosis).

## 4. Minimize at fixed cell

    omnimd-mlmd minimize minimize.json new-minimum.jsonl

    {
      "options":{"native_model":"/absolute/new-trained-directory/model.json"},
      "dataset_frame":{"dataset":"/absolute/new-data.jsonl","index":0},
      "minimization":{
        "force_tolerance_ev_per_angstrom":0.001,
        "energy_tolerance_ev":0.000001,
        "initial_step_angstrom2_per_ev":0.02,
        "max_displacement_angstrom":0.05,
        "max_backtracks":32,
        "max_iterations":500,
        "armijo":0.0001
      }
    }

Check the completed record's status, converged flag and both criteria. A
nonconverged run returns nonzero even though it exports the last accepted
geometry. A small example is not assurance of a physical/global minimum.
[MINIMIZATION.md](engine/MINIMIZATION.md) explains all outcomes.

Geometry-only outputs are new-minimum.jsonl.final.extxyz and
new-minimum.jsonl.final.dataset.jsonl. They carry no inferred training labels.

## 5. Initialize MD from the exported structure

    omnimd-mlmd check md.json
    omnimd-mlmd run md.json new-trajectory.jsonl

For an illustrative three-atom O/H/H structure, md.json is:

    {
      "options":{"native_model":"/absolute/new-trained-directory/model.json"},
      "dataset_frame":{"dataset":"/absolute/new-minimum.jsonl.final.dataset.jsonl","index":0},
      "masses":[15.999,1.008,1.008],
      "dynamics_units":"EvAngstromFsU",
      "initialize_velocities":{"temperature_kelvin":300,"seed":42,"rescale_to_temperature":true},
      "remove_center_of_mass":true,
      "ensemble":{"kind":"nve"},
      "timestep_fs":0.01,
      "steps":100,
      "sample_every":10,
      "checkpoint_every":50
    }

Mass count and order must match the actual frame; no masses are guessed.
The timestep, temperature and stopping tolerances above are illustrative input,
not validated production settings. Check model suitability and equilibration
for the actual scientific problem. For seeded NVT and restart see
[engine README](engine/README.md).

## 6. An active-learning iteration on the GPU runtime

The commands below cover one round of train, explore, compare and select on one
NVIDIA GPU, for se_e2_a, se_e2_r and se_e3 models, hybrids of them, and dpa1
models (DPA-1 without attention layers, of which [whole trainings of
DeePMD-kit have been replayed, but none has been started from omniMD's own fresh
networks, statistics and order](native/GPU_TRAINING.md#dpa1-what-is-there))
([limits of the trainer](native/GPU_TRAINING.md#limits)). Each is a separate program with
its own request file; nothing loops over them. Build the engine with
`--features native-gpu` and the `omnimd-native` binaries with `--features gpu`
([guide step 28](GETTING_STARTED.md#28-run-models-on-the-gpu-runtime-and-compute-dataset-statistics)).
Requests and their fields are specified in the linked documents; paths are
absolute and outputs are never overwritten.

0. **Bring the data in.** DeePMD NPY systems are imported one by one with
   `import-deepmd`, with an `id_prefix` per system and one common `type_map`,
   and joined with `merge-datasets`
   ([guide step 4](GETTING_STARTED.md#4-import-and-inspect-your-data)).

1. **Train the ensemble.** One request per member, differing in seeds and
   output names, all in one command:

       omnimd-native-gpu-train member-0.json member-1.json member-2.json member-3.json

   A request carries the `model`, `learning_rate`, `loss` and `training`
   sections of a DeePMD input script ([GPU_TRAINING.md](native/GPU_TRAINING.md)).
   As in DeePMD-kit's PyTorch backend, a loss term with a zero prefactor at
   either end is off: `"start_pref_v": 0` trains without virials. In a later
   round give the previous model's path as `model` to continue from it
   instead of drawing fresh networks. The members train at about the speed
   of one after the other; one command is the convenient form.

2. **Score against held-out labels** (the counterpart of `dp test`):

       omnimd-native-gpu-test member-0.native.json test.jsonl > test-0.json

3. **Explore** with one member, at fixed cell or constant pressure, sampling
   every frame you may want to examine:

       omnimd-mlmd run explore.json explore.jsonl

   with, in `explore.json`, the GPU runtime in `options` and for example

       "options": {"native_model": "/abs/member-0.native.json", "device": "cuda:0",
                   "gpu_runtime": {"precision": "float32", "compress_min_distance": 0.5}},
       "ensemble": {"kind": "npt_csvr_crescale", "temperature_kelvin": 300, "tau_fs": 50,
                    "seed": 1, "pressure_bar": 1.01325, "barostat_tau_fs": 500,
                    "compressibility_per_bar": 1e-6, "coupling": "triclinic"},
       "timestep_fs": 0.5, "steps": 100000, "sample_every": 50

   ([engine README](engine/README.md#configuration-and-units)). Several
   explorations of one model, for example the same structure at several
   temperatures or several structures, go in one command that advances them
   together and writes a trajectory for each:

       omnimd-mlmd run-replicas explore-all.json /abs/explored

   ([run-replicas](engine/README.md#several-runs-at-once)); systems of a few
   hundred atoms then cost a half to a quarter of what they cost one by one.
   Name the other members in a `deviation` section of either request and the
   sampled frames carry their model deviation and candidate marks already
   ([along a run](engine/MODEL_DEVIATION.md#7-along-a-run-the-members-watch-the-sampled-frames)).
   Step 4 is then one command for the whole exploration:

       omnimd-mlmd collect-candidates collect.json /abs/candidates

   with `{"schema": "omnimd-candidates-v1", "replica_runs": ["/abs/explored"],
   "max_per_trajectory": 30}`. It writes the candidates of all runs, at most
   thirty of each and those evenly spread in time, as one dataset, and a
   summary with the share of the frames the members agree on
   ([the candidates of an exploration](engine/MODEL_DEVIATION.md#8-the-candidates-of-an-exploration)).

4. **Turn the trajectory into a dataset** and **compare the members** on it:

       omnimd-mlmd import-trajectory import.json explored.jsonl
       omnimd-mlmd model-deviation deviation.json deviations.jsonl

   `deviation.json` lists every member with the same `gpu_runtime` and a
   `force_window`; each frame is marked as a candidate when its largest force
   deviation lies in the window, and the `completed` record counts the frames
   below, inside and above it ([MODEL_DEVIATION.md](engine/MODEL_DEVIATION.md)).
   A frame with more neighbors than a member's `sel` is evaluated without the
   farthest of them. `model-deviation` names such members in
   `members_truncated` of the frame's record and counts the frames of each in
   `members_truncated_frames` of the `completed` record
   ([section 3](engine/MODEL_DEVIATION.md#3-run-and-read-the-completed-stream)).
   The exploring run marks its frames with `"neighbors_truncated"` for the
   model that drives it, and with `deviation` as above for every member;
   `import-trajectory` does not carry these marks into the dataset.

5. **Select** the candidate IDs you reviewed, and hand them to the external
   calculator:

       omnimd-mlmd select-dataset select.json /abs/selected
       omnimd-mlmd prepare-labels prepare.json /abs/label-job
       omnimd-mlmd import-labels import-labels.json /abs/labelled

   ([DATASET_SELECTION.md](engine/DATASET_SELECTION.md),
   [EXTERNAL_LABELS.md](engine/EXTERNAL_LABELS.md)). No calculator is started
   by these commands. For scripts that take extended XYZ instead,
   `omnimd-mlmd export-xyz export.json candidates.extxyz` writes a dataset in
   that format with each frame's ID as its comment
   ([DATA.md](engine/DATA.md#exporting-a-dataset)), and `import-xyz` reads the
   labelled file back.

6. **Add the labelled frames to the training set** for the next round:

       omnimd-mlmd merge-datasets merge.json train-next.jsonl

   with `{"schema": "omnimd-dataset-merge-v1", "datasets": ["/abs/train.jsonl",
   "/abs/labelled/dataset.jsonl"]}`. The datasets must share type map and
   units and have distinct frame IDs; frames and labels are copied unchanged.

What these steps were compared with is in the
[benchmark summary](bench/results/SUMMARY.md): training, a constant-pressure
exploration and its model deviation against DeePMD-kit and LAMMPS records of
one real pipeline. Thresholds, run lengths and the decision to label remain
yours; a small deviation among members is not evidence of accuracy.

## Reproducible software evidence

The stdlib/NumPy script validate_structure_workflow.py in mlmd/scripts accepts
existing synthetic teacher data, initial model and public regression model paths.
It performs actual import, prediction, explicit-heldout readout fitting, both
minimization backends, geometry export/reimport and short MD continuation.

The public regression model converged under the demo thresholds. The separately
fitted synthetic teacher hit the declared 300-step limit; its exported last
accepted frame was intentionally used for a five-step IO/integration check.
That check does not represent equilibration or a converged physical structure.
See [VALIDATION.md](validation/VALIDATION.md) and the committed evidence for exact numbers.
## Final native CUDA cache acceptance

This optional inference-only follow-up is local, based on published a74804d.
CPU stays the default. Optional bounded CUDA gradients/Adam now retain CPU
inference, geometry, reduction and assessment; see [CUDA training](native/CUDA_FULL_TRAINING.md). The recorded run uses
existing original synthetic inputs and the already converted public regression
model. It does not use research data or an equilibrated-water accuracy dataset.

Preserve the baseline a74804d release CLI and CUDA checker in a separate output
location before building this candidate. Build both versions with the same
Rust/toolchain and release profile. The measured baseline checker adds only
host timing instrumentation; its hash is recorded. No CUDA library, driver or
system change is needed. Candidate build:

    cargo build --release --locked --offline --manifest-path mlmd/Cargo.toml -p omnimd-mlmd -p omnimd-native --features omnimd-mlmd/native-cuda,omnimd-native/cuda --bin omnimd-mlmd --bin omnimd-native-cuda-check

Prepare the existing inputs using native/tools/replay_cuda.py without --run-gpu
and native/tools/replay_cuda_infra.py, as described in [CUDA_INFRA.md](native/CUDA_INFRA.md).
Use the same 216-atom medium model/frame and 192-atom public-model water frame.
Then, only in an explicitly coordinated exclusive GPU window, run once:

```sh
python mlmd/scripts/validate_cuda_infra.py \
  --baseline-engine /saved/a74804d/omnimd-mlmd \
  --baseline-check /saved/a74804d/omnimd-native-cuda-check \
  --engine /current/mlmd/target/release/omnimd-mlmd \
  --check /current/mlmd/target/release/omnimd-native-cuda-check \
  --public-model /prepared/public-native.json \
  --public-frames /prepared/public-water192.jsonl \
  --medium-model /prepared/medium-model.json \
  --medium-frames /prepared/medium-frames.jsonl \
  --work /new/acceptance-directory --run-gpu
```

Append .exe on Windows. The script permits a directory containing the preserved
baseline binaries but requires new report/request/output names. It records input
and binary hashes; two five-repeat timing pairs; 20-step old-CUDA/current-CPU/
current-CUDA MD with matching output/checkpoint cadence; exact 10-step restart;
and a seven-frame moving/rebuild check in one persistent potential. It stops on
first process failure/timeout with no retry or GPU reset. An owned timed-out
process tree is stopped. Normal completion leaves no worker running.

[Final receipt](evidence/native-cuda-infra-final.json) and [release measurements](archive/RELEASE.md#local-native-cuda-cache-follow-up)
separate CUDA construction, first evaluation, warm evaluation and complete MD.
A large old/new CUDA warm ratio must not be relabeled GPU-over-CPU acceleration.
The CPU algorithm is unchanged and has no candidate cache. In the recorded run,
final CUDA's complete short MD still took longer than CPU because initialization
is material. Changed cells, wrapping or large displacements can require rebuilds;
independent-frame workloads need not obtain the same warm-cache benefit.


## Integrated cooperative CUDA acceptance

The later local integration combines native source b6b7aa7, C API source 1aee39c
and A's preflight/tutorial. Exact tested runtime: 9b8d184. The new compact
[GPU receipt](evidence/native-cuda-integrated-fit.json) and
[CPU tutorial receipt](evidence/cpu-tutorial-integrated.json) supersede no historical
receipts: they identify their own binaries and inputs. The numerical
validation of the C API is separate ([CPU record](deepmd/BACKEND_VALIDATION.md));
this check exercises native CUDA only.

Build and preserve the engine and CUDA checker from 9eaf284 before building the
integrated candidate with identical release settings. Use the build and input
preparation above, then run the same acceptance script with the actual provenance
arguments (paths must name the newly built/preserved binaries and existing inputs):

```sh
python mlmd/scripts/validate_cuda_infra.py \
  --baseline-engine /saved/9eaf284/omnimd-mlmd \
  --baseline-check /saved/9eaf284/omnimd-native-cuda-check \
  --engine /integrated/mlmd/target/release/omnimd-mlmd \
  --check /integrated/mlmd/target/release/omnimd-native-cuda-check \
  --public-model /prepared/public-native.json \
  --public-frames /prepared/public-water192.jsonl \
  --medium-model /prepared/medium-model.json \
  --medium-frames /prepared/medium-frames.jsonl \
  --baseline-commit 9eaf284050257dae5ffeb53210987d7c35d391a5 \
  --source-commit 9b8d1847f892e32751c73d3262e0245d0efb4cdd \
  --native-source-commit b6b7aa7bc239702dafdefb559d758efd4c357eaa \
  --work /new/integrated-acceptance --run-gpu
```

Only run in a coordinated GPU window. The recorded invocation completed without
errors/retries and released its window at 2026-10-16 07:50:26 UTC. Complete MD
throughput is 20 steps divided by total process wall time, including startup,
model loading/compilation, JSON output and checkpoint fsync. Warmed five-repeat
means exclude those startup costs. Normal desktop graphics remain uncontrolled;
these figures do not establish a scaling curve or production performance.

## External label return after candidate selection

Use [EXTERNAL_LABELS.md](engine/EXTERNAL_LABELS.md) for the exact preparation and
return contract. Select a hash-bound subset, export its frame identities, obtain
external results separately, then import complete E/F labels into a new dataset.
The merge fills missing labels and rejects conflicts, changed geometry/parameters,
duplicates and mismatched hashes. Inspect before explicitly retraining. The
[CPU replay](evidence/external-labels.json) closes these file/CLI steps on saved
synthetic labels, while preserving v2 context in a separate IO check. It does not
launch an external calculator or make the native trainer parameter-aware.
