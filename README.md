# omniMD: Rust MLIP molecular dynamics

omniMD is alpha software under the MIT license. Its MLIP workspace in
[`mlmd/`](mlmd/README.md) evaluates and trains machine-learned interatomic
potentials with descriptors of DeePMD-kit, and runs molecular dynamics with
them, in Rust: a CPU reference, a runtime for one NVIDIA GPU, and DeePMD-kit's
own C API as another backend, with one fallible, explicit-unit, float64 contract
for energy, forces and virial. It is not a physical model; its timings are
bounded measurements, not general speed claims.

## What it can do today

Everything here is in the MLIP workspace; the
[feature matrix](mlmd/FEATURE_MATRIX.md) compares it, function by function, with
DeePMD-kit 3.1.3. Broad DeePMD-kit feature parity is not implemented.

- **Descriptors.** se_e2_a, se_e2_r, se_e3, hybrids of these three, and dpa1
  (DPA-1 without attention layers), on the CPU and on the GPU. dpa1 was checked
  against DeePMD-kit on small untrained models and, on the GPU runtime only, by
  the errors on the test frames, on sixteen trained ones; the CPU reference was
  compared on one trained model, with its export in LAMMPS
  ([checks](mlmd/native/CONVERSION.md#checks)).
- **GPU runtime.** Networks in float64 or float32, exact or with the embedding
  networks replaced by tables (what DeePMD-kit calls compression); geometry and
  the sums that give forces and virial stay float64. Several frames, or several
  models of one architecture, go in one pass, and large frames are split into
  chunks sized from free device memory ([device notes](mlmd/gpu/README.md)). The
  CPU is the default; the GPU is always selected explicitly.
- **Training.** `omnimd-native-gpu-train` trains all of these descriptors on the
  GPU with DeePMD-kit's `ener` loss, learning-rate schedule and Adam settings,
  from a DeePMD-kit `model` section or an existing native model, with snapshots
  and restart ([contract, checks and comparisons](mlmd/native/GPU_TRAINING.md)).
  What it was accepted on, and the milestone it missed, is in the
  [roadmap](ROADMAP.md#training-and-acceleration). The training of dpa1 without
  attention layers follows DeePMD-kit's, from its start model and in its order
  of the frames, in the
  [three cases of the rule](mlmd/bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31).
  That rule was fixed before the runs. Trainings of dpa1 from omniMD's own start were
  compared with DeePMD-kit's in two cases by another rule, also fixed before the
  runs: not decided by the rule, neither "as good" nor "worse" is shown
  ([record](mlmd/bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02),
  2027-01-02).
- **Dynamics.** NVE, NVT (CSVR) and constant-pressure NPT with an
  isotropic, semi-isotropic, per-axis or fully flexible cell (the first and the
  third also with fixed axes), checkpoints and restart, and fixed-cell
  minimization ([engine](mlmd/engine/README.md)). `run-replicas` advances many
  systems of one model together. A run can mark the frames whose largest force
  deviation among the members of an ensemble lies in a given window, which is not
  a calibrated uncertainty ([model deviation](mlmd/engine/MODEL_DEVIATION.md)).
  An 88-atom hydroxyapatite (HAP) cell under a model trained by omniMD and exported gave
  the same temperature, energy distribution and radial distribution functions in 1
  ns runs of LAMMPS and of `omnimd-mlmd`, within margins fixed before the runs
  (met 2026-12-29, Nose-Hoover not tested; O-H stretch energy open: LAMMPS 0.81 of kT in three runs, omniMD 1.00;
  [summary](mlmd/bench/results/SUMMARY.md#1-ns-of-hap-in-lammps-and-in-the-native-engine-the-same-ensemble-by-the-rule-the-o-h-stretch-open-2026-12-29)).
  That model is not qualified for production.
- **From and to DeePMD-kit.** [Conversion](mlmd/native/CONVERSION.md) of
  DeePMD-kit 3.1.3 `.dp`/YAML models and of two audited frozen `.pb` graph
  profiles; unsupported models fail explicitly.
  [`export_deepmd.py`](mlmd/native/CONVERSION.md#back-to-deepmd-kit) writes a
  native model, trained by omniMD or converted before, as a `.dp`/YAML file.
  DeePMD-kit's own commands make of it the frozen model that LAMMPS loads with
  `pair_style deepmd`; omniMD has no pair style of its own. An exported se_e2_a
  model was checked in LAMMPS. Of a dpa1 model only the frozen `.pth` is to be
  used; one was run in LAMMPS, a crystal of 88 atoms for 200 steps on the CPU and
  200 with the card visible. Which file and which neighbor skin
  LAMMPS needs: [faults to know about](mlmd/native/CONVERSION.md#faults-of-deepmd-kit-313-to-know-about).
- **Data.** [Import](mlmd/engine/DATA.md) of DeePMD-kit NPY sets, XYZ and a
  documented extxyz subset, batch evaluation with error metrics, and DeePMD-style
  dataset statistics (`omnimd-native-stat`: neighbor statistics, the input
  statistics of se_e2_a and the energy bias). No units, type maps or labels are
  guessed.

## Times against DeePMD-kit

Milliseconds per energy/force/virial evaluation of water on one RTX 4090, and
DeePMD-kit's time over omniMD's; the programs took turns in one session on
2026-12-30, the least of five samples each. DeePMD-kit 3.1.3 is LAMMPS `pair_style
deepmd` (PyTorch backend) in Docker's Linux VM with the atoms held in place, omniMD
is baa9db4 on Windows. The se_e2_a model (cutoff 6 angstrom; [its
sizes](mlmd/bench/README.md#case)) is untrained: throughput, not accuracy. Tables
are `--compress 0.5` in omniMD and `dp compress` in DeePMD-kit.

| Atoms | Precision | DeePMD-kit | omniMD | Ratio | DeePMD-kit, tables | omniMD, tables | Ratio |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | float64 | 9.97 | 1.10 | 9.1 | 7.74 | 0.631 | 12.3 |
| 192 | float32 | 7.97 | 0.220 | 36.3 | 6.86 | 0.164 | 41.7 |
| 1,536 | float64 | 36.8 | 7.46 | 4.9 | 19.1 | 3.89 | 4.9 |
| 1,536 | float32 | 10.3 | 1.10 | 9.4 | 7.50 | 0.508 | 14.8 |
| 12,288 | float64 | 258 | 57.9 | 4.5 | 108 | 29.5 | 3.7 |
| 12,288 | float32 | 55.6 | 6.65 | 8.4 | 23.4 | 2.18 | 10.7 |

- LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches
  out to 8 angstrom; omniMD searches the neighbors in every evaluation. Docker's VM
  is held to no cores, omniMD to the performance cores.
- The median clock of the card at 192 atoms was 2,760 MHz for omniMD in float64 and
  in float32, 2,775 MHz for DeePMD-kit in float64 and 2,520 MHz in float32.
- At 192 atoms most of a DeePMD-kit step does not depend on the number of atoms,
  so the ratios there say little about the arithmetic; the float32 ratios at 1,536
  atoms still carry some of this.
- For this table DeePMD-kit was run in one way only, not shown to be its fastest
  setting. omniMD's tables are short for these untrained networks (in float32 178
  pieces, against 5,659 for the trained model below), and no ratio with tables
  exists for a trained model. The two programs are not alike in all things, float32
  among them
  ([list](mlmd/bench/results/omnimd-deepmd-in-turn-rtx4090-2026-12-30-report.md#not-alike)).
- In NVT dynamics of a trained five-element model with 88, 169 and 224 atoms, in the
  same session, a step took 0.612, 1.09 and 1.32 ms in omniMD with float64 networks
  and 10.0, 13.1 and 12.0 ms in DeePMD-kit with the frozen TensorFlow graph and
  LAMMPS' default skin of 2 angstrom (10.4, 13.8 and 12.7 ms with a skin of 0):
  16.4, 12.1 and 9.1 times as long, by the faster of the two. DeePMD-kit can
  compress such a graph, which was neither timed nor checked: this compares networks
  with networks and is not its fastest possible setting. The model is not
  production-qualified.

The other descriptors, 98,304 atoms and all conditions:
[summary](mlmd/bench/results/SUMMARY.md#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30)
([rule](mlmd/bench/results/omnimd-deepmd-in-turn-rtx4090-2026-12-30-rule.md), [amendments](mlmd/bench/results/omnimd-deepmd-in-turn-rtx4090-2026-12-30-amendments.md)).
How to run it: [`mlmd/bench`](mlmd/bench/README.md).

## Quickstart: no external model runtime

From the repository root with Rust/Cargo installed:

    cargo build --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd -p omnimd-native --bins

Run the checked-in synthetic fixture (a software test, not a chemistry model),
on Linux/macOS:

    cat mlmd/native/fixtures/frame.jsonl | ./mlmd/target/debug/omnimd-native-eval mlmd/native/fixtures/synthetic-v1.json
    ./mlmd/target/debug/omnimd-mlmd capabilities

On Windows PowerShell:

    cmd /c "mlmd\target\debug\omnimd-native-eval.exe mlmd/native/fixtures/synthetic-v1.json < mlmd\native\fixtures\frame.jsonl"
    .\mlmd\target\debug\omnimd-mlmd.exe capabilities

The first command prints one combined E/F/virial JSON result. Native execution
requires no Python, DeePMD-kit, LibTorch or chemfiles. The initial build resolves
the locked Rust dependencies; offline builds need them cached already. Rust 1.88
is the oldest version that builds it: CI compiles everything on Windows and Linux
with that version and with the current stable one.

For a short MD example, copy [native-nvt.json](mlmd/engine/examples/native-nvt.json),
set native_model to the absolute fixture path (on Windows with `/`, not `\`), then use:

    omnimd-mlmd check request.json
    omnimd-mlmd run request.json new-trajectory.jsonl

Use the executable path above if it is not on PATH. Output names must be new. The
example parameters only exercise software behavior. Inference through DeePMD-kit's
C API additionally requires a trusted compatible DeePMD-kit runtime
([setup and limits](mlmd/deepmd/README.md)).

The GPU runtime needs an NVIDIA GPU with a current driver and the CUDA 12 runtime
libraries for NVRTC and cuBLAS on the library path; the build itself needs no CUDA
toolkit. If the build stops with `dlltool could not create import library` (Rust's
GNU toolchain on Windows), see guide step 28, linked below. Build the engine with

    cargo build --release --locked --manifest-path mlmd/Cargo.toml -p omnimd-mlmd --features native-gpu --bin omnimd-mlmd

and add `"device":"cuda:0","gpu_runtime":{}` to the native model options of the
request. This program is `mlmd/target/release/omnimd-mlmd` (`.exe` on Windows); the
one under `target/debug` was built without the GPU runtime and refuses the request.
Evaluation, training and statistics on the command line:
[guide step 28](mlmd/GETTING_STARTED.md#28-run-models-on-the-gpu-runtime-and-compute-dataset-statistics).

## Current limitations

- **No production validation,** long-time stability guarantees or general speedup
  claims. A [pilot on physical labels](mlmd/validation/PHYSICAL_DATA_VALIDATION.md)
  passed as a test of the pipeline; both its models are unsuitable for scientific
  acceptance or production use.
- **Models.** No attention layers, no type embedding other than that of dpa1, no
  generic `.pb`/`.pth`/pickle import. The export writes no training checkpoints
  (`.pt`) and no embedding tables, and refuses what DeePMD-kit cannot express.
- **GPU runtime.** One GPU. Tested on one card, an RTX 4090, under Windows, and on
  Linux under WSL2 only: a comparison with DeePMD-kit before dpa1, and the test
  suites again with dpa1 on 2027-01-02, in a rehearsal
  ([records](mlmd/validation/LINUX_CUDA_VALIDATION.md)); CI has no GPU. A descriptor
  whose kernels need more than 48 KiB of shared memory is refused. An atom with more
  neighbors than `sel` is an error on the CPU; the GPU runtime drops the farthest,
  as DeePMD-kit 3 does outside LAMMPS, and reports it; energy and forces jump when
  the neighbors kept change. Forces differ in the last digits from run to run, so a
  trajectory is not repeated bit for bit. The engine passes each frame through the
  host.
- **GPU trainer.** One frame at a time on one GPU (`training.batch_size` frames per
  step), at most 10,000 training frames and 128 MiB, and the same for validation
  frames; it builds tanh networks only; no fine-tuning controls; every frame must
  fit the device in one piece with its intermediates, which for se_e3 grow with the
  square of an atom's neighbors. No sharded or distributed training.
- **Dynamics.** No cell relaxation, constraints, surface-tension coupling, partial
  PBC, mixed-type or virtual atoms, classical potentials or domain decomposition.
- **Older code.** The CUDA path and the `train-native` trainers of October 2026
  have limits of their own and do not use the GPU runtime
  ([which is which](mlmd/README.md#two-gpu-paths)). The root legacy workspace
  keeps its default features, which do not imply equivalent support in the MLIP runner.

## Documentation

- [Setup and usage guide](mlmd/GETTING_STARTED.md), step by step;
  [workflow](mlmd/WORKFLOW.md) with exact requests; [index](mlmd/README.md) of
  every document of the MLIP workspace, by topic; [contract](mlmd/CONTRACT.md);
  [native models](mlmd/native/README.md); [DeePMD-kit's C API](mlmd/deepmd/README.md).
- [Validation and its limits](mlmd/validation/VALIDATION.md),
  [benchmark summary](mlmd/bench/results/SUMMARY.md), [plan](mlmd/PLAN.md),
  [roadmap](ROADMAP.md), [history to 2026-10-16](mlmd/archive/RELEASE.md).

## License

[MIT](LICENSE), with [third-party notices](mlmd/THIRD_PARTY_NOTICES.md);
DeePMD-derived topology profiles retain separate LGPL notices/licenses. External
runtimes, public pretrained weights, generated training data, raw operational logs
and private research inputs are excluded from the repository. No HAP research
inputs are committed; the benchmark scripts read the HAP pipeline's models, frames
and records in place, and only the scripts and compact result records are tracked.
