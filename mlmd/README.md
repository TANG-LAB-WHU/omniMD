# mlmd documentation index

`mlmd/` is the MLIP workspace: the shared contract (`contract/`), the official
DeepMD C API backend (`deepmd/`), the engine and its command line (`engine/`),
the CUDA runtime (`gpu/`), native models and their trainers
(`native/`) and the throughput benchmark (`bench/`). The repository root holds
the legacy classical engine; see [Outside mlmd](#outside-mlmd).

## Start here

- [GETTING_STARTED.md](GETTING_STARTED.md): steps 1 to 9 build the workspace,
  connect a model, import data, evaluate, train, minimize, run MD and diagnose
  failures; step 28 runs and trains native models on the GPU runtime. Steps 11,
  12 and 14 are opt-in features.
- [BOUNDED_TRAINING_GUIDE.md](BOUNDED_TRAINING_GUIDE.md): steps 10, 13 and
  15 to 27 of that guide, opt-in features, most of them the bounded CUDA trainers.
- [FEATURE_MATRIX.md](FEATURE_MATRIX.md): DeepMD feature coverage against
  reference version 3.1.3, backend by backend.
- [CONTRACT.md](CONTRACT.md): the shared contract: `Frame`, `Evaluation`, the
  `Potential` and `Committee` traits, precision and errors. Its source is
  [contract/src/lib.rs](contract/src/lib.rs).
- [WORKFLOW.md](WORKFLOW.md): sections 1 to 6 walk one structure from import to
  MD and one active-learning iteration on the GPU runtime; the later sections
  are evidence and acceptance records.

## Plan

- [PLAN.md](PLAN.md): the current plan, its decisions and dates.

## By component

- engine: [README](engine/README.md) (the MD runner),
  [DATA](engine/DATA.md) (dataset schema),
  [DATASET_SELECTION](engine/DATASET_SELECTION.md),
  [EXTERNAL_LABELS](engine/EXTERNAL_LABELS.md),
  [MINIMIZATION](engine/MINIMIZATION.md),
  [MODEL_DEVIATION](engine/MODEL_DEVIATION.md),
  [PARAMETERS](engine/PARAMETERS.md).
- native: [README](native/README.md) (model format, mathematics, steps),
  [CONVERSION](native/CONVERSION.md), [FROZEN](native/FROZEN.md),
  [TRAINING](native/TRAINING.md) (final readout),
  [FULL_TRAINING](native/FULL_TRAINING.md) (full supported network),
  [GPU_TRAINING](native/GPU_TRAINING.md) (se_e2_a, se_e2_r, se_e3,
  hybrids of them and dpa1 on the GPU runtime),
  [TRAINING_NEXT](native/TRAINING_NEXT.md) (scope and remaining work of the
  bounded trainers).
- gpu: [README](gpu/README.md).
- deepmd: [README](deepmd/README.md), [BACKEND_GUIDE](deepmd/BACKEND_GUIDE.md).

## Two GPU paths

| | GPU runtime (`omnimd-native/gpu`; engine `native-gpu`) | Bounded CUDA path (`omnimd-native/cuda`; engine `native-cuda`) |
| --- | --- | --- |
| Documents | [gpu/README.md](gpu/README.md), [native/GPU_TRAINING.md](native/GPU_TRAINING.md) | [native/CUDA.md](native/CUDA.md), [native/CUDA_FULL_TRAINING.md](native/CUDA_FULL_TRAINING.md) and the specs below |
| Getting started | step 28 | step 7 and the CUDA options among [steps 10, 13 and 15 to 27](BOUNDED_TRAINING_GUIDE.md) |

## Bounded CUDA trainer specs

Each document specifies one opt-in feature of the bounded trainers, all added
in October 2026:

| Feature | Document |
| --- | --- |
| Virial supervision | [VIRIAL_TRAINING.md](native/VIRIAL_TRAINING.md) |
| Cached reverse CUDA gradients | [CUDA_REVERSE_TRAINING.md](native/CUDA_REVERSE_TRAINING.md) |
| Fixed training geometry | [FIXED_GEOMETRY_TRAINING.md](native/FIXED_GEOMETRY_TRAINING.md) |
| Deterministic minibatches | [MINIBATCH_TRAINING.md](native/MINIBATCH_TRAINING.md) |
| Bounded indexed datasets | [INDEXED_TRAINING.md](native/INDEXED_TRAINING.md) |
| Learning-rate schedules | [LEARNING_RATE.md](native/LEARNING_RATE.md) |
| Multi-frame tiles | [TILED_TRAINING.md](native/TILED_TRAINING.md) |
| GPU prediction and loss seeds | [DEVICE_LOSS_TRAINING.md](native/DEVICE_LOSS_TRAINING.md) |
| Frames of up to 256 atoms | [LARGE_FRAME_TRAINING.md](native/LARGE_FRAME_TRAINING.md) |
| Resident optimizer state | [RESIDENT_STATE_TRAINING.md](native/RESIDENT_STATE_TRAINING.md) |

## Benchmarks

- [bench/README.md](bench/README.md): how the omniMD and DeePMD-kit throughput
  is measured.
- [bench/results/SUMMARY.md](bench/results/SUMMARY.md): one entry per
  measurement, newest first. Its `## Findings` and `## Not measured yet`
  sections belong to the oldest entry, the W1 baseline of 2026-10-29, at the
  bottom.

## Validation records and evidence

- [validation/VALIDATION.md](validation/VALIDATION.md),
  [validation/LINUX_CUDA_VALIDATION.md](validation/LINUX_CUDA_VALIDATION.md)
  (the evidence of its older record in [validation/linux-cuda-06439f1/](validation/linux-cuda-06439f1/)),
  [validation/NVE_DRIFT.md](validation/NVE_DRIFT.md),
  [validation/PHYSICAL_DATA_VALIDATION.md](validation/PHYSICAL_DATA_VALIDATION.md).
- [deepmd/BACKEND_VALIDATION.md](deepmd/BACKEND_VALIDATION.md),
  [deepmd/CUDA_VALIDATION.md](deepmd/CUDA_VALIDATION.md).
- Receipts: [evidence/](evidence/) and the `*-report.json` files in
  [native/fixtures/](native/fixtures/).
- Records of earlier tranches: [native/CUDA_INFRA.md](native/CUDA_INFRA.md),
  [native/CUDA_FIT.md](native/CUDA_FIT.md) and
  [native/TRANSFER_BATCHING.md](native/TRANSFER_BATCHING.md).

## Archive

- [archive/RELEASE.md](archive/RELEASE.md): publication history through
  2026-10-16.
- [archive/DATA_CONTRACT_PROPOSAL.md](archive/DATA_CONTRACT_PROPOSAL.md): the
  dataset contract proposal v1, superseded by [engine/DATA.md](engine/DATA.md).
- [archive/NATIVE_HANDOFF.md](archive/NATIVE_HANDOFF.md): the October task
  brief for the native line.
- [archive/PATH_MAP.md](archive/PATH_MAP.md): old and new paths of the
  documents moved on 2026-12-04.

## Licensing

- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
  [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md),
  [native/tools/frozen_profiles/README.md](native/tools/frozen_profiles/README.md),
  and the root [LICENSE](../LICENSE).

## Outside mlmd

- The engine depends on the root crates `omnimd-core` and `omnimd-sim`; the
  MLIP glue is [omnimd-sim/src/md/mlip.rs](../omnimd-sim/src/md/mlip.rs) and
  [omnimd-sim/src/min/mlip.rs](../omnimd-sim/src/min/mlip.rs).
- The legacy classical engine (`src/`, `omnimd-input/`, `benches/`,
  `examples/`, `tests/`, `tutorials/`, the Sphinx manual in `doc/`, `scripts/`)
  is unchanged since 761b248 apart from `TODO.md`. `scripts/ci/` holds Travis
  scripts that no workflow runs.
- [ROADMAP.md](../ROADMAP.md) at the root holds what was delivered,
  the open findings and how changes are published; the plan is
  [PLAN.md](PLAN.md).
