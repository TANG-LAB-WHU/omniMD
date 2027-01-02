# Rust MLIP-MD roadmap

The [DeepMD 3.1.3 feature matrix](mlmd/FEATURE_MATRIX.md) is the versioned coverage
baseline. [Stepwise usage](mlmd/GETTING_STARTED.md) connects implemented features
with executable commands; pending branch work is not counted as integrated.

## Implemented and published

- Shared fallible, explicit eV/angstrom, float64 E/F/virial contract.
- Official DeepMD 3.1.3 C API binding: one model handle, combined evaluation,
  strict metadata/type/shape/finite/error checks, explicit CPU policy.
- Native CPU se_e2_a environment matrix, periodic neighbor images, smooth cutoff,
  normalization, embedding/fitting networks, versioned weights and analytic
  energy derivatives. Unsupported architectures fail explicitly.
- Actual omniMD System integration through fallible fixed-cell NVE dynamics,
  initial forces, cached E/F/virial and explicit internal-unit conversion.
- Backend-selectable run/check CLI, seeded thermal initialization, upstream CSVR
  NVT, explicit DOF, streamed trajectories, periodic checkpoints and exact RNG restart.
- Standard XYZ and bounded extxyz import with explicit units/PBC and optional labels.
- Dual-backend fixed-cell steepest descent, bounded Armijo trials, force/energy
  convergence, explicit nonconvergence and label-free structure export.
- Explicit DeepMD standard NPY import, normalized dataset JSONL, partial E/F/V
  labels, batch predictions/metrics, dataset-frame MD entry and model queries.
- Model-free dataset inspection with byte-exact SHA256, provenance declarations,
  PBC/species counts and bounded E/F label coverage; complete synthetic CPU tutorial.
- Public-model C API/Python parity and independent integration comparison;
  synthetic native invariance/gradient checks. See mlmd/validation/VALIDATION.md for limits.

Since November 2026:

- Native se_e2_r, se_e3, hybrids of se_e2_a, se_e2_r and se_e3, and dpa1 (DPA-1
  without attention layers), on the CPU and on the GPU runtime. dpa1 was checked
  against DeePMD-kit on small untrained models and, on the GPU runtime only, by the
  errors on the test frames, on sixteen trained ones; the CPU reference was compared
  on one trained model, with its export in LAMMPS
  ([checks](mlmd/native/CONVERSION.md#checks)). The bounded CUDA path and
  the bounded trainers refuse all of these; a hybrid in a hybrid is refused too.
- [GPU runtime](mlmd/gpu/README.md) for se_e2_a and these models, without the
  network-size bounds of the CUDA path (a descriptor whose kernels
  need more than 48 KiB of shared memory is refused): networks in float64 or
  float32, exact or as embedding tables, large frames in chunks, several frames or several models of one architecture in one pass. It
  uses one GPU. The forces of a frame, and in some cases its virial, differ in the last
  digits from run to run. Neighbors beyond
  `sel` are dropped with a report. Its
  [Linux record](mlmd/validation/LINUX_CUDA_VALIDATION.md) is of eb1bde0 under WSL2,
  before dpa1. The suites, now with those of dpa1, passed there at ff39ef0 on
  2027-01-02, in a
  [rehearsal](mlmd/validation/LINUX_CUDA_VALIDATION.md#the-suites-on-linux-at-ff39ef0-with-dpa1-a-rehearsal-2027-01-02);
  the comparison with DeePMD-kit was not repeated.
- [GPU trainer](mlmd/native/GPU_TRAINING.md) for the same models, with DeePMD-kit's
  `ener` loss and learning-rate schedule, snapshots and restart. It builds tanh
  networks only. One GPU, one frame at a time, at most 10,000 frames and 128 MiB; no fine-tuning
  controls, frame or atom parameters. What it was accepted on is
  [below](#training-and-acceleration). The training of dpa1 without attention
  layers follows DeePMD-kit's, from its start model and in its order of the
  frames, in the [three cases of the rule](mlmd/bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31);
  whole trainings of dpa1 from omniMD's own fresh networks, statistics and order
  were compared with DeePMD-kit's by a rule, in two cases; its verdict is "not
  decided", since omniMD's energy error for water, 1.054 times DeePMD-kit's, is
  shown neither to be below the margin of the rule, 1.10 times DeePMD-kit's, nor
  to be larger than DeePMD-kit's at all, so neither "as good" nor "worse" is
  shown
  ([record](mlmd/bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02),
  2027-01-02).
- Dataset statistics (`omnimd-native-stat`: neighbor statistics, se_e2_a input
  statistics and energy bias) and errors of a model against labels
  (`omnimd-native-gpu-test`, GPU runtime only).
- Constant-pressure dynamics ([NPT](mlmd/engine/README.md#configuration-and-units))
  with stochastic cell rescaling: isotropic, semi-isotropic, per-axis or fully
  flexible cell, the isotropic and the per-axis one also with fixed axes; no
  surface-tension coupling.
- [Replicas](mlmd/engine/README.md#several-runs-at-once): 1 to 1,024 independent runs
  of one model advanced together. Only the GPU runtime gains from it; frame and
  atom parameters are not carried.
- [Model deviation](mlmd/engine/MODEL_DEVIATION.md) on the GPU runtime and along a run,
  and `collect-candidates`, `import-trajectory`, `merge-datasets` and `export-xyz`.
  They are separate commands; no driver loops over them.
- [Export](mlmd/native/CONVERSION.md#back-to-deepmd-kit) of native models to DeePMD-kit
  3.1.3, whose own commands make the frozen model that LAMMPS loads. No training
  checkpoint and no embedding tables; of dpa1 only the frozen `.pth`, which was
  run in LAMMPS for one model and one crystal of 88 atoms, 200 steps on the CPU and
  200 with the card visible ([checks](mlmd/native/CONVERSION.md#checks)).

## Model interchange

- Implemented strict conversion of the supported DeepMD 3.1.3 .dp/safe-YAML subset
  into native weights, with no pickle loading or architecture guessing.
- Passed same-model native/C API E/F/virial comparison on generated float64 fixtures.
- Explicit dpmodel/tensorflow geometry semantics; no implicit radius rounding.
- Implemented two audited frozen-graph profiles with complete offsets and strict
  topology checks; public and synthetic native/C API parity passed. Arbitrary .pb
  graphs remain unsupported; hybrids of se_e2_a, se_e2_r and se_e3, including the
  HAP project's earlier se_e2_a with se_e3, convert from .dp/YAML, and so does
  dpa1 without attention layers.

## Next simulation milestones

- Longer NVE and equal-duration timestep convergence on suitable public models.
- Fallible Simulation/Propagator and output-snapshot bridge to more upstream features.
- Broader NVT and NPT validation (NPT with stochastic cell rescaling is implemented;
  see mlmd/engine/README.md).
- Import of external typed trajectory formats (omniMD's own runs import with
  import-trajectory), optional classical coupling and constraints only after the
  corresponding fallible force/update contracts are implemented.
- Reproducible benchmarks beyond the RTX 4090 water and HAP cases of mlmd/bench
  (other hardware and models), with fixed precision and tolerances.

## Training and acceleration

- The GPU trainer (`omnimd-native-gpu-train`) is accepted by the maintainer
  (2026-12-22) on [replays of DeePMD-kit 3.1.3 runs](mlmd/bench/results/SUMMARY.md#replays-of-deepmd-kits-methane-runs-nopbc-the-same-one-seed-of-ch4-not-2026-12-22):
  water and `nopbc` end at DeePMD-kit's errors, and so do three seeds of `ch4`;
  the fourth forks at the 14th digit. The milestone M1, a bound on the ratio of
  the errors, stays missed by its rule. Not covered by those replays, all of
  se_e2_a: batches that mix systems, the virial term, float32 networks. The
  replays of dpa1 of 2026-12-31 and the trainings of dpa1 from omniMD's own
  start of 2027-01-01 and 2027-01-02 came later and are not part of this
  acceptance; one of the three cases of the replays has a virial term, with a
  constant weight.

- Bounded frozen-hidden final-readout E+F fitting is integrated, including explicit
  heldout IDs and rank-aware QR. It is not complete-network training.
- Full supported tanh network E+F training is integrated: exact mixed
  parameter-coordinate AD, default full-batch or explicit minibatch Adam and
  deterministic checkpoints.
  Normalization/cutoff/type-map/selection/atomic offsets stay fixed; small-model
  CPU bounds and independent duplicated one-side networks are explicit. Optional
  bounded CUDA computes all neural E/F gradients and Adam; CPU inference/loss
  seeds, geometry, stable reduction and assessment remain. CUDA checkpoint v2
  binds execution identity; CPU v1 remains compatible. See [scope](mlmd/native/CUDA_FULL_TRAINING.md).
- Optional [row-strain virial supervision](mlmd/native/VIRIAL_TRAINING.md) is
  implemented for full CPU/CUDA training, with explicit weight/per-atom scale and
  full-batch checkpoint v3 on CPU/default hyperdual, or v4 on reverse CUDA;
  minibatching uses v5. Legacy E/F-only checkpoint schemas remain compatible.
- Deterministic minibatching is integrated for CPU and both CUDA executors,
  with actual-count tails and v5 sampler checkpoints. Bounded indexed v1 input is
  also integrated; sharded access, broader activation support and scalable
  training remain future work; no generic DeepMD training compatibility is claimed.
- CPU ensemble disagreement and explicit candidate marking are implemented with
  independent population-statistics checks. Hash-bound subset extraction is now
  implemented and verified through assessment and CPU training of preserved
  existing labels. Bound external-label preparation/import now closes the file
  return and explicit CPU retraining workflow, preserving v2 context. Calculator
  adapters, job submission and scientific validation remain separate future work.
- Broader sampling and active learning with explicit formats.
- DeepMD C API CUDA device propagation and kernel/synchronization checks are
  published with actual public-model E/F/virial agreement, GPU batch
  and two-step MD evidence. The six-atom paired sample was 8.27 times slower on
  GPU including verification/synchronization overhead. CPU remains the default;
  larger-model performance is unmeasured.
- Native CUDA inference and three-fixture CPU/GPU numerical evidence are
  published behind the explicit native-cuda CLI feature. The bounded
  216-atom timing was 1.155x faster; small cases were about 8.4x slower.
  (These are October's figures of the bounded path. The GPU runtime came later
  and is much faster: its times against DeepMD-kit are in the
  [README](README.md#times-against-deepmd-kit),
  its history in the [benchmark summary](mlmd/bench/results/SUMMARY.md).)
  The unified CLI passed CPU routing/build checks and a short same-model NVE
  CPU/GPU comparison with exact checkpoint continuation. Broader GPU simulation
  validation remains future work. Optional CUDA readout feature generation is now
  integrated; QR and assessment remain CPU and the microcase was slower on CUDA.
- Broader descriptors (beyond se_e2_a, se_e2_r, se_e3, hybrids of them, and dpa1
  without attention layers), only with
  implementation and validation.

## Integrated after 9eaf284 (2026-10-16, published)

- Native cooperative per-atom fitting and persistent host workspace are integrated.
  Final same-window 192-atom / 20-step complete MD measured 662 ms old CUDA,
  412 ms current CUDA and 1352 ms CPU, with numerical agreement and exact same-
  environment restart. This is a bounded result, not general GPU acceleration.
- C API adapter-local homogeneous batching, explicit fparam/aparam, optional
  atomic E/virial, stored frame-default opt-in and standalone inspection are
  integrated with TF/PT CPU numerical acceptance. Engine dataset v2, explicit
  NPY parameter import and fixed-parameter CPU MD/checkpoint v3 are implemented.
  Shared geometry/EFV types are unchanged; one combined call per frame remains.
  TF restart is exact; PT first-call runtime roundoff prevents a bitwise promise.
- The full CPU tutorial was rerun with the integrated feature-enabled executable
  selecting CPU. CUDA full-gradient/Adam integration is now available within its
  stricter bounds; end-to-end GPU execution of these bounded trainers and generic
  DeepMD coverage remain missing; the separate GPU runtime trainer is described in
  mlmd/native/GPU_TRAINING.md.

## Remaining substantial compatibility gaps

- Native model coverage remains `se_e2_a`, `se_e2_r`, `se_e3` and hybrids
  of them with restricted conversion (`se_e2_r`, `se_e3` and hybrids on the
  CPU reference and on the [GPU runtime](mlmd/gpu/README.md), whose trainer
  takes the three descriptors, alone or together in a hybrid), and `dpa1`
  without attention layers (on the CPU reference and on the GPU runtime,
  both checked on small untrained models, the GPU runtime also, by the errors on
  the test frames, on sixteen trained ones, and the CPU reference on one, against its
  export in LAMMPS; the GPU trainer takes it, and what was tested of that is said
  [above](#implemented-and-published)); attention layers, DPA-2/3, other type embeddings, spin and
  tensor models are not implemented. Two audited frozen graph profiles are not a generic
  `.pb` importer; native `.pth`/JAX/Paddle import, reading DeePMD-compressed
  models and compression in the CPU reference are absent (the GPU runtime builds
  its own embedding tables).
- Training supports full-batch defaults and explicit deterministic minibatches
  with fixed normalization/atomic offsets and separately documented shape/data/
  tape budgets. Bounded indexed datasets are supported; sharded datasets,
  distributed/multi-task training, tied one-side embeddings and general DeepMD
  training-file/checkpoint compatibility remain missing. Optional virial loss
  closes one loss-function gap, without removing those execution restrictions.
  (This item is about the bounded `train-native` trainers. The separate
  [GPU runtime trainer](mlmd/native/GPU_TRAINING.md) follows DeePMD's schedule
  and loss, computes the statistics and ties one-side embeddings.)
- Engine parameterized models are CPU C API only; native parameterized training,
  CUDA engine parameter propagation, parameterized minimization/ensembles and
  shared atomic/tensor outputs remain unsupported. New C API GPU batch/parameter
  acceptance remains unverified. Native CUDA now has bounded
  [Linux x86_64/WSL2 acceptance](mlmd/validation/LINUX_CUDA_VALIDATION.md); other Linux
  configurations, new large-frame v9 execution and cross-platform checkpoint
  restore remain unverified.
- NPT surface-tension coupling, constraints, domain decomposition, broader classical
  coupling and external MD ecosystem adapters remain separate simulation gaps.
  Physical accuracy and production stability have not been established. The
  [physical-label pilot and diagnosis](mlmd/validation/PHYSICAL_DATA_VALIDATION.md) demonstrate
  pipeline feasibility and a loss-weight tradeoff. Both fitted models remain
  unsuitable for scientific acceptance; the 43 diagnostic-validation frames are
  not an untouched final test.

## Delivered: optional reverse CUDA joint gradients

The [cached reverse executor](mlmd/native/CUDA_REVERSE_TRAINING.md) is integrated
and verified, replacing parameter-by-parameter differentiated forwards only when
`config.cuda_gradient="reverse"` is explicit. Hyperdual remains the default and
an independent numerical oracle. Reverse checkpoint v4 binds loss and execution
identity. Existing model/data/work limits remain, with an additional 64 MiB
planned device-buffer payload limit that excludes context/code/driver memory.

[B's receipt](mlmd/native/fixtures/cuda-reverse-training-report.json) records
all-parameter CPU/hyperdual agreement, joint E/F/V learning, exact 150+150 restart
and bounded complete-process measurements. The 466-parameter/64-atom fixture's
three-repeat medians were CPU 2963 ms, hyperdual 1349 ms and reverse 877 ms. The
112-parameter tiny replay remained faster on CPU (615 ms versus reverse 1573 ms).
[A's final short replay](mlmd/evidence/native-reverse-integrated.json) verifies the
integrated CLI, CPU parity, exact v4 continuation and refusal contracts; it adds
no performance result. CPU inference/loss seeds, geometry, stable reduction,
clipping and assessment remain. No general speedup or larger-model support follows.

## Delivered: bounded reuse of immutable training geometry

The optional [fixed geometry cache](mlmd/native/FIXED_GEOMETRY_TRAINING.md) is
implemented for both CUDA full-training gradient executors. It reuses selected
training-frame neighbors, full periodic displacements and normalized R/J for CPU
primal inference and gradient direction construction. Current-model predictions,
loss seeds and directional rows are rebuilt every step. The default remains off;
CPU-only requests reject. Exact identity changes invalidate the entire pool and
stop training. Existing numerical bounds and checkpoint schemas remain unchanged;
cache toggles are allowed on restart under the same execution identity.

The 64 MiB retained host payload cap includes identity snapshots and cache records,
not allocator overhead, original dataset or temporary construction buffers. Eager
construction fails as a whole over budget. Assessment remains uncached, and input
rows still transfer each gradient call. This cache is separate from moving-frame
MD candidate/Verlet reuse.

[B's evidence](mlmd/native/fixtures/fixed-geometry-training-report.json) includes
cache-on/off exact gradients, Adam and cross-toggle continuation for both CUDA
executors, old-checkpoint compatibility, and three complete processes per setting.
The 466-parameter/64-atom cluster off/on medians are 865.5/818.4 ms; the triclinic
periodic variant is 6946.3/956.9 ms. These bounded synthetic measurements include
cache construction and reflect avoided CPU geometry enumeration, not a general
GPU speedup or production-model scaling result.

Remaining throughput work should first measure current-model CPU inference,
geometry-input transfers and launch costs with this cache enabled. Keeping fixed
rows/types resident on device would need its own device-memory accounting, exact
identity and failure/restart checks before implementation. Sharded datasets,
larger accepted models and moving primal inference remain distinct later work;
no supported limit is raised by this cache.

## Delivered: deterministic minibatches and v5 sampler restart

Explicit `config.minibatch` supports CPU and both CUDA executors for E/F/optional-V
training. Actual short-batch normalization, epoch-local sequential/shuffled
sampling and canonical next-batch state are specified in the
[native guide](mlmd/native/MINIBATCH_TRAINING.md). Full-batch defaults and actual
v1-v4 historical continuation remain compatible. [Final integrated evidence](mlmd/evidence/native-minibatch-integrated.json)
covers the CLI, sampler reference, tail/mid-epoch/cache-toggle restart and CPU
parity. This milestone changes sampling, not supported physics or dataset capacity.

## Delivered: bounded indexed dataset access

Explicit top-level `dataset_access="indexed"` with minibatching now validates and
indexes the existing v1 JSONL file, then reads frames individually for training,
assessment and reload checks. The [indexed contract](mlmd/native/INDEXED_TRAINING.md)
sets separate bounds: 100000 frames, 16 GiB input, 256 KiB records and 64 MiB index
payload. Index/sampler/report/checkpoint metadata remains O(frame count). Default
memory limits, model architecture/64-atom bounds and the geometry-cache cap remain.
Per-line and publication-boundary whole-file hashes preserve raw dataset identity.
[Final integration](mlmd/evidence/native-indexed-integrated.json) verifies exact
CPU/CUDA state/metrics, old-memory continuation and both access/cache directions.

The separate 2051-frame, 128.19-MiB input is deliberately whitespace padded. Its
12.83-MiB Windows peak working set and 319722-byte index are boundary-test evidence,
not representative physical throughput or a universal RAM bound. The full indexed
ceiling and other-platform execution remain unvalidated. Sharding/distributed
training and unchanged per-frame model limits remain open.

## Delivered: consolidate confirmed duplicate startup validation

The full trainer reuses the parameter layout returned by its complete checkpoint
and device validation; the CLI no longer repeats that validation immediately
before entry. This removes two frame passes per CLI invocation. The public
constructor/validator and trainer entry still validate independently. No token
or cross-call cache is introduced: public state may change between invocations.
Per-read hashes and every publication whole-file verification remain unchanged.

[CPU-only final acceptance](mlmd/evidence/native-indexed-startup-integrated.json)
records fresh seven-update and historical step-6-to-7 indexed runs with exact
checkpoint contents, model bytes, initial/final metrics and sampler. Each saves
48 frame reads on the existing 24-frame input; whole-file checks remain 9 and 3.
Default-memory comparison and three pre-output refusals also pass. Nine focused
CPU checks and the locked offline release build passed; no GPU ran this tranche.

[Separate native timing evidence](mlmd/native/fixtures/indexed-startup-report.json)
uses three alternating comparisons on the deliberately whitespace-padded
2051-frame input with warm filesystem cache. Fresh/resumed complete-process
medians decrease from 2127.12/1518.39 ms to 1860.17/1261.83 ms. This bounded parsing/
IO result is not a physical-training, cold-disk or general GPU throughput claim.

Remaining costs include the initial strict scan, constructor validation on fresh
runs, trainer validation, full initial/final assessments, reload verification and
O(file bytes) publication hashes. Metadata/sampler/checkpoints remain O(N).
Sharding/prefetch, broader architectures, larger models,
distributed execution and other-platform acceptance remain separate substantial
work. No further feature was started as part of this tranche (2026-10-16).

## Delivered: optimizer-update learning-rate schedules

Optional explicit constant/exponential staircase schedules apply to the supported
full CPU/CUDA trainers. The globally completed update count determines the next
rate; no epoch inference or mutable scheduler state is added. Explicit schedules
use v6 (v7 with tiling, v8 with GPU loss, v9 with an expanded frame ceiling)
with immutable base/schedule identity, while absent/null preserve legacy
constant behavior and v1-v5. [Final engine evidence](mlmd/evidence/native-learning-rate-integrated.json)
records exact decay-boundary continuation and historical-checkpoint compatibility.
Model/atom/workspace limits, CUDA kernels and PTX remain unchanged.

## Delivered: bounded multi-frame reverse CUDA execution

Explicit `cuda_tiling` packs independent frames into actual GPU tiles with four
reverse kernels each. Original per-frame gradient reduction order, optimizer
batch normalization, schedules and Adam boundaries remain. v7 binds the tiled
executor and capacities; storage/cache may switch on restart. The
[final engine receipt](mlmd/evidence/native-tiled-integrated.json) records exact
framewise state/metrics, storage/cache-switch continuation and refusal checks.

This milestone batches the existing supported models; it does not expand them.
Requested capacities up to 32 frames/1024 aggregate atoms are reduced by checked
work and payload budgets. That milestone retained 64 atoms per frame, 2048
parameters, width 32 and 64 neighbor slots. A later explicit frame expansion is
documented below. Explicit device buffers are capped at 64 MiB and
host tile payload at 32 MiB, with documented exclusions from total memory.

[Separate native evidence](mlmd/native/fixtures/tiled-training-report.json)
records three alternating 128-update whole-process comparisons. Synthetic tiny
and medium medians decrease 1071->551 ms and 4484->3568 ms. These results do not
establish physical accuracy, larger-architecture support or universal speedup.

## Delivered: optional tiled GPU prediction and loss preparation

Explicit `cuda_loss="gpu"` computes E/F/V predictions and detached loss seeds on
GPU, reusing forward values in directional/mixed reverse derivatives. Ten kernels
and one synchronization execute per tile. v8 binds this arithmetic mode, while
absent/CPU loss preserves historical v7 state/PTX. Geometry, stable reduction/
clipping, assessment and publication remain CPU work. See the
[contract](mlmd/native/DEVICE_LOSS_TRAINING.md) and
[final engine acceptance](mlmd/evidence/native-device-loss-integrated.json).

The earlier medium tiled CPU prediction bottleneck motivated this implementation;
its cost moved rather than disappearing. B's three alternating 128-update
whole-process synthetic medians are 604.53->756.03 ms for 112 parameters (a
regression) and 3505.78->3060.90 ms for 466 parameters (1.15x). Tiny initialization
increases from about 329 to 523 ms. On the medium case, GPU kernel/sync and upload
costs increase while CPU assessment still takes about 446 ms. Keep the option
explicit; no general speed guarantee or automatic selection follows.

## Delivered: explicit resource-bounded larger frames

`cuda_tiling.max_atoms_per_frame` accepts 64..256 with default 64. Larger ceilings
require reverse CUDA tiling and select v9; GPU-loss execution uses backend v2.
The strided gather covers every force/virial output of actual large Frames.
High-level admission checks all dataset sizes before cache/context construction;
the low-level batch checks sizes before any tile allocation/launch. Frames are
not split or truncated. Default v7/v8 identities and CPU/untiled bounds remain.

[Final engine evidence](mlmd/evidence/native-large-frame-integrated.json) verifies
four scheduled updates on 32/128/256-atom inputs, six training/two validation
frames, exact 2+2 continuation across storage/cache changes and resource refusals.
B's separate independent derivative/capacity checks and 12-update measurements
are recorded in the [native contract](mlmd/native/LARGE_FRAME_TRAINING.md).
The process observations were 1554 ms CPU-loss CUDA and 1721 ms GPU-loss CUDA;
this delivery expands admitted capacity, not demonstrated throughput.

## Delivered: packed transfers and resident GPU optimizer state

Sources `cb2b94f` and `f4ca7f3` are integrated as `9d389ca` and `8743e0a` after
engine-only diagnostic reuse `76d60c6`. Explicit reverse/tiled `cuda_loss="gpu"`
training retains parameters and Adam moments on device until original save
boundaries, with a synchronized status check each update and full validation before
publication. Packed inputs use 256-byte offsets. No kernels, FP64 formulas, model/
checkpoint formats, default device or new configuration fields changed.

The [fixed-work comparison](mlmd/native/RESIDENT_STATE_TRAINING.md) records Windows
RTX 4090 whole-process medians versus `201cdef`: public 531-parameter E/F,
1,000 updates, 1332.67->1229.95 ms (7.7% less elapsed time); medium synthetic
466-parameter E/F/V, 128 updates, 2946.89->2875.74 ms (2.4%). The medium incremental
benefit over transfer-only is unresolved. Tiny CPU 504.19 ms remains faster than
CUDA 703.56 ms. Earlier transfer-only public regression is retained; alignment
and residency contributions are not separately identified. Frequent checkpoints
reduce savings. No current Linux performance or residency acceptance is claimed.

[Integrated CLI acceptance](mlmd/evidence/native-resident-integrated.json) reproduces
the complete public run and historical v8 step-500 continuation with exact model,
checkpoint, metric and execution identity. Full all-frame export validation remains.
Native 29-test/CPU-only/v9 evidence was reused; no benchmark suite was repeated.
See [step 27](mlmd/BOUNDED_TRAINING_GUIDE.md#27-use-resident-gpu-training-state-and-interpret-measured-speed).
Scientific model suitability remains unchanged.

## Physical-label diagnosis: measured loss tradeoff, model quality unsuitable

The unchanged `8167a4a` runtime completed the original physical-label fit and one
controlled comparison: same 531-parameter model, initialization, split and 1,000
updates, with only `energy_weight` changed from 1 to 0.1. Validation force RMSE
was 3.933565 initially, 4.164336 after the original fit and 3.707381 eV/angstrom
after the comparison. Validation E/atom RMSE was 0.569513/0.455950/0.523472 eV/atom.
Force improvement accompanies less energy progress; new training total-energy
RMSE worsened from initial 6.626241 to 6.650750 eV. Both models remain unsuitable.

A two-update CPU/CUDA comparison of 531 parameters and Adam state differed by
about 1.11e-16 at most over 16 frame visits. It supports limited numerical
consistency, not absence of shared defects or full 1,000-update agreement.
Normalization was unchanged and its independent effect was not tested. Clipping
settings were unchanged, but clipping frequency under the changed loss was not
measured. No implementation fix is established by this evidence.

The [recorded diagnosis](mlmd/validation/PHYSICAL_DATA_VALIDATION.md#bounded-training-diagnosis)
retains both fits, their losses and all composition groups. The 43 index-held-out
frames are now diagnostic validation, not an untouched final test. Original
trajectory identities remain unavailable. There are no physical virial labels,
transferability or production-quality claims. This Linux default-limit/v8 case
does not validate v9; integration adds no new experiment or feature.

## Remaining end-to-end and model limits

Supported bounded `train-native` training remains tanh se_e2_a with fixed
normalization, atomic offsets, selection, cutoffs and type map. Its full-network
CUDA training accepts at most 2048 parameters, width 32 and 64 selected slots.
(The separate GPU runtime
trainer, mlmd/native/GPU_TRAINING.md, has none of these bounds (but
a descriptor whose kernels need more than 48 KiB of shared memory is refused), trains se_e2_r,
se_e3, hybrids and dpa1 without attention layers, computes its statistics and ties one-side embeddings; it is
likewise limited to tanh in the networks it builds, runs on one GPU one frame at a time and reads at most
10,000 frames and 128 MiB.) Frames default to 64 atoms; explicit reverse
tiling admits up to 256 only when unchanged resource budgets permit it. Requested
tile ceilings of 32 frames/1024 aggregate atoms can shrink under work/payload
planning. The 112-parameter fixture fits 256, while the 466-parameter GPU-loss
example has effective capacity 138 with the expanded ceiling and rejects 256.
The configured ceiling contributes conservatively to quadratic gather work even
for smaller actual frames. These bounds do not establish representative large-model use.

Data validation, geometry/scales, gradient reduction/clipping, assessment and
export remain CPU work. Indexed metadata/samplers/checkpoints are O(frame count),
and publication hashes remain O(file bytes). No sharding, prefetch/distributed
execution, generic DeepMD architecture support, learned normalization/offsets or
production chemical validation is added, and the bounded trainers have no tied
one-side embeddings. The
[Linux acceptance](mlmd/validation/LINUX_CUDA_VALIDATION.md) covers only the recorded
Ubuntu x86_64/WSL2 container, RTX 4090 and small synthetic inference/training
v7/v8 cases; it does not cover new large-frame v9 execution, other Linux
configurations or cross-platform restart.
The 64 MiB device/32 MiB tile budgets are explicit payloads, not total VRAM or
process memory limits.

Whole-process startup, transfers and ten-kernel tile execution are now material
costs alongside assessment and constrained occupancy. Any later throughput work
should compare matching workloads with those phases separated, retaining numerical,
restart, failure and resource guarantees. Cache-off resume timing is a different
invocation and cannot quantify cache speedup. Larger architectures and physical
quality require independent acceptance. No new feature or benchmark began in
this integration tranche (2026-10-16); later work is in mlmd/gpu,
mlmd/native/GPU_TRAINING.md and mlmd/bench.

## Open findings of the 2026-11-26 audit

A read-only audit of af9ff5a read the MD path, the GPU runtime's host code,
the tests and CI, and the documents; a verifier checked every finding against
the sources. The confirmed document fixes merged with this section. What is
still open is numbered [below](#open-items).

Fixed on the MD path (#49): a kinetic energy that
overflows fails the step, velocity initialization or the ensemble check with
an error instead of a panic; the batch evaluations of `MlipReplicas` name the
replicas they held; `EnsembleState::settle` is all or nothing and
`advance_replicas` checks every state before any settles; the thermostat
check covers the step, charges, kinds and interactions, puts back what undo
does not hold, and a changed number of particles fails every later step
instead of panicking; units.rs:16 gives the internal energy unit as 1e4
kJ/mol.

Fixed in the GPU evaluator (#51): the
`Potential` trait carries a per-frame flag for neighbors dropped beyond
`sel`, which the GPU runtime sets for every frame of a batch, the fallback
from the embedding tables included, and says whether a backend can tell
at all (the DeePMD-kit C API cannot); the engine warns once, marks each
sample and counts the evaluations in its completed record (null when the
backend cannot tell), and `MlipDynamics` and `MlipReplicas` report the flag
of the evaluations whose forces a step integrated; float64 fused fitting no
longer allocates tile buffers. The search's tie rule is documented in
gpu_model.rs. What that report left out was item 6 below.

### Open items

Counted and checked against the source at c5090d1 on 2026-12-21; items 9 to 12
and 16 to 18 were brought up to date after that day's changes to the device
tests, CI and the local scripts, and items 1, 6 and 13 were closed on
2026-12-26 with unit 9 of the plan. Every open item is planned, with its unit in
[PLAN](mlmd/PLAN.md#next-units), or an accepted risk, with the reason; a closed
one keeps its number. The dispositions were taken by the assistant under the
maintainer's instruction of 2026-12-21 to decide autonomously, and await
review. An accepted risk is looked at again when the code it concerns changes.

Risks:

The evaluation kernels index with 32-bit ints. Since #58 the search and every
pass of an evaluation take at most `MAX_ATOMS` = 715,827,882 atoms (`3 * i`
must fit), atoms times models within i32::MAX, atoms plus cells of all grids
plus one within i32::MAX (conservative: the cells plus one alone must fit), and
a frame-sums layout within i32::MAX entries. Larger batches fail with an error;
cuBLAS's dimensions and batch counts were checked already. Items 1 to 4 are
what #58 left.

1. **The trainer's kernels were not audited for the same overflow.** *Closed
   2026-12-26, read:* the kernels `gpu_train.rs` launches (its own, those of
   the model it shares with the evaluator, and those of `TrainSet`) form their
   indices into device memory in 64 bits, or from numbers the host has checked:
   the rows that `slot_row` adds up end within i32::MAX, as do the pairs of an
   se_e3 frame, the first row of every piece of the gradient, and the offsets
   and columns of the nets, and with them the descriptor's components. The
   slots of a descriptor are few, by its shared memory, and the neighbor search
   bounds the atoms of a frame. What the host took for granted it now checks:
   the blocks of a frame's slots (`check_frame`, which repeats the bound of the
   atoms), the lengths of the tables the network kernels index with ints, and
   their blocks (2^31 - 1, the longest grid CUDA documents; it was 2^32 - 1).
   None of these is in reach of a card of today: the nearest, the blocks of the
   gradient, would take nets some 10,000 wide. The functions are tested at
   their limits; as in item 4, no test shows the calls. A second reader went
   through the same kernels and found no index without a bound.
2. **The kernels' products stay 32-bit.** *Accepted risk:* the host refuses
   what would overflow, and the bound is out of reach: with the 138 neighbor
   slots of the water model, the indices alone of a list of `MAX_ATOMS` atoms
   take 395 GB. Widening them changes the kernels, which needs a timed
   comparison; it goes with the next kernel change that is timed anyway.
3. **se_e3's `f * n` in `pair_row` would overflow past 46,341 neighbors of one
   atom.** *Closed 2026-12-21, not reachable:* the neighbors are at most the
   descriptor's slots, and an se_e3 descriptor whose kernels need more than
   48 KB of shared memory a block is refused when the potential or the trainer
   is built. That is the case above 1,751 slots (about 945 in the trainer).
4. **No test shows that each entry calls its bound;** only the functions are
   tested, at their limits. *Accepted risk:* such a test needs a batch past the
   limit. There are five calls, all read on 2026-12-21: `check_atoms` in the
   search, `check_cells` in `plan` and `plan_on_device`, `check_pass` and
   `check_layout` in the evaluator's pass.
5. **Exact ties across types at the search's overall `sum(sel)` cut** go to the
   lower type index on the GPU (see the head of `gpu_model.rs`) and to the
   lower atom index of the frame in `Geometry::selected_neighbors`. Which order
   DeePMD-kit keeps is not known. *Accepted risk:* it takes a frame with more
   neighbors than `sum(sel)`, which the GPU runtime reports as truncated and
   the CPU potential refuses, and two of them at the same distance to the last
   bit at the cut. To be settled against DeePMD-kit if a truncated frame ever
   disagrees with it.
6. **Dropped neighbors were not reported everywhere.** *Closed 2026-12-26.*
   `Separate`, the committee of models that cannot share a pass, passed on the
   first member's flag only; `model-deviation`, `batch-eval`, `minimize` and
   `check` read no flag, and `omnimd-native-gpu-train` did not say that it
   trained with the nearest neighbors. The contract now has an answer per
   member and frame (dropped, not dropped, not known), the four commands and
   runs with model deviation report it
   ([engine](mlmd/engine/README.md#the-omnimd-gpu-runtime)), and the
   trainer names the first such frame and counts them, for training and
   validation frames ([its limits](mlmd/native/GPU_TRAINING.md#limits)). The
   DeePMD-kit C API still cannot tell, and the records say so with null.
7. **`CSVRThermostat::apply` and `StateView::temperature_kelvin` still call
   `System::kinetic_energy`, which panics when the sum overflows** (#49 replaced
   it elsewhere on the MD path). *Accepted risk:* `MlipDynamics` and
   `MlipReplicas` do not reach it. A step takes the same sum and fails with an
   error before it applies a thermostat, and every state that can be asked for
   its temperature has passed a check of the kinetic energy in eV, a hundred
   times the internal number. The classical engine asserts by design.
8. **The eV factor is the 2002 value** (`omnimd-core/src/units.rs`), 6.5e-8
   relative below the exact one, and `K_BOLTZMANN`
   (`omnimd-core/src/consts.rs`) is 2.7e-8 high, so k_B in eV/K comes out
   9.1e-8 high. *Accepted risk:* changing either ends the bit-for-bit match with
   every earlier trajectory, and no comparison has needed the digits yet.

Tests and CI:

9. **Device tests count as passed where there is no device.** Without a device
   and with `OMNIMD_REQUIRE_GPU` unset, 151 tests return early: 35 of
   `omnimd-gpu` (28 in `tests/device.rs`, 7 in `nlist.rs`), 104 of
   `omnimd-native` (41 in `gpu_parity.rs` besides an ignored one, 27 in
   `gpu_train.rs`, 21 in `gpu_dpa1.rs`, 8 in `gpu_train_cli.rs`, 7 in
   `gpu_eval_cli.rs`) and 12 of the engine (7 in `gpu_runtime.rs`, 2 in
   `dpa1.rs`, one each in `hybrid.rs`, `se_e2_r.rs` and `se_e3.rs`). Since "tests: name the device tests that skip, and skip only without a
   device" each names itself in the log, CI puts their number on the run's
   page, and with a device a potential that does not build fails the engine's
   tests, which used to skip then. *Accepted risk* for the rest: cargo still
   counts the 151 as passed and no workflow sets the variable, since no CI
   machine has a GPU, so a green CI says of the kernels that they compile
   (item 12) and not that they are right. That takes a local run.
10. **An older cuBLAS hides checks even with the variable set.** One device test
    (`grouped_network_matches_cpu_value_and_gradient`) returns before cuBLAS
    12.5, four checks of `gpu_parity.rs` then compare the same path twice, and
    `one_potential_serves_frames_of_different_sizes_in_turn` leaves out its
    comparison of the grouped products. The first names itself among the
    skipped tests; the others say so on standard error, which cargo shows only
    with `--nocapture` or when the test fails. The evaluation tests of
    `gpu_dpa1.rs` leave out the grouped products there without a message. *Accepted risk:* the local runs
    use CUDA 12.8; whoever runs the tests on an older one must read their
    output.
11. **The suites' records did not say what they ran on.** *Closed 2026-12-21*
    by "scripts: the local Windows build, suite and comparison tools": the
    runner (`mlmd/scripts/local/wt_suites.sh`) sets the variable and starts its
    record with the `OMNIMD_*` variables, the commit, the device, the driver
    and the NVRTC and cuBLAS versions (`provenance.py`). Older records stay as
    they are.
12. **No job compiled the kernels' CUDA sources.** *Closed 2026-12-21* by "ci:
    compile the CUDA kernels, run the slow CPU tests weekly, read-only tokens":
    a job of `mlmd.yml` compiles every kernel module of `omnimd-gpu` and
    `omnimd-native` with NVRTC, without a device, for compute capabilities 7.5,
    8.9 and 12.0. It runs no kernel, and the other tests behind the `cuda`
    features are still only compiled there (#55).
13. **No test ran `omnimd-native-gpu-eval`,** the program behind the
    evaluator's timings and comparisons of builds. *Closed 2026-12-26* by
    `mlmd/native/tests/gpu_eval_cli.rs`, with item 9's rule for a missing
    device: its evaluations against the CPU reference (frames alone and in
    batches, committees, tables, float32), the lines on standard error that
    the scripts of `mlmd/bench` read, and what it refuses. It found that the
    warning of more neighbors than `sel` named the first frame of a batch,
    whichever frame it was, and that the note of a frame outside the embedding
    tables spoke of the first batch only; both now speak of every frame.
    Which kernels ran shows only where the program says it, not for the
    choice between cuBLAS and the fused fitting nets.
14. **No test pins the measured choices:** 576 centers for the device sums, and
    the lanes of #45 and #46. *Accepted risk:* they decide speed, not results.
    The tests run both sides of the 576 by its name, and a change of either
    needs a timed comparison.
15. **`download_into`'s arm for a buffer of another context runs in no test.**
    *Accepted risk:* it takes two contexts, in practice two devices; the engine
    opens one.
16. **Lints.** *Closed for the format:* `root-tests.yml` checks it for the root
    workspace, as `mlmd.yml` does for mlmd. Clippy runs in both, as advice and
    with default features only; its warnings are not cleared. *Accepted.*
17. **Most ignored tests run in no job.** There are 34, and CI runs five since
    the change named in item 12: the three that compile the kernels, in
    `mlmd.yml`, and two in the release build of `mlmd-weekly.yml`, the only NPT
    check of an interacting crystal (`mlmd/engine/tests/npt.rs`, about four
    minutes) and the engine's timing probe (`step_cost.rs`), the latter only so
    that it keeps running: its times on a shared runner mean nothing.
    *Accepted* for the other 29, which are run by hand on a free card: 20 need
    a GPU and an operator, and 9 are the timing probes of `costs.rs`.
18. **CI repeats itself only in part.** `mlmd-weekly.yml`, of the same change,
    builds and tests the mlmd workspace (its default features) in release every
    Monday, with the stable Rust of that day. The root workspace has no such
    run: its tests build with the current stable Rust, `chemfiles` follows a
    branch, and there is no committed `Cargo.lock`; so a green run there ages
    without notice. It has happened once: PyTorch was not pinned, and by
    2026-12-21 its version 2.16.0 stopped the root tests from building, until
    #59 pinned `torch` and `tch` to versions that match. *Accepted risk* until
    PLAN's provisional decision to keep the root workspace in use is reviewed;
    locking it waits for that.

### Found after the audit

Found during PR D2 (2026-12-04) and fixed after it: compute-sanitizer's
initcheck on the evaluator reported uninitialized reads in every se_e2_a
descriptor kernel and on the copy of the results back to the host. Traced,
none reached an output: the descriptor copied the environment rows of
empty slots, which the environment kernel does not write, into shared
memory and read only the neighbors' rows; the copy back took the pad after
an odd count of ints or float32s and, with the sums on the host, the device's
unwritten sums. The descriptor now copies the rows of neighbors only, and
every word copied back is cleared first (#57). An unfiltered initcheck over
nineteen cases (se_e2_a, se_e2_r, se_e3 and both hybrids; float32 and
float64, tables stored and looked up, the exact nets, a four-model
committee, both sums paths, an odd atom count and a batch of three frames)
reports none. It reported the build before in all nineteen, so it saw the
reads removed here. The run took device memory from the driver's pool, however,
and on 2026-12-30 initcheck did not report a planted unwritten read in the
trainer's tests (#81) with the pool and did with plain allocation. A run with
plain allocation and no kernel filter at ff39ef0, 2026-12-31 to 2027-01-01, has
158 cases with nothing reported, all controls seen, 1 se_e3 test open: it ran
out of memory in the last of its seven parts, a cluster without a cell. That
part was run on 2027-01-02 as a test of its own, from a copy of its lines, also
at ff39ef0 with plain allocation and no kernel filter: nothing reported, and
three controls, on a shorter form of it, seen. The whole test has not run to its
end under the tool. *Accepted risk,* proposed by the assistant on 2027-01-02 and
awaiting review like those above: each of its seven parts ran with nothing
reported, the last by itself from a copy.
Fifteen of the nineteen cases are in the run of 2026-12-31
with the same model, atoms and precision, and the other four, in float64, with
3,072 atoms in place of 1,536 (se_e3 in chunks of 1,024 atoms); these four and
the one of 12,288 atoms ran in a build with two added reads in the kernels that
pack the search's input. The outputs of #57 were compared with the build before
it on twelve of the nineteen cases: energies and virials are the same to the bit
wherever that
build repeats its own, and forces differ by at most 1.33 times what its own
runs differ by (their sums are atomic; the bar was twice).

Plan: the MD-path fixes (#49) and the evaluator's (#51) merged on
2026-12-04, after D2, which packs the search's input on the device (#52); a
later A/B rebuilds its base build, since the evaluator changed. The int
products are bounded on the host (see Risks). The descriptor's initcheck
reads are fixed (see above). omnimd-sim's and omnimd-core's tests run on
shawn_dev since #56 (item 18 tells how they stopped building once); the other
tests and CI items go in PRs of their own.
The eV and Boltzmann constants wait for a reference comparison that needs
them.

## How changes are published

Work goes from a feature branch through a pull request and CI into
`shawn_dev`, the repository's default branch. The request states what changed,
how it was checked and what was not. It is merged when CI has finished on its
final head (#48 to #54 were merged before that) and the branch is deleted.
A green CI covers the host's side and that the kernels compile (items 9 and 12
above), so a change to the GPU runtime also names its local device run.

The repository is public: pushing any branch publishes it. Private research
data, models and logs are never committed, which is checked before the first
push and not at the merge; of benchmarks on them only scripts and compact result
records are tracked. `main` and `dev` are not part of this line of work.

This describes the process in use since November 2026 and replaces the clause
that asked for an authorization before every push. The change of text was made
by the assistant under the same instruction as the dispositions above and awaits
review. The CPU baseline fce0af9 and the CUDA release 9074817 were this work's
first publications.
