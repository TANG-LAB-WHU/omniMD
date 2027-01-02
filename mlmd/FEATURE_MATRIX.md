# DeepMD feature coverage: reference version 3.1.3

Matrix revision 25. Every row was read on 2027-01-02 against the code and the
tests of `f1e2efd`, by reading only: nothing was built or run for it. Timings,
step rates, measured errors and what was validated where are those of the earlier
runs and were not measured again. Three rows were given results of later runs
after that reading, on the same day: DPA-1, the export and the Linux GPU runtime.
Earlier checks: 2026-12-30 against `9ce8412` (revision 24), 2026-11-26 against
`af9ff5a` (revision 22) and, for a part of the rows, 2026-12-21 against `c5090d1`
(revision 23).
Previous integrated CUDA runtime:
`9b8d1847f892e32751c73d3262e0245d0efb4cdd`. This includes engine inspection/tutorial,
native source `b6b7aa7` and C API source `1aee39c`. Implementation and real-runtime
validation are separate. C API CPU follow-up is now verified in `ce27786`
(integrated as `87abf57`); the new engine parameter route has its own receipt. DeepMD 3.1.3 is a pinned comparison target, not a claim about the newest
release. Recorded C API CPU tests use 3.1.3; recorded C API CUDA tests use 3.1.0.
The native model format version, DeepMD package version, C API version and frozen
graph version are different identifiers.
GPU-loss source `36ee5cf` (2026-10-16) is integrated as `230279d` on `f6030da`.
Final engine acceptance verifies historical v7 equality, tolerant opt-in v8
comparison and exact same-backend v8 restart. Default CPU-loss PTX is preserved;
the GPU-loss program has a separate identity. Commit `06439f1` subsequently
passed [bounded Linux native CUDA acceptance](validation/LINUX_CUDA_VALIDATION.md), recorded
in evidence commit `1dc936c`. This adds platform evidence without implementation
changes; the C API runtime matrix remains separate. Native large-frame source
`c7ec6f1` is now integrated on `cfe1680e`: v9 capacity/forwarding/restart acceptance
is Windows-only. The earlier Linux v7/v8 evidence does not cover this new path.
Physical-label evidence `fd19b9f` and diagnosis source `bd82b25` (integrated as
`0338e57`) record unchanged runtime `8167a4a`. **Pipeline feasibility passed;
both models remain unsuitable.** Lower energy weight improves force error with
an energy tradeoff. The 43 frames are diagnostic validation, not a final test;
neither scientific acceptance nor new v9 Linux validation follows.

Packed-transfer source `cb2b94f` and resident-state source `f4ca7f3` are integrated
as `9d389ca` and `8743e0a` after the engine diagnostic-reuse commit `76d60c6`.
The [minimal engine receipt](evidence/native-resident-integrated.json) verifies the
unchanged public workload and historical v8 continuation. Current residency/alignment
acceptance is Windows-only; earlier Linux evidence does not cover these changes.

**omniMD does not implement all DeepMD features.** Native means arithmetic in
this Rust/CUDA implementation. Delegated means the official external runtime
performs inference through FFI. Partial means a documented bounded subset.
Missing means no implementation in this MLIP runner. External tools listed below
are not functionality implemented or automatically invoked by omniMD.

## Models and inference

Official comparison sources: [model catalogue](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/model/index.html),
[backend formats and differences](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/backend.html),
and [C/C++ interfaces](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/inference/cxx.html).
The official project's own backend feature sets differ; a descriptor name alone
is insufficient evidence of compatibility.

| Feature | Native Rust / optional native CUDA | Official backend through this adapter | Evidence or remaining gate |
| --- | --- | --- | --- |
| Scalar total energy, forces, virial | Implemented for supported native-v1 models: CPU in float64, bounded CUDA subset in float64, GPU runtime with networks in float64 or float32 | Delegated combined `DP_DeepPotCompute2`, one model load | [Contract](CONTRACT.md), [CPU validation](validation/VALIDATION.md) |
| `se_e2_a` energy model | Partial: explicit normalization, cutoff, selection, residual and fitting restrictions | Delegated for accepted runtime/model pair | [Native scope](native/README.md), [conversion](native/CONVERSION.md) |
| `se_e2_r` (`se_r`) energy model | Inference: CPU reference and GPU runtime (float64 or float32, exact nets or tables, batches and committees), converted from DeePMD-kit 3.1.3 `.dp`/YAML with one embedding net per neighbor type. Training: `omnimd-native-gpu-train`, with a net per pair of types or per neighbor type (the bounded trainers refuse the descriptor) | Delegated for accepted runtime/model pair | Equals DeePMD-kit 3.1.3 on a two-type fixture with and without a cell and with `sel` below the neighbor counts, and on the water benchmark ([summary](bench/results/SUMMARY.md)); training checked against finite differences and against DeePMD-kit's own training on the same frames ([GPU training](native/GPU_TRAINING.md)); [format and mathematics](native/README.md#model-format-v1), [conversion](native/CONVERSION.md) |
| `se_e3` (`se_at`, `se_a_3be`) energy model | Inference: CPU reference and GPU runtime (float64 or float32, exact nets or [tables](native/README.md#embedding-tables), batches and committees), converted from DeePMD-kit 3.1.3 `.dp`/YAML. Training: `omnimd-native-gpu-train`, alone or in a hybrid (the bounded trainers refuse the descriptor) | Delegated for accepted runtime/model pair | Equals DeePMD-kit 3.1.3 on a three-type fixture with and without a cell and with `sel` below the neighbor counts, and on the water benchmark ([summary](bench/results/SUMMARY.md)); [format and mathematics](native/README.md#model-format-v1), [conversion](native/CONVERSION.md) |
| `hybrid` energy model of `se_e2_a`, `se_e2_r` and `se_e3` descriptors | Inference: CPU reference and GPU runtime (float64 or float32, batches and committees, embedding tables for every descriptor), converted from DeePMD-kit 3.1.3 `.dp`/YAML. One neighbor list for all descriptors, selected as DeePMD-kit selects it. Trained by the GPU trainer (below); the bounded trainers refuse any hybrid. A hybrid in a hybrid, or of other descriptors, is refused | Delegated for accepted runtime/model pair | Equals DeePMD-kit 3.1.3 on a three-type fixture of all three descriptors with and without a cell and with slots below the neighbor counts in the list and in every descriptor, and on the water benchmark ([summary](bench/results/SUMMARY.md)); [format and mathematics](native/README.md#model-format-v1), [conversion](native/CONVERSION.md) |
| DPA-1 (`dpa1`, `se_atten`) with `attn_layer` 0 | Inference: CPU reference and GPU runtime (float64 or float32, exact nets or tables, batches and committees), converted from DeePMD-kit 3.1.3 `.dp`/YAML (`tebd_input_mode` `concat`, zero means). A frame in which an atom has more neighbors than `sel` is refused by the CPU and evaluated by the GPU runtime with the nearest, as DeePMD-kit does, but with a report. The bounded CUDA path and the bounded trainers refuse the model. Training: `omnimd-native-gpu-train` ([what is there](native/GPU_TRAINING.md#dpa1-what-is-there)); its references on the CPU are the parameter gradient of one frame and the input statistics | Delegated for accepted runtime/model pair, not tested | The CPU reference equals DeePMD-kit 3.1.3 within 1.4e-14 eV and 1.2e-15 eV/Å (the test asserts 1e-12 and 1e-13) on 12 frames of three small untrained models. The GPU runtime passed its tests (`native/tests/gpu_dpa1.rs`) on one RTX 4090 under Windows on 2026-12-29 (under Linux on 2027-01-02, see the row Linux GPU runtime): DeePMD-kit's numbers for 14 frames, two of them with more neighbors than `sel`, energy within 1e-12 and forces and virial within 1e-10 in float64, 1e-6 and 1e-4 in float32 (the energy relative to its size, or to 1 eV if that is more; forces and virial relative to their largest component). These are the limits that the tests assert, not measured differences. The parameter gradient of the CPU library equals DeePMD-kit's within 1.2e-12 of the largest entry of each parameter array on 12 frames of four such models. The statistics equal DeePMD-kit's within 1e-12 on six small frames. The GPU trainer passed its tests on one RTX 4090 on 2026-12-30: in float64 its gradient equals DeePMD-kit's on nine frames, two of them with more neighbors than `sel`, within 1e-9 of the largest entry of each parameter array (the limit that the test asserts). The training of dpa1 without attention layers follows DeePMD-kit's, from its start model and in its order of the frames, in the [three cases of the rule](bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31) (2026-12-31), and `dp test` gives the errors that omniMD gives, for the six models of DeePMD-kit there and the six of omniMD. Whole trainings from omniMD's own fresh networks, statistics and order were compared with DeePMD-kit's by a rule, in two cases; its verdict is "not decided", since omniMD's energy error for water, 1.054 times DeePMD-kit's, is shown neither to be below the margin of the rule, 1.10 times DeePMD-kit's, nor to be larger than DeePMD-kit's at all, so neither "as good" nor "worse" is shown ([record](bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02), 2027-01-02); [format and mathematics](native/README.md#dpa-1-without-attention-layers), [conversion](native/CONVERSION.md) |
| Attention layers (DPA-1 with `attn_layer` above 0), DPA-2/3 | Missing | No adapter-side architecture implementation; an ordinary parameter-free DeepPot may be delegated if the runtime supports it, but these architectures have not been accepted by a fixture matrix here | Native implementation and per-architecture parity remain open |
| Type embedding other than that of `dpa1` above, masked descriptors, `se_e3_tebd` | Missing | Unverified runtime-dependent scope; no mixed-type/virtual-atom input route | New typed input or model fixture coverage required |
| Spin, dipole/polarizability, DOS, other tensor/property outputs, Hessian | Missing | Missing: this wrapper uses DeepPot E/F/V, not DeepSpin/DeepTensor or Hessian APIs | Shared typed outputs/input extensions required |
| Frame/atomic parameters (`fparam`, `aparam`) | Missing | Explicit adapter/CLI inputs; engine dataset v2, NPY import, CPU batch and fixed-parameter MD | [Engine contract and evidence](engine/PARAMETERS.md); native/CUDA engine parameter routes, `run-replicas` and parameterized ensembles/minimization reject |
| Model-stored frame defaults | Missing | Explicit opt-in, confirmed runtime availability, one frame per call; atomic values remain explicit | PT CPU fixture verified; TF defaults rejected; model hash binds unexposed defaults |
| DPLR, range correction, linear/pair-potential combinations | Missing | No electrostatic/modifier/coupling orchestration; no acceptance claim | Dedicated model/physics interfaces required |
| Nonperiodic and triclinic all-axis PBC | Implemented, analytic image derivatives | Delegated after common cell/type validation | Partial PBC remains rejected |
| Atomic energy / atomic virial output | Internal values may exist; no shared public output | Optional adapter/standalone CLI outputs from the same combined call | TF/PT CPU comparisons passed; engine still exposes total E/F/V; new GPU paths untested |
| Precision | Parameters are stored in float64. The CPU reference and the bounded CUDA path compute in float64; the GPU runtime runs the networks, the descriptor and their adjoints in float64 or float32, with float64 geometry and force and virial sums | Double IO only; internal precision is model-dependent | [Contract](CONTRACT.md#precision); neither backend can infer training units |
| More neighbors than `sel` | CPU reference: the frame fails (dpa1, whose `sel` is one number for all types, too, and the message says what DeePMD-kit does). Bounded CUDA: the frame fails and the instance stops. GPU runtime: neighbors are dropped as DeePMD-kit 3 selects them (of dpa1 the nearest `sel` of any type stay), so energy and forces jump when the selection changes, and every frame of an evaluation says so (`Potential::truncated`); `run` and `run-replicas` warn once for each trajectory, mark its sampled frames and count such evaluations in its completed record; `check`, `batch-eval` and `minimize` report it too, and `model-deviation` and runs with `deviation` for every member; the GPU trainer trains on such a frame with the nearest neighbors, names the first and [counts them](native/GPU_TRAINING.md#limits) | The runtime may drop neighbors; its C API cannot tell, and the count is null | [Engine](engine/README.md#the-omnimd-gpu-runtime) |
| Native JSON loading | Implemented with strict schema checks | Not applicable | No auto architecture or unit inference |
| DeepMD 3.1.3 `.dp` / safe YAML conversion | Partial, bounded serialized `se_e2_a`, `se_e2_r` (`se_r`), `se_e3`, hybrid and `dpa1` (without attention layers) energy models | Not a C API conversion path | [Exact import rules](native/CONVERSION.md) |
| Export to DeePMD-kit 3.1.3 | `tools/export_deepmd.py`: a native `se_e2_a`, `se_e2_r`, `se_e3`, hybrid or `dpa1` model as `.dp`/YAML, from which DeePMD-kit's commands make the frozen, the compressed and the TensorFlow model (of `dpa1` use only the frozen `.pth`); what DeePMD-kit does not build is refused, and it warns of fitting nets whose residuals the TensorFlow backend leaves out | LAMMPS `pair_style deepmd` loads the frozen model made from it (checked with exported `se_e2_a` models and, for a few steps, with one small hybrid; one exported `dpa1` model ran 200 steps there on the CPU and 200 with the card visible, as the frozen `.pth` with `neighbor 0.0 bin`); which file and which neighbor skin LAMMPS needs is in the [faults to know about](native/CONVERSION.md#faults-of-deepmd-kit-313-to-know-about) | A model trained by omniMD, exported and frozen, equals omniMD within 1.6e-13 eV per atom and 5.6e-13 eV/Å on 123 frames; round trips of DeePMD-kit models bit for bit, but for the last bit of the energy of one small model whose two biases become one. Five small untrained `dpa1` models that went through the native format evaluate in DeePMD-kit on the CPU as they did before, with no difference; eight `dpa1` models that omniMD trained, exported and frozen, have in `dp test` the errors on test frames that omniMD gives, within 4.4e-7 of their value. In LAMMPS the one `dpa1` model, 88 atoms in NVT, has at every step the energy and forces of DeePMD-kit in Python and of omniMD within 5.0e-13 eV per atom and 1.8e-13 eV/Å; not run with a skin, with more neighbors than `sel`, at constant pressure or longer; [rules, limits and checks](native/CONVERSION.md#back-to-deepmd-kit). No training checkpoint (`.pt`), no export of tables |
| TensorFlow `.pb` conversion | Two exact audited graph profiles, finite replaceable parameters | Direct official runtime loading bypasses native conversion | [Frozen graph rules](native/FROZEN.md); arbitrary graphs reject natively |
| PyTorch / JAX / Paddle model formats | No native importer; no pickle loading | PT `.pth` CPU single-frame parameter/default fixture verified; other formats unverified; CUDA currently accepts TF `.pb` only | Do not infer support from file extension or symbols |
| Model compression / tabulation | GPU runtime: the embedding nets of every descriptor as piecewise quintic [tables](native/README.md#embedding-tables) built at load time (`gpu_runtime.compress_min_distance`, `--compress RMIN`): pieces of uneven length, each within a tolerance of its net (1e-13 of its largest value in float64 unless another is asked for), found from the bits of the input; exact networks for a frame that leaves the table range. CPU `NativePotential`: missing | Runtime-dependent, unverified compressed models | With tables, float64 within 1.8e-13 eV per atom and 7.8e-11 eV/Å of DeePMD-kit's four uncompressed `se_e2_a` models on the HAP test frames, float32 within 2.9e-7 and 6.3e-6 a frame at a time and within 3.3e-7 and 1.2e-5 as a committee in batches of 16 ([summary](bench/results/SUMMARY.md)); a table file written by `dp compress` is not read; [official compression](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/freeze/compress.html) is external |
| CUDA inference | Partial, of the bounded path (feature `cuda`): NN/descriptor/pullback kernels; CPU geometry and final force/virial reduction. The GPU runtime, whose neighbor search and geometry run on the device, has its own row, GPU inference, in the next table | Partial: official TF kernels observed through CUPTI, synchronized per evaluation | [Native](native/CUDA.md), [C API](deepmd/CUDA_VALIDATION.md); no automatic fallback |
| CUDA cache / profiling | Conservative CPU candidate cache, cooperative per-atom fitting, retained host/device buffers and type uploads, segmented timing | Runtime manages its internal memory/work | [Final integrated evidence](evidence/native-cuda-integrated-fit.json): warmed and whole-MD improvements reported separately, limited to measured cases |
| Linux GPU runtime (`omnimd-gpu`) | Validated at `eb1bde0` on Ubuntu 24.04.4 x86_64 under WSL2, RTX 4090, NVRTC and cuBLAS 12.9: the six local suites with the device required (ignored tests and the `cuda` feature not run), and four trained models against DeePMD-kit on 123 frames. At `ff39ef0` the same suites, now with those of `dpa1`, passed there on 2027-01-02, in a rehearsal and not as the test of a release; the comparison with DeePMD-kit was not repeated | Not part of this validation; the reference was DeePMD-kit's Python `DeepPot` | [Record](validation/LINUX_CUDA_VALIDATION.md), [rehearsal](validation/LINUX_CUDA_VALIDATION.md#the-suites-on-linux-at-ff39ef0-with-dpa1-a-rehearsal-2027-01-02); one system, no bare metal, no timing; the four models are `se_e2_a` |
| Linux native CUDA runtime | Validated on Ubuntu 22.04.5 x86_64 under WSL2, RTX 4090, driver 617.42/NVRTC 12.9.86; one FP64 inference fixture and 24-frame tiled v7/v8 training with exact same-runtime v8 resume | Not part of this native acceptance | [Environment and receipt](validation/LINUX_CUDA_VALIDATION.md); new large-frame v9, other Linux configurations, cross-platform restore and production models unverified; no performance advantage established |
| CUDA graphs, multi-GPU, MPI/domain decomposition | Missing | Graph/stream capture rejected; no distributed adapter | Single selected device per fresh worker |

## Data, training and workflows

Official comparison sources: [data formats](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/data/index.html),
[training catalogue](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/train/index.html)
and [command-line interface](https://docs.deepmodeling.com/projects/deepmd/en/v3.1.3/cli.html).
The native trainer is a separate implementation with its own request schema;
an official `input.json` is not a native training request.

| Feature | Current omniMD implementation | What remains |
| --- | --- | --- |
| DeepMD standard NPY data | Partial: explicitly ordered sets, C-order float64 arrays, fixed real type map, optional E/F/V; the request can declare a wider type map and a prefix for the frame IDs | Optional v2 explicit fparam/aparam float64 arrays added; mixed types, spin, arbitrary dtypes/layouts and other formats remain unsupported |
| XYZ / extxyz | Import of plain XYZ and of a strict labeled extxyz profile with explicit units/PBC; `export-xyz` writes a dataset in that profile (geometry, the labels a frame has, its ID as comment), read back to the same numbers | General ASE metadata and stress conversion are not inferred; parameterized datasets are not exported |
| Dataset preflight | `inspect-dataset`: complete structural check, exact read-byte SHA256, counts, PBC and label coverage | Source hashes are declarations; model suitability and trainer limits are separate |
| Batch E/F/V assessment | Engine retains one model; on the GPU runtime `batch-eval` sends a batch of frames in one device pass, other backends stream single-frame calls. C API standalone CLI additionally packs homogeneous multi-frame calls | TF homogeneous C API batch/atomic CPU comparisons passed; engine retains one call per frame, including parameterized TF/PT; the C API cannot tell whether neighbors were dropped (`null` in the last record) |
| Dataset subset selection | Hash-bound explicit IDs; complete input validation; source-order frames, preserved IDs/labels, new contiguous indices and bundle receipt; `merge-datasets` joins 2 to 256 datasets without frame or atom parameters and with the same type map, units and virial convention into one | [Scope and replay](engine/DATASET_SELECTION.md); 10000 IDs / 256 MiB subset bounds; no external labeling or automatic active learning |
| Model disagreement | `model-deviation` on the CPU or on one GPU (there every member needs `gpu_runtime`): 2..16 retained models, absolute population E/atom, vector F and nine-component V/atom deviations, explicit candidate interval; on the GPU runtime the members of one architecture are evaluated together, a batch of frames per device pass; `run` and `run-replicas` can carry the other members along (`deviation`) and write the deviation and the candidate mark of every sampled frame, and `import-trajectory` can keep the candidates only; `collect-candidates` writes the candidates of a whole exploration (1 to 4096 such trajectories, those of `run-replicas` directories included) as one dataset, at most `max_per_trajectory` of a run and evenly spread in time, with a summary of the accurate, candidate and failed frames of every run; `import-trajectory` turns the sampled frames of a finished run (fixed cell or constant pressure) into the unlabeled dataset it reads | [Scope and replay](engine/MODEL_DEVIATION.md); native CPU verified; the GPU runtime is tested against the CPU (`engine/tests/gpu_runtime.rs`, passed at `eb1bde0`: [record](validation/LINUX_CUDA_VALIDATION.md)); C API ensemble route (CPU only) unverified; the steps train, run, import, deviation, selection, labeling and merging the new frames into the training set are separate commands ([one round in order](WORKFLOW.md#6-an-active-learning-iteration-on-the-gpu-runtime)), with no driver that loops over them |
| External label return | Hash-bound job preparation and E/F/optional-V import; exact geometry/atom/parameter identity; fill missing labels, preserve source order/v2 | [Contract and replay](engine/EXTERNAL_LABELS.md); calculator/provenance declarations unverified; no job submission or automatic training |
| Readout training | CPU default; optional native CUDA E/F/V feature columns, CPU rank-aware QR and assessment, optional bias | Frozen hidden layers; bounded dense solve; [microcase slower on CUDA](native/fixtures/cuda-readout-report.json); separate full-network route below |
| Full supported-network training | CPU default; optional bounded CUDA all-neural E/F and optional V gradients and Adam, tanh/linear, checkpoint/restart | CPU geometry/reduction/assessment retained; prediction/loss seeds default CPU with explicit tiled GPU alternative; fixed normalization/cutoff/selection/atomic offsets; independent one-side copies; [CUDA bounds](native/CUDA_FULL_TRAINING.md) |
| CUDA gradient executor | Hyperdual default; explicit cached reverse accumulation, same shape/work bounds, 64 MiB planned device-buffer payload | [Activation and evidence](native/CUDA_REVERSE_TRAINING.md); full-batch reverse checkpoint v4 (minibatch v5, explicit schedule v6, tiling v7, GPU loss v8, expanded frame ceiling v9), no executor switch on resume; payload excludes driver/context memory |
| Multi-frame CUDA reverse | Explicit `cuda_tiling`; four gradient kernels per packed tile with default CPU loss, original batch normalization/reduction/Adam boundaries; v7 executor identity | [Contract](native/TILED_TRAINING.md); up to 32 frames/1024 total atoms subject to work/payload planning; default 64 atoms/frame, explicit larger ceiling below; architecture bounds unchanged; CPU geometry remains; GPU prediction/seeds is a separate opt-in below |
| GPU prediction/loss seeds | Explicit `cuda_loss="gpu"` with reverse+tiling; E/F/V, detached seeds and reused primal intermediates; ten kernels/tile; immutable v8 (v9 with expanded frame ceiling) | [Contract](native/DEVICE_LOSS_TRAINING.md); CPU loss remains default, geometry/scalars/reduction/assessment remain CPU; current workload measurements are in [step 27](BOUNDED_TRAINING_GUIDE.md#27-use-resident-gpu-training-state-and-interpret-measured-speed) |
| Resident GPU optimizer state | Automatic within explicit reverse/tiled GPU-loss full training; per-update status checks, validated host snapshots at original save boundaries; packed inputs with 256-byte offsets | [Contract/evidence](native/RESIDENT_STATE_TRAINING.md); unchanged FP64 kernels and checkpoint versions; combined whole-run time reductions versus `201cdef`: public 7.7%, medium synthetic 2.4%; medium incremental gain over transfer-only unresolved; tiny prefers CPU; frequent saves reduce benefit; Windows-only acceptance |
| Larger CUDA training frames | Explicit `cuda_tiling.max_atoms_per_frame=64..256`, default 64; reverse tiling only; v9 for >64, GPU-loss backend v2 | [Contract](native/LARGE_FRAME_TRAINING.md); no work/payload increase; 112-parameter fixture fits 256, 466-parameter example effective capacity 138 rejects 256; CPU/untiled remain 64; new v9 Linux unverified; no speed claim |
| Fixed training geometry | Explicit CUDA full-training cache, both gradient executors; default false; 64 MiB retained host payload; exact identity checks | [Contract](native/FIXED_GEOMETRY_TRAINING.md); fixed training frames only; cache may toggle on resume; excludes temporary/allocator memory, assessment and current-loss directions |
| Virial supervision | Optional full-network CPU/CUDA loss on all nine row-strain virial entries per atom; explicit positive weight/scale; loss-bound full-batch CPU/hyperdual v3 or reverse v4; minibatch v5; explicit schedule v6; tiling v7; GPU loss v8; expanded frame ceiling v9 | [Contract](native/VIRIAL_TRAINING.md); E/F labels still required; readout QR remains E/F-only; no stress/volume conversion |
| Split/provenance | Seeded or explicit held-out IDs, dataset/source hashes, validation isolation | No trajectory-independent split guarantee from random frames |
| Deterministic minibatches | Explicit batch size/seed/order on CPU and both CUDA executors; actual-count tail normalization; v5/v6/v7/v8/v9 next-batch sampler and exact restart | [Contract](native/MINIBATCH_TRAINING.md); full-batch default; memory 1024 frames, explicit indexed access has separate bounds; no convergence equivalence claim |
| Indexed training input | Explicit indexed v1 JSONL with minibatches; framewise read, offset/ID/line SHA index, whole-file checks before publication; runtime storage-mode switching | [Bounds and evidence](native/INDEXED_TRAINING.md); max 100000 frames/16 GiB input, 256 KiB record, 64 MiB index payload; metadata/sampler O(N); default 64 training atoms, explicit bounded expansion to 256; maximum dataset ceiling not benchmarked |
| Startup validation | One complete validation inside the trainer; reuse returned layout and omit duplicate CLI preflight; two frame passes removed per invocation | [CPU acceptance](evidence/native-indexed-startup-integrated.json); constructor/public validation, per-read hashes and publication whole-file checks retained; overlapping timing fields are diagnostic |
| Learning-rate schedules | Explicit constant or exponential staircase by globally completed optimizer updates; CPU and both CUDA full trainers; immutable v6 identity (v7 tiling, v8 GPU loss, v9 expanded frame ceiling) | [Contract](native/LEARNING_RATE.md); absent/null retains constant/v1-v5; no warmup, continuous/adaptive decay, rate floor or scheduled loss weights |
| Dataset statistics | `omnimd-native-stat` and `omnimd_native::stats`: `dp neighbor-stat` (smallest distance, largest per-type neighbor counts, `sel: auto`), se_e2_a input statistics `davg`/`dstd`, energy bias by minimum-norm least squares; for `dpa1` the library, not the program, has the neighbor count over all types and the widths `dstd`; all cores, results independent of thread count | Match DeePMD-kit 3.1.3 (`NeighborStatOP`, `compute_input_stats`, `compute_stats_from_redu`) to 1e-8 on a mixed-composition fixture; CPU brute-force neighbor search; one JSONL dataset at a time, at most 10,000 frames and 128 MiB, energy and forces on every frame (no multi-system sampling); applied by `omnimd-native-gpu-train` when it starts from a DeePMD `model` section; not used by the bounded trainers |
| GPU inference (`se_e2_a`, `se_e2_r`, `se_e3`, hybrids of them, `dpa1` with `attn_layer` 0) | Feature `gpu` (`omnimd-gpu` crate): `GpuPotential<f32 or f64>` with device cell-list neighbors (a search that keeps its buffers: one upload and one launch per step, or, from 3,072 atoms of one periodic system that no list names, the positions' upload and three packing kernels before the search), one download per evaluation (into page-locked memory kept between evaluations; the sums of each frame formed on the device in passes of 576 centers and more; with an se_e3 descriptor a pass brings the neighbor counts back once more, unless it reads the tables of every such descriptor, has at most 1,024 atoms and is one chunk even with every neighbor slot full), no work for empty neighbor slots, fused embedding kernel, fused fitting kernels whose wide first layer runs in shared-memory tiles and whose other layers take two rows a block (float32), optional model compression (`compress`, `--compress RMIN`: piecewise quintic embedding tables in pieces of uneven length within a tolerance of the nets, exact-network fallback for frames outside the table range), cuBLAS fitting nets, float64 geometry and float64 sums for forces and virial (a float32 model is single precision from the stored environment matrix to its adjoint), memory-bounded chunks; a batch of frames, for one model or for several models of one architecture (a committee), in one pass over the device (`eval_batch`, `GpuPotential::committee`); `omnimd-native-gpu-eval` (`--batch`, `--member`), and engine `run`/`run-replicas`/`check`/`minimize`/`model-info`/`batch-eval`/`model-deviation` with `options.gpu_runtime` (`--features native-gpu`), the last two a batch of frames at a time | Float64 `se_e2_a` equals DeePMD-kit 3.1.3 on the water benchmark and on a tight-`sel` fixture (DeePMD-kit 3 neighbor selection), the other descriptors as their rows above say; [timings](bench/results/SUMMARY.md), [device cost model](gpu/README.md); inference only; a descriptor whose force kernels need more than 48 KiB of shared memory for an atom (it grows with the embedding width and the neighbor slots) is refused; no Verlet skin (priced against the search it would replace and left out: [device notes](gpu/README.md)); the CPU `NativePotential` still rejects frames with more neighbors than `sel` |
| GPU training of se_e2_a, se_e2_r and se_e3, alone or in a hybrid, and of `dpa1` with `attn_layer` 0 (its state is in its row above) | `omnimd-native-gpu-train` (feature `gpu`): se_e2_a or se_e2_r, with an embedding net per pair of types or per neighbor type (`type_one_side`, kept tied), se_e3 with a net per pair of neighbor types, or a hybrid of such descriptors, each with its own cutoffs, `sel`, nets and statistics; DeePMD `ener` loss with energy, force and virial terms (a term with a zero prefactor at either end is off, as in the PyTorch backend), prefactors tied to the learning rate, stepped exponential decay, Adam; from a DeePMD `model` section (fresh networks, `davg`/`dstd`, energy bias or `atom_ener`, which is refused for `dpa1`, and `sel: auto` from the data) or from an existing native model; float64 networks, or float32 networks over float64 parameters; snapshots of model and optimizer state and restart from them (the optimizer state names its model file and is refused with another; a state of the first file version names none and is taken with a warning); validation frames in the learning curve; several requests (for example the members of an ensemble) trained at once on one device; per-stage timing | [Contract, checks and a full run](native/GPU_TRAINING.md): gradient verified against finite differences; four models of 300,000 steps on the frames of the HAP pipeline's iteration-0 training in 30 minutes, with the sealed-test errors of the pipeline's DeePMD models (force RMSE 0.0698 to 0.0723 against 0.0699 to 0.0711 eV/Å) and the same exploration statistics; 604 steps/s in float32 and 289 in float64 on that model with the 196 frames now in the pipeline's directory, 544 and 252 with the 171 it was trained on (DeePMD-kit: 12.3 recorded, 10.4 measured on the 171); se_e2_r with a net per neighbor type 1,246 and 443 steps/s on the 171 frames (DeePMD-kit 41.3 on the same request), with the sealed-test errors of DeePMD-kit after 20,000 steps of it (four seeds each, force RMSE 0.304 to 0.352 against 0.338 to 0.347 eV/Å) and 0.153 to 0.157 after the full schedule (0.155 to 0.183 with a net per pair of types, se_e2_a 0.0698 to 0.0723); a hybrid of se_e2_a to 4 Å and se_e2_r to 6 Å 471 and 220 steps/s (DeePMD-kit 27.8 on the same request), its step DeePMD-kit's for the energy and force terms (given DeePMD-kit's initial model and frame order, a float64 replay of 4,000 steps ends 4e-10 from DeePMD-kit's parameters on average), 0.072 to 0.075 eV/Å after the full schedule; se_e3 to 4 Å 1,293 and 355 steps/s (DeePMD-kit 19.3) and the pipeline's se_e2_a with it 414 and 160 (DeePMD-kit 7.0), its step DeePMD-kit's again (a float64 replay of 4,000 steps ends 9e-11 from DeePMD-kit's parameters with se_e3 alone, and 3e-8 to 5e-8 with a hybrid of se_e2_a and se_e3 in a run that amplifies a change of its initial model two thousand times), 0.064 to 0.066 eV/Å after the full schedule with se_e3 beside the pipeline's se_e2_a; one GPU, one frame at a time (of an se_e3 descriptor all pairs of every atom's neighbors at once), a training set of at most 10,000 frames and 128 MiB, with energy and forces on every frame; a descriptor whose kernels need more than 48 KiB of shared memory for a block (it grows with the embedding width and the neighbor slots) is refused; no fine-tuning controls or fparam/aparam |
| Model test against labels | `omnimd-native-gpu-test MODEL DATASET`: energy RMSE/MAE per atom, force RMSE/MAE and virial RMSE per atom, overall and per system (the counterpart of `dp test`); a dataset of at most 10,000 frames and 128 MiB, with energy and forces on every frame | Reproduces the recorded sealed-test errors of a converted DeePMD ensemble to their printed precision; GPU runtime only |
| Generic DeepMD training options | Missing | Sharded, distributed and multi-task training; end-to-end GPU execution of the bounded trainers (the GPU trainer, in the GPU training row above, returns to the host for the loss each step); generic pretrained adaptation and broader architectures |
| Training monitoring | JSON reports and checkpoints; `omnimd-native-gpu-train` also writes a learning-curve file during the run (`disp_file`), with DeePMD-kit's columns for the energy, force and virial errors and the learning rate, but not its total error (`rmse_trn`, `rmse_val`) | No TensorBoard integration or live monitoring service |
| Freeze/export | Native training writes native-v1 JSON, reload checked (by the GPU trainer only for the model it starts from, before the first step); [`export_deepmd.py`](native/CONVERSION.md#back-to-deepmd-kit) writes such a model as a DeePMD-kit 3.1.3 `.dp`/YAML file, which `dp convert-backend` turns into a frozen `.pth` or `.pb` (the `.pb` not for every fitting net; of `dpa1` use only the `.pth`) | No training checkpoint (`.pt`): continuing a training in DeePMD-kit from an exported model is untested |
| Physical-label pilot and diagnosis | Original 1,000-update fit plus one comparison changing only energy weight 1->0.1; same 531 parameters, initialization and 168 train/43 diagnostic-validation split; two-step CPU/GPU optimizer consistency checked | [Measured tradeoff](validation/PHYSICAL_DATA_VALIDATION.md#bounded-training-diagnosis): validation F 3.933565 initial / 4.164336 original / 3.707381 new eV/angstrom; E/atom 0.569513 / 0.455950 / 0.523472 eV/atom; new training total-E RMSE 6.650750 exceeds initial 6.626241 eV; models unsuitable, no untouched final test or v9 validation |
| Model information | `capabilities` static and GPU-free; `model-info` loads selected model | Metadata does not prove graph architecture, training units or GPU execution |
| Geometry minimization | Fixed-cell Armijo steepest descent, explicit force/energy criteria, geometry-only exports | Cell relaxation, other minimizers and production convergence validation |
| MD | Actual omniMD System, several independent systems of one model advanced together with one batched model evaluation per step (`run-replicas`, each replica with its own ensemble, trajectory and checkpoints), NVE Verlet, CSVR NVT and constant-pressure NPT (CSVR plus stochastic cell rescaling with isotropic, semi-isotropic, per-axis or fully flexible cell, optionally with fixed axes, and a Metropolis acceptance test, so the sampled ensemble does not depend on the barostat settings), combined evaluation cache, pressure and volume in every periodic frame, evaluations that dropped neighbors marked and counted where the backend can tell, exact same-environment restart on the native CPU, on the bounded CUDA path and of TensorFlow models through the C API on the CPU (not on the GPU runtime, where the order of the force sums varies: a run and its restart can drift apart) | Fixed parameters added for CPU C API; PT restart is numerical, not bitwise, due to runtime first-call roundoff. [NPT contract and checks](engine/README.md#configuration-and-units): sampled volume distribution verified on test systems and against a recorded LAMMPS `fix npt tri` run of a trained model; each cell move costs one extra model evaluation; no surface-tension coupling. Constraints/domain decomposition/classical mixing remain missing |
| Third-party ecosystem | No new LAMMPS/ASE/i-PI/GROMACS interface provided by this runner | Official external integrations remain separate projects |

## Integrated scope and validation boundaries

- C API source `1aee39c` is integrated as `3be7687`: adapter-local batched E/F/V,
  explicit frame/atom parameters, optional atomic outputs and standalone
  inspection. All 17 library and four CLI tests pass on the integrated tree.
  Follow-up `ce27786` is integrated as `87abf57`: real CPU TF batch/parameters,
  PT explicit/defaults and atomic comparisons passed; 23 library and 5 CLI
  checks pass. No new C API GPU-path validation is claimed.
- Shared Frame/Evaluation data are unchanged; Potential gained a defaulted
  `eval_batch` and a Committee trait was added. Later (2026-11-27) Potential
  gained a defaulted `eval_into`, which writes one frame into an evaluation
  the caller keeps: the GPU runtime writes the forces in place
  (`GpuPotential::evaluate_into`), and the MD loop of one system swaps a
  spare evaluation in ([summary](bench/results/SUMMARY.md)).
  Later still (2026-12-04) `ModelMetadata::type_keys` and
  `Frame::type_ids_into` were added: the keys of a type map validated once,
  and a frame's names mapped into a kept buffer; `Frame::type_ids` keeps
  its signature and its result. The GPU runtime packs the neighbor search's
  input on the device when a search holds one periodic system of at least
  3,072 atoms (a frame alone, or a batch of one frame); batches of two
  frames or more, open cells and systems named by a list keep the host's pack
  (`OMNIMD_DEVICE_PACK_ATOMS` overrides the threshold). The same day
  `Potential` gained the defaulted `truncated` and `reports_truncation` (#51):
  whether the backend dropped neighbors beyond `sel`, frame by frame, and
  whether it can tell; `Committee::member_dropped_neighbors` says the same of
  every member since 2026-12-26. Since #58 a search or a pass of more than 715,827,882
  atoms fails with an error, and so does one whose cells or frame sums pass
  the kernels' 32-bit indices.
  On the GPU runtime `batch-eval`, `model-deviation` and `run-replicas` evaluate
  frames in batches; the C API and CPU backends keep single-frame calls. Engine
  dataset v2 and fixed MD now
  carry CPU C API parameters; parameter-free records remain compatible. Use the separate
  [C API CLI guide](deepmd/BACKEND_GUIDE.md) and [engine guide](engine/PARAMETERS.md). Native inference
  has not acquired C API-only parameter/atomic/model capabilities.
- Native source `b6b7aa7` is integrated as `887c52d`. Final integrated GPU checks
  passed warmed same-model parity, old/new/CPU complete 20-step NVE, exact restart
  and a seven-frame candidate-cache motion/rebuild sequence. See the
  [integrated receipt](evidence/native-cuda-integrated-fit.json).
- The complete [CPU tutorial](evidence/cpu-tutorial-integrated.json) was rerun with
  the final feature-enabled engine selecting CPU explicitly: import, inspection,
  readout training, batch assessment, CSVR NVT and exact checkpoint continuation.

- Native readout source `dc5449e` is integrated as `65a7192`. CUDA computes feature
  columns only; QR/reference/assessment remain CPU. B recorded GPU parity, while
  A runs CPU-safe integration checks without a GPU context.

- Engine CPU model-deviation is committed as `304e818`; native-only CUDA readout
  integration is `65a7192`, with top-level scope update `4f41f15`. The subsequent
  hash-bound subset workflow is covered by [its receipt](evidence/dataset-selection.json),
  including CPU `train-native` on preserved existing labels. These new checks
  do not rerun GPU acceptance. The subsequent [engine parameter receipt](evidence/engine-parameters.json)
  records TF/PT CPU batch, explicit/default fixed MD and restart. TF replay is
  bitwise exact; PT has measured runtime first-call roundoff, with zero coordinate
  difference and maximum restart velocity difference 2.65e-23 Angstrom/fs.

- Native CUDA full-training source `f4dbf62` is integrated as `02b5457`. B records
  independent CPU-gradient parity, all 112 parameters trained, 300-step learning
  and exact 150+150 continuation. The 64-atom 3.46x ratio is a warmed gradient
  stage measurement; tiny whole training is slower. [B receipt](native/fixtures/cuda-full-training-report.json).
  This earlier result does not cover Linux CUDA or physical training accuracy;
  [later Linux evidence](validation/LINUX_CUDA_VALIDATION.md) covers the bounded tiled path.
  The final integrated
  [engine CLI receipt](evidence/native-cuda-full-integrated.json) records six steps,
  exact 3+3 model/moment continuation, all 112 parameters changed, zero reload
  E/F/V difference and rejected backend switching. Seven CPU-safe affected
  checks and the final release build passed.

- Optional virial-loss source `d12fdb5` is integrated as `7d3d472`, following the
  external-label workflow `69cdf12`. [Final short CLI acceptance](evidence/native-virial-integrated.json)
  records exact v3 3+3 continuation, six-step CPU/CUDA parameter/model parity,
  unchanged E/F CUDA-v2 continuation and rejected objective/backend changes.
  B's independent gradient and 300-step evidence remains separate. Tiny complete
  joint training was slower on CUDA (1816 ms vs CPU 619 ms); no acceleration claim.

- Native reverse-gradient source `f33d332` is integrated as `f4e794a` on `78cfd034`.
  It is explicitly selected with `config.cuda_gradient="reverse"`; hyperdual
  remains the default. [Final CLI acceptance](evidence/native-reverse-integrated.json)
  records six E/F/V steps, exact v4 3+3 model/moment continuation, CPU E/F/V
  agreement within 4.45e-16, zero reload difference, and rejected loss/device/
  executor changes. Five CPU-safe checks and the offline release build passed.
  [B's separate receipt](native/fixtures/cuda-reverse-training-report.json) records
  all-parameter derivatives, 300-step learning and rotated fresh-process timings:
  medium CPU/hyperdual/reverse 2963/1349/877 ms; tiny CPU/reverse 615/1573 ms.
  CPU primal/loss seeds, geometry, stable reduction and assessment remain. No
  architecture/dataset bound was raised. Linux was outside this earlier check;
  see the subsequent [tiled Linux acceptance](validation/LINUX_CUDA_VALIDATION.md).

- Native fixed-geometry source `bbfecc6` is integrated as `a6a841d` on `94427ef`.
  [Final cache CLI acceptance](evidence/native-geometry-cache-integrated.json)
  records six reverse E/F/V steps, exact same-cache and both cache-toggle
  continuation, old uncached checkpoint compatibility, CPU parity and zero reload
  difference. Fifteen CPU-safe checks and the offline release build passed.
  [Native evidence](native/fixtures/fixed-geometry-training-report.json) separately
  covers both CUDA executors and bounded three-run timing medians. Cache arrays
  remain transient; fixed training frames only, unchanged numerical limits.

- Native minibatch source `3e7091c` is integrated as `5be7e49` on `b8ce8fa`.
  [Final engine acceptance](evidence/native-minibatch-integrated.json) records
  seven reverse E/F/V updates in batches 7,7,4,7,7,4,7; exact sampler agreement
  with an independent integer reference; mid-epoch/tail/cache-toggle restart;
  five refusal cases; CPU parity and exact old-v4 full-batch continuation.
  Ten CPU-safe checks and the locked offline release build passed. The
  [native receipt](native/fixtures/minibatch-training-report.json) separately
  covers both CUDA executors and actual v1-v4 150-to-300 continuation. No new
  performance result, streaming, larger dataset or physical accuracy is claimed.

- Native indexed-access source `be573fe` is integrated as `dc24b26` on `8f80ee5`.
  [Final engine acceptance](evidence/native-indexed-integrated.json) records
  seven indexed reverse updates and CPU comparison against actual prior memory
  checkpoints: exact model/Adam/sampler and initial/final train/validation metrics,
  identical exported model bytes, both storage/cache-switch directions and three
  refusal cases. Eleven CPU-safe checks and the offline release build passed.
  The [native capacity receipt](native/fixtures/indexed-training-report.json)
  separately covers both CUDA executors and the deliberately padded 2051-frame
  boundary input. That is not representative physical throughput; 100000 frames /
  16 GiB is the enforced ceiling, not a fully benchmarked operating point.

- Native startup source `cdf66b4` is integrated as `958b362` on `798d2d4`.
  [Final CPU CLI acceptance](evidence/native-indexed-startup-integrated.json)
  records fresh seven-update and old-checkpoint step-6-to-7 runs: exact checkpoint
  contents, exported model bytes, four partition metrics and sampler, with zero
  reload difference. Each removes 48 reads on 24 frames; whole-file counts remain
  nine and three. Default-memory equality and three pre-output refusals pass.
  Nine focused CPU checks and the offline release build pass. No GPU was used.
  [Separate native timing evidence](native/fixtures/indexed-startup-report.json)
  uses three alternating repeats with warm filesystem cache on deliberately
  padded 2051-frame input; these measurements are not general throughput claims.

- Native learning-rate source `63ea457` is integrated as `7fdb1e2` on `e0decf3`.
  [Final CPU engine acceptance](evidence/native-learning-rate-integrated.json)
  verifies seven scheduled updates, exact step-2/step-3 v6 continuation, constant
  equality with actual historical v5, null legacy restart, and three pre-output
  refusals. Three engine CPU-routing checks and the offline release build pass.
  [Separate native evidence](native/fixtures/learning-rate-report.json) covers
  fullbatch/minibatch/indexed/cache permutations on CPU and both CUDA executors;
  maximum parameter/moment differences from CPU are 9.44e-16 and 8.88e-16.
  These broad runs were not repeated by A; no speed, physics or size-limit change.

- Native tiled source `cce7f8c` is integrated as `0937cb9` on `6bb5295`.
  [Final engine acceptance](evidence/native-tiled-integrated.json) records seven
  scheduled updates: exact same-model framewise state/metrics, 43 frames in 19
  tiles, 76 rather than 172 gradient kernels, and exact step-2 v7 continuation
  with storage/cache switching. Three refusal cases, four host-only checks and
  the offline build pass. Reload differences are zero. B's separate
  [receipt](native/fixtures/tiled-training-report.json) covers gradients, failure
  atomicity, capacity boundaries and three-repeat synthetic timings; those broad
  checks and benchmarks were not rerun by A. No architecture limit is raised.

- Native GPU-loss source `36ee5cf` is integrated as `230279d` on `f6030da`.
  [Final engine receipt](evidence/native-device-loss-integrated.json) records
  historical v7 exact state/model/metrics/PTX, seven opt-in v8 updates with maximum
  parameter/moment difference 8.89e-16, exact v8 step-2 storage/cache-switch restart
  and zero reload difference. Three refusals, four host-only checks and offline
  build pass. [Separate native evidence](native/fixtures/device-loss-training-report.json)
  covers independent predictions/seeds/mixed derivatives, a finite-difference
  dimer and 1024-atom aggregate capacity. B's three-repeat synthetic medians show
  tiny regression and medium improvement; broad tests/benchmarks were not rerun.

- Linux evidence commit `1dc936c` validates the unchanged `06439f1` runtime on
  Ubuntu 22.04.5/WSL2 x86_64 with RTX 4090, driver 617.42 and NVRTC 12.9.86.
  [Receipt](evidence/native-linux-cuda.json): inference E/F/V errors
  0/4.44e-16/4.44e-16; 24-frame v8/v7 parameter/moment difference 5.83e-16;
  step-2 to step-7 v8 continuation exact, including exported model bytes.
  The v7 reference still uses CUDA gradients/Adam. Small single-process v8/v7
  times were 1.034/0.806 seconds, not a speed benchmark. No GPU fallback/error/
  retry; no source fix or new installation. This documentation integration
  does not rerun tests or broaden model/resource limits.

- Native large-frame source `c7ec6f1` is integrated unchanged on `cfe1680e`.
  [Final engine receipt](evidence/native-large-frame-integrated.json) records
  actual 256-atom frames/512-atom tiles, four updates, CPU/GPU-loss parameter/Adam
  difference 5.55e-17, exact v9 2+2 storage/cache-switch restart and zero reload
  E/F/V difference. Three refusals, four host-only checks and offline release
  build passed. B's [separate evidence](native/fixtures/large-frame-training-report.json)
  covers 32/83/128/256 atoms, independent derivatives, late-frame preflight,
  historical v8 identity and a 6+6 restart; no broad matrix was rerun by A.
  Existing budgets remain: the 466-parameter example rejects 256 at effective capacity 138.
  Separate single-process observations were 1554 ms CPU-loss CUDA and 1721 ms
  GPU-loss CUDA, not a speed claim. New v9 Linux execution remains unverified.

- Physical-label evidence `fd19b9f` retains the original 1,000-update result with
  published Gaussian 16 MN15/6-31G** labels: improved energy, worsening forces.
  Diagnosis source `bd82b25`, integrated as `0338e57`, compares the same initial
  model/data/split/steps with only energy weight 1->0.1. Validation E/atom RMSE is
  initial/original/new 0.569513/0.455950/0.523472 eV/atom; force RMSE is
  3.933565/4.164336/3.707381 eV/angstrom. New training total-E RMSE worsens versus
  initialization, 6.626241->6.650750 eV. This is a loss-weight tradeoff, not
  scientific acceptance. The 43 frames are diagnostic validation, with no
  untouched final test. [Full report](validation/PHYSICAL_DATA_VALIDATION.md#bounded-training-diagnosis)
  and [receipt](evidence/physical-nopbc-diagnosis.json) retain every composition.
- The separate two-update comparison checks all 531 parameters and Adam moments
  across CPU/CUDA, maximum difference about 1.11e-16 over 16 frame visits. It does
  not establish full-trajectory equivalence or rule out shared defects. New-model
  three-frame inference E/F/V differences are 0/8.88e-16/4.44e-16, reload zero;
  these are not physical-accuracy measurements. Only the default 64-atom ceiling/v8 with 7-10 atoms
  per frame was exercised. No new tests, training or implementation changes in integration.

- Packed-transfer/resident-state sources `cb2b94f`/`f4ca7f3` retain the original
  checkpoint cadence and all-frame export validation. The public integrated
  1,000-update run and historical 500+500 v8 continuation reproduce reference model,
  checkpoint, metrics and execution identity exactly. Native 29-test/CPU-only/v9
  acceptance is retained. Performance comes from the separate fixed rotating
  comparison, not the integration replay. See [step 27](BOUNDED_TRAINING_GUIDE.md#27-use-resident-gpu-training-state-and-interpret-measured-speed).

## Implementation order and acceptance gates

1. Engine preflight and reproducible executable workflow: delivered in this
   tranche, without a shared contract change. See [stepwise guide](GETTING_STARTED.md).
2. Native CUDA cooperative fitting is integrated and verified. Complete the
   separate GPU acceptance for any newly exposed C API parameter/batch path.
   CPU TF/PT acceptance is recorded. Keep CPU defaults and explicit devices.
3. Engine parameters use a versioned side context without changing shared Frame/EFV.
   New typed inputs/outputs (spin, tensor properties) still need versioned
   contracts, bounded validation, unsupported-input rejection and fixtures before
   engine exposure. A wrapper around an official API is labeled delegation.
4. Native descriptors beyond `se_e2_a`, `se_e2_r`, `se_e3`, their hybrids and `dpa1`
   without attention layers (and their training), and distributed simulation, require actual implementations
   and independent derivative, parity and restart tests. These are substantial
   future milestones, not enabled flags.

No percentage of complete DeepMD parity is claimed. Update the pinned baseline,
source version and evidence links together when the implemented scope changes.

Bounded multi-frame gradients and optional GPU predictions/seeds are implemented.
Remaining CPU work includes data validation/geometry/scalars, stable reduction/
clipping, assessment and export. Ten kernels per GPU-loss tile, transfers,
compilation/startup and constrained occupancy still cost time; the tiny benchmark
regressed. For the bounded full-network CUDA trainer of `train-native`,
limits remain 2048 parameters, width 32, 64 neighbor slots, default 64 atoms/frame with
explicit reverse-tiled expansion to at most 256 subject to unchanged tile work/
payload limits. The 466-parameter example cannot fit 256. The full-network CPU trainer
takes at most 10000 parameters, 128 neighbor slots and 64 atoms/frame. Larger physical workloads,
generic DeepMD architectures, new v9 Linux execution, Linux configurations beyond
the recorded WSL2/container case and distributed/CPU-free training remain
unsupported or unvalidated.
The GPU runtime trainer does not have these limits; its own are in the GPU
training row above.
The physical-label pilot and comparison add pipeline and loss-tradeoff evidence,
but both models remain unsuitable. Diagnostic validation is not a final test;
this is not a scientific acceptance milestone.
See [the roadmap](../ROADMAP.md#remaining-end-to-end-and-model-limits). No next
feature was started by the integration tranche of 2026-10-16.
