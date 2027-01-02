# Changelog

## Unreleased

Counted from `aced665` (2026-10-16), the last state that the
[publication history](mlmd/archive/RELEASE.md) records as published; what was
there by then is not listed. The work went into the public development branch
step by step, so changes and faults of parts that are themselves new since then
are listed too. Numbers are pull requests.

### New

- **A GPU runtime** for native models (features `gpu` and `native-gpu`), beside
  the older bounded CUDA path and without its limits on the size of the
  networks: se_e2_a, se_e2_r, se_e3 and hybrids of them, in float64 or float32,
  with the exact networks or with embedding tables, large frames in chunks,
  several frames or models in one pass (#11, #12, #13, #18, #26, #28, #29, #32,
  #33). It needs an NVIDIA card and the CUDA 12 libraries NVRTC and cuBLAS. When
  an atom has more neighbors than `sel` it keeps the nearest, as DeePMD-kit 3
  does outside LAMMPS. `omnimd-mlmd` uses it for dynamics, minimization, batch
  evaluation and model deviation when the model options of a request have
  `gpu_runtime` and a `device` `cuda:N`; the CPU stays the default.
  `omnimd-native-gpu-eval` evaluates frames by itself. The CPU evaluates
  se_e2_r, se_e3 and hybrid models now too (#26, #28, #29).
- **A trainer on it**, `omnimd-native-gpu-train`, for the same descriptors, with
  DeePMD-kit's `ener` loss, learning-rate schedule and Adam settings, snapshots
  and restart (#14, #15, #27, #30, #31). `omnimd-native-gpu-test` gives the
  errors of a model against labels (#14), `omnimd-native-stat` DeePMD-kit's
  statistics of a dataset (#12).
- **DPA-1 without attention layers** (`dpa1` with `attn_layer` 0): conversion
  and evaluation on the CPU (#74), its parameter gradient and input statistics
  in the library (#76), evaluation (#78) and training (#81) on the GPU runtime.
  The CPU refuses a frame in which an atom has more neighbors than `sel`; the
  GPU runtime takes the nearest and says so. Only models with `tebd_input_mode`
  `"concat"` and zero means are taken. No speed of dpa1 is given: no time
  measured with it is a result.
- **Export to DeePMD-kit 3.1.3** of se_e2_a, se_e2_r, se_e3 and hybrid models
  (#62), whose own commands make of it the model that LAMMPS loads (run there
  with exported se_e2_a models and, for three steps, with one small hybrid); of
  dpa1 models too (#75), of which one was run there, a crystal of 88 atoms for
  200 steps on the CPU and 200 with the card visible (#99). In DeePMD-kit itself
  the frozen `.pth` of one trained se_e2_a model gave omniMD's energy, forces
  and virial, those of trained dpa1 models gave omniMD's test errors, and small
  models gave what the DeePMD-kit models they came from give. Of a dpa1 model no
  other file than the `.pth` is to be used.
  [Which file LAMMPS needs](mlmd/native/CONVERSION.md#faults-of-deepmd-kit-313-to-know-about)
  depends on faults of DeePMD-kit that give wrong forces without a message.
- The converter from DeePMD-kit takes se_e2_r, se_e3, hybrid and dpa1 models,
  all with `--geometry dpmodel`, and models whose precision is `default` (#13,
  #26, #28, #29, #74). It marks models with one embedding net per neighbor type
  with `"type_one_side": true`; builds from before #27 refuse such a file.
- Dynamics at constant pressure, `npt_csvr_crescale`, with an isotropic,
  semi-isotropic, per-axis or fully flexible cell; the isotropic and the per-axis
  one also with fixed axes (#14, #15).
- `run-replicas`: up to 1,024 independent runs of one model advanced together
  (#19).
- For exploration: the other models of an ensemble compared along a run (#21),
  `collect-candidates` (#23), `import-trajectory` (#14), `merge-datasets` (#15)
  and `export-xyz` (#25); `import-deepmd` takes an `id_prefix` and a `type_map`
  (#15).
- Timings against DeePMD-kit 3.1.3 of 2026-12-30 (#94), on one RTX 4090. Water
  of 192 to 12,288 atoms, untrained se_e2_a models, DeePMD-kit with the atoms
  held in place: in float64 it took 4.5 to 9.1 times as long with the exact
  networks and 3.7 to 12.3 times with tables, in float32 8.4 to 36.3 and 10.7 to
  41.7 times. omniMD's tables are short for untrained networks; no ratio with
  tables exists for a trained model. The largest ratios are at 192 atoms, where
  most of DeePMD-kit's step does not depend on the number of atoms. Dynamics of
  one trained model of 88 to 224 atoms, exact networks in float64: 9.1 to 16.4
  times. DeePMD-kit is not shown to have run in its fastest setting; the
  [summary](mlmd/bench/results/SUMMARY.md#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30)
  has the tables and what was not alike.

### Changed

- **Rust 1.88** is the oldest version that builds the `mlmd` workspace, and CI
  builds it with that version. The 1.82 declared before did not hold:
  `libloading` 0.9.0, which came with the GPU runtime, asks for 1.88 (#92).
- The root crates with their default features need PyTorch 2.15.0: `tch` is
  pinned to a revision that takes no other (#59). The `mlmd` workspace does not
  use it.
- Neighbors dropped beyond `sel` on the GPU runtime are reported: by `run`,
  `run-replicas`, `minimize`, `batch-eval` and `model-deviation` with a warning,
  a mark in the record and a count at the end, for every model of an ensemble,
  by `check` in its line of output, and by the trainer and
  `omnimd-native-gpu-eval` (#51, #68, #70, #71). The count is `null` for models
  that run through DeePMD-kit's C API, which cannot tell.
- `model-deviation` runs on the GPU runtime too and counts the frames below and
  above the force window (#13, #14, #18).
- Frames of periodic systems in a trajectory carry the pressure and the volume
  (#14).
- An optimizer state of the GPU trainer names its model file. One that belongs
  to another model file, or is damaged, is refused; one written before that is
  read with a warning (#79).
- Embedding tables are pieces of uneven length, each within a tolerance of its
  network, and `table_step` names that tolerance (#32, #33). The first tables,
  with a knot every `table_step`, put forces of some trained models up to 1.1e-3
  eV/angstrom off.
- The GPU runtime became faster in many steps (#16, #17, #22, #24, #34 to #41,
  #43 to #45, #48, #52), a plain run also by a lighter step on the host (#19),
  and the start with tables (#20). Against the build of #41, timed beside it on
  2026-12-30, 23 of 40 cases were faster, 17 showed no change and none was
  slower; water under se_e2_a with float32 tables took 24.7% less time at 12,288
  atoms and 26.6% less at 98,304 (#94).
- For code that implements `Potential`: the trait has new methods, all with
  defaults (#18, #48, #51, #71).
- Tests that need a GPU print their names when they skip for want of one (#61).
- Six documents moved to `mlmd/archive/` and `mlmd/validation/` (#54;
  [old and new paths](mlmd/archive/PATH_MAP.md)).

### Fixed

- A kinetic energy that overflows fails the step, which is taken back, instead
  of ending the program with a panic (#49).
- The exponential learning rate of the bounded trainers no longer depends on the
  compiler omniMD was built with (#11).
- On the GPU runtime, an se_e3 atom with more neighbors than its kernel has
  threads (257, 260 and 300 were tried) had a force off by 4e-9 to 1.5e-8
  eV/angstrom. It no longer has; the cause was not found (#36).
- The GPU evaluator copied memory that nothing had written. Traced, none of it
  reached an output; the outputs before and after were compared in 12 cases and
  agree within the bounds set for that (#57). One se_e3 test of the trainer has
  not been run to its end under the checker for unwritten memory (initcheck): it
  ran out of memory in the last of its seven parts. That part was then run by
  itself, from a copy of its lines, with nothing reported.
- Sizes past the 32-bit numbers of the GPU kernels are refused with an error, in
  the evaluator (#58) and in the trainer (#69).
- Where all environment entries of a dataset are equal, as in a perfect crystal,
  rounding could give a width that is not a number, and the model was refused
  (#73).

### Known limits

- Alpha software. No trained model comes with it, and nothing here is qualified
  for production.
- Not there: attention layers, DPA-2 and DPA-3, spin, more than one GPU. The GPU
  trainer takes at most 10,000 frames and 128 MiB, works on one frame at a time
  (`batch_size` frames a step), and builds tanh networks only. A descriptor
  whose kernels need more than 48 KiB of shared memory is refused.
- Forces on the GPU runtime, and in some cases the virial, differ in the last
  digits from run to run, so neither a trajectory nor a training is repeated bit
  for bit.
- Training against DeePMD-kit's own water and methane examples missed the bar
  set for it: the energy error of water was 1.15 times DeePMD-kit's, the bar 1.1
  (#65). The maintainer accepted the training on replays of DeePMD-kit's runs,
  which end at its errors but for one seed of four in one of the three examples
  (#66; [plan](mlmd/PLAN.md#where-things-stand)). Those replays are all of
  se_e2_a and do not cover batches that mix systems, the virial term or float32
  networks.
- The training of dpa1 without attention layers follows DeePMD-kit's, from its start model and in its order of the frames, in the three cases of the rule
  (#96; [record](mlmd/bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31)).
  Trainings from omniMD's own start were compared with DeePMD-kit's in two cases:
  [not decided by the rule](mlmd/bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02)
  (#97).
- 1 ns of hydroxyapatite in LAMMPS and in `omnimd-mlmd`, under one se_e2_a model
  that omniMD trained and exported, compared by a rule set before the runs
  (#86):
  met, Nose-Hoover not tested; O-H stretch energy open: LAMMPS 0.81 of kT in three runs, omniMD 1.00
  ([record](mlmd/bench/results/SUMMARY.md#1-ns-of-hap-in-lammps-and-in-the-native-engine-the-same-ensemble-by-the-rule-the-o-h-stretch-open-2026-12-29)).
- 100 ps at constant energy, 88 atoms of hydroxyapatite, two seeds: all runs of
  omniMD and of LAMMPS with DeePMD-kit drift less than the bound set before; that
  omniMD drifts no more than DeePMD-kit is not shown for every run (#67;
  [record](mlmd/validation/NVE_DRIFT.md)).
- The GPU runtime was tested on one card, an RTX 4090, under Windows. On Linux
  it was tested under WSL2 only
  ([records](mlmd/validation/LINUX_CUDA_VALIDATION.md)): against DeePMD-kit and
  Windows in a state from before dpa1 (#63), and by the test suites again with
  dpa1, in a rehearsal (#99). In the earlier state its numbers with tables
  differ from those on Windows by more than repeated runs do, in the forces by
  at most 3.2e-10 eV/angstrom. CI has no GPU.
