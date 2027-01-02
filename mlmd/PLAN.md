# omniMD plan, 2026-12-21

This plan replaces the one of 2026-10-29, which was kept outside the
repository and was never revised. Open defects and test gaps are not listed
here: they are numbered in [ROADMAP](../ROADMAP.md#open-items). Items marked
*provisional* were chosen by the coding assistant under the maintainer's
instruction of 2026-12-21 to decide autonomously; the maintainer has not
reviewed them and can reverse them. Brought up to date on 2027-01-02.

## Where things stand

| Milestone of the old plan | State |
| --- | --- |
| M0, one line of work | Done 2026-11-09 (#11) |
| M1, training parity on methane and water | **Missed as written; the training accepted on the replays by the maintainer**, both 2026-12-22 (unit 6 below): the energy error of water is 1.15 times DeePMD-kit's, the bar 1.1. Replays of DeePMD-kit's four water runs end at its errors to 1e-7, so for water (periodic, one frame a step, float64) the training step is the same. The replays of `nopbc` (no cell, 4 frames a step, three systems) end within 2.1e-4. Of `ch4` (7 frames a step, nets per pair of types) three seeds agree to 2e-7 and one misses the 1% asked for, by 10 to 12%: that run forks near step 1000, and with DeePMD-kit's float32 loss prefactors in omniMD a change of the initial numbers in the 14th digit moves the end by 11 to 14%, to within 0.5% of DeePMD-kit's. Accepted before that on another system: parity with DeePMD-kit's round-0 HAP models and a 4,000-step replay |
| M2, GPU inference at 12,288 atoms | Done ahead of time (bench/results/SUMMARY.md). The comparison with DeePMD-kit was timed again on 2026-12-30, with the build after #81 ([record](bench/results/SUMMARY.md#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30)) |
| M3a, compression | Done: tables built when a model is loaded, no `compress` command |
| M3, the HAP model | Met on different models than planned: the HAP pipeline's four se_e2_a models of iteration 4, which the pipeline marks as not production-qualified, instead of its October hybrid |
| M4, LAMMPS and 1 ns of HAP | Reshaped into P3 below: met 2026-12-29, Nose-Hoover not tested; O-H stretch energy open: LAMMPS 0.81 of kT in three runs, omniMD 1.00 ([record](bench/results/SUMMARY.md#1-ns-of-hap-in-lammps-and-in-the-native-engine-the-same-ensemble-by-the-rule-the-o-h-stretch-open-2026-12-29)) |
| M5, DPA-1 | Begun ahead of its date as P4 below: models without attention layers, on the CPU and on the GPU runtime, evaluation and training, whose tests passed on one RTX 4090 on 2026-12-29 and 30. The training of dpa1 without attention layers follows DeePMD-kit's, from its start model and in its order of the frames, in the three cases of a rule ([record](bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31), 2026-12-31). Whole trainings from omniMD's own fresh networks, statistics and order were compared with DeePMD-kit's by a rule, in two cases; its verdict is "not decided", since omniMD's energy error for water, 1.054 times DeePMD-kit's, is shown neither to be below the margin of the rule, 1.10 times DeePMD-kit's, nor to be larger than DeePMD-kit's at all, so neither "as good" nor "worse" is shown ([record](bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02), 2027-01-02) |
| M6, v0.2 | In preparation. Merged on 2026-12-30: the declared Rust version is true (1.88) and CI builds with it (#92), and the pages were revised after the code (#93); the guide still has places to mend. The version numbers are unchanged, and nothing is released; not due |

Never started and never rescheduled, dropped here until a measurement asks
for them: CUDA graphs, the nightly GPU runner (the only GPU is a desktop in
use), a Harbor task, safetensors and checkpoint v10, multi-core CPU
inference. Also never started, kept but unscheduled: Python bindings with an
ASE calculator; training batches by system, with `batch_size: "auto"` and
system probabilities (frames of several systems can be trained together
already); and MD that stays on the GPU between steps. DPA-2 inference follows
P4 below, without a date.

## Decisions

- **MD route (old ADR-7), provisional.** The native engine does exploration,
  training and tests. LAMMPS keeps what the engine has no counterpart for:
  PLUMED-biased runs and the HAP project's stage-7 validation. What links the
  two is an export of native models to DeePMD-kit, not a pair style of our
  own. The root workspace is therefore not frozen: it carries NPT and
  whatever the engine needs. A LAMMPS plugin is taken up only if the exported
  model proves too slow there. The HAP production workflow still does not
  depend on omniMD.
- **Forces (old ADR-4), superseded.** Forces are summed with atomic
  operations, so runs differ in the last bits. A change is judged against the
  base build's own run-to-run spread. A deterministic mode is a separate item
  if someone needs it.
- **Process (old ADR-9), adopted.** Feature branch, PR, CI on the final
  head finished, merge into `shawn_dev`. Green CI says of the GPU code only
  that it compiles: no CI job has a GPU. GPU results come from recorded local
  runs.

## Next units

**Order from 2026-12-27** (the maintainer's decision of that day: the HAP
pipeline pauses when the labels it was then computing are done, and omniMD then
has the machine. HAP has been paused since 2026-12-28, after the labels of its
iteration 7, counted from 0. The order within omniMD is the assistant's,
*provisional*):

1. P3 is over since 2026-12-29; its result is in the [table](#milestones-from-here)
   below.
2. Unit 8 is done. Unit 7 is set aside, behind the two points that follow.
3. P4, open. The training of dpa1 without attention layers follows
   DeePMD-kit's, from its start model and in its order of the frames, in the
   three cases of a rule ([record](bench/results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31),
   2026-12-31). Whole trainings from omniMD's own fresh networks, statistics and
   order were compared with DeePMD-kit's by a rule, in two cases; its verdict is
   "not decided", since omniMD's energy error for water, 1.054 times
   DeePMD-kit's, is shown neither to be below the margin of the rule, 1.10 times
   DeePMD-kit's, nor to be larger than DeePMD-kit's at all, so neither "as good"
   nor "worse" is shown
   ([record](bench/results/SUMMARY.md#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02),
   2027-01-02). Whether water is asked again is open; it would take a new
   rule with new seeds. The parts for the CPU are merged: conversion, evaluation,
   export, the parameter gradient and the input statistics (#74 to #76). The evaluation and the
   training on the GPU are merged since 2026-12-30 (#78, #81); their tests
   passed on the card on 2026-12-29 and 30. DPA-1 with attention layers is not
   begun; whether P4 needs it is for the maintainer to decide.
4. v0.2 (P5 below): what is merged of it is in the table above.

The numbered units, of which 7 is set aside:

1. Delivered on 2026-12-21: export of native models to DeePMD-kit, checked in
   DeePMD-kit and LAMMPS ([CONVERSION.md](native/CONVERSION.md#back-to-deepmd-kit)).
2. Done on 2026-12-23: 100 ps of NVE against DeePMD-kit in LAMMPS, all runs of
   both engines within the gate; "no worse than DeePMD-kit" is not shown for
   every run ([record](validation/NVE_DRIFT.md)). The other half of this unit,
   the first validation of the GPU runtime on Linux with a device, was done on
   2026-12-21 ([record](validation/LINUX_CUDA_VALIDATION.md)).
3. Delivered on 2026-12-21: CI for the root crates, a format check and advisory
   clippy (ROADMAP item 16); and for items 9, 12 and 17 device tests that name
   themselves when they skip, a job that compiles the CUDA sources, and a weekly
   release run with the ignored NPT test.
4. Delivered on 2026-12-21: local build and comparison tools in the repository
   ([scripts/local](scripts/local/README.md)); their runner sets
   `OMNIMD_REQUIRE_GPU` and records the driver and cuBLAS versions (item 11).
5. Delivered on 2026-12-21 (#60): records of #57 and #58; documents brought up
   to the code; ROADMAP's open items numbered, each with a unit or as an
   accepted risk.
6. Run on 2026-12-21 and 22, missed: M1 as first written, DeePMD-kit's methane
   and water examples, the same data, settings and steps, validation errors at
   most 1.1 times those of `dp train`
   ([record](bench/results/SUMMARY.md#training-against-deepmd-kit-on-its-own-examples-m1-missed-by-its-rule-the-training-step-the-same-for-water-2026-12-22)).
   The methane runs were replayed on 2026-12-22 at the maintainer's request
   ([record](bench/results/SUMMARY.md#replays-of-deepmd-kits-methane-runs-nopbc-the-same-one-seed-of-ch4-not-2026-12-22)):
   `nopbc` meets the criterion, `ch4` does not, for one seed of four, whose end
   rounding decides.
   Decided by the maintainer on 2026-12-22: the training is accepted on the
   replays, M1 stays recorded as missed by its rule, no further seeds are run,
   and the prefactors of the loss stay in float64. The replays did not cover:
   batches that mix systems (omniMD's own way, which DeePMD-kit has not), the
   virial term, float32 networks, and, for seed 2 of `ch4`, the change in the
   14th digit on omniMD as it is (it was made on a scratch build that rounds the
   prefactors as DeePMD-kit does).
7. Neighbor search kernel: an A/B under a rule written first. Set aside on
   2026-12-31 by the assistant, behind P4's training and v0.2: the gain of both
   candidates together priced from the records at 4% of an evaluation of many
   thousand atoms at the most, not measured anew. This is an order of the work,
   no result. The kernel took 13 to 14% of a float32 evaluation with tables at
   98,304 and 12,288 water atoms on 2026-11-23; #48 and #52 have shortened the
   evaluation since, and the share was not measured again.
8. Done on 2026-12-30 (#94): timings against DeePMD-kit again, since those of
   2026-11-22 predated #43 to #52, with the older build beside the new one and
   with the dynamics of a trained model, by a rule closed before the session
   ([record](bench/results/SUMMARY.md#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30)).
9. Done on 2026-12-26 (#68 to #71): the planned items of ROADMAP's list that
   are not above. A test of the evaluation program (item 13), the trainer's
   32-bit indices read and bounded (item 1), and dropped neighbors reported
   by the trainer, by `check`, `model-deviation`, `batch-eval` and `minimize`,
   and for every member of a committee (item 6).

## Milestones from here

| Milestone | Criterion | Date |
| --- | --- | --- |
| P1 | Units 1 to 5 merged | Met 2026-12-23, #60 to #64 and #67 (planned for 2027-01-08) |
| P2 (old M1) | Unit 6: run, missed by its rule; training accepted on the replays | Closed 2026-12-22 |
| P3 (old M4) | An omniMD-trained HAP model, exported: 1 ns of NVT in LAMMPS and in the native engine give the same RDFs, energy distribution and bond alarms | Met 2026-12-29 (planned for 2027-02-05), Nose-Hoover not tested; O-H stretch energy open: LAMMPS 0.81 of kT in three runs, omniMD 1.00 |
| P4 (old M5) | DPA-1: inference, then training, against DeePMD-kit | 2027-03-26, as before; begun 2026-12-27 |
| P5 (old M6) | v0.2 | 2027-04-30, as before; in preparation since 2026-12-30 (#92, #93), nothing released |
